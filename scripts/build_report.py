# -*- coding: utf-8 -*-
"""Build the research report (PDF and vector SVG figures) from saved results.

Reads only saved machine-readable outputs (summary.json, extended_analysis.json,
threshold_sweep.csv, cow_affected_pairs.json, diagnostic_pairs.csv,
simulated_worker_risk.json) and renders PDF via headless Chrome with embedded
vector SVG figures.

Usage:
    python3 scripts/build_report.py                # English report (default)
    python3 scripts/build_report.py --lang both    # English and Chinese editions
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
OUTPUT = ROOT / "output"

CHROME_BIN = os.environ.get(
    "CHROME_BIN",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)
REPO_URL = os.environ.get(
    "REPO_URL",
    "https://github.com/averylin21/annotation-disagreement-audit",
)
REPORT_DATE_EN = os.environ.get("REPORT_DATE_EN", "November 2026")
REPORT_DATE_ZH = os.environ.get("REPORT_DATE_ZH", "2026 年 11 月")

COLORS = {
    "character": "#2563eb",
    "word": "#64748b",
    "word_cow": "#0f766e",
    "hybrid": "#c26a1b",
    "ink": "#182830",
    "muted": "#52656e",
    "grid": "#e2e8ea",
    "axis": "#334155",
}


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def pct(value: float, digits: int = 2) -> str:
    return f"{100.0 * value:.{digits}f}%"


def ci_pct(ci: list[float], digits: int = 2) -> str:
    return f"[{100.0 * ci[0]:.{digits}f}, {100.0 * ci[1]:.{digits}f}]"


def ci_num(ci: list[float], digits: int = 4, signed: bool = False) -> str:
    fmt = f"+.{digits}f" if signed else f".{digits}f"
    return f"[{ci[0]:{fmt}}, {ci[1]:{fmt}}]"


def load_all_data() -> dict:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    extended = json.loads((RESULTS / "extended_analysis.json").read_text(encoding="utf-8"))
    with (RESULTS / "threshold_sweep.csv").open(encoding="utf-8-sig") as f:
        sweep = list(csv.DictReader(f))
    with (RESULTS / "diagnostic_pairs.csv").open(encoding="utf-8-sig") as f:
        diagnostics = {r["id"]: r for r in csv.DictReader(f)}
    cow_pairs = json.loads((RESULTS / "cow_affected_pairs.json").read_text(encoding="utf-8"))
    sim_task = json.loads((RESULTS / "simulated_worker_risk.json").read_text(encoding="utf-8"))

    # Locate MuCGEC Item 445 crossing example
    threshold = summary["metrics"]["word"]["fixed"]["threshold"]
    candidates = [
        r for r in cow_pairs
        if r["split"] == "heldout" and r["word"] < threshold <= r["word_cow"]
    ]
    preferred = ("445", 0, 3)
    case445 = min(
        candidates,
        key=lambda r: (
            (r["id"], r["ref_a"], r["ref_b"]) != preferred,
            len(r["a"]) + len(r["b"]),
            int(r["id"]),
            r["ref_a"],
            r["ref_b"],
        ),
    )
    with (ROOT / "data/raw/MuCGEC_dev.txt").open(encoding="utf-8-sig") as f:
        source445 = next(
            fields[1] for fields in csv.reader(f, delimiter="\t") if fields[0] == case445["id"]
        )
    case445 = {**case445, "source": source445}

    return {
        "config": config,
        "summary": summary,
        "extended": extended,
        "sweep": sweep,
        "diagnostics": diagnostics,
        "case445": case445,
        "sim_task": sim_task,
    }


def make_fig1_threshold_svg(sweep: list[dict], threshold: float, budget: float, lang: str) -> str:
    """Vector SVG: Held-out reference-pair alarm rate vs. similarity threshold."""
    w, h = 640, 265
    ml, mr, mt, mb = 56, 22, 16, 44
    pw, ph = w - ml - mr, h - mt - mb
    xmin, xmax = 0.45, 1.00
    ymin, ymax = 0.0, 100.0

    def sx(x: float) -> float:
        return ml + (x - xmin) / (xmax - xmin) * pw

    def sy(y: float) -> float:
        return mt + (ymax - y) / (ymax - ymin) * ph

    font_family = (
        "'Helvetica Neue', Arial, sans-serif"
        if lang == "en"
        else "'PingFang SC', 'Hiragino Sans GB', 'Arial Unicode MS', sans-serif"
    )
    names = (
        {"character": "Character-level", "word": "Word-level", "word_cow": "Word + COW"}
        if lang == "en"
        else {"character": "字符级", "word": "词级", "word_cow": "词级＋公开词库 (COW)"}
    )
    xlabel = "Similarity threshold (τ)" if lang == "en" else "相似度阈值 (τ)"
    ylabel = "Reference-pair alarm rate (%)" if lang == "en" else "参考答案对触发率 (%)"
    lbl_budget = f"5% calibration target" if lang == "en" else "5% 校准目标"
    lbl_fixed = f"Fixed τ = {threshold:.2f}" if lang == "en" else f"固定阈值 τ = {threshold:.2f}"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" '
        f'style="display:block;font-family:{font_family};">'
    ]
    # Grid lines
    for ytick in [0, 20, 40, 60, 80, 100]:
        yy = sy(ytick)
        if ytick > 0:
            lines.append(
                f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" '
                f'stroke="{COLORS["grid"]}" stroke-width="0.9"/>'
            )
        lines.append(
            f'<text x="{ml - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" '
            f'fill="{COLORS["muted"]}">{ytick}</text>'
        )
    for xtick in [0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
        xx = sx(xtick)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{mt + ph}" x2="{xx:.1f}" y2="{mt + ph + 4}" '
            f'stroke="{COLORS["axis"]}" stroke-width="0.9"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{mt + ph + 16}" text-anchor="middle" font-size="9.5" '
            f'fill="{COLORS["muted"]}">{xtick:.2f}</text>'
        )

    # Reference guidelines (5% budget & fixed 0.80)
    yb = sy(budget * 100.0)
    xf = sx(threshold)
    lines.append(
        f'<line x1="{ml}" y1="{yb:.1f}" x2="{w - mr}" y2="{yb:.1f}" '
        f'stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,3"/>'
    )
    lines.append(
        f'<text x="{ml + 6}" y="{yb - 5:.1f}" font-size="8.6" fill="#64748b">{esc(lbl_budget)}</text>'
    )
    lines.append(
        f'<line x1="{xf:.1f}" y1="{mt}" x2="{xf:.1f}" y2="{mt + ph}" '
        f'stroke="#94a3b8" stroke-width="1" stroke-dasharray="2,3"/>'
    )
    lines.append(
        f'<text x="{xf - 5:.1f}" y="{mt + 12}" text-anchor="end" font-size="8.6" '
        f'fill="#64748b">{esc(lbl_fixed)}</text>'
    )

    # Axes
    lines.append(
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="{COLORS["axis"]}" stroke-width="1"/>'
    )
    lines.append(
        f'<line x1="{ml}" y1="{mt + ph}" x2="{w - mr}" y2="{mt + ph}" stroke="{COLORS["axis"]}" stroke-width="1"/>'
    )

    # Curves
    for model in ["character", "word", "word_cow"]:
        pts = [
            (float(r["threshold"]), 100.0 * float(r["heldout_reference_alarm"]))
            for r in sweep
            if r["model"] == model and float(r["threshold"]) >= xmin - 1e-9
        ]
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{sx(x):.2f},{sy(y):.2f}" for i, (x, y) in enumerate(pts)
        )
        lines.append(
            f'<path d="{d}" fill="none" stroke="{COLORS[model]}" stroke-width="2.1" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        # Mark fixed 0.80 point
        p80 = next(y for x, y in pts if abs(x - threshold) < 1e-6)
        lines.append(
            f'<circle cx="{sx(threshold):.2f}" cy="{sy(p80):.2f}" r="3.1" '
            f'fill="{COLORS[model]}" stroke="white" stroke-width="1"/>'
        )

    # Axis titles
    lines.append(
        f'<text x="{ml + pw / 2:.1f}" y="{h - 7}" text-anchor="middle" font-size="10.2" '
        f'fill="{COLORS["ink"]}" font-weight="600">{esc(xlabel)}</text>'
    )
    lines.append(
        f'<text x="15" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="10.2" '
        f'fill="{COLORS["ink"]}" font-weight="600" transform="rotate(-90 15 {mt + ph / 2:.1f})">'
        f'{esc(ylabel)}</text>'
    )

    # Legend box (top-left)
    lx, ly = ml + 12, mt + 14
    for idx, model in enumerate(["character", "word", "word_cow"]):
        yy = ly + idx * 17
        lines.append(
            f'<line x1="{lx}" y1="{yy}" x2="{lx + 18}" y2="{yy}" '
            f'stroke="{COLORS[model]}" stroke-width="2.2"/>'
        )
        lines.append(
            f'<text x="{lx + 24}" y="{yy + 3.5}" font-size="9.5" fill="{COLORS["ink"]}">'
            f'{esc(names[model])}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def make_fig2_tradeoff_svg(summary: dict, extended: dict, lang: str) -> str:
    """Two-panel vector SVG:
    Left: Threshold-free trade-off curve (Held-out ref alarm vs. 20% span deletion detection) + AUCs.
    Right: Perturbation detection at Fixed (0.80) vs Calibrated (5% budget), incl. hybrid negation guard.
    """
    w, h = 680, 290
    font_family = (
        "'Helvetica Neue', Arial, sans-serif"
        if lang == "en"
        else "'PingFang SC', 'Hiragino Sans GB', 'Arial Unicode MS', sans-serif"
    )
    aucs = extended["tradeoff_auc"]
    curves = extended["tradeoff_curves"]
    metrics = summary["metrics"]
    neg_guard = extended["negation_guard_audit"]["combined_with_word_cow"]

    if lang == "en":
        title_a = "(A) Scale-Invariant Trade-Off: 20% Span Deletion"
        title_b = "(B) Perturbation Detection at Fixed vs. Calibrated τ"
        xlab_a = "Held-out reference-pair alarm rate (%)"
        ylab_a = "20% span-deletion detection (%)"
        ylab_b = "Perturbation detection (%)"
        callout_1 = "Character step jump near τ≈0.80"
        callout_2 = "(20%-char probe aligns with char scale)"
        bar_groups = ["Del. 20%\n(τ=0.80)", "Ins. '不'\n(τ=0.80)", "Del. 20%\n(5% cal.)", "Ins. '不'\n(5% cal.)"]
        leg_names = {
            "character": f"Character (AUC {aucs['character']['auc']:.3f})",
            "word": f"Word (AUC {aucs['word']['auc']:.3f})",
            "word_cow": f"Word + COW (AUC {aucs['word_cow']['auc']:.3f})",
            "hybrid": "Word + COW + Substring rule",
        }
        chance_lbl = "Chance"
    else:
        title_a = "(A) 阈值无关权衡曲线：20% 删段检出 vs. 参考触发"
        title_b = "(B) 固定阈值 (0.80) 与 5% 校准下的扰动检出"
        xlab_a = "留出集参考答案对触发率 (%)"
        ylab_a = "20% 连续删段检出率 (%)"
        ylab_b = "构造扰动检出率 (%)"
        callout_1 = "字符级在 τ≈0.80 附近阶跃"
        callout_2 = "（20% 字符删段与字符分母对齐）"
        bar_groups = ["删段 20%\n(τ=0.80)", "插“不”探针\n(τ=0.80)", "删段 20%\n(5% 校准)", "插“不”探针\n(5% 校准)"]
        leg_names = {
            "character": f"字符级 (AUC {aucs['character']['auc']:.3f})",
            "word": f"词级 (AUC {aucs['word']['auc']:.3f})",
            "word_cow": f"词级＋COW (AUC {aucs['word_cow']['auc']:.3f})",
            "hybrid": "词级＋COW＋子串规则",
        }
        chance_lbl = "随机基线"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" '
        f'style="display:block;font-family:{font_family};">'
    ]

    # ---------- PANEL A (Left) ----------
    ax1, ay1, aw1, ah1 = 50, 28, 278, 198

    def sx1(x: float) -> float:
        return ax1 + (x / 100.0) * aw1

    def sy1(y: float) -> float:
        return ay1 + ((100.0 - y) / 100.0) * ah1

    lines.append(
        f'<text x="{ax1 + aw1 / 2:.1f}" y="15" text-anchor="middle" font-size="9.8" '
        f'font-weight="700" fill="{COLORS["ink"]}">{esc(title_a)}</text>'
    )
    for t in [0, 20, 40, 60, 80, 100]:
        yy = sy1(t)
        if t > 0:
            lines.append(
                f'<line x1="{ax1}" y1="{yy:.1f}" x2="{ax1 + aw1}" y2="{yy:.1f}" '
                f'stroke="{COLORS["grid"]}" stroke-width="0.8"/>'
            )
        lines.append(
            f'<text x="{ax1 - 6}" y="{yy + 3.2:.1f}" text-anchor="end" font-size="8.6" '
            f'fill="{COLORS["muted"]}">{t}</text>'
        )
        xx = sx1(t)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{ay1 + ah1}" x2="{xx:.1f}" y2="{ay1 + ah1 + 3.5}" '
            f'stroke="{COLORS["axis"]}" stroke-width="0.8"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{ay1 + ah1 + 14}" text-anchor="middle" font-size="8.6" '
            f'fill="{COLORS["muted"]}">{t}</text>'
        )

    # Diagonal chance line
    lines.append(
        f'<line x1="{sx1(0):.1f}" y1="{sy1(0):.1f}" x2="{sx1(100):.1f}" y2="{sy1(100):.1f}" '
        f'stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>'
    )
    lines.append(
        f'<text x="{sx1(72):.1f}" y="{sy1(66):.1f}" font-size="8" fill="#94a3b8" '
        f'transform="rotate(-35 {sx1(72):.1f} {sy1(66):.1f})">{esc(chance_lbl)}</text>'
    )

    # Axes A
    lines.append(
        f'<line x1="{ax1}" y1="{ay1}" x2="{ax1}" y2="{ay1 + ah1}" stroke="{COLORS["axis"]}" stroke-width="1"/>'
    )
    lines.append(
        f'<line x1="{ax1}" y1="{ay1 + ah1}" x2="{ax1 + aw1}" y2="{ay1 + ah1}" stroke="{COLORS["axis"]}" stroke-width="1"/>'
    )

    # Trade-off curves (draw word, word_cow, character so key curves are clean)
    for model in ["word", "word_cow", "character"]:
        pts = curves[model]
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{sx1(100 * p['reference_alarm']):.2f},{sy1(100 * p['perturbation_detection']):.2f}"
            for i, p in enumerate(pts)
        )
        lines.append(
            f'<path d="{d}" fill="none" stroke="{COLORS[model]}" stroke-width="1.9" '
            f'stroke-linejoin="round"/>'
        )

    # Callout pointing to character jump around (27%, 79%) -> (31%, 100%)
    cx_pt, cy_pt = sx1(29.5), sy1(86.0)
    tx_pt, ty_pt = sx1(46.0), sy1(88.0)
    lines.append(
        f'<line x1="{tx_pt - 3:.1f}" y1="{ty_pt - 2:.1f}" x2="{cx_pt + 2:.1f}" y2="{cy_pt:.1f}" '
        f'stroke="{COLORS["character"]}" stroke-width="0.9"/>'
    )
    lines.append(
        f'<circle cx="{cx_pt:.1f}" cy="{cy_pt:.1f}" r="2.5" fill="{COLORS["character"]}"/>'
    )
    lines.append(
        f'<text x="{tx_pt:.1f}" y="{ty_pt:.1f}" font-size="7.8" font-weight="600" '
        f'fill="{COLORS["character"]}">{esc(callout_1)}</text>'
    )
    lines.append(
        f'<text x="{tx_pt:.1f}" y="{ty_pt + 10.5:.1f}" font-size="7.4" '
        f'fill="{COLORS["muted"]}">{esc(callout_2)}</text>'
    )

    # Panel A labels
    lines.append(
        f'<text x="{ax1 + aw1 / 2:.1f}" y="{ay1 + ah1 + 29}" text-anchor="middle" font-size="9.2" '
        f'font-weight="600" fill="{COLORS["ink"]}">{esc(xlab_a)}</text>'
    )
    lines.append(
        f'<text x="14" y="{ay1 + ah1 / 2:.1f}" text-anchor="middle" font-size="9.2" '
        f'font-weight="600" fill="{COLORS["ink"]}" transform="rotate(-90 14 {ay1 + ah1 / 2:.1f})">'
        f'{esc(ylab_a)}</text>'
    )

    # ---------- PANEL B (Right) ----------
    ax2, ay2, aw2, ah2 = 392, 28, 276, 198
    ymax_b = 112.0

    def sy2(y: float) -> float:
        return ay2 + ((ymax_b - y) / ymax_b) * ah2

    lines.append(
        f'<text x="{ax2 + aw2 / 2:.1f}" y="15" text-anchor="middle" font-size="9.8" '
        f'font-weight="700" fill="{COLORS["ink"]}">{esc(title_b)}</text>'
    )
    for t in [0, 20, 40, 60, 80, 100]:
        yy = sy2(t)
        if t > 0:
            lines.append(
                f'<line x1="{ax2}" y1="{yy:.1f}" x2="{ax2 + aw2}" y2="{yy:.1f}" '
                f'stroke="{COLORS["grid"]}" stroke-width="0.8"/>'
            )
        lines.append(
            f'<text x="{ax2 - 6}" y="{yy + 3.2:.1f}" text-anchor="end" font-size="8.6" '
            f'fill="{COLORS["muted"]}">{t}</text>'
        )

    lines.append(
        f'<line x1="{ax2}" y1="{ay2}" x2="{ax2}" y2="{ay2 + ah2}" stroke="{COLORS["axis"]}" stroke-width="1"/>'
    )
    lines.append(
        f'<line x1="{ax2}" y1="{ay2 + ah2}" x2="{ax2 + aw2}" y2="{ay2 + ah2}" stroke="{COLORS["axis"]}" stroke-width="1"/>'
    )

    # Divider between fixed 0.80 and calibrated 5%
    mid_x = ax2 + aw2 * 0.5
    lines.append(
        f'<line x1="{mid_x:.1f}" y1="{ay2 + 4}" x2="{mid_x:.1f}" y2="{ay2 + ah2}" '
        f'stroke="#cbd5e1" stroke-width="0.9" stroke-dasharray="3,3"/>'
    )

    # Four symmetric bar groups (all 4 models plotted for every probe & operating regime):
    # 0: Del 20% (fixed 0.80)
    # 1: Ins '不' (fixed 0.80)
    # 2: Del 20% (5% calibrated; hybrid recalibrated to tau=0.40)
    # 3: Ins '不' (5% calibrated; hybrid recalibrated to tau=0.40)
    group_data = [
        [
            ("character", 100 * metrics["character"]["fixed"]["perturbation_detection"]["delete_span_20pct"]["rate"]),
            ("word", 100 * metrics["word"]["fixed"]["perturbation_detection"]["delete_span_20pct"]["rate"]),
            ("word_cow", 100 * metrics["word_cow"]["fixed"]["perturbation_detection"]["delete_span_20pct"]["rate"]),
            ("hybrid", 100 * neg_guard["fixed_0.80"]["hybrid_delete_span_rate"]),
        ],
        [
            ("character", 100 * metrics["character"]["fixed"]["perturbation_detection"]["insert_negation"]["rate"]),
            ("word", 100 * metrics["word"]["fixed"]["perturbation_detection"]["insert_negation"]["rate"]),
            ("word_cow", 100 * metrics["word_cow"]["fixed"]["perturbation_detection"]["insert_negation"]["rate"]),
            ("hybrid", 100 * neg_guard["fixed_0.80"]["hybrid_negation_rate"]),
        ],
        [
            ("character", 100 * metrics["character"]["calibrated"]["perturbation_detection"]["delete_span_20pct"]["rate"]),
            ("word", 100 * metrics["word"]["calibrated"]["perturbation_detection"]["delete_span_20pct"]["rate"]),
            ("word_cow", 100 * metrics["word_cow"]["calibrated"]["perturbation_detection"]["delete_span_20pct"]["rate"]),
            ("hybrid", 100 * neg_guard["recalibrated_5pct"]["hybrid_delete_span_rate"]),
        ],
        [
            ("character", 100 * metrics["character"]["calibrated"]["perturbation_detection"]["insert_negation"]["rate"]),
            ("word", 100 * metrics["word"]["calibrated"]["perturbation_detection"]["insert_negation"]["rate"]),
            ("word_cow", 100 * metrics["word_cow"]["calibrated"]["perturbation_detection"]["insert_negation"]["rate"]),
            ("hybrid", 100 * neg_guard["recalibrated_5pct"]["hybrid_negation_rate"]),
        ],
    ]

    group_width = aw2 / 4.0
    bar_w = 11.2
    gap = 2.0
    for gi, bars in enumerate(group_data):
        cx = ax2 + (gi + 0.5) * group_width
        total_w = len(bars) * bar_w + (len(bars) - 1) * gap
        start_x = cx - total_w / 2.0
        for bi, (mkey, val) in enumerate(bars):
            bx = start_x + bi * (bar_w + gap)
            bh = (val / ymax_b) * ah2
            # Draw minimal 1.2px bar baseline for 0% so reader sees the zero explicitly
            draw_h = max(bh, 1.2)
            draw_y = ay2 + ah2 - draw_h
            lines.append(
                f'<rect x="{bx:.1f}" y="{draw_y:.1f}" width="{bar_w:.1f}" height="{draw_h:.1f}" '
                f'fill="{COLORS[mkey]}" rx="1"/>'
            )
            if mkey == "hybrid":
                lbl_val = f"{val:.0f}%" if val >= 99.5 else f"{val:.1f}%"
                lines.append(
                    f'<text x="{bx + bar_w / 2:.1f}" y="{draw_y - 4:.1f}" '
                    f'text-anchor="middle" font-size="7.5" font-weight="700" '
                    f'fill="{COLORS[mkey]}">{lbl_val}</text>'
                )
            elif gi == 2 and mkey == "word_cow":
                lines.append(
                    f'<text x="{bx + bar_w / 2 - 4:.1f}" y="{draw_y - 4:.1f}" '
                    f'text-anchor="middle" font-size="7.2" font-weight="600" '
                    f'fill="{COLORS[mkey]}">{val:.1f}%</text>'
                )
        # Multi-line x-axis label
        parts = bar_groups[gi].split("\n")
        for pi, part in enumerate(parts):
            lines.append(
                f'<text x="{cx:.1f}" y="{ay2 + ah2 + 13 + pi * 10.5:.1f}" text-anchor="middle" '
                f'font-size="8.2" fill="{COLORS["ink"]}">{esc(part)}</text>'
            )

    lines.append(
        f'<text x="357" y="{ay2 + ah2 / 2:.1f}" text-anchor="middle" font-size="9.2" '
        f'font-weight="600" fill="{COLORS["ink"]}" transform="rotate(-90 357 {ay2 + ah2 / 2:.1f})">'
        f'{esc(ylab_b)}</text>'
    )

    # Shared Legend at Bottom
    ly = h - 13
    legend_items = [
        ("character", leg_names["character"], 22),
        ("word", leg_names["word"], 182),
        ("word_cow", leg_names["word_cow"], 322),
        ("hybrid", leg_names["hybrid"], 494),
    ]
    for mkey, label, lx in legend_items:
        lines.append(
            f'<rect x="{lx}" y="{ly - 7}" width="11" height="8" rx="1.5" fill="{COLORS[mkey]}"/>'
        )
        lines.append(
            f'<text x="{lx + 15}" y="{ly}" font-size="8.6" fill="{COLORS["ink"]}">{esc(label)}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


COMMON_CSS = """
@page {
  size: A4;
  margin: 16.5mm 16.5mm 16.5mm 16.5mm;
  @top-left {
    content: var(--running-left);
    font-family: var(--sans);
    font-size: 8pt;
    color: #52656e;
    border-bottom: 0.5pt solid #cbd9d7;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
    vertical-align: bottom;
  }
  @top-right {
    content: var(--running-right);
    font-family: var(--sans);
    font-size: 8pt;
    color: #52656e;
    border-bottom: 0.5pt solid #cbd9d7;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
    vertical-align: bottom;
  }
  @bottom-left {
    content: var(--running-footer);
    font-family: var(--sans);
    font-size: 8pt;
    color: #52656e;
    border-top: 0.5pt solid #cbd9d7;
    padding-top: 4pt;
    margin-top: 8pt;
    vertical-align: top;
  }
  @bottom-right {
    content: counter(page) " / " counter(pages);
    font-family: var(--sans);
    font-size: 8pt;
    color: #52656e;
    border-top: 0.5pt solid #cbd9d7;
    padding-top: 4pt;
    margin-top: 8pt;
    vertical-align: top;
  }
}
@page :first {
  margin-top: 15mm;
  @top-left { content: none; border: none; }
  @top-right { content: none; border: none; }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  color: #182830;
  font-family: var(--serif);
  font-size: var(--body-size);
  line-height: var(--body-lh);
  text-rendering: optimizeLegibility;
}
.kicker {
  font-family: var(--sans);
  font-size: 8.2pt;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #135a56;
  margin-bottom: 5pt;
}
h1.doc-title {
  font-family: var(--head);
  font-size: var(--title-size);
  line-height: 1.22;
  color: #102129;
  margin: 0 0 2.5pt 0;
  font-weight: 700;
}
.doc-subtitle {
  font-family: var(--sans);
  font-size: 10.6pt;
  line-height: 1.32;
  color: #135a56;
  font-weight: 500;
  margin: 0 0 7pt 0;
}
.meta-bar {
  font-family: var(--sans);
  font-size: 8.6pt;
  line-height: 1.48;
  color: #3f535c;
  border-top: 1.4pt solid #135a56;
  border-bottom: 0.6pt solid #c7d6d4;
  padding: 6.5pt 0;
  margin-bottom: 10pt;
}
.meta-row { margin: 1pt 0; }
.meta-label { font-weight: 700; color: #182830; }
a { color: #135a56; text-decoration: none; border-bottom: 0.5pt solid #8ab5b1; }
.abstract-box {
  background: #f3f8f7;
  border-left: 2.5pt solid #135a56;
  padding: 8.5pt 11pt;
  margin: 0 0 11pt 0;
}
.abstract-title {
  font-family: var(--sans);
  font-size: 8.8pt;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: #135a56;
  margin: 0 0 4pt 0;
}
.abstract-box p { margin: 0; font-size: var(--abs-size); line-height: var(--abs-lh); }
h2 {
  font-family: var(--head);
  font-size: var(--h2-size);
  line-height: 1.28;
  color: #102129;
  margin: 12pt 0 5.5pt 0;
  padding-bottom: 2.5pt;
  border-bottom: 0.8pt solid #d4e1df;
  page-break-after: avoid;
  break-after: avoid;
}
h3 {
  font-family: var(--sans);
  font-size: var(--h3-size);
  line-height: 1.3;
  color: #135a56;
  margin: 9pt 0 4pt 0;
  font-weight: 700;
  page-break-after: avoid;
  break-after: avoid;
}
p { margin: 0 0 5.6pt 0; text-align: justify; }
ul, ol { margin: 0 0 6pt 0; padding-left: 16pt; }
li { margin-bottom: 2.8pt; text-align: justify; }
.note {
  font-family: var(--sans);
  font-size: 8.3pt;
  line-height: 1.44;
  color: #4f636c;
  margin: 0 0 6.5pt 0;
}
.example-box {
  background: #eff6f5;
  border-left: 2.4pt solid #135a56;
  padding: 6.5pt 9.5pt;
  margin: 5pt 0 7pt 0;
  break-inside: avoid;
}
.example-table { width: 100%; border-collapse: collapse; margin: 0; }
.example-table td {
  border: none;
  padding: 2.2pt 4pt;
  vertical-align: top;
  background: transparent !important;
}
.example-table td.ex-key {
  width: var(--ex-key-w);
  font-family: var(--sans);
  font-size: 8.4pt;
  font-weight: 700;
  color: #135a56;
  white-space: nowrap;
}
.example-table td.ex-val {
  font-family: var(--serif);
  font-size: var(--ex-val-size);
  line-height: 1.44;
  color: #182830;
}
.gloss {
  display: block;
  font-family: var(--sans);
  font-size: 8pt;
  color: #4b5e67;
  margin-top: 1pt;
}
.eq-block {
  font-family: 'Menlo', 'Consolas', monospace;
  font-size: 8.3pt;
  line-height: 1.55;
  color: #135a56;
  background: #f6f9f9;
  border-left: 2pt solid #9dbbb8;
  padding: 5pt 10pt;
  margin: 5pt 0 7pt 0;
  break-inside: avoid;
}
.table-caption {
  font-family: var(--sans);
  font-size: 8.2pt;
  line-height: 1.38;
  color: #364952;
  margin: 6pt 0 3pt 0;
  page-break-after: avoid;
  break-after: avoid;
}
table.data-table {
  width: 100%;
  border-collapse: collapse;
  margin: 5pt 0 8pt 0;
  font-family: var(--sans);
  font-size: 8.3pt;
  line-height: 1.36;
  break-inside: avoid;
}
table.data-table thead th {
  background: #135a56;
  color: #ffffff;
  font-weight: 600;
  text-align: left;
  padding: 4.5pt 6pt;
  border-bottom: 1pt solid #0d423f;
}
table.data-table tbody td {
  padding: 4pt 6pt;
  border-bottom: 0.5pt solid #dce6e5;
  vertical-align: middle;
}
table.data-table tbody tr:nth-child(even) { background: #f5f9f8; }
table.data-table tbody tr.highlight { background: #e8f3f1; font-weight: 600; }
table.data-table tbody tr.warn-row { background: #fdf5ed; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.center { text-align: center; }
.ci { display: block; font-size: 7.5pt; color: #5a6d75; font-weight: 400; }
.figure-wrap {
  margin: 6pt 0 8pt 0;
  padding: 5pt 6pt 3pt 6pt;
  border: 0.5pt solid #dce6e5;
  background: #ffffff;
  break-inside: avoid;
}
.figure-caption {
  font-family: var(--sans);
  font-size: 8.1pt;
  line-height: 1.4;
  color: #4b5e67;
  margin: 4pt 2pt 2pt 2pt;
  text-align: justify;
}
.page-break { page-break-before: always; break-before: page; }
.two-col {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10pt;
  margin: 4pt 0 6pt 0;
  break-inside: avoid;
}
.card {
  background: #f7faf9;
  border: 0.5pt solid #d4e1df;
  border-top: 2pt solid #135a56;
  padding: 6.5pt 8.5pt;
}
.card-title {
  font-family: var(--sans);
  font-size: 8.6pt;
  font-weight: 700;
  color: #135a56;
  margin-bottom: 3.5pt;
}
.card p { font-size: 8.5pt; line-height: 1.42; margin: 0; }
.badge-hit {
  display: inline-block;
  font-size: 7.3pt;
  font-weight: 700;
  padding: 1pt 4.5pt;
  border-radius: 2pt;
  background: #135a56;
  color: #fff;
}
.badge-miss {
  display: inline-block;
  font-size: 7.3pt;
  font-weight: 700;
  padding: 1pt 4.5pt;
  border-radius: 2pt;
  background: #d97706;
  color: #fff;
}
.refs p {
  font-family: var(--sans);
  font-size: 7.9pt;
  line-height: 1.38;
  color: #42555e;
  margin: 0 0 2.6pt 0;
  padding-left: 16pt;
  text-indent: -16pt;
  text-align: left;
}
code {
  font-family: 'Menlo', 'Consolas', monospace;
  font-size: 8.2pt;
  background: #eef4f3;
  padding: 0.5pt 3pt;
  border-radius: 2pt;
  color: #135a56;
}
.zh-inline {
  font-family: 'Songti SC', 'PingFang SC', 'Arial Unicode MS', serif;
}
"""


def build_english_html(ctx: dict, fig1_svg: str, fig2_svg: str) -> str:
    cfg = ctx["config"]
    summary = ctx["summary"]
    ext = ctx["extended"]
    data = summary["data"]
    metrics = summary["metrics"]
    cow = summary["cow_ablation"]
    small = summary["synonym_ablation"]
    sims = summary["simulations"]
    diag = ctx["diagnostics"]
    case445 = ctx["case445"]
    tau = metrics["word"]["fixed"]["threshold"]
    budget = cfg["calibration_alarm_budget"]

    aucs = ext["tradeoff_auc"]
    auc_diffs = ext["paired_auc_differences"]
    probe_audit = ext["negation_probe_audit"]
    neg = ext["negation_guard_audit"]
    neg_080 = neg["combined_with_word_cow"]["fixed_0.80"]
    neg_bolton = neg["combined_with_word_cow"]["bolton_0.60"]
    neg_recal = neg["combined_with_word_cow"]["recalibrated_5pct"]
    max_refs = ext["max_references_by_split"]
    uw = ext["unequal_workload_simulation"]
    budgets = {b["calibration_budget"]: b["models"] for b in ext["calibration_budget_matched"]}

    model_labels = {
        "character": "Character-level",
        "word": "Word-level",
        "word_synonym": "Word + teaching list",
        "word_cow": "Word + COW lexicon",
    }

    # Table 3.2 rows
    t32_rows = []
    for m in cfg["models"]:
        fx = metrics[m]["fixed"]["accepted_reference_alarm"]
        cal = metrics[m]["calibrated"]
        ca = cal["accepted_reference_alarm"]
        cls = ' class="highlight"' if m == "word_cow" else ""
        t32_rows.append(
            f"<tr{cls}><td>{model_labels[m]}</td>"
            f"<td class='num'>{fx['flagged']}/{fx['n']}</td>"
            f"<td class='num'>{pct(fx['rate'])}<span class='ci'>{ci_pct(fx['ci95'])}</span></td>"
            f"<td class='num'>{cal['threshold']:.2f}</td>"
            f"<td class='num'>{pct(ca['rate'])}<span class='ci'>{ci_pct(ca['ci95'])}</span></td>"
            f"<td class='num'>{aucs[m]['auc']:.4f}<span class='ci'>{ci_num(aucs[m]['ci95'], 4)}</span></td></tr>"
        )

    # Budget-matched compact rows (5%, 10%, 15%, 20%, 25%, 30%)
    bm_rows = []
    for bval in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        bm = budgets[bval]
        bm_rows.append(
            f"<tr><td class='center'>&le; {bval:.0%}</td>"
            f"<td class='num'>{bm['character']['threshold']:.2f} / {pct(bm['character']['heldout_alarm'])}</td>"
            f"<td class='num'>{pct(bm['character']['delete_span_detection'])}</td>"
            f"<td class='num'>{bm['word']['threshold']:.2f} / {pct(bm['word']['heldout_alarm'])}</td>"
            f"<td class='num'>{pct(bm['word']['delete_span_detection'])}</td>"
            f"<td class='num'>{bm['word_cow']['threshold']:.2f} / {pct(bm['word_cow']['heldout_alarm'])}</td>"
            f"<td class='num'>{pct(bm['word_cow']['delete_span_detection'])}</td></tr>"
        )

    # Group size rows
    gs_rows = []
    for r in sims["small_groups"]:
        cls = ' class="warn-row"' if r["healthy_flagged"] > 0 and r["workers"] in (3, 4) else ""
        gs_rows.append(
            f"<tr{cls}><td class='center'>{r['workers']}</td>"
            f"<td class='center'>{r['required_disagreements']}</td>"
            f"<td class='center'>{r['healthy_flagged']}/{r['healthy']}</td>"
            f"<td class='center'>{'Flagged' if r['disturbed_flagged'] else 'Unflagged'}</td></tr>"
        )

    # Unequal workload table (display representative 6 key workers + note 4 identical medium workers)
    # Better: show all 10 workers cleanly in compact rows or group identical w03-w06!
    # Grouping w03-w06 into one row keeps the table razor-sharp and readable while listing exact totals.
    uw_map = {w["worker"]: w for w in uw["workers"]}
    uw_display = [
        ("w01", uw_map["w01"], "warn-row"),
        ("w02", uw_map["w02"], ""),
        ("w03–w06 (each)", uw_map["w03"], ""),
        ("w07", uw_map["w07"], ""),
        ("w08", uw_map["w08"], "highlight"),
        ("w09", uw_map["w09"], "warn-row"),
        ("w10", uw_map["w10"], ""),
    ]
    uw_rows = []
    for label, wrow, cls in uw_display:
        if not wrow["eligible"]:
            r_c = r_p = r_w = "Ineligible (C&le;3)"
        else:
            r_c = "#1 (Selected)" if label == "w01" else ("#4–#7" if "w03" in label else f"#{wrow['rank_count']}")
            r_p = "#1 (Selected)" if label == "w09" else ("#5–#8" if "w03" in label else f"#{wrow['rank_rate']}")
            r_w = "#1 (Selected)" if label == "w08" else ("#5–#8" if "w03" in label else f"#{wrow['rank_wilson_lcb']}")
        c_attr = f' class="{cls}"' if cls else ""
        uw_rows.append(
            f"<tr{c_attr}><td>{esc(label)}</td><td>{esc(wrow['role_en'])}</td>"
            f"<td class='num'>{wrow['flagged_units']}/{wrow['assessed_units']}</td>"
            f"<td class='num'>{100 * wrow['flagged_rate']:.1f}%</td>"
            f"<td class='num'>{100 * wrow['wilson_95_lcb']:.2f}%</td>"
            f"<td class='center'>{r_c}</td><td class='center'>{r_p}</td><td class='center'>{r_w}</td></tr>"
        )

    cow_diff = cow["paired_alarm_difference_vs_word"]
    word_alarm = metrics["word"]["fixed"]["accepted_reference_alarm"]
    cow_alarm = metrics["word_cow"]["fixed"]["accepted_reference_alarm"]
    char_alarm = metrics["character"]["fixed"]["accepted_reference_alarm"]
    cal_word = metrics["word"]["calibrated"]["accepted_reference_alarm"]
    cal_cow = metrics["word_cow"]["calibrated"]["accepted_reference_alarm"]
    cow_pert = metrics["word_cow"]["fixed"]["perturbation_detection"]
    cal_pert = metrics["word_cow"]["calibrated"]["perturbation_detection"]
    top = sims["top_budget"]
    n_sim_sent = len({u["sentence"] for u in ctx["sim_task"]["units"]})
    excl = data["exclusion_counts"]

    lang_css = f"""
:root {{
  --serif: Georgia, 'Times New Roman', 'Songti SC', serif;
  --head: 'Helvetica Neue', Arial, 'PingFang SC', sans-serif;
  --sans: 'Helvetica Neue', Arial, 'PingFang SC', sans-serif;
  --body-size: 9.25pt;
  --body-lh: 1.42;
  --title-size: 16.2pt;
  --h2-size: 11.6pt;
  --h3-size: 9.7pt;
  --abs-size: 8.8pt;
  --abs-lh: 1.40;
  --ex-key-w: 66pt;
  --ex-val-size: 8.9pt;
  --running-left: "Disagreement Detection and Human Review in Chinese Essay Annotation";
  --running-right: "Xiru Lin";
  --running-footer: "Methodological Study & Reproducible Evaluation · {REPORT_DATE_EN}";
}}
"""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Disagreement Detection and Human Review in Chinese Essay Annotation</title>
<style>{COMMON_CSS}{lang_css}</style>
</head>
<body>

<!-- PAGE 1 -->
<div class="kicker">Research Report · Methodological Excerpt &amp; Reproducible Evaluation</div>
<h1 class="doc-title">Disagreement Detection and Human Review in Chinese Essay Annotation</h1>
<div class="doc-subtitle">A Methodological Study and Reproducible Public-Data Evaluation</div>

<div class="meta-bar">
  <div class="meta-row"><span class="meta-label">Author:</span> Xiru Lin &nbsp;|&nbsp; <span class="meta-label">Date:</span> {esc(REPORT_DATE_EN)}</div>
  <div class="meta-row"><span class="meta-label">Provenance:</span> Methodological formalization of MEng Thesis (§5.6.2, Beijing Jiaotong University, 2021) with independent public-corpus statistical audit</div>
  <div class="meta-row"><span class="meta-label">Code &amp; Reproducibility Repository:</span> <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>When preparing training corpora for automatic Chinese essay grading, two annotators frequently correct the same student sentence in different yet equally valid ways. Naive string matching treats such stylistic variation as disagreement and overloads human reviewers. To address this, §5.6.2 of my 2021 MEng thesis proposed a two-stage triage method: computing word-level edit distance with <strong>zero substitution cost for synonyms</strong>, followed by peer-disagreement flagging and task-level review ranking. Because the original enterprise essays and internal lexicon from the 2021 internship are proprietary and no longer accessible, this report documents the thesis method together with explicit implementation choices and tests whether zero-cost synonym matching achieves its intended effect on the public MuCGEC multi-reference corpus ({data['usable_rows']:,} source sentences, split strictly by source group) paired with Chinese Open WordNet (COW). On {data['heldout_pairs']} held-out reference pairs at fixed &tau; = {tau:.2f}, COW reduces alarms from <strong>{word_alarm['flagged']} to {cow_alarm['flagged']}</strong> ({pct(word_alarm['rate'])} to {pct(cow_alarm['rate'])}; paired &Delta; = {100 * cow_diff['difference']:.2f} pp, 95% cluster CI {ci_pct(cow_diff['ci95'])}) and raises threshold-free 20%-deletion trade-off AUC over plain word matching ({aucs['word_cow']['auc']:.4f} vs. {aucs['word']['auc']:.4f}). However, once calibrated to a 5% alarm budget on the calibration split, both word variants trigger identically (<strong>{cal_cow['flagged']}/602</strong>, {pct(cal_cow['rate'])}). Stress tests and aggregation checks (§3.3&ndash;3.4) further show that word-level edit distance flags only {cow_pert['insert_negation']['flagged']} of {cow_pert['insert_negation']['n']} mechanically constructed <span class="zh-inline">不</span>-insertion probes ({pct(cow_pert['insert_negation']['rate'])}) at &tau; = {tau:.2f}, apparent character-vs-word gaps depend on denominator scaling, and group size or uneven workloads shift review queues—demonstrating why automated disagreement scores should operate as calibrated triage signals alongside human judgement rather than error verdicts.</p>
</div>

<h2>1. Problem Formulation and Workflow Context</h2>
<p>In Chinese grammatical error correction (GEC) and automated essay scoring (AES), training labels are rarely unique. Consider the following constructed student sentence containing a redundant causal construction:</p>

<div class="example-box">
  <table class="example-table">
    <tr>
      <td class="ex-key">Source</td>
      <td class="ex-val"><span class="zh-inline">因为下雨的原因，比赛推迟了。</span>
        <span class="gloss">Literal: &ldquo;Because of the reason of rain, the match was postponed.&rdquo; (redundant causal frame)</span></td>
    </tr>
    <tr>
      <td class="ex-key">Rewrite A</td>
      <td class="ex-val"><span class="zh-inline">因为下雨，比赛推迟了。</span>
        <span class="gloss">&ldquo;Because of rain, the match was postponed.&rdquo; (valid grammar fix)</span></td>
    </tr>
    <tr>
      <td class="ex-key">Rewrite B</td>
      <td class="ex-val"><span class="zh-inline">由于下雨，比赛延期了。</span>
        <span class="gloss">&ldquo;Due to rain, the match was delayed.&rdquo; (valid paraphrase using near-synonyms)</span></td>
    </tr>
    <tr>
      <td class="ex-key">Polarity Flip</td>
      <td class="ex-val"><span class="zh-inline">由于下雨，比赛<strong>没有</strong>延期。</span>
        <span class="gloss">&ldquo;Due to rain, the match was <strong>not</strong> delayed.&rdquo; (adding the negation <span class="zh-inline">没有</span> reverses the truth value)</span></td>
    </tr>
  </table>
</div>

<p>Rewrites A and B both fix the syntactic redundancy and preserve the original meaning, differing only in lexical choice (<span class="zh-inline">因为/由于</span> and <span class="zh-inline">推迟/延期</span>). By contrast, inserting a single negation marker (<span class="zh-inline">没有</span>, &ldquo;not&rdquo;) changes very few characters yet reverses the factual statement. An annotation quality-control rule therefore faces a classic statistical trade-off: reducing unnecessary alarms on acceptable paraphrases without silencing signals of meaning-altering mistakes.</p>

<h3>1.1 Scope and Provenance</h3>
<p>This document extracts and formalizes the core algorithmic component of my 2021 MEng thesis (<em>Design and Implementation of Chinese Composition Labeling Platform</em>, §5.6.2, pp. 71&ndash;73; review workflow in §5.4) [1]. In the internal annotation platform developed for the thesis, a random subset of essays from each task was double- or multi-annotated, grouped strictly by source sentence, and separated by annotation channel—<strong>grammar correction</strong> versus <strong>fluency rewriting</strong>—before computing text similarity on the post-edit sentences. Separating channels prevented stylistic reordering in fluency tasks from being compared directly against minimal grammatical edits.</p>

<p>Because the original platform source code, K12 student essays, and internal department lexicon belonged to the host organisation from the 2021 internship and are proprietary and no longer accessible, Sections 1&ndash;2 document the quality-control method recorded in the 2021 thesis together with the explicit implementation choices added for reproducible execution, while Section 3 presents an independent statistical evaluation built entirely on version-pinned public resources (MuCGEC and Chinese Open WordNet). All experimental numbers in Section 3 evaluate the formalized rules on public data and are not claimed as historical performance of the internal production system.</p>

<!-- PAGE 2 -->
<h2>2. Methodology: Two-Stage Disagreement Detection</h2>

<h3>2.1 Word-Level Synonym-Aware Similarity</h3>
<p>Given two post-edit rewrites within the same (task, source sentence, annotation channel) group, each sentence is segmented into a token sequence <em>x</em> = (<em>x</em><sub>1</sub>, &hellip;, <em>x</em><sub><em>m</em></sub>) and <em>y</em> = (<em>y</em><sub>1</sub>, &hellip;, <em>y</em><sub><em>n</em></sub>). Rather than computing character-level Levenshtein distance, the thesis computes word-level edit distance <em>D</em>(<em>m</em>, <em>n</em>) with unit insertion/deletion cost and zero-cost substitution whenever two tokens are identical or judged synonymous by a lexicon [1]:</p>

<div class="eq-block">
  D(i, 0) = i, &nbsp; D(0, j) = j &nbsp;&nbsp;&bull;&nbsp;&nbsp; D(i, j) = min( D(i&minus;1, j) + 1, &nbsp; D(i, j&minus;1) + 1, &nbsp; D(i&minus;1, j&minus;1) + c(x<sub>i</sub>, y<sub>j</sub>) )<br/>
  c(x<sub>i</sub>, y<sub>j</sub>) = 0 if x<sub>i</sub> = y<sub>j</sub> or (x<sub>i</sub>, y<sub>j</sub>) &isin; &Sigma;<sub>syn</sub>, else 1 &nbsp;&nbsp;&bull;&nbsp;&nbsp; S(x, y) = 1 &minus; D(m, n) / max(m, n)
</div>

<p>Normalizing by <em>L</em> = max(<em>m</em>, <em>n</em>) maps distances across varying sentence lengths onto [0, 1], with <em>S</em> = 1 when both sequences are empty and <em>S</em> = 0 when exactly one is empty. Rolling two dynamic-programming rows requires <em>O</em>(<em>mn</em>) time and <em>O</em>(<em>n</em>) auxiliary space. Applying this alignment to the illustrative rewrites from Section 1 yields:</p>

<div class="example-box">
  <table class="example-table">
    <tr>
      <td class="ex-key">Rewrite A</td>
      <td class="ex-val"><span class="zh-inline">因为</span> (because) &nbsp;|&nbsp; <span class="zh-inline">下雨</span> (rain) &nbsp;|&nbsp; ， &nbsp;|&nbsp; <span class="zh-inline">比赛</span> (match) &nbsp;|&nbsp; <span class="zh-inline">推迟</span> (postpone) &nbsp;|&nbsp; <span class="zh-inline">了</span> &nbsp;|&nbsp; 。</td>
    </tr>
    <tr>
      <td class="ex-key">Rewrite B</td>
      <td class="ex-val"><span class="zh-inline">由于</span> (due to) &nbsp;&nbsp;|&nbsp; <span class="zh-inline">下雨</span> (rain) &nbsp;|&nbsp; ， &nbsp;|&nbsp; <span class="zh-inline">比赛</span> (match) &nbsp;|&nbsp; <span class="zh-inline">延期</span> (delay) &nbsp;&nbsp;&nbsp;|&nbsp; <span class="zh-inline">了</span> &nbsp;|&nbsp; 。</td>
    </tr>
  </table>
</div>

<p>Under strict token matching, two positions differ (<em>D</em> = 2, <em>L</em> = 7, <em>S</em> = 0.714). Under the public COW lexicon evaluated in §3, (<span class="zh-inline">推迟, 延期</span>) share a synset while (<span class="zh-inline">因为, 由于</span>) do not, reducing <em>D</em> from 2 to 1 and raising <em>S</em> from <strong>0.714 to 0.857</strong>—crossing the 0.80 threshold (if a domain lexicon matched both pairs, <em>D</em> = 0 and <em>S</em> = 1.000). Two structural properties follow immediately by construction. First, lowering substitution costs under a fixed tokenizer can <em>never</em> decrease <em>S</em>; a higher score is therefore not evidence of improved quality unless it separates acceptable paraphrases from substantive errors. Second, because synonym overlap is not transitive across polysemous synsets, 1 &minus; <em>S</em> does not satisfy the triangle inequality and acts as a heuristic dissimilarity rather than a formal metric.</p>

<h3>2.2 Annotation-Level Flagging and Task-Level Triage</h3>
<p>Within a comparison group of <em>k</em> distinct annotators on the same sentence and annotation type (channel), every submission is compared pairwise against the other <em>k</em> &minus; 1 peers. A pair is counted as disagreeing if <em>S</em> &lt; &tau;. An annotation record is flagged if its peer disagreements reach at least 30% of peers, i.e., &lceil;0.30 &times; (<em>k</em> &minus; 1)&rceil;. After all sampled essays in a task finish, the number of flagged annotations <em>C</em><sub><em>w</em></sub> is summed per annotator <em>w</em>, <strong>counted separately by sentence and annotation type</strong> (thus an annotator flagged on both grammar and fluency channels for the same two sentences accumulates <em>C</em><sub><em>w</em></sub> = 4). Annotators satisfying both <em>C</em><sub><em>w</em></sub> &gt; 3 and ranking within the top 10% of task annotators (&lceil;0.10 &times; <em>W</em>&rceil;) trigger alerts to the team lead and human reviewer together with the flagged records [1].</p>

<table class="data-table">
  <thead>
    <tr><th style="width:27%">Design Element</th><th style="width:33%">Specified in 2021 Thesis (§5.6.2)</th><th style="width:40%">Formalization for Reproducible Audit</th></tr>
  </thead>
  <tbody>
    <tr><td>Similarity threshold &tau;</td><td>Described qualitatively (&ldquo;excessive difference&rdquo;)</td><td>Report fixed &tau; = 0.80, calibration-only 5% budget sweep, and threshold-free ROC trade-off curve</td></tr>
    <tr><td>Length denominator <em>L</em></td><td>MAX(length of two annotation results)</td><td>Token count for word models; character count for character baseline; explicit empty-string boundary</td></tr>
    <tr><td>30% peer denominator</td><td>30% of annotations on the same sentence</td><td>Exclude self-comparison: &lceil;0.30 &times; (<em>k</em> &minus; 1)&rceil;; groups with <em>k</em> &lt; 2 marked unassessed</td></tr>
    <tr><td>Top-10% tie-breaking &amp; exposure</td><td>Count <em>C</em><sub><em>w</em></sub> &gt; 3 and top 10% in task</td><td>Deterministic ID tie-break for baseline audit; also emit assessed annotation count <em>N</em><sub><em>w</em></sub>, rate, and Wilson 95% LCB</td></tr>
    <tr><td>Channel &amp; duplicate isolation</td><td>Grammar and fluency compared separately</td><td>Independent grouping per (task, sentence, channel); duplicate (task, sentence, channel, worker) keys rejected</td></tr>
  </tbody>
</table>

<h3>2.3 Three Methodological Questions</h3>
<p>Even before running experiments, the rule structure raises three questions central to data-intensive evaluation—specifically, whether an apparent change reflects genuine methodological improvement, a shift in scale, or an artifact of aggregation:</p>
<ol>
  <li><strong>Attribution of gains:</strong> Controlling for tokenization, how much does synonym matching reduce alarms on valid paraphrases, and how much of the gap between character and word scores is merely a change in denominator scale?</li>
  <li><strong>Sensitivity&ndash;burden trade-offs:</strong> Once thresholds are matched on equal review burden or compared threshold-free, which semantic errors (content deletion, negation flips) remain undetected, and what is the cost of adding targeted guards?</li>
  <li><strong>Aggregation stability:</strong> How do annotator group size <em>k</em>, hard top-10% capacity caps, and unequal workloads distort who enters the human review queue?</li>
</ol>

<!-- PAGE 3 -->
<h2>3. Reproducible Public-Data Evaluation</h2>

<h3>3.1 Corpus, Ablation Design, and Statistical Protocol</h3>
<p>Empirical evaluation uses the version-pinned development set of <strong>MuCGEC</strong> [2], a public Chinese GEC corpus providing multiple human-verified reference rewrites per source sentence from second-language (L2) learners. Starting from {data['raw_rows']:,} raw entries, {excl['unannotatable']} explicitly unannotatable sentences and {excl['placeholder']} entries containing placeholder tokens (<code>[缺失成分]</code>) are excluded; &ldquo;no error&rdquo; labels are mapped back to the source sentence, and duplicate references after Unicode NFKC normalization and whitespace removal are deduplicated. This yields {data['usable_rows']:,} usable source sentences.</p>

<p>To prevent data leakage during threshold calibration, sentences are partitioned strictly by <code>source_group</code> (70%/30%, seed <code>{cfg['seed']}</code>) so that all references belonging to the same source sentence remain inside one split:</p>

<table class="data-table">
  <thead>
    <tr><th style="width:20%">Split</th><th class="num" style="width:18%">Source Sentences</th><th class="num" style="width:22%">Multi-Ref. Pairs</th><th style="width:40%">Role in Evaluation</th></tr>
  </thead>
  <tbody>
    <tr><td>Calibration</td><td class="num">{data['calibration_rows']:,}</td><td class="num">{data['calibration_pairs']:,}</td><td>Select budget-matched similarity thresholds only (0.00&ndash;1.00, step 0.01)</td></tr>
    <tr><td>Held-out</td><td class="num">{data['heldout_rows']:,}</td><td class="num">{data['heldout_pairs']:,} (from {data['heldout_pair_source_groups']} sources)</td><td>Evaluate reference-pair alarms, trade-off AUC, perturbations, and polarity guard</td></tr>
  </tbody>
</table>

<p>Four similarity variants are compared under a controlled ablation design:</p>

<table class="data-table">
  <thead>
    <tr><th style="width:25%">Variant</th><th style="width:27%">Unit &amp; Tokenizer</th><th style="width:48%">Zero-Cost Substitution Policy &amp; Role</th></tr>
  </thead>
  <tbody>
    <tr><td>Character-level</td><td>Unicode characters</td><td>Exact character identity only; tests granularity and denominator scale</td></tr>
    <tr><td>Word-level</td><td><code>jieba 0.42.1</code> (<code>HMM=False</code>)</td><td>Exact token identity; shares identical dictionary augmentation with lexicon variants</td></tr>
    <tr><td>Word + teaching list</td><td>Same word tokenizer</td><td>Exact match or co-membership in {small['lexicon_groups']} curated synonym groups ({small['lexicon_unique_terms']} terms); tests low coverage</td></tr>
    <tr><td>Word + COW lexicon</td><td>Same word tokenizer</td><td>Exact match or shared Chinese Open WordNet synset [3] ({cow['lexicon_groups']:,} multi-term synsets, {cow['lexicon_unique_terms']:,} terms); direct within-synset match, no transitive closure or WSD</td></tr>
  </tbody>
</table>

<p>Because all three word-level variants share the exact same tokenizer and dictionary additions, any difference among them is strictly attributable to synonym substitution costs. By contrast, switching from characters to words changes both the edit unit and the length denominator <em>L</em>, motivating the threshold-free trade-off analysis in §3.3. Note that COW was introduced after initial runs showed minimal coverage from the 30-group list; although no threshold is tuned on held-out outcomes, the overall study is an <em>exploratory audit</em> rather than a pre-registered blind test.</p>

<p><strong>Uncertainty quantification and interpretation bounds.</strong> Because multiple reference pairs derived from the same source sentence are statistically correlated, all 95% confidence intervals (for alarm rates, paired differences, and trade-off AUCs) are computed via <strong>source-sentence cluster bootstrap</strong> ({cfg['bootstrap_replicates']:,} replicates, seed <code>{cfg['seed']}</code>), resampling identical clusters across compared models for paired contrasts. A pair is flagged iff <em>S</em> &lt; &tau;. Because MuCGEC references are human-verified alternatives rather than noisy annotator logs, the <em>reference-pair alarm rate</em> measures the risk of over-flagging valid paraphrases—it is not an empirical annotator error rate.</p>

<div class="two-col">
  <div class="card">
    <div class="card-title">Why Cluster Bootstrap Matters</div>
    <p>In the held-out split, {data['heldout_pairs']} reference pairs arise from only {data['heldout_pair_source_groups']} multi-reference source sentences (up to {max_refs['heldout']} references per source in held-out; up to {max_refs['calibration']} in calibration). Treating pairs as i.i.d. would artificially narrow confidence intervals; resampling whole source clusters preserves within-sentence dependence.</p>
  </div>
  <div class="card">
    <div class="card-title">Calibration vs. Held-Out Drift</div>
    <p>Choosing &tau; so calibration alarms stay &le; 5% does not guarantee &le; 5% on held-out sentences because of finite-sample variance across source groups—an important reminder when translating offline calibration budgets into live annotation queues.</p>
  </div>
</div>

<!-- PAGE 4 -->
<h3>3.2 Acceptable-Paraphrase Alarm Rates and Threshold Calibration</h3>
<p>Table 1 summarizes held-out reference-pair alarm rates at the fixed threshold &tau; = {tau:.2f}, at the calibration-selected 5%-budget threshold, and across all thresholds via the 20%-span-deletion trade-off AUC (examined in §3.3).</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width:24%">Method</th>
      <th class="num" style="width:13%">Flagged<br/>(&tau; = {tau:.2f})</th>
      <th class="num" style="width:17%">Alarm Rate<br/>[95% CI, %]</th>
      <th class="num" style="width:10%">Cal. &tau;<br/>(&le;5%)</th>
      <th class="num" style="width:18%">Cal. Alarm<br/>[95% CI, %]</th>
      <th class="num" style="width:18%">Trade-Off AUC<br/>[95% CI]</th>
    </tr>
  </thead>
  <tbody>
    {"".join(t32_rows)}
  </tbody>
</table>

<p>Holding tokenization fixed at &tau; = {tau:.2f}, adding COW reduces held-out reference alarms from {word_alarm['flagged']}/{word_alarm['n']} ({pct(word_alarm['rate'])}) to {cow_alarm['flagged']}/{cow_alarm['n']} ({pct(cow_alarm['rate'])}). Across all {data['heldout_pairs']} pairs, COW alters the similarity of {cow['heldout_affected_pairs']} pairs, of which {cow['heldout_pairs_rescued_at_fixed_threshold']} cross &tau; = {tau:.2f}. The paired cluster-bootstrap reduction is <strong>{100 * cow_diff['difference']:.2f} percentage points</strong> (95% CI {ci_pct(cow_diff['ci95'])} pp). By contrast, the 30-group teaching list affects only {small['heldout_affected_pairs']} pairs and rescues {small['heldout_pairs_rescued_at_fixed_threshold']} pairs across &tau; = {tau:.2f}, confirming that lexicon coverage is a prerequisite for any practical effect.</p>

<p>Two further patterns stand out in Figure 1. First, at the same nominal threshold &tau; = {tau:.2f}, the character baseline triggers substantially fewer alarms ({pct(char_alarm['rate'])}) than word-level models ({pct(word_alarm['rate'])} and {pct(cow_alarm['rate'])}), demonstrating that changing the edit unit alters the score scale itself. Second, once each method is calibrated on the calibration split to keep alarms &le; {budget:.0%}, both Word and Word + COW select &tau; = {metrics['word_cow']['calibrated']['threshold']:.2f} and trigger identical held-out counts ({cal_word['flagged']}/602, {pct(cal_cow['rate'])})—showing that lexicon benefits depend strongly on the operating threshold and that finite-sample calibration overshoots the 5% target on held-out sentences.</p>

<div class="figure-wrap">
  {fig1_svg}
  <div class="figure-caption"><strong>Figure 1.</strong> Held-out accepted reference-pair alarm rate across similarity thresholds &tau; &isin; [0.45, 1.00] ({data['heldout_pairs']} pairs from {data['heldout_pair_source_groups']} source sentences). Vertical dotted line marks fixed &tau; = {tau:.2f}; horizontal dashed line marks the {budget:.0%} calibration target. Word + teaching list overlaps closely with Word-level and is omitted for visual clarity.</div>
</div>

<h3>Qualitative Inspection: A Pair Rescued Across &tau; = {tau:.2f} (MuCGEC Item {case445['id']})</h3>
<div class="example-box">
  <table class="example-table">
    <tr>
      <td class="ex-key">Source</td>
      <td class="ex-val"><span class="zh-inline">{esc(case445['source'])}</span>
        <span class="gloss">&ldquo;I think the key to managing an enterprise and employees [is] reaching a harmonious and disciplined cooperative environment.&rdquo;</span></td>
    </tr>
    <tr>
      <td class="ex-key">Reference {case445['ref_a'] + 1}</td>
      <td class="ex-val"><span class="zh-inline">{esc(case445['a'])}</span>
        <span class="gloss">&ldquo;&hellip;is having a harmonious (<span class="zh-inline">和谐</span>) and disciplined <em>working</em> environment (<span class="zh-inline">工作环境</span>).&rdquo;</span></td>
    </tr>
    <tr>
      <td class="ex-key">Reference {case445['ref_b'] + 1}</td>
      <td class="ex-val"><span class="zh-inline">{esc(case445['b'])}</span>
        <span class="gloss">&ldquo;&hellip;is fostering a harmonious (<span class="zh-inline">和睦</span>) and disciplined <em>cooperative</em> environment (<span class="zh-inline">合作环境</span>).&rdquo;</span></td>
    </tr>
  </table>
</div>
<p class="note"><strong>Interpretation:</strong> Plain word similarity is {case445['word']:.3f} (&lt; {tau:.2f}, flagged); COW matches <span class="zh-inline">和谐</span> and <span class="zh-inline">和睦</span> within a shared synset, raising similarity to {case445['word_cow']:.3f} (&ge; {tau:.2f}, unflagged). Yet whether substituting &ldquo;working environment&rdquo; for the source phrase &ldquo;cooperative environment&rdquo; preserves intent still requires reviewer judgement against the source sentence.</p>

<!-- PAGE 5 -->
<h3>3.3 Scale-Invariant Trade-Off, Perturbation Stress Tests, and Substring Cue-Rule Audit</h3>
<p>Lowering alarms on acceptable paraphrases is valuable only if genuine mistakes remain detectable. Because MuCGEC lacks expert labels for erroneous edits, I construct three controlled perturbations on the first reference of each held-out source sentence: (i) deleting a contiguous span of &lceil;0.20 &times; <em>L</em><sub>char</sub>&rceil; characters, where <em>L</em><sub>char</sub> is the reference character length (<em>n</em> = {cow_pert['delete_span_20pct']['n']}), to test content omission, (ii) iterating through a fixed 10-item cue list (<code>可以, 应该, …, 是, 会, 能</code>) in list order, selecting the first cue present in the sentence, and mechanically inserting a single character <span class="zh-inline">不</span> before that cue&rsquo;s first occurrence (<em>n</em> = {cow_pert['insert_negation']['n']}) as a 1-character insertion stress test, and (iii) substituting an unrelated sentence (<em>n</em> = {cow_pert['unrelated_reference']['n']}) as a high-divergence control. All three methods detect 100.00% of unrelated replacements at both fixed and calibrated thresholds.</p>

<div class="figure-wrap">
  {fig2_svg}
  <div class="figure-caption"><strong>Figure 2.</strong> (A) Threshold-free sensitivity&ndash;burden trade-off curve plotting held-out 20% span-deletion detection against held-out accepted reference-pair alarm rate across all thresholds; AUCs carry 340-cluster bootstrap 95% CIs (Table 1). (B) Detection rates for 20% deletion and mechanical <span class="zh-inline">不</span>-insertion at fixed &tau; = {tau:.2f} and 5%-budget calibrated thresholds for all four rules; under the 5% budget, the hybrid substring rule (amber) is recalibrated independently on the calibration split (&tau; = {neg['recalibrated_5pct_threshold']:.2f}, 5.00% calibration alarm) and detects {neg_recal['hybrid_delete_span_total']}/340 ({pct(neg_recal['hybrid_delete_span_rate'])}) deletions overall ({neg_recal['hybrid_delete_span_cue_exclusive']} cue-only, {neg_recal['hybrid_delete_span_both']} both, {neg_recal['hybrid_delete_span_sim_exclusive']} similarity-only).</div>
</div>

<p><strong>What the scale-invariant trade-off curve reveals.</strong> Comparing Character and Word at the same nominal &tau; = {tau:.2f} confounds representation quality with score scaling. Sweeping all thresholds resolves that confound (Figure 2A) and uncovers two distinct effects:</p>
<ul>
  <li><strong>Consistent lexical lift under fixed tokenization:</strong> Word + COW achieves a higher trade-off AUC ({aucs['word_cow']['auc']:.4f}) than plain Word ({aucs['word']['auc']:.4f}), with a paired 340-cluster bootstrap gain of <strong>{auc_diffs['word_cow_minus_word']['difference']:+.4f}</strong> (95% CI {ci_num(auc_diffs['word_cow_minus_word']['ci95'], 4, True)}). At a matched 25% calibration budget (Table 2), COW detects {pct(budgets[0.25]['word_cow']['delete_span_detection'])} of deletions versus {pct(budgets[0.25]['word']['delete_span_detection'])} for plain Word.</li>
  <li><strong>Probe&ndash;denominator alignment explains the character AUC advantage:</strong> Character-level achieves a higher overall AUC ({aucs['character']['auc']:.4f}; Word + COW minus Character = {auc_diffs['word_cow_minus_character']['difference']:+.4f}, 95% CI {ci_num(auc_diffs['word_cow_minus_character']['ci95'], 4, True)}). Crucially, however, Table 2 shows that at low review budgets (&le;10%&ndash;15%), <em>word-level models actually detect more deletions</em> ({pct(budgets[0.10]['word']['delete_span_detection'])}&ndash;{pct(budgets[0.15]['word']['delete_span_detection'])} for plain Word and {pct(budgets[0.10]['word_cow']['delete_span_detection'])}&ndash;{pct(budgets[0.15]['word_cow']['delete_span_detection'])} for Word + COW vs. {pct(budgets[0.10]['character']['delete_span_detection'])}&ndash;{pct(budgets[0.15]['character']['delete_span_detection'])} for Character) because deleting a character span corrupts multi-character boundary words. Character detection surges vertically from {pct(budgets[0.20]['character']['delete_span_detection'])} to 100.00% between &tau; = 0.78 and 0.81 specifically because the deletion probe was defined as &lceil;0.20 &times; <em>L</em><sub>char</sub>&rceil; characters, concentrating character similarities just below 0.80. This illustrates a core methodological hazard: apparent model superiority can arise from alignment between the evaluation probe and the metric denominator rather than superior linguistic fidelity.</li>
</ul>

<table class="data-table">
  <thead>
    <tr>
      <th class="center" style="width:13%">Cal. Budget</th>
      <th class="num" style="width:16%">Char. &tau; / Alarm</th>
      <th class="num" style="width:13%">Char. Del.</th>
      <th class="num" style="width:16%">Word &tau; / Alarm</th>
      <th class="num" style="width:13%">Word Del.</th>
      <th class="num" style="width:16%">COW &tau; / Alarm</th>
      <th class="num" style="width:13%">COW Del.</th>
    </tr>
  </thead>
  <tbody>
    {"".join(bm_rows)}
  </tbody>
</table>
<p class="note"><strong>Table 2.</strong> Calibration-budget matched operating points (threshold &tau; chosen solely on the calibration split on a 0.01 grid; Alarm = held-out reference-pair alarm rate; Del. = held-out 20% span-deletion detection rate).</p>

<!-- PAGE 6 -->
<h3>Diagnostic Pairs, Probe Audit, and Substring Cue-Rule Recalibration</h3>
<p>Lowering thresholds to a 5% review budget collapses 20% span-deletion detection to {cal_pert['delete_span_20pct']['flagged']}/340 ({pct(cal_pert['delete_span_20pct']['rate'])}) for Word + COW and 0/340 for Character. Even at &tau; = {tau:.2f}, word-level edit distance flags only {cow_pert['insert_negation']['flagged']}/{cow_pert['insert_negation']['n']} ({pct(cow_pert['insert_negation']['rate'])}) of the mechanical <span class="zh-inline">不</span>-insertion probes (0/253 for Character). Inspecting those {probe_audit['n_probes']} probes reveals an important measurement caveat: because insertion locates cues by substring search (<code>text.find</code>), {probe_audit['inserted_inside_four_words_count']} probes insert <span class="zh-inline">不</span> inside non-verb words (<span class="zh-inline">但是/可是/社会/机会</span>), and the <em>only two</em> pairs flagged at &tau; = {tau:.2f} (Items {probe_audit['flagged_at_0.80_word_cow'][0]['id']} and {probe_audit['flagged_at_0.80_word_cow'][1]['id']}) both split <span class="zh-inline">但是</span> (&ldquo;however&rdquo;) into <span class="zh-inline">但不是</span>. Accordingly, 2/253 (0.79%) measures insensitivity to a 1-character insertion stress test rather than empirical recall on verified semantic reversals—which requires human-verified polarity benchmarks. Two constructed diagnostic pairs (from 20 total) directly illustrate how adding a single <span class="zh-inline">不</span> can still receive a high score while a meaning-preserving paraphrase can receive a low score:</p>

<div class="example-box">
  <table class="example-table">
    <tr>
      <td class="ex-key">D09 (Negation)<br/>S = {float(diag['D09']['word_cow']):.3f}</td>
      <td class="ex-val"><span class="zh-inline">{esc(diag['D09']['a'])}</span> &nbsp;vs.&nbsp; <span class="zh-inline">{esc(diag['D09']['b'])}</span>
        <span class="gloss">&ldquo;The teacher thinks this plan <em>can</em> be adopted.&rdquo; vs. &ldquo;&hellip;<em>cannot</em> be adopted.&rdquo; &mdash; Polarity flips with edit cost 1.</span></td>
    </tr>
    <tr>
      <td class="ex-key">D18 (Paraphrase)<br/>S = {float(diag['D18']['word_cow']):.3f}</td>
      <td class="ex-val"><span class="zh-inline">{esc(diag['D18']['a'])}</span> &nbsp;vs.&nbsp; <span class="zh-inline">{esc(diag['D18']['b'])}</span>
        <span class="gloss">&ldquo;He did not attend the meeting because he was ill.&rdquo; vs. &ldquo;The reason for his absence was illness.&rdquo; &mdash; Meaning holds, syntax shifts.</span></td>
    </tr>
  </table>
</div>

<p><strong>Constructive audit: pairing edit distance with a substring cue rule—and recalibrating to the same 5% budget.</strong> A direct zero-training extension pairs Word + COW with a check flagging any sentence pair whose non-overlapping count of five negation-associated substrings (<code>{esc(neg['cue_pattern'])}</code>) differs. Because the probe inserts <span class="zh-inline">不</span>, this rule triggers on all 253 probes by construction; the informative empirical test is how the combined rule behaves on genuine multi-reference pairs and on 20% span deletions once recalibrated fairly to the same 5% calibration budget:</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width:31%">Screening Rule</th>
      <th class="num" style="width:11%">Cal.<br/>(1,320)</th>
      <th class="num" style="width:18%">Held-Out Alarm<br/>[95% CI, %]</th>
      <th class="num" style="width:14%">Paired &Delta;<br/>[95% CI, pp]</th>
      <th class="num" style="width:13%">Del. 20%<br/>(of 340)</th>
      <th class="num" style="width:13%">Ins. &ldquo;<span class="zh-inline">不</span>&rdquo;<br/>(of 253)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Word + COW (&tau; = {tau:.2f})</td>
      <td class="num">{pct(neg_080['base_calibration_alarm'])}</td>
      <td class="num">{neg_080['base_reference_flagged']}/602 ({pct(neg_080['base_reference_alarm'])})<span class="ci">{ci_pct(cow_alarm['ci95'])}</span></td>
      <td class="num">&mdash;</td>
      <td class="num">{cow_pert['delete_span_20pct']['flagged']} ({pct(cow_pert['delete_span_20pct']['rate'])})</td>
      <td class="num">{neg_080['base_negation_detected']} ({pct(neg_080['base_negation_rate'])})</td>
    </tr>
    <tr class="highlight">
      <td>Word + COW (&tau; = {tau:.2f}) + Cue Rule</td>
      <td class="num">{pct(neg_080['hybrid_calibration_alarm'])}</td>
      <td class="num">{neg_080['hybrid_reference_flagged']}/602 ({pct(neg_080['hybrid_reference_alarm'])})<span class="ci">{ci_pct(neg_080['hybrid_reference_ci95'])}</span></td>
      <td class="num">+{100 * neg_080['delta_reference_alarm']:.2f} pp<span class="ci">{ci_pct(neg_080['delta_reference_ci95'])}</span></td>
      <td class="num">{neg_080['hybrid_delete_span_total']} ({pct(neg_080['hybrid_delete_span_rate'])})</td>
      <td class="num">{neg_080['hybrid_negation_detected']} (100%*)</td>
    </tr>
    <tr>
      <td>Word + COW (5%-Cal. &tau; = 0.60)</td>
      <td class="num">{pct(neg_bolton['base_calibration_alarm'])}</td>
      <td class="num">{neg_bolton['base_reference_flagged']}/602 ({pct(neg_bolton['base_reference_alarm'])})<span class="ci">{ci_pct(cal_cow['ci95'])}</span></td>
      <td class="num">&mdash;</td>
      <td class="num">{cal_pert['delete_span_20pct']['flagged']} ({pct(cal_pert['delete_span_20pct']['rate'])})</td>
      <td class="num">{neg_bolton['base_negation_detected']} (0.00%)</td>
    </tr>
    <tr class="warn-row">
      <td>Bolt-on at &tau; = 0.60 (exceeds 5%)</td>
      <td class="num">{pct(neg['uncalibrated_bolt_on_at_0.60_calibration']['rate'])}</td>
      <td class="num">{neg_bolton['hybrid_reference_flagged']}/602 ({pct(neg_bolton['hybrid_reference_alarm'])})<span class="ci">{ci_pct(neg_bolton['hybrid_reference_ci95'])}</span></td>
      <td class="num">+{100 * neg_bolton['delta_reference_alarm']:.2f} pp<span class="ci">{ci_pct(neg_bolton['delta_reference_ci95'])}</span></td>
      <td class="num">{neg_bolton['hybrid_delete_span_total']} ({pct(neg_bolton['hybrid_delete_span_rate'])})</td>
      <td class="num">{neg_bolton['hybrid_negation_detected']} (100%*)</td>
    </tr>
    <tr class="highlight">
      <td>Recalibrated (&le;5% Cal., &tau; = {neg['recalibrated_5pct_threshold']:.2f})</td>
      <td class="num">{pct(neg['recalibrated_5pct_calibration']['rate'])}</td>
      <td class="num">{neg_recal['hybrid_reference_flagged']}/602 ({pct(neg_recal['hybrid_reference_alarm'])})<span class="ci">{ci_pct(neg_recal['hybrid_reference_ci95'])}</span></td>
      <td class="num">{100 * neg_recal['delta_reference_alarm']:+.2f} pp<span class="ci">{ci_pct(neg_recal['delta_reference_ci95'])}</span></td>
      <td class="num">{neg_recal['hybrid_delete_span_total']} ({pct(neg_recal['hybrid_delete_span_rate'])}&dagger;)</td>
      <td class="num">{neg_recal['hybrid_negation_detected']} (100%*)</td>
    </tr>
  </tbody>
</table>
<p class="note">*100% holds by construction for the mechanical <span class="zh-inline">不</span>-insertion probe and does not represent recall on verified polarity errors. Bolting the cue rule onto &tau; = 0.60 raises calibration alarms to {neg['uncalibrated_bolt_on_at_0.60_calibration']['flagged']}/1,320 ({pct(neg['uncalibrated_bolt_on_at_0.60_calibration']['rate'])}), violating the 5% budget; recalibrating to &le;5% forces &tau; down to {neg['recalibrated_5pct_threshold']:.2f} ({neg['recalibrated_5pct_calibration']['flagged']}/1,320 calibration; {neg_recal['hybrid_reference_flagged']}/602 held-out). &dagger;Of the {neg_recal['hybrid_delete_span_total']}/340 ({pct(neg_recal['hybrid_delete_span_rate'])}) deletions flagged by the recalibrated hybrid rule at &tau; = {neg['recalibrated_5pct_threshold']:.2f}, {neg_recal['hybrid_delete_span_cue_exclusive']} trigger by the cue rule only, {neg_recal['hybrid_delete_span_both']} triggers by both rules, and {neg_recal['hybrid_delete_span_sim_exclusive']} trigger by similarity <em>S</em> &lt; {neg['recalibrated_5pct_threshold']:.2f} alone (at &tau; = 0.80: {neg_080['hybrid_delete_span_sim_exclusive']} similarity-only, {neg_080['hybrid_delete_span_both']} both, and {neg_080['hybrid_delete_span_cue_exclusive']} cue-only = {neg_080['hybrid_delete_span_total']}/340).</p>

<p>Error inspection of the {neg_080['added_reference_flagged']} held-out reference pairs with <em>S</em> &ge; {tau:.2f} newly flagged by the cue rule explains why the standalone substring regex already consumes {neg['standalone_calibration_mismatch']['flagged']}/1,320 ({pct(neg['standalone_calibration_mismatch']['rate'])}) of the calibration budget. Two distinct false-alarm mechanisms appear: (i) <strong>non-negation morpheme collisions</strong> (7 of 15 pairs)—most strikingly MuCGEC Item 699 (<em>S</em><sub>word+COW</sub> = 0.909), where revising <span class="zh-inline">我<strong>特别</strong>喜欢的音乐</span> (&ldquo;music I <em>especially</em> like&rdquo;) to <span class="zh-inline">我<strong>很</strong>喜欢的音乐</span> (&ldquo;music I <em>very much</em> like&rdquo;) triggers solely because <span class="zh-inline">特别</span> (&ldquo;especially&rdquo;) contains the substring <span class="zh-inline">别</span> (similarly <span class="zh-inline">未来</span> &ldquo;future&rdquo; matches <span class="zh-inline">未</span> in Item 344 and <span class="zh-inline">别人</span> &ldquo;others&rdquo; matches <span class="zh-inline">别</span> in Item 229); and (ii) <strong>lexicalized negation paraphrases</strong> (6 of 15 pairs), such as Item 247 (<em>S</em> = 0.947), pairing <span class="zh-inline">对个人健康<strong>不好</strong></span> (&ldquo;<em>not good</em> for health&rdquo;) with <span class="zh-inline">对个人健康<strong>有害</strong></span> (&ldquo;<em>harmful</em> to health&rdquo;). This diagnostic audit is more instructive than the synthetic 100% hit rate: naive substring polarity rules cannot simply be bolted onto an existing threshold without word-boundary/syntactic parsing and joint budget recalibration.</p>

<!-- PAGE 7 -->
<h3>3.4 Multi-Annotator Aggregation: Group Size, Capacity Caps, and Exposure Confounding</h3>
<p>Because MuCGEC does not preserve stable annotator identities, worker-level rules are audited via controlled simulations executed directly through the core aggregation module (<code>assess_annotations</code>). Three distinct structural behaviours emerge.</p>

<p><strong>1. Small-group cascade (<em>k</em> &le; 4).</strong> Suppose one annotator submits an unrelated sentence while the remaining <em>k</em> &minus; 1 annotators submit identical text. Because a submission is flagged when peer disagreements reach &lceil;0.30 &times; (<em>k</em> &minus; 1)&rceil;, every agreeing annotator in a 3- or 4-person group still disagrees with the lone dissenter (1/2 = 50% or 1/3 = 33.3% &ge; 30%) and is flagged alongside the dissenter:</p>

<table class="data-table">
  <thead>
    <tr><th class="center" style="width:20%">Group Size (<em>k</em>)</th><th class="center" style="width:25%">Min. Disagreements &lceil;0.30(<em>k</em>&minus;1)&rceil;</th><th class="center" style="width:30%">Identical Rewrites Flagged</th><th class="center" style="width:25%">Sole Dissenter</th></tr>
  </thead>
  <tbody>
    {"".join(gs_rows)}
  </tbody>
</table>

<p>Only at <em>k</em> &ge; 5 does a single outlier drop below the 30% peer threshold (1/4 = 25% &lt; 30%), isolating the dissenter cleanly. The exact same textual rule therefore behaves qualitatively differently depending on staffing per essay.</p>

<p><strong>2. Hard top-10% cap as capacity limit, not quality estimate.</strong> In a second simulation with {top['simulated_workers']} annotators each labelling {n_sim_sent} sentences, two annotators (<code>w08</code>, <code>w09</code>) systematically diverge from the group (both accumulating <em>C</em> = 20 &gt; 3 flags). Because &lceil;0.10 &times; 10&rceil; = 1 permits only one worker in the alert queue, deterministic ID tie-breaking selects <code>{', '.join(top['selected'])}</code> and silently omits <code>w09</code> despite identical statistical evidence.</p>

<p><strong>3. Unequal-workload sensitivity under uniform <em>C</em><sub><em>w</em></sub> &gt; 3 eligibility.</strong> In production platforms, annotators rarely label identical sentence counts. To isolate how workload exposure and sample size interact with task-level ranking—independently of the <em>k</em> &le; 4 cascade—I construct a {uw['n_sentences']}-sentence simulation ({uw['min_workers_per_sentence']}&ndash;{uw['max_workers_per_sentence']} annotators per sentence, at most one dissenter per flagged sentence) with 10 annotators whose assigned volumes range from 8 to 100 sentences. Table 3 applies the <strong>same <em>C</em><sub><em>w</em></sub> &gt; 3 eligibility gate</strong> from the thesis consistently across three ranking statistics on the outputs of <code>assess_annotations</code>:</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width:15%">Worker</th>
      <th style="width:24%">Constructed Profile</th>
      <th class="num" style="width:10%">Flags / <em>N</em></th>
      <th class="num" style="width:9%">Raw Rate</th>
      <th class="num" style="width:10%">Wilson LCB</th>
      <th class="center" style="width:11%">Count Rank</th>
      <th class="center" style="width:10%">Rate Rank</th>
      <th class="center" style="width:11%">Wilson Rank</th>
    </tr>
  </thead>
  <tbody>
    {"".join(uw_rows)}
  </tbody>
</table>
<p class="note"><strong>Table 3.</strong> Task-level ranking sensitivity on a constructed {uw['n_sentences']}-sentence single-channel (<code>grammar</code>) unequal-workload simulation (all three rules apply <em>C</em><sub><em>w</em></sub> &gt; 3 and a top-10% queue of 1 slot; <code>w10</code> is excluded by <em>C</em> &le; 3 under all rules). Wilson LCB denotes the 95% Wilson score lower confidence bound [5] (<em>z</em> = 1.96). Because disagreement rates are set by construction, this check illustrates ranking sensitivity to exposure and sample size rather than empirical error-detection accuracy.</p>

<p>Even with identical <em>C</em><sub><em>w</em></sub> &gt; 3 filtering, the three criteria select three different workers for the single review slot. Raw count <em>C</em><sub><em>w</em></sub> selects high-volume worker <code>w01</code> (10/100 = 10.0%) over higher-rate profiles with smaller exposure; raw proportion <em>C</em><sub><em>w</em></sub> / <em>N</em><sub><em>w</em></sub> selects the smallest eligible sample <code>w09</code> (4/8 = 50.0%), whose point estimate has wide sampling uncertainty; the <strong>95% Wilson lower confidence bound</strong> [5] shrinks small-sample proportions conservatively without penalizing volume, placing <code>w08</code> (9/20 = 45.0%, LCB 25.82%) ahead of both <code>w09</code> (21.52%) and <code>w01</code> (5.52%). Which criterion is appropriate depends on operational goals, but any ranking must be interpreted alongside exposure <em>N</em><sub><em>w</em></sub> and audited error logs.</p>

<!-- PAGE 8 -->
<h2>4. Discussion, Practical Recommendations, and Reproducibility</h2>

<h3>4.1 Synthesis and Deployment Recommendations</h3>
<p>Evaluating the 2021 methodology through controlled ablations, scale-invariant trade-off curves, and aggregation simulations clarifies a recurring lesson in data-intensive systems: <strong>an intuitive pipeline refinement can improve one summary number while leaving critical error modes untouched—or even inverting priorities downstream.</strong> Specifically, synonym matching genuinely reduces lexical-paraphrase alarms under identical tokenization, yet its practical leverage depends heavily on threshold calibration, word-level edit distance can miss short, meaning-altering edits—especially when only a single negation marker changes—and its sentence-level improvements can be overridden by group-size cascades or workload-biased task ranking. Based on these findings, three concrete design upgrades follow for deploying annotation quality control:</p>
<ol>
  <li><strong>Pair similarity triage with targeted semantic guards and source context.</strong> Combine word-level similarity with explicit polarity, numeric, and entity-change cues, and present reviewers with the source sentence, competing rewrites, and peer comparison count so automated flags serve as transparent evidence rather than error labels.</li>
  <li><strong>Calibrate jointly on burden and sensitivity rather than fixed nominal scores.</strong> Because character and word denominators induce different score scales, thresholds should be compared via matched-budget or ROC-like trade-off curves on domain review data rather than fixed rules such as &tau; = 0.80.</li>
  <li><strong>Decouple review capacity from exposure-adjusted statistical risk.</strong> Require <em>k</em> &ge; 5 annotators (at least 4 peers per submission) where 30% consensus rules are used—or adjust the peer fraction explicitly for small <em>k</em>—replace raw count ranking with exposure-aware uncertainty bounds (such as Wilson LCB or hierarchical Beta-Binomial shrinkage), and log audit outcomes rather than truncating evidence at an arbitrary top-10% cutoff.</li>
</ol>

<h3>4.2 Limitations and Next-Step Experimental Protocol</h3>
<p>Four scope boundaries govern how these results should be interpreted. First, MuCGEC reflects L2 learner sentences rather than K12 native student essays; absolute alarm rates cannot be extrapolated directly across domains. Second, because reference pairs lack gold annotator-error labels and perturbations are synthetic stress tests, neither yields real-world review precision or recall. Third, COW synset lookup performs no word-sense disambiguation and may occasionally merge context-incompatible words. Fourth, this study audits the triage mechanism itself and does not measure downstream gains on GEC or essay-scoring models.</p>

<p>A decisive next-stage evaluation would collect a modest, shareable domain benchmark containing source essays, multiple annotator rewrites with persistent worker IDs and workload logs, and independent expert adjudication—crucially including a <strong>stratified random audit of unflagged sentences</strong> so false-negative rates and true precision-at-budget can be estimated without selection bias.</p>

<h3>4.3 Computational Specifications and Reproducibility</h3>
<p>All code runs deterministically on CPU with no model training. Inputs undergo Unicode NFKC normalization with whitespace removed and punctuation preserved; word-level variants share <code>jieba 0.42.1</code> (<code>HMM=False</code>) and identical lexicon additions [4]. Public COW parsing retains {cow['lexicon_groups']:,} synsets covering {cow['lexicon_unique_terms']:,} unique lemmas with symmetric within-synset matching only. Data splits and cluster bootstraps use fixed seed <code>{cfg['seed']}</code>; 12 unit tests verify DP invariants, empty-string boundaries, non-transitivity, small-group cascades, channel isolation, and zero cross-split leakage. Complete source code, frozen public-data download scripts with upstream licenses, pairwise CSV outputs, extended analyses (<code>results/extended_analysis.json</code>), and SHA-256 input/output checksums (<code>results/run_manifest.json</code>) are provided at:</p>
<div class="eq-block"><a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a></div>

<h3>References</h3>
<div class="refs">
  <p>[1] Lin, X. (2021). <em>Design and Implementation of Chinese Composition Labeling Platform</em> (<span class="zh-inline">中文作文标注平台的设计与实现</span>). MEng Thesis, Beijing Jiaotong University. §5.6.2 (pp. 71&ndash;73); human review workflow in §5.4.</p>
  <p>[2] Zhang, Y. et al. (2022). MuCGEC: A Multi-Reference Multi-Source Evaluation Dataset for Chinese Grammatical Error Correction. <em>Proceedings of NAACL 2022</em>, 3118&ndash;3130. <a href="https://aclanthology.org/2022.naacl-main.227/">Paper</a> · <a href="https://github.com/HillZhang1999/MuCGEC/tree/39221934ee4ccf07801879136a75dd7e11319977">Pinned commit</a>.</p>
  <p>[3] Wang, S. &amp; Bond, F. (2013). Building the Chinese Open Wordnet (COW): Starting from Core Synsets. <em>IJCNLP 2013</em>. <a href="https://bond-lab.github.io/cow/">Project page</a> · <a href="https://github.com/omwn/omw-data/tree/406bf83b3c507a3d1f26e88252d5d66893fd36bf/wns/cow">Pinned lexicon</a>.</p>
  <p>[4] fxsjy. <code>jieba</code> Chinese text segmentation library, version 0.42.1. <a href="https://github.com/fxsjy/jieba">Repository</a>.</p>
  <p>[5] Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. <em>Journal of the American Statistical Association</em>, 22(158), 209&ndash;212.</p>
</div>

</body>
</html>
"""


def build_chinese_html(ctx: dict, fig1_svg: str, fig2_svg: str) -> str:
    cfg = ctx["config"]
    summary = ctx["summary"]
    ext = ctx["extended"]
    data = summary["data"]
    metrics = summary["metrics"]
    cow = summary["cow_ablation"]
    small = summary["synonym_ablation"]
    sims = summary["simulations"]
    diag = ctx["diagnostics"]
    case445 = ctx["case445"]
    tau = metrics["word"]["fixed"]["threshold"]
    budget = cfg["calibration_alarm_budget"]

    aucs = ext["tradeoff_auc"]
    auc_diffs = ext["paired_auc_differences"]
    probe_audit = ext["negation_probe_audit"]
    neg = ext["negation_guard_audit"]
    neg_080 = neg["combined_with_word_cow"]["fixed_0.80"]
    neg_bolton = neg["combined_with_word_cow"]["bolton_0.60"]
    neg_recal = neg["combined_with_word_cow"]["recalibrated_5pct"]
    max_refs = ext["max_references_by_split"]
    uw = ext["unequal_workload_simulation"]
    budgets = {b["calibration_budget"]: b["models"] for b in ext["calibration_budget_matched"]}

    model_labels = {
        "character": "字符级",
        "word": "词级",
        "word_synonym": "词级＋教学小词表",
        "word_cow": "词级＋公开词库 (COW)",
    }

    t32_rows = []
    for m in cfg["models"]:
        fx = metrics[m]["fixed"]["accepted_reference_alarm"]
        cal = metrics[m]["calibrated"]
        ca = cal["accepted_reference_alarm"]
        cls = ' class="highlight"' if m == "word_cow" else ""
        t32_rows.append(
            f"<tr{cls}><td>{model_labels[m]}</td>"
            f"<td class='num'>{fx['flagged']}/{fx['n']}</td>"
            f"<td class='num'>{pct(fx['rate'])}<span class='ci'>{ci_pct(fx['ci95'])}</span></td>"
            f"<td class='num'>{cal['threshold']:.2f}</td>"
            f"<td class='num'>{pct(ca['rate'])}<span class='ci'>{ci_pct(ca['ci95'])}</span></td>"
            f"<td class='num'>{aucs[m]['auc']:.4f}<span class='ci'>{ci_num(aucs[m]['ci95'], 4)}</span></td></tr>"
        )

    bm_rows = []
    for bval in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        bm = budgets[bval]
        bm_rows.append(
            f"<tr><td class='center'>&le; {bval:.0%}</td>"
            f"<td class='num'>{bm['character']['threshold']:.2f} / {pct(bm['character']['heldout_alarm'])}</td>"
            f"<td class='num'>{pct(bm['character']['delete_span_detection'])}</td>"
            f"<td class='num'>{bm['word']['threshold']:.2f} / {pct(bm['word']['heldout_alarm'])}</td>"
            f"<td class='num'>{pct(bm['word']['delete_span_detection'])}</td>"
            f"<td class='num'>{bm['word_cow']['threshold']:.2f} / {pct(bm['word_cow']['heldout_alarm'])}</td>"
            f"<td class='num'>{pct(bm['word_cow']['delete_span_detection'])}</td></tr>"
        )

    gs_rows = []
    for r in sims["small_groups"]:
        cls = ' class="warn-row"' if r["healthy_flagged"] > 0 and r["workers"] in (3, 4) else ""
        gs_rows.append(
            f"<tr{cls}><td class='center'>{r['workers']}</td>"
            f"<td class='center'>{r['required_disagreements']}</td>"
            f"<td class='center'>{r['healthy_flagged']}/{r['healthy']}</td>"
            f"<td class='center'>{'被标记' if r['disturbed_flagged'] else '未标记'}</td></tr>"
        )

    uw_map = {w["worker"]: w for w in uw["workers"]}
    uw_display = [
        ("w01", uw_map["w01"], "warn-row"),
        ("w02", uw_map["w02"], ""),
        ("w03–w06 (各1人)", uw_map["w03"], ""),
        ("w07", uw_map["w07"], ""),
        ("w08", uw_map["w08"], "highlight"),
        ("w09", uw_map["w09"], "warn-row"),
        ("w10", uw_map["w10"], ""),
    ]
    uw_rows = []
    for label, wrow, cls in uw_display:
        if not wrow["eligible"]:
            r_c = r_p = r_w = "未达门槛(C&le;3)"
        else:
            r_c = "#1 (被选中)" if label == "w01" else ("#4–#7" if "w03" in label else f"#{wrow['rank_count']}")
            r_p = "#1 (被选中)" if label == "w09" else ("#5–#8" if "w03" in label else f"#{wrow['rank_rate']}")
            r_w = "#1 (被选中)" if label == "w08" else ("#5–#8" if "w03" in label else f"#{wrow['rank_wilson_lcb']}")
        c_attr = f' class="{cls}"' if cls else ""
        uw_rows.append(
            f"<tr{c_attr}><td>{esc(label)}</td><td>{esc(wrow['role_zh'])}</td>"
            f"<td class='num'>{wrow['flagged_units']}/{wrow['assessed_units']}</td>"
            f"<td class='num'>{100 * wrow['flagged_rate']:.1f}%</td>"
            f"<td class='num'>{100 * wrow['wilson_95_lcb']:.2f}%</td>"
            f"<td class='center'>{r_c}</td><td class='center'>{r_p}</td><td class='center'>{r_w}</td></tr>"
        )

    cow_diff = cow["paired_alarm_difference_vs_word"]
    word_alarm = metrics["word"]["fixed"]["accepted_reference_alarm"]
    cow_alarm = metrics["word_cow"]["fixed"]["accepted_reference_alarm"]
    char_alarm = metrics["character"]["fixed"]["accepted_reference_alarm"]
    cal_word = metrics["word"]["calibrated"]["accepted_reference_alarm"]
    cal_cow = metrics["word_cow"]["calibrated"]["accepted_reference_alarm"]
    cow_pert = metrics["word_cow"]["fixed"]["perturbation_detection"]
    cal_pert = metrics["word_cow"]["calibrated"]["perturbation_detection"]
    top = sims["top_budget"]
    n_sim_sent = len({u["sentence"] for u in ctx["sim_task"]["units"]})
    excl = data["exclusion_counts"]

    lang_css = f"""
:root {{
  --serif: 'Songti SC', Georgia, serif;
  --head: 'PingFang SC', 'Helvetica Neue', sans-serif;
  --sans: 'PingFang SC', 'Helvetica Neue', sans-serif;
  --body-size: 9.5pt;
  --body-lh: 1.52;
  --title-size: 17pt;
  --h2-size: 11.8pt;
  --h3-size: 9.8pt;
  --abs-size: 9pt;
  --abs-lh: 1.48;
  --ex-key-w: 62pt;
  --ex-val-size: 9.2pt;
  --running-left: "中文作文标注中的分歧检测与人工复核";
  --running-right: "蔺熙如 (Xiru Lin)";
  --running-footer: "方法提炼与可复现统计评估 · {REPORT_DATE_ZH}";
}}
"""

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>中文作文标注中的分歧检测与人工复核：方法提炼与可复现统计评估</title>
<style>{COMMON_CSS}{lang_css}</style>
</head>
<body>

<!-- PAGE 1 -->
<div class="kicker">研究报告 · 硕士论文方法提炼与可复现统计评估</div>
<h1 class="doc-title">中文作文标注中的分歧检测与人工复核</h1>
<div class="doc-subtitle">基于硕士论文第 5.6.2 节的方法提炼与可复现统计评估</div>

<div class="meta-bar">
  <div class="meta-row"><span class="meta-label">作者：</span>蔺熙如 (Xiru Lin) &nbsp;|&nbsp; <span class="meta-label">日期：</span>{esc(REPORT_DATE_ZH)}</div>
  <div class="meta-row"><span class="meta-label">研究来源：</span>提炼自 2021 年硕士学位论文第 5.6.2 节（北京交通大学），并基于公开语料完成独立可复现统计验证</div>
  <div class="meta-row"><span class="meta-label">代码与复现仓库：</span><a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a></div>
</div>

<div class="abstract-box">
  <div class="abstract-title">摘要</div>
  <p>为中文作文自动批改准备训练语料时，两位标注员常常会以措辞不同但同样合理的方式修改同一病句。若仅做字面严格匹配，系统就会把合理改写当成分歧频频报警，显著加重人工审核负担。针对这一问题，本人 2021 年硕士论文第 5.6.2 节提出了两步质检方法：在词级编辑距离中<strong>将同义词替换的代价设为零</strong>，再结合句级分歧比例与任务级排序筛选人工复核名单。鉴于当年实习机构的中小学作文数据与内部词库不可公开且现已无法取得，本文说明 2021 年论文记载的方法及本次补定的实现细节，并在固定版本的 MuCGEC 多参考公开语料（清洗后 {data['usable_rows']:,} 条原句，按原句严格分组切分）与开源词库 Chinese Open WordNet（COW）上检验“零代价同义替换”是否达到预期效果。在 {data['heldout_pairs']} 对留出参考改写上，固定阈值 &tau; = {tau:.2f} 时，加入 COW 将报警数从 <strong>{word_alarm['flagged']} 对降至 {cow_alarm['flagged']} 对</strong>（{pct(word_alarm['rate'])} 降至 {pct(cow_alarm['rate'])}，配对差值 {100 * cow_diff['difference']:.2f} 个百分点，95% 原句簇 CI {ci_pct(cow_diff['ci95'])}），并在阈值无关的 20% 删段权衡曲线上相对纯词级提升 AUC（{aucs['word_cow']['auc']:.4f} vs. {aucs['word']['auc']:.4f}）；但按校准集 5% 预算分别校准后，两种词级方案触发数完全相同（均为 <strong>{cal_cow['flagged']}/602</strong>，{pct(cal_cow['rate'])}）。进一步的压力测试与多人规则检查（§3.3&ndash;3.4）表明：词级方法在 &tau; = {tau:.2f} 下对 {cow_pert['insert_negation']['n']} 条机械插入“不”字的扰动样本仅触发 {cow_pert['insert_negation']['flagged']} 条（{pct(cow_pert['insert_negation']['rate'])}），字符级与词级之间的差异受分母尺度影响，而小组规模和工作量不均也会改变最终复核名单——由此说明自动分歧分数应作为经过校准的复核初筛线索，而非直接判定标注正误的标准。</p>
</div>

<h2>1. 问题定义与工作流背景</h2>
<p>在中文语法纠错（GEC）和作文自动评分语料生产中，同一病句的标准修改通常并非唯一。以如下构造的因果重复病句为例：</p>

<div class="example-box">
  <table class="example-table">
    <tr><td class="ex-key">原句</td><td class="ex-val">因为下雨的原因，比赛推迟了。<span class="gloss">（因果句式杂糅，存在语法冗余）</span></td></tr>
    <tr><td class="ex-key">改写甲</td><td class="ex-val">因为下雨，比赛推迟了。<span class="gloss">（保留原意，修正语法冗余）</span></td></tr>
    <tr><td class="ex-key">改写乙</td><td class="ex-val">由于下雨，比赛延期了。<span class="gloss">（保留原意，选用近义词“由于/延期”）</span></td></tr>
    <tr><td class="ex-key">极性反转</td><td class="ex-val">由于下雨，比赛<strong>没有</strong>延期。<span class="gloss">（加入否定词“没有”后，原意反转）</span></td></tr>
  </table>
</div>

<p>甲和乙都正确修正了病句且保留了“比赛因雨推迟”的含义，差异仅在于近义词选择（因为/由于、推迟/延期）；反之，增添一个否定词“没有”只涉及极少编辑操作，却彻底反转了原句真值。因此，标注质检方法面临典型的统计权衡：既要压低合理同义改写带来的无效复核负担，又要尽量避免漏检会改变原意的局部错误。</p>

<h3>1.1 研究范围与方法来源说明</h3>
<p>本文提炼并形式化了本人 2021 年工程硕士论文《中文作文标注平台的设计与实现》第 5.6.2 节（正文第 71&ndash;73 页，人工审核流程见第 5.4 节）的核心质检方法 [1]。原平台在创建任务时随机抽取部分作文供多位标注员重复标注，完成后先按原句归集结果，再将<strong>语法修改</strong>与<strong>流利度修改</strong>拆分至独立分组进行比较，避免为提升表达流畅度而调整语序的改写与仅修正病句的改写混在同一集合中。比较程序读取修改生效后的纯文本，审核员复核时可同步回看原句与各份改写。</p>

<p>由于原平台代码、中小学作文数据及部门自建词库属于当年实习机构内部资产，既不可对外公开，离职后也已无法取得，本文第 1&ndash;2 节说明 2021 年论文记载的质检方法，并标出本次验证补定的实现细节；第 3 节则全部基于固定版本的公开语料（MuCGEC）与开源词库（COW）构建独立、可复现的统计评估管线。第 3 节的所有数值均刻画该方法在公开数据上的行为特征，不用于推断原企业历史系统的业务指标。</p>

<!-- PAGE 2 -->
<h2>2. 方法论：两步分歧检测与复核筛选</h2>

<h3>2.1 词级同义词感知相似度</h3>
<p>对同一（任务、原句、标注类型）组内的任意两份修改后文本，先分词得到词序列 <em>x</em> = (<em>x</em><sub>1</sub>, &hellip;, <em>x</em><sub><em>m</em></sub>) 与 <em>y</em> = (<em>y</em><sub>1</sub>, &hellip;, <em>y</em><sub><em>n</em></sub>)。不同于传统按字符逐位计算的 Levenshtein 编辑距离，原论文在词语维度计算编辑距离 <em>D</em>(<em>m</em>, <em>n</em>)：插入与删除一个词各计代价 1；若两个词完全相同或被词库判为同义，则替换代价为 0，否则计为 1 [1]：</p>

<div class="eq-block">
  D(i, 0) = i, &nbsp; D(0, j) = j &nbsp;&nbsp;&bull;&nbsp;&nbsp; D(i, j) = min( D(i&minus;1, j) + 1, &nbsp; D(i, j&minus;1) + 1, &nbsp; D(i&minus;1, j&minus;1) + c(x<sub>i</sub>, y<sub>j</sub>) )<br/>
  c(x<sub>i</sub>, y<sub>j</sub>) = 0（x<sub>i</sub> = y<sub>j</sub> 或 (x<sub>i</sub>, y<sub>j</sub>) &isin; &Sigma;<sub>syn</sub>），否则为 1 &nbsp;&nbsp;&bull;&nbsp;&nbsp; S(x, y) = 1 &minus; D(m, n) / max(m, n)
</div>

<p>用较长序列长度 <em>L</em> = max(<em>m</em>, <em>n</em>) 归一化后，不同长短的句子可映射到同一 [0, 1] 尺度（双方均为空时取 <em>S</em> = 1，仅一方为空时取 <em>S</em> = 0）。动态规划仅需滚动保存相邻两行，时间复杂度 <em>O</em>(<em>mn</em>)，额外空间复杂度 <em>O</em>(<em>n</em>)。对第 1 节的两份合理改写分词对齐：</p>

<div class="example-box">
  <table class="example-table">
    <tr><td class="ex-key">改写甲</td><td class="ex-val">因为 &nbsp;|&nbsp; 下雨 &nbsp;|&nbsp; ， &nbsp;|&nbsp; 比赛 &nbsp;|&nbsp; 推迟 &nbsp;|&nbsp; 了 &nbsp;|&nbsp; 。</td></tr>
    <tr><td class="ex-key">改写乙</td><td class="ex-val">由于 &nbsp;|&nbsp; 下雨 &nbsp;|&nbsp; ， &nbsp;|&nbsp; 比赛 &nbsp;|&nbsp; 延期 &nbsp;|&nbsp; 了 &nbsp;|&nbsp; 。</td></tr>
  </table>
</div>

<p>仅按词形比对时有两处不同（<em>D</em> = 2，<em>L</em> = 7，<em>S</em> = 0.714）。使用第 3 节的公开 COW 词库实测时，“推迟/延期”共享同一义集而“因为/由于”未匹配，因此 <em>D</em> 由 2 降至 1，<em>S</em> 由 <strong>0.714 升至 0.857</strong>，恰好跨过 0.80 阈值（若领域词库同时收录两组同义词，则 <em>D</em> = 0，<em>S</em> = 1.000）。由此可立即看出两项数学性质：第一，在同一分词器下将部分替换代价从 1 降至 0 必然使 <em>S</em> 单调不降，因此“分数变高”本身并不是效果证明，必须检验其是否减少合理改写误报且未掩盖关键错误；第二，由于多义词的重叠同义词集不具备传递性，1 &minus; <em>S</em> 不满足度量公理中的三角不等式，应视为启发式差异度而非严格语义距离。</p>

<h3>2.2 标注记录级分歧标记与任务级复核汇总</h3>
<p>在同一原句与标注类型（通道）下，设共有 <em>k</em> 位标注员。每份改写与其他 <em>k</em> &minus; 1 份两两比较，当 <em>S</em> &lt; &tau; 时记一次差异；若差异数达到其他成员数的 30%（即至少 &lceil;0.30 &times; (<em>k</em> &minus; 1)&rceil; 次），则标记该条标注记录并记入对应标注员名下。整个任务完成后，统计每位标注员<strong>被标记的标注记录数 <em>C</em><sub><em>w</em></sub>（同一原句按标注类型分别计数</strong>；例如同一人在 2 条原句的语法与流利度两类标注上均被标记，则累计 <em>C</em><sub><em>w</em></sub> = 4）。当 <em>C</em><sub><em>w</em></sub> &gt; 3 且位列任务内前 10%（&lceil;0.10 &times; <em>W</em>&rceil;）时，系统将风险提示连同问题标注记录发送给组长与审核员复核 [1]。</p>

<table class="data-table">
  <thead>
    <tr><th style="width:24%">规则要素</th><th style="width:34%">2021 硕士论文原文描述（§5.6.2）</th><th style="width:42%">可复现评估中的显式形式化约定</th></tr>
  </thead>
  <tbody>
    <tr><td>相似度阈值 &tau;</td><td>定性表述为“差异过大”，未给出具体数值</td><td>同时报告固定阈值 &tau; = 0.80、仅校准集 5% 预算阈值，以及阈值无关权衡曲线</td></tr>
    <tr><td>归一化分母 <em>L</em></td><td>MAX（两条标注结果的长度）</td><td>词级方法取词数，字符对照取字符数；明确定义空字符串边界</td></tr>
    <tr><td>30% 差异分母</td><td>和 30% 的标注结果差异过大</td><td>排除自身比较，取 &lceil;0.30 &times; (<em>k</em> &minus; 1)&rceil;；单人组（<em>k</em> &lt; 2）记为无法比较</td></tr>
    <tr><td>前 10% 并列与工作量</td><td>异常数 <em>C</em><sub><em>w</em></sub> &gt; 3 且居任务内前 10%</td><td>基线复现按人员 ID 稳定打破并列；同时输出已比较的标注记录数 <em>N</em><sub><em>w</em></sub>、比例与 Wilson 95% 下界</td></tr>
    <tr><td>通道与重复记录隔离</td><td>语法错误与流利度错误分开比较</td><td>按（任务、原句、通道）独立分组；拒绝同键重复记录</td></tr>
  </tbody>
</table>

<h3>2.3 三个可检验的方法论问题</h3>
<p>在运行实验前，上述两层设计自然引出三个数据科学核心问题——即如何辨别指标变化究竟来自方法本身、尺度变化还是汇总偏差：</p>
<ol>
  <li><strong>收益归因：</strong>在严格固定分词器时，同义词匹配究竟能减少多少合理改写误报？字符级与词级之间的差异，有多少只是分母尺度变化所致？</li>
  <li><strong>敏感度与负担权衡：</strong>在相同审核负担预算或阈值无关比较下，哪些语义变化（内容缺失、否定反转）容易漏检？增加针对性补充规则会付出多大误报代价？</li>
  <li><strong>多人汇总稳定性：</strong>小组人数 <em>k</em>、前 10% 人数上限以及标注员工作量不均，会如何改变最终进入复核队列的人选？</li>
</ol>

<!-- PAGE 3 -->
<h2>3. 公开数据上的可复现统计评估</h2>

<h3>3.1 语料清洗、受控消融与统计协议</h3>
<p>验证实验采用公开中文语法纠错多参考语料 <strong>MuCGEC</strong> 的固定版本开发集 [2]（来源为中文第二语言学习者，同一原句配有经人工审核的多份参考改写）。原始 {data['raw_rows']:,} 条记录中，排除 {excl['unannotatable']} 条明确标注为“无法标注”和 {excl['placeholder']} 条含占位符 <code>[缺失成分]</code> 的记录；“没有错误”映射回原句，经 Unicode NFKC 规范化并去除空白后对相同参考去重，保留 {data['usable_rows']:,} 条有效原句。</p>

<p>为避免阈值选择过程中发生跨集合泄漏，数据严格按 <code>source_group</code>（原句标识）做 70%/30% 分组切分（固定种子 <code>{cfg['seed']}</code>），同一原句的全部参考改写必定落入同一集合：</p>

<table class="data-table">
  <thead>
    <tr><th style="width:18%">数据子集</th><th class="num" style="width:16%">原句数</th><th class="num" style="width:26%">可比较参考答案对</th><th style="width:40%">实验用途</th></tr>
  </thead>
  <tbody>
    <tr><td>校准集</td><td class="num">{data['calibration_rows']:,}</td><td class="num">{data['calibration_pairs']:,}</td><td>仅用于搜索并确定预算匹配的相似度阈值（0.00&ndash;1.00，步长 0.01）</td></tr>
    <tr><td>留出集</td><td class="num">{data['heldout_rows']:,}</td><td class="num">{data['heldout_pairs']:,}（来自 {data['heldout_pair_source_groups']} 条原句）</td><td>评估参考改写触发率、阈值无关 AUC、受控扰动与否定词补充规则</td></tr>
  </tbody>
</table>

<p>实验采用四组受控消融方案以剥离分词粒度与同义词替换代价的影响：</p>

<table class="data-table">
  <thead>
    <tr><th style="width:24%">比较方案</th><th style="width:28%">切分粒度与分词器</th><th style="width:48%">零代价替换规则与对照作用</th></tr>
  </thead>
  <tbody>
    <tr><td>字符级</td><td>逐 Unicode 字符</td><td>仅完全相同字符免计代价；检验表征粒度与长度分母尺度的影响</td></tr>
    <tr><td>词级</td><td><code>jieba 0.42.1</code>（关闭 HMM）</td><td>仅完全相同词免计代价；与词库方案共享完全相同的增补词典</td></tr>
    <tr><td>词级＋教学小词表</td><td>同一词级分词器</td><td>相同或同属 {small['lexicon_groups']} 组教学近义词（{small['lexicon_unique_terms']} 词）；检验小覆盖词表的局限</td></tr>
    <tr><td>词级＋公开词库 (COW)</td><td>同一词级分词器</td><td>相同或在 Chinese Open WordNet [3] 共享至少一个义集（{cow['lexicon_groups']:,} 个义集、{cow['lexicon_unique_terms']:,} 词）；仅义集内直接匹配，不跨义集传递，不做词义消歧</td></tr>
  </tbody>
</table>

<p>三个词级方案共享同一分词器与增补词条，因此它们之间的差异可以严格归因于同义词替换代价；而从字符切换为词同时改变了编辑单元与分母 <em>L</em>，因此必须在 §3.3 中引入阈值无关权衡曲线才能公平比较。需要说明的是，公开 COW 是在初试发现 30 组小词表覆盖极低后补充引入的；尽管所有阈值均未接触留出集，整体研究仍应界定为<strong>探索性统计评估</strong>而非预注册盲测。</p>

<p><strong>不确定性量化与解释边界：</strong>同一原句产生的多对参考并不独立，因此本文所有 95% 置信区间（触发率、配对差值及权衡 AUC）均采用<strong>按原句成组的 cluster bootstrap</strong>（{cfg['bootstrap_replicates']:,} 次重采样，种子 <code>{cfg['seed']}</code>），在配对比较两种方法时每次抽取同一批原句簇。当 <em>S</em> &lt; &tau; 时记一次分歧提示。由于 MuCGEC 参考均经人工审核，<em>参考答案对触发率</em>衡量的是合理改写引发多余复核负担的风险，并非真实标注员错误率。</p>

<div class="two-col">
  <div class="card">
    <div class="card-title">为何采用成组 Bootstrap</div>
    <p>留出集中的 {data['heldout_pairs']} 对参考仅来自 {data['heldout_pair_source_groups']} 条多参考原句（留出集单句最多 {max_refs['heldout']} 份参考，校准集最多 {max_refs['calibration']} 份）。若将句对视作独立样本会人为收窄置信区间；按原句整簇重采样可如实保留句内相关性。</p>
  </div>
  <div class="card">
    <div class="card-title">校准集与留出集的有限样本漂移</div>
    <p>在校准集上控制触发率 &le; 5% 并不能保证留出集严格 &le; 5%，因为跨原句簇存在有限样本方差——这在将离线阈值迁移至真实审核队列时必须留出冗余余量。</p>
  </div>
</div>

<!-- PAGE 4 -->
<h3>3.2 合理改写上的触发率与阈值校准</h3>
<p>表 1 汇总了四种方案在固定阈值 &tau; = {tau:.2f}、校准集 5% 预算阈值下的留出集参考触发率，以及后文 §3.3 讨论的 20% 删段阈值无关权衡 AUC。</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width:24%">方法</th>
      <th class="num" style="width:13%">触发数<br/>(&tau; = {tau:.2f})</th>
      <th class="num" style="width:17%">触发率<br/>[95% CI, %]</th>
      <th class="num" style="width:10%">校准 &tau;<br/>(&le;5%)</th>
      <th class="num" style="width:18%">校准后触发率<br/>[95% CI, %]</th>
      <th class="num" style="width:18%">权衡 AUC<br/>[95% CI]</th>
    </tr>
  </thead>
  <tbody>
    {"".join(t32_rows)}
  </tbody>
</table>

<p>在相同分词与固定阈值 &tau; = {tau:.2f} 下，加入 COW 使留出集参考提示数从 {word_alarm['flagged']}/{word_alarm['n']}（{pct(word_alarm['rate'])}）降至 {cow_alarm['flagged']}/{cow_alarm['n']}（{pct(cow_alarm['rate'])}）。词库共改变了 {cow['heldout_affected_pairs']} 对参考的分数，其中 {cow['heldout_pairs_rescued_at_fixed_threshold']} 对跨过阈值，触发率配对差值为 <strong>{100 * cow_diff['difference']:.2f} 个百分点</strong>（95% CI {ci_pct(cow_diff['ci95'])}）。相比之下，30 组教学小词表仅改变 {small['heldout_affected_pairs']} 对的分数，跨过阈值的为 {small['heldout_pairs_rescued_at_fixed_threshold']} 对，说明词库覆盖度是同义词策略能否起效的前提。</p>

<p>结合图 1 还可观察到两点关键现象：第一，在同一固定阈值 0.80 下，字符级基线仅触发 {pct(char_alarm['rate'])}，明显低于词级方案（{pct(word_alarm['rate'])} 与 {pct(cow_alarm['rate'])}），直接印证了“更换分词粒度会改变分数尺度”；第二，按校准集 &le; {budget:.0%} 预算分别校准后，纯词级与词级＋COW 均选出 &tau; = {metrics['word_cow']['calibrated']['threshold']:.2f}，在留出集上提示数完全相同（均为 {cal_word['flagged']}/602，{pct(cal_cow['rate'])}），既高于 5% 设定目标，也表明词库收益高度依赖于所处的工作阈值区间。</p>

<div class="figure-wrap">
  {fig1_svg}
  <div class="figure-caption"><strong>图 1.</strong> 留出集参考答案对触发率随相似度阈值 &tau; &isin; [0.45, 1.00] 的变化（{data['heldout_pairs']} 对，来自 {data['heldout_pair_source_groups']} 条原句）。竖虚线为固定阈值 &tau; = {tau:.2f}，横虚线为 {budget:.0%} 校准目标。教学小词表与纯词级曲线几乎重合，图中展示其余三条。</div>
</div>

<h3>实例剖视：跨过阈值 &tau; = {tau:.2f} 的参考改写对（MuCGEC 条目 {case445['id']}）</h3>
<div class="example-box">
  <table class="example-table">
    <tr><td class="ex-key">原句</td><td class="ex-val">{esc(case445['source'])}</td></tr>
    <tr><td class="ex-key">参考 {case445['ref_a'] + 1}</td><td class="ex-val">{esc(case445['a'])}</td></tr>
    <tr><td class="ex-key">参考 {case445['ref_b'] + 1}</td><td class="ex-val">{esc(case445['b'])}</td></tr>
  </table>
</div>
<p class="note"><strong>解读：</strong>两份参考纯词级得分为 {case445['word']:.3f}（小于 {tau:.2f}，触发提示）；加入 COW 后，“和谐”与“和睦”共享同一义集，得分升至 {case445['word_cow']:.3f}（跨过 {tau:.2f}，免于提示）。但将原句中的“合作环境”改为“工作环境”是否完全贴合原意，仍需审核员对照原句判断。</p>

<!-- PAGE 5 -->
<h3>3.3 阈值无关权衡曲线、受控扰动测试与子串规则审计</h3>
<p>单看参考答案对上少报了多少无法判断质检效果，因为盲目压低阈值同样会漏掉真实错误。对留出集每条原句的第一份参考构造三类受控扰动：（1）删除 &lceil;0.20 &times; <em>L</em><sub>char</sub>&rceil; 个连续字符（其中 <em>L</em><sub>char</sub> 为该参考句字符数，<em>n</em> = {cow_pert['delete_span_20pct']['n']}），检验内容缺失敏感度；（2）按固定 10 词表顺序（<code>可以, 应该, …, 是, 会, 能</code>）选出第一个在句中出现的词项，并在该词首次出现的位置前机械插入一个“不”字（<em>n</em> = {cow_pert['insert_negation']['n']}），作为单字插入压力测试；（3）整句替换为另一原句的参考（<em>n</em> = {cow_pert['unrelated_reference']['n']}）作为高差异对照。三种方法在固定与校准阈值下对异句替换的检出率均为 100.00%。</p>

<div class="figure-wrap">
  {fig2_svg}
  <div class="figure-caption"><strong>图 2.</strong> (A) 阈值无关的敏感度&ndash;负担权衡曲线（横轴：留出集参考答案对触发率；纵轴：20% 连续删段检出率）；图例给出留出集上的精确 AUC，其按 340 条原句成组 bootstrap 估计的 95% 置信区间见表 1。(B) 固定阈值 &tau; = {tau:.2f} 与 5% 校准预算下四种规则对 20% 删段及机械插“不”探针的检出率；在 5% 校准预算下，混合子串方案（橙色）已按同一校准集重新选定阈值（&tau; = {neg['recalibrated_5pct_threshold']:.2f}，校准集触发 5.00%），整体检出 {neg_recal['hybrid_delete_span_total']}/340（{pct(neg_recal['hybrid_delete_span_rate'])}）对删段（{neg_recal['hybrid_delete_span_cue_exclusive']} 对仅命中子串规则、{neg_recal['hybrid_delete_span_both']} 对同时命中、{neg_recal['hybrid_delete_span_sim_exclusive']} 对仅命中相似度）。</div>
</div>

<p><strong>阈值无关权衡曲线揭示的两层深层机制：</strong>由于字符级与词级分数尺度不同，在全阈值上绘制敏感度&ndash;负担权衡曲线（图 2A）才能消除尺度混杂，并揭示出两个极具启发性的结果：</p>
<ul>
  <li><strong>控制分词后，COW 具备稳定的阈值无关增益：</strong>词级＋COW 的整体权衡 AUC（{aucs['word_cow']['auc']:.4f}）高于纯词级（{aucs['word']['auc']:.4f}），340 原句簇配对差值为 <strong>{auc_diffs['word_cow_minus_word']['difference']:+.4f}</strong>（95% CI {ci_num(auc_diffs['word_cow_minus_word']['ci95'], 4, True)}）。在表 2 的 25% 匹配校准预算下，COW 的删段检出率为 {pct(budgets[0.25]['word_cow']['delete_span_detection'])}，明显高于纯词级的 {pct(budgets[0.25]['word']['delete_span_detection'])}。</li>
  <li><strong>字符级整体 AUC 占优的本质是“探针构造与度量分母对齐”：</strong>字符级的整体 AUC 达到 {aucs['character']['auc']:.4f}（词级＋COW 减字符级 = {auc_diffs['word_cow_minus_character']['difference']:+.4f}，95% CI {ci_num(auc_diffs['word_cow_minus_character']['ci95'], 4, True)}）。但细看表 2 与图 2A 会发现：在低审核预算（&le;10%&ndash;15%）区间，<strong>词级方案的删段检出率反而高于字符级</strong>（纯词级 {pct(budgets[0.10]['word']['delete_span_detection'])}&ndash;{pct(budgets[0.15]['word']['delete_span_detection'])}、词级＋COW {pct(budgets[0.10]['word_cow']['delete_span_detection'])}&ndash;{pct(budgets[0.15]['word_cow']['delete_span_detection'])} vs. 字符级 {pct(budgets[0.10]['character']['delete_span_detection'])}&ndash;{pct(budgets[0.15]['character']['delete_span_detection'])}），因为连续删去字符常会截断相邻多字词。字符级曲线之所以在 &tau; = 0.78 到 0.81 之间近乎垂直跃升（从 {pct(budgets[0.20]['character']['delete_span_detection'])} 跳至 100.00%），正是因为删段探针本身按“&lceil;0.20 &times; <em>L</em><sub>char</sub>&rceil; 个字符”定义，使字符相似度集中落在 0.80 附近。这直观说明：即便使用阈值无关指标，表面上的模型优势也可能来自测试探针与分母尺度的耦合，而非纯粹的语言表征优势。</li>
</ul>

<table class="data-table">
  <thead>
    <tr>
      <th class="center" style="width:13%">校准预算</th>
      <th class="num" style="width:16%">字符 &tau; / 触发</th>
      <th class="num" style="width:13%">字符删段</th>
      <th class="num" style="width:16%">词级 &tau; / 触发</th>
      <th class="num" style="width:13%">词级删段</th>
      <th class="num" style="width:16%">COW &tau; / 触发</th>
      <th class="num" style="width:13%">COW 删段</th>
    </tr>
  </thead>
  <tbody>
    {"".join(bm_rows)}
  </tbody>
</table>
<p class="note"><strong>表 2.</strong> 不同校准预算下的匹配工作点对比（阈值 &tau; 仅在校准集上以 0.01 步长选出；触发 = 留出集参考答案对触发率；删段 = 留出集 20% 连续删段检出率）。</p>

<!-- PAGE 6 -->
<h3>诊断用例、探针复核与子串规则同预算重校准</h3>
<p>当阈值按 5% 预算降至 0.60 后，词级＋COW 对 20% 连续删段的检出率骤降至 {cal_pert['delete_span_20pct']['flagged']}/340（{pct(cal_pert['delete_span_20pct']['rate'])}），字符级降至 0%。即便在 &tau; = {tau:.2f} 下，词级方法对 {probe_audit['n_probes']} 条机械插入“不”字的样本也仅触发 {cow_pert['insert_negation']['flagged']} 条（{pct(cow_pert['insert_negation']['rate'])}），字符级为 0/253。逐条核查这 {probe_audit['n_probes']} 条探针发现一项关键测量局限：因脚本采用子串查找（<code>text.find</code>），仅插进“但是、可是、社会、机会”四个非动词内部的就有 {probe_audit['inserted_inside_four_words_count']} 条；更关键的是，&tau; = {tau:.2f} 下唯一被检出的 2 条（第 {probe_audit['flagged_at_0.80_word_cow'][0]['id']}、{probe_audit['flagged_at_0.80_word_cow'][1]['id']} 条）恰好都是把“但是”改成了“但不是”。因此，2/253（0.79%）刻画的是对单字机械插入的不敏感，不能直接等同于真实语义反转的检出率（后者需经人工核验的反转样本）。20 组构造的教学诊断句中的两例可直接展示这两种相反的失效情形——加一个“不”字仍然得高分，同义改写却可能得低分：</p>

<div class="example-box">
  <table class="example-table">
    <tr>
      <td class="ex-key">D09 (否定)<br/>S = {float(diag['D09']['word_cow']):.3f}</td>
      <td class="ex-val">“{esc(diag['D09']['a'])}” &nbsp;vs.&nbsp; “{esc(diag['D09']['b'])}”
        <span class="gloss">仅增加一个“不”字彻底反转结论，编辑代价仅为 1，整句仍得高分。</span></td>
    </tr>
    <tr>
      <td class="ex-key">D18 (句式)<br/>S = {float(diag['D18']['word_cow']):.3f}</td>
      <td class="ex-val">“{esc(diag['D18']['a'])}” &nbsp;vs.&nbsp; “{esc(diag['D18']['b'])}”
        <span class="gloss">缺席原因完全相同，但语序与句法重构导致编辑距离很大、相似度很低。</span></td>
    </tr>
  </table>
</div>

<p><strong>建设性检验：子串规则的引入代价与同预算重校准。</strong>一个直接的零训练尝试是在 <em>S</em> &lt; &tau; 之外叠加辅助规则：当两份改写中五个常见否定相关子串（<code>{esc(neg['cue_pattern'])}</code>）的非重叠出现次数不等时即触发复核。由于构造探针正是插入“不”，该规则在 253 对样本上按构造全部触发；真正有诊断价值的实证检验，是观察混合规则在真实多参考改写与 20% 删段上的表现，特别是严格按同一 5% 校准预算重校准后的结果：</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width:31%">筛选规则</th>
      <th class="num" style="width:11%">校准集<br/>(1,320)</th>
      <th class="num" style="width:18%">留出集触发<br/>[95% CI, %]</th>
      <th class="num" style="width:14%">配对 &Delta;<br/>[95% CI, pp]</th>
      <th class="num" style="width:13%">删段 20%<br/>(共 340 对)</th>
      <th class="num" style="width:13%">插“不”探针<br/>(共 253 对)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>词级＋COW (&tau; = {tau:.2f})</td>
      <td class="num">{pct(neg_080['base_calibration_alarm'])}</td>
      <td class="num">{neg_080['base_reference_flagged']}/602 ({pct(neg_080['base_reference_alarm'])})<span class="ci">{ci_pct(cow_alarm['ci95'])}</span></td>
      <td class="num">&mdash;</td>
      <td class="num">{cow_pert['delete_span_20pct']['flagged']} ({pct(cow_pert['delete_span_20pct']['rate'])})</td>
      <td class="num">{neg_080['base_negation_detected']} ({pct(neg_080['base_negation_rate'])})</td>
    </tr>
    <tr class="highlight">
      <td>词级＋COW (&tau; = {tau:.2f})＋子串规则</td>
      <td class="num">{pct(neg_080['hybrid_calibration_alarm'])}</td>
      <td class="num">{neg_080['hybrid_reference_flagged']}/602 ({pct(neg_080['hybrid_reference_alarm'])})<span class="ci">{ci_pct(neg_080['hybrid_reference_ci95'])}</span></td>
      <td class="num">+{100 * neg_080['delta_reference_alarm']:.2f} pp<span class="ci">{ci_pct(neg_080['delta_reference_ci95'])}</span></td>
      <td class="num">{neg_080['hybrid_delete_span_total']} ({pct(neg_080['hybrid_delete_span_rate'])})</td>
      <td class="num">{neg_080['hybrid_negation_detected']} (100%*)</td>
    </tr>
    <tr>
      <td>词级＋COW (5% 校准 &tau; = 0.60)</td>
      <td class="num">{pct(neg_bolton['base_calibration_alarm'])}</td>
      <td class="num">{neg_bolton['base_reference_flagged']}/602 ({pct(neg_bolton['base_reference_alarm'])})<span class="ci">{ci_pct(cal_cow['ci95'])}</span></td>
      <td class="num">&mdash;</td>
      <td class="num">{cal_pert['delete_span_20pct']['flagged']} ({pct(cal_pert['delete_span_20pct']['rate'])})</td>
      <td class="num">{neg_bolton['base_negation_detected']} (0.00%)</td>
    </tr>
    <tr class="warn-row">
      <td>沿用 &tau; = 0.60＋子串规则 (超 5%)</td>
      <td class="num">{pct(neg['uncalibrated_bolt_on_at_0.60_calibration']['rate'])}</td>
      <td class="num">{neg_bolton['hybrid_reference_flagged']}/602 ({pct(neg_bolton['hybrid_reference_alarm'])})<span class="ci">{ci_pct(neg_bolton['hybrid_reference_ci95'])}</span></td>
      <td class="num">+{100 * neg_bolton['delta_reference_alarm']:.2f} pp<span class="ci">{ci_pct(neg_bolton['delta_reference_ci95'])}</span></td>
      <td class="num">{neg_bolton['hybrid_delete_span_total']} ({pct(neg_bolton['hybrid_delete_span_rate'])})</td>
      <td class="num">{neg_bolton['hybrid_negation_detected']} (100%*)</td>
    </tr>
    <tr class="highlight">
      <td>同预算重校准 (&le;5%，&tau; = {neg['recalibrated_5pct_threshold']:.2f})</td>
      <td class="num">{pct(neg['recalibrated_5pct_calibration']['rate'])}</td>
      <td class="num">{neg_recal['hybrid_reference_flagged']}/602 ({pct(neg_recal['hybrid_reference_alarm'])})<span class="ci">{ci_pct(neg_recal['hybrid_reference_ci95'])}</span></td>
      <td class="num">{100 * neg_recal['delta_reference_alarm']:+.2f} pp<span class="ci">{ci_pct(neg_recal['delta_reference_ci95'])}</span></td>
      <td class="num">{neg_recal['hybrid_delete_span_total']} ({pct(neg_recal['hybrid_delete_span_rate'])}&dagger;)</td>
      <td class="num">{neg_recal['hybrid_negation_detected']} (100%*)</td>
    </tr>
  </tbody>
</table>
<p class="note">*100% 属于规则对机械插“不”探针的构造性覆盖，不代表经核验语义反转的召回率。直接沿用 &tau; = 0.60 附加子串规则时，校准集触发率升至 {neg['uncalibrated_bolt_on_at_0.60_calibration']['flagged']}/1,320（{pct(neg['uncalibrated_bolt_on_at_0.60_calibration']['rate'])}），超出 5% 预算；严格按 &le;5% 重校准后阈值被迫降至 &tau; = {neg['recalibrated_5pct_threshold']:.2f}（校准集 {neg['recalibrated_5pct_calibration']['flagged']}/1,320，留出集 {neg_recal['hybrid_reference_flagged']}/602）。&dagger;重校准混合规则在删段上共检出 {neg_recal['hybrid_delete_span_total']}/340（{pct(neg_recal['hybrid_delete_span_rate'])}），逐对拆分中 {neg_recal['hybrid_delete_span_cue_exclusive']} 对仅命中子串规则、{neg_recal['hybrid_delete_span_both']} 对同时命中子串与相似度规则、{neg_recal['hybrid_delete_span_sim_exclusive']} 对仅命中相似度规则（&tau; = 0.80 下为 {neg_080['hybrid_delete_span_sim_exclusive']} 对仅相似度＋{neg_080['hybrid_delete_span_both']} 对同时命中＋{neg_080['hybrid_delete_span_cue_exclusive']} 对仅子串 = {neg_080['hybrid_delete_span_total']}/340）。</p>

<p>逐条回查在 &tau; = {tau:.2f} 下被子串规则额外报警的 {neg_080['added_reference_flagged']} 对高分合理参考，可以解释为何仅子串规则本身就占掉了校准集 {neg['standalone_calibration_mismatch']['flagged']}/1,320（{pct(neg['standalone_calibration_mismatch']['rate'])}）的预算。误报主要来自两类机制：（1）<strong>非否定词的语素/子串误撞</strong>（占 15 对中的 7 对）——最典型的如 MuCGEC 条目 699（<em>S</em><sub>词+COW</sub> = 0.909），仅把“我<strong>特别</strong>喜欢的音乐”改为“我<strong>很</strong>喜欢的音乐”，却因“特别”中含有字符“别”而被规则额外报警（同理，条目 344 中的“未来”误撞“未”，条目 229 中的“别人”误撞“别”）；（2）<strong>词汇化否定改写</strong>（占 6 对），例如条目 247（<em>S</em> = 0.947）将“对个人健康<strong>不好</strong>”改写为“对个人健康<strong>有害</strong>”。这一错误分析比构造探针上的 100% 检出率更有价值：简单的子串规则不能直接外挂在既有阈值上，必须结合词边界/句法作用域识别，并按目标审核预算联合重校准。</p>

<!-- PAGE 7 -->
<h3>3.4 多人汇总规则：小组规模、人数上限与工作量混杂偏差</h3>
<p>公开 MuCGEC 参考不包含稳定的真实标注员编号，因此通过核心聚合程序（<code>assess_annotations</code>）构造受控模拟，检验原论文多人汇总规则的三类数学行为。</p>

<p><strong>1. 小组规模级联效应（<em>k</em> &le; 4）。</strong>设同组内仅 1 位成员提交完全不同的句子，其余 <em>k</em> &minus; 1 人提交完全相同的句子。由于分歧标记门槛为 &lceil;0.30 &times; (<em>k</em> &minus; 1)&rceil;，在 3 人组与 4 人组中，哪怕意见一致的多数成员，各自与那 1 位异见者的差异比例也达到 1/2（50%）与 1/3（33.3%），均不低于 30%，从而全部被连带标记：</p>

<table class="data-table">
  <thead>
    <tr><th class="center" style="width:20%">小组人数 (<em>k</em>)</th><th class="center" style="width:26%">最少分歧数 &lceil;0.30(<em>k</em>&minus;1)&rceil;</th><th class="center" style="width:30%">一致改写中被标记的份数</th><th class="center" style="width:24%">唯一不同的改写</th></tr>
  </thead>
  <tbody>
    {"".join(gs_rows)}
  </tbody>
</table>

<p>直到 5 人组时，单个异见者占其他成员的比例才降至 1/4（25% &lt; 30%），规则才只标记异常个体。同一检测规则的复核范围会随每篇作文分配的人数发生质变。</p>

<p><strong>2. 前 10% 上限是审核容量约束，而非质量估计。</strong>另一项模拟设 {top['simulated_workers']} 位成员各标注 {n_sim_sent} 句，其中 <code>w08</code> 与 <code>w09</code> 持续给出不同于多数人的答案（被标记数均为 20 &gt; 3）。但前 &lceil;0.10 &times; 10&rceil; = 1 名的硬上限只能容纳 1 人，按编号打破并列后仅选中 <code>{', '.join(top['selected'])}</code>，同等证据的 <code>w09</code> 被静默截断。</p>

<p><strong>3. 统一 <em>C</em><sub><em>w</em></sub> &gt; 3 门槛下的工作量与样本量敏感性。</strong>真实平台中标注员承担的句数往往悬殊。为把工作量和样本量对任务级名单的影响与 <em>k</em> &le; 4 级联效应隔离开，本文在 <code>assess_annotations</code> 中构造了 {uw['n_sentences']} 句模拟任务（每句 {uw['min_workers_per_sentence']}&ndash;{uw['max_workers_per_sentence']} 人参与，每句至多 1 位异见者），10 位成员的工作量从 8 句到 100 句不等。表 3 对三种排序统计量统一施加原论文的 <strong><em>C</em><sub><em>w</em></sub> &gt; 3 入选门槛</strong>进行对照：</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width:15%">标注员</th>
      <th style="width:22%">预设模拟画像</th>
      <th class="num" style="width:10%">标记 / 总句</th>
      <th class="num" style="width:9%">原始比例</th>
      <th class="num" style="width:11%">Wilson 下界</th>
      <th class="center" style="width:11%">原次数排名</th>
      <th class="center" style="width:11%">朴素比例排名</th>
      <th class="center" style="width:11%">Wilson 排名</th>
    </tr>
  </thead>
  <tbody>
    {"".join(uw_rows)}
  </tbody>
</table>
<p class="note"><strong>表 3.</strong> 预设 {uw['n_sentences']} 句单一标注类型（<code>grammar</code>）工作量不均模拟任务下的排序敏感性对照（三种规则统一要求 <em>C</em><sub><em>w</em></sub> &gt; 3 且前 10% 名额为 1 人，<code>w10</code> 在三种规则下均因 <em>C</em> &le; 3 排除）。Wilson 下界指 95% Wilson 置信下界 [5]（<em>z</em> = 1.96）。由于各成员分歧次数由模拟预先指定，本表检验的是工作量、样本量与入选门槛如何改变复核名单，并不构成对真实标注员检出准确率的实证证明。</p>

<p>即使统一采用 <em>C</em><sub><em>w</em></sub> &gt; 3 门槛，三种排序准则仍为唯一的复核名额选出了三位不同成员：按原始次数 <em>C</em><sub><em>w</em></sub> 排序选中高工作量的 <code>w01</code>（10/100 = 10.0%）；按朴素比例 <em>C</em><sub><em>w</em></sub> / <em>N</em><sub><em>w</em></sub> 排序选中刚过门槛但样本量最小的 <code>w09</code>（4/8 = 50.0%）；而 <strong>95% Wilson 置信下界</strong> [5] 对小样本比例做保守收缩且不惩罚高工作量，将 <code>w08</code>（9/20 = 45.0%，下界 25.82%）排在 <code>w09</code>（21.52%）与 <code>w01</code>（5.52%）之前。具体选用何种排序取决于业务目标，但任何名单都应结合工作量 <em>N</em><sub><em>w</em></sub> 与真实审核记录共同解读。</p>

<!-- PAGE 8 -->
<h2>4. 讨论、部署建议与可复现说明</h2>

<h3>4.1 研究总结与工程改进建议</h3>
<p>通过受控消融、阈值无关权衡曲线及多人汇总模拟重新审视 2021 年方法，可以得到一条在数据密集型系统中反复出现的经验教训：<strong>直观合理的局部改进可能只在单一指标上看似有效，却未触及关键语义盲区，甚至在下游汇总环节被尺度或工作量偏差抵消。</strong>具体而言，同义词匹配在固定分词下确实减少了合理改写的误触发，但其实际作用取决于工作阈值，词级编辑距离可能漏过改变原意的短编辑（尤其是只改动一个否定词时），且容易被小规模分组或按次数排序掩盖。基于上述证据，部署此类质检系统建议优先采取三项升级：</p>
<ol>
  <li><strong>结构相似度与定向语义守卫并行，并向审核员提供上下文证据。</strong>将词级相似度与否定词、数字及主体关系变动规则组合，复核界面同步呈现原句、各份改写和分歧比较次数，使自动提示承担可审计的初筛角色而非最终错判。</li>
  <li><strong>基于匹配审核预算或权衡曲线联合校准阈值。</strong>由于字符级与词级分母改变了分数尺度，应在目标领域审核数据上按同等复核负担或类 ROC 权衡曲线比较方案，避免沿用未经校准的经验阈值（如 &tau; = 0.80）。</li>
  <li><strong>将审核容量与经过工作量校正的风险估计解耦。</strong>采用 30% 分歧规则时确保每句至少 5 人参与（或针对小 <em>k</em> 显式调整分歧比例），用 Wilson 置信下界或分层 Beta-Binomial 收缩替代原始次数排序，并保留完整人工审核记录而非被前 10% 名额截断。</li>
</ol>

<h3>4.2 研究局限与下一步验证方案</h3>
<p>解读本文结论需牢记四项边界：第一，MuCGEC 属于中文二语学习者语料，与原场景中的 K12 母语作文存在领域差异，绝对触发率不能直接外推；第二，公开参考对不含真实人工错误标签，受控扰动亦非专家金标准，因此无法直接估计真实审核精确率与召回率；第三，COW 同义词匹配未做上下文词义消歧，可能容许在特定语境中不恰当的替换；第四，当前实验仅检验质检筛选机制本身，尚未评估其对下游作文纠错或自动评分模型性能的实际影响。</p>

<p>下一步最具价值的验证，是构建一个小规模、可合规共享的目标作文领域基准，同时包含原句、多位标注员改写（带稳定人员编号与工作量记录）及独立专家裁决，并<strong>对未被提示的句子按比例随机抽审</strong>，以便在无选择偏差的条件下同时估计固定审核预算下的真实精确率与漏检率。</p>

<h3>4.3 计算约定与实验复现说明</h3>
<p>全部程序可在纯 CPU 环境离线确定性运行，无需训练模型。文本统一按 Unicode NFKC 规范化、去除空白并保留标点；词级方案共享 <code>jieba 0.42.1</code>（关闭 HMM）及相同教学增补词条 [4]。公开 COW 解析保留 {cow['lexicon_groups']:,} 个多词义集、涉及 {cow['lexicon_unique_terms']:,} 个唯一词项，仅做义集内对称直接匹配。分组切分与成组抽样统一固定种子 <code>{cfg['seed']}</code>；12 项单元测试覆盖动态规划性质、空文本边界、非传递性、三四人小组级联、通道隔离及无跨集合泄漏切分。完整源代码、固定版本公开数据下载脚本与上游许可证、逐对 CSV 评分结果、扩展分析文件（<code>results/extended_analysis.json</code>）及输入输出 SHA-256 校验清单（<code>results/run_manifest.json</code>）见公开仓库：</p>
<div class="eq-block"><a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a></div>

<h3>参考文献</h3>
<div class="refs">
  <p>[1] 蔺熙如（2021）. 中文作文标注平台的设计与实现. 北京交通大学工程硕士学位论文. 第 5.6.2 节（正文第 71&ndash;73 页）；人工审核流程参见第 5.4 节.</p>
  <p>[2] Zhang, Y. et al. (2022). MuCGEC: A Multi-Reference Multi-Source Evaluation Dataset for Chinese Grammatical Error Correction. <em>Proceedings of NAACL 2022</em>, 3118&ndash;3130. <a href="https://aclanthology.org/2022.naacl-main.227/">论文</a> · <a href="https://github.com/HillZhang1999/MuCGEC/tree/39221934ee4ccf07801879136a75dd7e11319977">固定版本语料</a>.</p>
  <p>[3] Wang, S. &amp; Bond, F. (2013). Building the Chinese Open Wordnet (COW): Starting from Core Synsets. <em>IJCNLP 2013</em>. <a href="https://bond-lab.github.io/cow/">项目说明</a> · <a href="https://github.com/omwn/omw-data/tree/406bf83b3c507a3d1f26e88252d5d66893fd36bf/wns/cow">固定版本词库</a>.</p>
  <p>[4] fxsjy. <code>jieba</code> 中文分词工具，版本 0.42.1. <a href="https://github.com/fxsjy/jieba">项目仓库</a>.</p>
  <p>[5] Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. <em>Journal of the American Statistical Association</em>, 22(158), 209&ndash;212.</p>
</div>

</body>
</html>
"""


def render_pdf(html_text: str, out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="report_pdf_") as tmp:
        tmp_dir = Path(tmp)
        html_path = tmp_dir / "report.html"
        profile_dir = tmp_dir / "chrome_profile"
        html_path.write_text(html_text, encoding="utf-8")
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={profile_dir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            html_path.as_uri(),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not out_pdf.exists():
            raise RuntimeError(f"Chrome PDF generation failed ({proc.returncode}):\n{proc.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build research report PDF and vector SVG figures.")
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="en",
                        help="Report edition to generate (default: en).")
    args = parser.parse_args()

    FIGURES.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ctx = load_all_data()
    tau = ctx["summary"]["metrics"]["word"]["fixed"]["threshold"]
    budget = ctx["config"]["calibration_alarm_budget"]

    built = []
    if args.lang in ("en", "both"):
        fig1_en = make_fig1_threshold_svg(ctx["sweep"], tau, budget, "en")
        fig2_en = make_fig2_tradeoff_svg(ctx["summary"], ctx["extended"], "en")
        (FIGURES / "fig1_threshold_en.svg").write_text(fig1_en, encoding="utf-8")
        (FIGURES / "fig2_tradeoff_en.svg").write_text(fig2_en, encoding="utf-8")
        en_html = build_english_html(ctx, fig1_en, fig2_en)
        en_pdf = OUTPUT / "Disagreement_Detection_and_Human_Review_in_Chinese_Essay_Annotation.pdf"
        render_pdf(en_html, en_pdf)
        built.append(en_pdf)

    if args.lang in ("zh", "both"):
        fig1_zh = make_fig1_threshold_svg(ctx["sweep"], tau, budget, "zh")
        fig2_zh = make_fig2_tradeoff_svg(ctx["summary"], ctx["extended"], "zh")
        (FIGURES / "fig1_threshold_zh.svg").write_text(fig1_zh, encoding="utf-8")
        (FIGURES / "fig2_tradeoff_zh.svg").write_text(fig2_zh, encoding="utf-8")
        zh_html = build_chinese_html(ctx, fig1_zh, fig2_zh)
        zh_pdf = OUTPUT / "Disagreement_Detection_and_Human_Review_in_Chinese_Essay_Annotation_zh.pdf"
        render_pdf(zh_html, zh_pdf)
        built.append(zh_pdf)

    for pdf in built:
        size_kb = pdf.stat().st_size / 1024.0
        print(f"Generated {pdf} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
