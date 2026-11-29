# Disagreement Detection and Human-Review Triage in Chinese Essay Annotation

A reproducible quantitative audit of the synonym-aware edit-distance disagreement triage workflow documented in Section 5.6.2 of Xiru Lin's 2021 MEng thesis (*Design and Implementation of Chinese Composition Labeling Platform*, Beijing Jiaotong University), evaluated on version-pinned public Chinese Grammatical Error Correction (GEC) data (**MuCGEC**) and **Chinese Open WordNet (COW)**.

> **Research Report (PDF):** [`output/Disagreement_Detection_and_Human_Review_in_Chinese_Essay_Annotation.pdf`](output/Disagreement_Detection_and_Human_Review_in_Chinese_Essay_Annotation.pdf)

---

## Background & Provenance

In multi-annotator Chinese essay correction, a single source sentence often admits multiple valid rewrites. The 2021 platform used a two-stage automated triage mechanism to prioritize human review:

1. **Sentence-level disagreement flagging:** Pairwise normalized token edit similarity $S(a, b) = 1 - D_{\text{syn}}(a, b) / \max(|a|, |b|)$ with zero-cost substitution across lexical synonyms; an annotation is flagged if it disagrees ($S < \tau$) with at least $\lceil 0.30(k - 1) \rceil$ of the other $k - 1$ annotators on the same sentence and annotation channel.
2. **Task-level review triage:** Flagged annotation counts $C_w$ are aggregated per annotator per task, routing workers with $C_w > 3$ in the top 10% to human review.

Because the original 2021 internship codebase and K12 essay annotation logs are proprietary and no longer accessible, this repository provides a clean, standalone formalization of the documented methodology—making previously implicit details explicit (self-comparison exclusion, empty-string boundaries, threshold calibration, tie-breaking, and exposure tracking)—and evaluates it on open, version-pinned public corpora.

---

## Key Empirical Findings

All headline metrics are computed on the **MuCGEC** development set (1,137 raw rows $\rightarrow$ 1,131 usable source sentences, split 70%/30% strictly by `source_group` with seed `20261115`: 791 calibration sentences / 1,320 multi-reference pairs; 340 held-out sentences / 602 pairs across 252 multi-reference sources), with 2,000-replicate source-sentence cluster bootstrap 95% confidence intervals.

| Metric / Audit | Core Result |
| :--- | :--- |
| **Lexical ablation at fixed $\tau = 0.80$** | Adding COW (19,969 multi-term synsets, 43,241 unique terms) reduces held-out accepted-paraphrase alarms from **211/602 (35.05%)** to **202/602 (33.55%)** under identical `jieba` tokenization (80 pairs raised, 9 rescued across $\tau = 0.80$; paired difference **$-1.50$ pp**, 95% CI $[-2.73, -0.49]$ pp). |
| **Budget-matched calibration ($\le 5\%$ on calibration split)** | Both Word and Word + COW select $\tau = 0.60$ and trigger identical held-out counts (**41/602, 6.81%**), showing strong threshold sensitivity and finite-sample calibration drift. |
| **Threshold-free trade-off AUC (20% span deletion vs. reference alarm)** | Word + COW achieves **0.7098** vs. plain Word **0.6976** (paired 340-cluster bootstrap lift **$+0.0122$**, 95% CI $[+0.0058, +0.0196]$). Character-level achieves higher overall AUC (**0.7445**) due to alignment with the character-defined deletion probe ($\lceil 0.20 L_{\text{char}} \rceil$), whereas word-level models detect more deletions at low review budgets ($\le 10\%$–$15\%$). |
| **Mechanical `不`-insertion probe audit ($n = 253$)** | Word + COW flags only **2/253 (0.79%)** at $\tau = 0.80$ and **0/253** at $\tau = 0.60$. Auditing the generator reveals 23/253 mid-word insertions inside `{但是, 可是, 社会, 机会}`, including both flagged cases (Items 667 and 986: `但是 → 但不是`), underscoring why string-level probes cannot be interpreted directly as verified semantic inversions. |
| **Hybrid substring negation-cue audit (`没有\|不\|没\|未\|别`)** | Catches **253/253 (100%)** probes. Under fixed $\tau = 0.80$, held-out reference alarms rise from 202 to 217 ($+15$, of which 7 are non-negation morpheme collisions such as Item 699 `特别`/`很`) and 20% deletion detection reaches **273/340 (80.29%)**. Recalibrated independently to respect the $\le 5\%$ calibration budget ($\tau = 0.40$, 66/1,320 = 5.00% calibration alarm), held-out reference alarms are **46/602 (7.64%)** and deletion detection is **60/340 (17.65%)** (59 cue-only, 1 both, 0 similarity-only). |
| **Multi-annotator aggregation rules** | Under the 30% peer rule, a single dissenter triggers a full-group cascade for $k \in \{2, 3, 4\}$ (clean isolation requires $k \ge 5$). In a 100-sentence unequal-workload simulation with uniform $C_w > 3$ eligibility, raw count $C_w$, raw rate $C_w / N_w$, and 95% **Wilson score lower confidence bound** select three different annotators for the top-10% queue (`w01`, `w09`, and `w08`, respectively). |

---

## Repository Structure

```text
annotation-disagreement-audit/
├── config.json                                    # Study parameters, seeds, and protocol definitions
├── requirements.txt                               # Full reproduction environment (jieba, numpy, matplotlib, reportlab)
├── requirements-core.txt                          # Minimal tokenizer dependency for core CLI tools
├── data/
│   ├── diagnostics.json                           # 20 constructed diagnostic pairs for qualitative analysis
│   ├── synonym_groups.json                        # 30-group lexical seed list (low-coverage baseline)
│   └── raw/
│       ├── MuCGEC_dev.txt                         # Pinned MuCGEC development set (commit 39221934)
│       ├── wn-data-cmn.tab                        # Pinned Chinese Open WordNet synsets (commit 406bf83b)
│       ├── manifest.json                          # Upstream URLs, commit SHAs, byte sizes, SHA-256 hashes
│       ├── LICENSE.MuCGEC.txt                     # Apache-2.0 license for MuCGEC
│       ├── LICENSE.COW.txt                        # Upstream license for COW
│       ├── citation.COW.bib                       # Upstream BibTeX citation for COW
│       └── README.upstream.md                     # Upstream MuCGEC dataset notes
├── src/annotation_quality/
│   ├── core.py                                    # Edit distance, synonym lookup, pairwise flagging, worker triage
│   └── data.py                                    # MuCGEC parser and deterministic source-grouped split
├── scripts/
│   ├── verify_results.py                          # Verifies all 20 SHA-256 input/output checksums
│   ├── download_data.py                           # Re-downloads pinned MuCGEC + COW files from upstream
│   ├── run_experiments.py                         # Full experiment suite (reference pairs, perturbations, bootstrap)
│   ├── run_extended_analysis.py                   # Trade-off AUC, probe audit, hybrid cue guard, unequal-workload sim
│   ├── build_report.py                            # Generates vector SVG figures and compiles the PDF report
│   ├── compare_texts.py                           # CLI: inspect tokenization and all 4 similarity scores for two texts
│   └── assess_task.py                             # CLI: run worker-level triage on an annotation JSON task file
├── tests/
│   ├── test_core.py                               # 10 unit tests (DP invariants, non-transitivity, k<=4 cascade, channels)
│   └── test_data.py                               # 2 unit tests (special labels, deduplication, zero-leakage split)
├── results/
│   ├── run_manifest.json                          # Environment metadata and SHA-256 checksums for 20 inputs/outputs
│   ├── summary.json                               # Core experiment summary metrics and cluster-bootstrap CIs
│   ├── extended_analysis.json                     # Supplementary trade-off, polarity-guard, and workload analyses
│   ├── reference_pairs.csv                        # Pairwise scores for all 1,922 calibration + held-out reference pairs
│   ├── perturbation_pairs.csv                     # Pairwise scores for all 933 held-out controlled perturbation pairs
│   ├── threshold_sweep.csv                        # Alarm rates across tau in [0.00, 1.00] (step 0.01)
│   ├── diagnostic_pairs.csv                       # Scores for all 20 constructed diagnostic pairs (D01–D20)
│   ├── cow_affected_pairs.json                    # Complete list of 80 held-out pairs altered by COW
│   ├── synonym_affected_pairs.json                # Complete list of held-out pairs altered by the 30-group seed list
│   ├── split_manifest.csv                         # Deterministic source-group split assignment for all 1,131 rows
│   ├── simulated_annotations.json                 # Synthetic 20-sentence x 10-worker task records
│   ├── simulated_worker_risk.json                 # Output of assess_annotations on the synthetic task
│   ├── examples.json                              # Illustrative highest-lift and lowest-similarity held-out pairs
│   └── figures/
│       ├── fig1_threshold_en.svg                  # Vector SVG: threshold sweep curve (Figure 1)
│       └── fig2_tradeoff_en.svg                   # Vector SVG: trade-off ROC + perturbation bar chart (Figure 2)
├── validation/
│   └── reproducibility.json                       # Fresh-process SHA-256 reproducibility check across 11 outputs
└── output/
    └── Disagreement_Detection_and_Human_Review_in_Chinese_Essay_Annotation.pdf
```

---

## Quick Verification & Reproduction

### 1. Verify Checksums & Unit Tests (Standard Library Only — No External Dependencies)

```bash
python3 scripts/verify_results.py
python3 -m unittest discover -s tests -v
```

Expected output:
- `Verified 20 input/output checksums.`
- `Ran 12 tests ... OK`

### 2. Re-run Supplementary Statistical & Aggregation Audits (`numpy` only)

```bash
python3 scripts/run_extended_analysis.py
```

Reads the frozen CSV/JSON artifacts in `results/`, executes the 100-sentence unequal-workload simulation end-to-end through `annotation_quality.core.assess_annotations()`, and regenerates `results/extended_analysis.json`.

### 3. Re-run the Full Experiment Pipeline from Raw Public Corpora

Install the pinned dependencies in a virtual environment (CPU only, no model training):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: re-fetch raw corpora from pinned GitHub commits
# python3 scripts/download_data.py

python3 scripts/run_experiments.py
python3 scripts/run_extended_analysis.py
```

### 4. Inspect Individual Text Pairs or Run Task Triage (CLI)

```bash
python3 scripts/compare_texts.py "因为下雨，比赛推迟了。" "由于下雨，比赛延期了。"
python3 scripts/assess_task.py results/simulated_annotations.json --model word_cow --threshold 0.8
```

### 5. Rebuild the PDF Report and Vector Figures

Requires Google Chrome / Chromium (override binary path via `CHROME_BIN` if needed):

```bash
python3 scripts/build_report.py
```

---

## Scope & Interpretation Boundaries

- **Domain transfer:** MuCGEC consists of Chinese L2 learner sentences rather than K12 native-speaker student essays; absolute alarm rates do not transfer directly across domains.
- **Proxy metrics:** Multi-reference alarm rates measure over-flagging on human-verified alternatives, and controlled perturbations serve as stress tests; neither provides real-world annotator precision/recall without independent expert adjudication.
- **Lexical lookup:** COW synset matching operates without word-sense disambiguation and may occasionally treat context-incompatible words as equivalent.
- **Synthetic worker checks:** Public references do not retain annotator IDs; all group-size and unequal-workload results are controlled rule audits rather than empirical workforce accuracy estimates.

---

## Data Provenance & References

1. Lin, X. (2021). *Design and Implementation of Chinese Composition Labeling Platform* (中文作文标注平台的设计与实现). MEng Thesis, Beijing Jiaotong University. §5.6.2 (pp. 71–73); human review workflow in §5.4.
2. Zhang, Y. et al. (2022). MuCGEC: A Multi-Reference Multi-Source Evaluation Dataset for Chinese Grammatical Error Correction. *Proceedings of NAACL 2022*, 3118–3130. [Paper](https://aclanthology.org/2022.naacl-main.227/) · [Pinned commit `39221934`](https://github.com/HillZhang1999/MuCGEC/tree/39221934ee4ccf07801879136a75dd7e11319977).
3. Wang, S., & Bond, F. (2013). Building the Chinese Open Wordnet (COW): Starting from Core Synsets. *IJCNLP 2013*. [Project page](https://bond-lab.github.io/cow/) · [Pinned commit `406bf83b`](https://github.com/omwn/omw-data/tree/406bf83b3c507a3d1f26e88252d5d66893fd36bf/wns/cow).
4. fxsjy. `jieba` Chinese text segmentation library, v0.42.1. [Repository](https://github.com/fxsjy/jieba).
5. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212.
