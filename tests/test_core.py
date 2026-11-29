import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from annotation_quality.core import (Annotation, Synonyms, assess_annotations,
                                     edit_distance, normalize, pairwise_flags,
                                     token_similarity)


class EditDistanceTests(unittest.TestCase):
    def test_known_reference_cases(self):
        for a, b, expected in [("kitten", "sitting", 3), ("", "abc", 3),
                                ("中文作文", "中文作业", 1), ("abc", "abc", 0)]:
            self.assertEqual(edit_distance(a, b), expected)

    def test_empty_and_normalization(self):
        self.assertEqual(token_similarity([], []), 1.0)
        self.assertEqual(token_similarity([], ["词"]), 0.0)
        self.assertEqual(normalize("Ａ b　中 文！"), "Ab中文!")

    def test_synonyms_do_not_merge_overlapping_groups(self):
        syn = Synonyms([["甲", "乙"], ["乙", "丙"]])
        self.assertTrue(syn.equivalent("乙", "甲"))
        self.assertFalse(syn.equivalent("甲", "丙"))

    def test_exhaustive_small_alphabet_properties(self):
        words = [tuple(x) for n in range(4) for x in itertools.product("abc", repeat=n)]
        syn = Synonyms([["a", "b"]])
        for a in words:
            for b in words:
                d = edit_distance(a, b)
                ds = edit_distance(a, b, syn.equivalent)
                self.assertEqual(d, edit_distance(b, a))
                self.assertLessEqual(abs(len(a) - len(b)), d)
                self.assertLessEqual(d, max(len(a), len(b)))
                self.assertLessEqual(ds, d)
                self.assertTrue(0 <= token_similarity(a, b, syn.equivalent) <= 1)


class RiskTests(unittest.TestCase):
    @staticmethod
    def score(a, b):
        return float(a == b)

    def test_single_worker_is_not_assessed(self):
        r = pairwise_flags(["A"], self.score)[0]
        self.assertFalse(r["assessed"])
        self.assertFalse(r["flagged"])

    def test_self_is_excluded_and_small_groups_can_all_flag(self):
        for n in (3, 4):
            r = pairwise_flags(["A"] * (n - 1) + ["B"], self.score)
            self.assertTrue(all(x["flagged"] for x in r))
        r = pairwise_flags(["A"] * 4 + ["B"], self.score)
        self.assertEqual([x["flagged"] for x in r], [False] * 4 + [True])

    def test_threshold_is_strict(self):
        r = pairwise_flags(["A", "B"], lambda a, b: 0.8, threshold=0.8)
        self.assertFalse(any(x["flagged"] for x in r))

    def test_channels_are_separate_and_duplicates_rejected(self):
        records = [Annotation("t", "s", "grammar", "w", "A"),
                   Annotation("t", "s", "fluency", "v", "B")]
        r = assess_annotations(records, self.score)
        self.assertTrue(all(w["assessed_units"] == 0 for w in r["workers"]))
        with self.assertRaises(ValueError):
            assess_annotations(records + records[:1], self.score)

    def test_count_cutoff_and_top_budget_are_independent(self):
        records = [Annotation("t", str(s), "grammar", f"w{w:02d}",
                              "B" if w >= 8 else "A")
                   for s in range(4) for w in range(10)]
        r = assess_annotations(records, self.score)
        flagged = [w for w in r["workers"] if w["risk"]]
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["worker"], "w08")
        r = assess_annotations(records[:30], self.score)
        self.assertFalse(any(w["risk"] for w in r["workers"]))

    def test_tasks_are_ranked_separately(self):
        records = [Annotation(t, str(s), "grammar", f"w{w}",
                              "B" if w == 4 else "A")
                   for t in ["t1", "t2"] for s in range(4) for w in range(5)]
        result = assess_annotations(records, self.score)
        self.assertEqual(sum(w["risk"] for w in result["workers"]), 2)


if __name__ == "__main__":
    unittest.main()
