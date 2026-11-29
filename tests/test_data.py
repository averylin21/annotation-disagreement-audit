from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from annotation_quality.data import assign_splits, load_mucgec


class DataTests(unittest.TestCase):
    def test_special_labels_and_normalized_deduplication(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.txt"
            path.write_text("1\t原句\t没有错误\n2\t模糊\t无法标注\n3\t原句\t答 案\t答案\n4\t句子\t[缺失成分]句子\n")
            rows, excluded = load_mucgec(path)
        self.assertEqual(excluded, [{"id": "2", "reason": "unannotatable"},
                                    {"id": "4", "reason": "placeholder"}])
        self.assertEqual(rows[0]["references"], ["原句"])
        self.assertEqual(rows[1]["references"], ["答案"])

    def test_duplicate_sources_stay_in_one_partition(self):
        rows = [{"id": str(i), "source": str(i // 2), "references": ["x"]} for i in range(20)]
        first = assign_splits(rows, 42, 0.7)
        second = assign_splits(list(reversed(rows)), 42, 0.7)
        self.assertEqual({r["id"]: r["split"] for r in first},
                         {r["id"]: r["split"] for r in second})
        cal = {r["source"] for r in first if r["split"] == "calibration"}
        held = {r["source"] for r in first if r["split"] == "heldout"}
        self.assertFalse(cal & held)
        self.assertEqual(len(cal), 7)


if __name__ == "__main__":
    unittest.main()
