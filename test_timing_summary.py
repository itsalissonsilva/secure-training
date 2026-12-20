"""Check the timing calculations and standalone command without training a model."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from timing_summary import DEFAULT_CSV, FIELDS, summarize


SCRIPT = Path(__file__).resolve().with_name("timing_summary.py")


class TimingSummary(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "sample timings.csv"

    def write(self, pairs):
        with self.path.open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["round", *FIELDS])
            for number, (once, each) in enumerate(pairs, 1):
                writer.writerow([number, number * 1000, 30, 40, 50, once, each])

    def test_paired_median_preserves_round_order(self):
        self.write([(1_000_000, 4_000_000), (2_000_000, 10_000_000), (9_000_000, 7_000_000)])
        result = summarize(self.path)
        self.assertEqual(result["timings"]["once"]["median_ms"], 2)
        self.assertEqual(result["timings"]["per_row"]["median_ms"], 7)
        self.assertEqual(result["median_per_row_minus_once_ms"], 3)
        self.assertEqual((result["once_faster"], result["per_row_faster"], result["ties"]), (2, 1, 0))

    def test_even_median_and_nearest_rank(self):
        self.write([(i, i) for i in range(20, 0, -1)])
        result = summarize(self.path)
        self.assertEqual(result["timings"]["train"], {"median_ms": 0.0105, "p95_ms": 0.019})
        self.assertEqual(result["timings"]["once"]["p95_ms"], 19 / 1_000_000)
        self.assertEqual(result["ties"], 20)

    def test_incomplete_or_invalid_rounds_are_rejected(self):
        header = "round," + ",".join(FIELDS) + "\n"
        valid = "1,1,2,3,4,5,6\n"
        for text in ("", header, header.replace("train_ns", "once_ns") + valid,
                     header + valid * 2, header + "1,1,2,3,4,5\n",
                     header + "1,1,2,3,4,5,6,7\n", header + "1,1,2,3,4,5,-1\n",
                     header + "1,1,2,3,4,5,nan\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.path.write_text(text, encoding="ascii")
                summarize(self.path)

    def test_bundled_file_from_another_directory_without_site_packages(self):
        raw = DEFAULT_CSV.read_bytes()
        command = [sys.executable, "-I", "-S", str(SCRIPT), "--json"]
        result = json.loads(subprocess.check_output(command, cwd=self.path.parent))
        self.assertEqual(result["rounds"], 100)
        self.assertEqual(result["timings"]["once"], {"median_ms": 2.7391, "p95_ms": 3.3594})
        self.assertEqual(result["timings"]["per_row"], {"median_ms": 57.065, "p95_ms": 75.1809})
        self.assertEqual(result["median_per_row_minus_once_ms"], 54.139)
        self.assertEqual(result["once_faster"], 100)
        self.assertEqual(raw, DEFAULT_CSV.read_bytes())
        self.write([(2_000_000, 1_000_000)])
        custom = json.loads(subprocess.check_output([*command, self.path.name], cwd=self.path.parent))
        self.assertEqual(custom["rounds"], 1)
        self.assertEqual(custom["median_per_row_minus_once_ms"], -1)


if __name__ == "__main__":
    unittest.main()
