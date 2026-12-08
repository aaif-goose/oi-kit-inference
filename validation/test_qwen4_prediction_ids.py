from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_qwen4_prediction_compare import write_rows

SCRIPT = Path(__file__).with_name("qwen4_prediction_ids.py")


def scores(top, runner_up=None, margin=1.0, width=8):
    row = [0.0] * width
    row[top] = 10.0
    if runner_up is not None:
        row[runner_up] = 10.0 - margin
    return [row]


class PredictionIdsTests(unittest.TestCase):
    def run_check(self, target_only, drafted):
        with tempfile.TemporaryDirectory() as directory:
            args = []
            for name, (ids, rows) in [("k0", target_only)] + [
                (f"k{index}", run) for index, run in enumerate(drafted, 1)
            ]:
                log, export = Path(directory, f"{name}.log"), Path(directory, f"{name}.rows")
                log.write_text("generate_seconds=1.0\n" + ("" if ids is None else f"ids={ids}\n"))
                write_rows(export, [("target", position, row) for position, row in rows])
                args += ["--target-only" if name == "k0" else "--drafted", str(log), str(export)]
            return subprocess.run([sys.executable, str(SCRIPT), *args],
                                  capture_output=True, text=True)

    def target_only(self, margin=1.0):
        return [3, 5, 1], [(0, scores(3)), (1, scores(5, 2, margin)), (2, scores(1))]

    def test_equal_ids_pass(self):
        ids, rows = self.target_only()
        result = self.run_check((ids, rows), [(ids, rows), (ids, rows), (ids, rows)])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_near_tie_committed_by_its_verification_row_passes(self):
        drafted = [3, 2, 4], [(0, scores(3)), (1, scores(2, 5, 0.01)), (2, scores(4))]
        result = self.run_check(self.target_only(margin=0.1), [drafted])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_difference_above_the_margin_fails(self):
        drafted = [3, 2, 4], [(0, scores(3)), (1, scores(2, 5, 0.01)), (2, scores(4))]
        result = self.run_check(self.target_only(margin=0.3), [drafted])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("position 1", result.stderr)

    def test_difference_not_committed_by_its_verification_row_fails(self):
        drafted = [3, 2, 1], [(0, scores(3)), (1, scores(5, 2, 0.01)), (2, scores(1))]
        result = self.run_check(self.target_only(margin=0.1), [drafted])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("verification", result.stderr)

    def test_missing_ids_or_rows_fail(self):
        ids, rows = self.target_only()
        for drafted in [(None, rows), (ids[:2], rows), ([3, 2, 1], rows[:1])]:
            result = self.run_check((ids, rows), [drafted])
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
