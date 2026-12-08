import array
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("qwen4_prediction_compare.py")


def write_rows(path, records):
    with open(path, "wb") as file:
        for role, position, rows in records:
            file.write(f"{role} {position} {len(rows)} {len(rows[0])}\n".encode())
            values = array.array("f", [value for row in rows for value in row])
            if sys.byteorder != "little":
                values.byteswap()
            file.write(values.tobytes())


def row(top, width=8):
    return [float(width - abs(index - top)) for index in range(width)]


class PredictionCompareTests(unittest.TestCase):
    def run_compare(self, actual, reference, *args):
        with tempfile.TemporaryDirectory() as directory:
            actual_path = Path(directory, "actual.rows")
            reference_path = Path(directory, "reference.rows")
            write_rows(actual_path, actual)
            write_rows(reference_path, reference)
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(actual_path), str(reference_path), *args],
                capture_output=True, text=True,
            )

    def reference(self):
        return [("target", 0, [row(1), row(2)]), ("target", 1, [row(3)]),
                ("draft", 1, [row(4)])]

    def test_matching_target_rows_pass(self):
        result = self.run_compare(self.reference(), self.reference(), "--role", "target")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        result = self.run_compare(self.reference(), self.reference(), "--role", "target",
                                  "--positions", "2")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_failing_target_row_fails(self):
        actual = [("target", 0, [row(1), row(2)]), ("target", 1, [row(6)])]
        result = self.run_compare(actual, self.reference(), "--role", "target")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("target 1", result.stderr)

    def test_empty_actual_export_fails(self):
        result = self.run_compare([], self.reference(), "--role", "target")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("missing", result.stderr)

    def test_missing_expected_position_fails(self):
        actual = [("target", 0, [row(1), row(2)])]
        result = self.run_compare(actual, actual, "--role", "target", "--positions", "2")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("missing", result.stderr)

    def test_row_width_mismatch_fails(self):
        actual = [("target", 0, [row(1), row(2)]), ("target", 1, [row(3, width=6)])]
        result = self.run_compare(actual, self.reference(), "--role", "target")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("width", result.stderr)

    def test_draft_rows_are_reported_only(self):
        actual = [("draft", 1, [row(0)])]
        result = self.run_compare(actual, self.reference(), "--role", "draft")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("profile fail", result.stdout)
        result = self.run_compare([("draft", 2, [row(0)])], self.reference(), "--role", "draft")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("no shared rows", result.stderr)


if __name__ == "__main__":
    unittest.main()
