import contextlib
import io
import json
import os
import tempfile
import unittest

from rollout_gate.__main__ import main

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ANSWERS = os.path.join(ROOT, "data", "answers.jsonl")
BRANDS = os.path.join(ROOT, "data", "brands.json")


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(argv)
        return code, out.getvalue()

    def test_shipped_demo_runs_and_reports_json(self):
        code, out = self.run_cli(["--answers", ANSWERS, "--brands", BRANDS, "--json", "--resamples", "500"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertIn(data["decision"], {"promote", "hold", "reject"})
        self.assertEqual(data["answers"], 240)
        self.assertEqual(data["prompts"], 80)
        self.assertEqual(len(data["brands"]), 5)

    def test_text_output_names_decision(self):
        code, out = self.run_cli(["--answers", ANSWERS, "--brands", BRANDS])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("decision: "))
        self.assertIn("changed answers:", out)

    def test_missing_file_exits_2(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["--answers", "/nonexistent/answers.jsonl", "--brands", BRANDS])
        self.assertEqual(code, 2)
        self.assertIn("error:", err.getvalue())

    def test_bad_row_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"answer_id": "a", "prompt_id": "p", "text": "t", "gold": ["Nobody"]}))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = main(["--answers", path, "--brands", BRANDS])
            self.assertEqual(code, 2)
            self.assertIn("not in the catalog", err.getvalue())


if __name__ == "__main__":
    unittest.main()
