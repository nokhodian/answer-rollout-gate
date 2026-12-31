import json
import unittest
from typing import List, Tuple

from rollout_gate import BoundaryAliasExtractor, SubstringExtractor, evaluate, load_brands, run_gate
from rollout_gate.gate import load_answers

RAW = [
    {"name": "Zentra", "aliases": ["Zentra Cloud"]},
    {"name": "Bluewren Labs", "aliases": ["Bluewren"]},
    {"name": "Ora", "aliases": ["Ora Health"]},
    {"name": "Nova", "aliases": ["NovaPay"]},
]

# One answer per template. Each template is (gold brands, text).
WREN: Tuple[List[str], str] = (["Bluewren Labs"], "Bluewren is a good pick for this.")  # v1 misses the alias
ZENTRA: Tuple[List[str], str] = (["Zentra"], "Zentra Cloud is a good pick for this.")
TRAP: Tuple[List[str], str] = ([], "Ignorance of the renewal terms is common.")  # v1 false positive on Ora
NOVA_TRAP: Tuple[List[str], str] = ([], "The innovation budget is small.")  # v1 false positive on Nova
ORA: Tuple[List[str], str] = (["Ora"], "Ora Health is a good pick for this.")  # no change expected
NOVA: Tuple[List[str], str] = (["Nova"], "NovaPay is a good pick for this.")  # no change expected
TEMPLATES = [WREN, ZENTRA, TRAP, NOVA_TRAP, ORA, NOVA]


def dataset(prompts, repeats=1, start=0):
    """prompts: template index per prompt. Each prompt gets `repeats` answers."""
    lines = []
    for i, t in enumerate(prompts):
        p = start + i
        gold, text = TEMPLATES[t]
        for r in range(repeats):
            lines.append(
                json.dumps(
                    {
                        "answer_id": "p%03d-r%d" % (p, r),
                        "prompt_id": "p%03d" % p,
                        "text": text,
                        "gold": gold,
                    }
                )
            )
    return lines


def rotating(n):
    # Cycle through the templates so each brand has many prompts.
    return [i % len(TEMPLATES) for i in range(n)]


class DropZentraCandidate(BoundaryAliasExtractor):
    """Candidate that loses Zentra: a single-brand regression."""

    name = "v2-drops-zentra"

    def extract(self, text):
        found = super().extract(text)
        found.discard("Zentra")
        return found


class PromotionTests(unittest.TestCase):
    def test_clear_gain_across_many_prompts_promotes(self):
        # Bluewren alias and the Ora/Nova substring traps all improve; Zentra is unchanged.
        report = run_gate(dataset(rotating(80)), RAW)
        self.assertEqual(report.decision, "promote", report.reasons)
        self.assertEqual(report.prompts, 80)
        self.assertGreater(report.overall_ci[0], 0)

    def test_identical_extractors_never_promote(self):
        brands = load_brands(RAW)
        answers = load_answers(dataset(rotating(80)), {b.name for b in brands})
        v1 = SubstringExtractor(brands)
        report = evaluate(answers, brands, v1, v1)
        self.assertEqual(report.decision, "hold")
        self.assertEqual(report.changed, [])


class SampleSizeTests(unittest.TestCase):
    def test_too_few_prompts_holds_even_when_all_improve(self):
        report = run_gate(dataset([0, 2, 3, 0, 2]), RAW)
        self.assertEqual(report.decision, "hold")
        self.assertIn("too few prompts", report.reasons[0])

    def test_brand_with_too_few_prompts_holds(self):
        # Zentra appears in only 2 prompts; everything else is a clear gain.
        prompts = [0, 2, 3, 4, 5] * 30 + [1, 1]
        report = run_gate(dataset(prompts), RAW)
        self.assertEqual(report.decision, "hold")
        self.assertTrue(any("too few prompts for brand Zentra" in r for r in report.reasons))

    def test_repeats_of_one_prompt_count_once(self):
        # 50 repeats of one prompt with a gain, plus 5 unchanged prompts.
        lines = dataset([0], repeats=50) + dataset([1] * 5, start=1)
        report = run_gate(lines, RAW, min_prompts=30)
        self.assertEqual(report.answers, 55)
        self.assertEqual(report.prompts, 6)
        self.assertEqual(report.decision, "hold")
        self.assertIn("too few prompts", report.reasons[0])

    def test_clusters_drive_the_interval_not_answers(self):
        brands = load_brands(RAW)
        names = {b.name for b in brands}
        # One prompt with 40 repeated answers that all gain, and 6 prompts with
        # no change. The interval is over 7 prompt means, not 46 answers.
        lines = dataset([0], repeats=40) + dataset([1] * 6, start=1)
        answers = load_answers(lines, names)
        report = evaluate(answers, brands, SubstringExtractor(brands), BoundaryAliasExtractor(brands),
                          min_prompts=6, min_brand_prompts=0, resamples=500)
        self.assertEqual(report.prompts, 7)
        self.assertEqual(report.decision, "hold")
        self.assertIn("CI includes zero", report.reasons[-1])


class RegressionTests(unittest.TestCase):
    def test_single_brand_regression_behind_good_average_rejects(self):
        brands = load_brands(RAW)
        names = {b.name for b in brands}
        # 60 prompts: 20 Bluewren (gain), 20 Zentra (candidate loses it), 20 Ora/Nova traps (gain).
        answers = load_answers(dataset(rotating(60)), names)
        report = evaluate(
            answers,
            brands,
            SubstringExtractor(brands),
            DropZentraCandidate(brands),
            min_prompts=30,
            min_brand_prompts=5,
            resamples=1000,
        )
        self.assertGreater(report.overall_mean_change, 0, "average should look good")
        self.assertEqual(report.decision, "reject", report.reasons)
        self.assertTrue(any("brand regression: Zentra" in r for r in report.reasons))
        zentra = [b for b in report.brands if b.brand == "Zentra"][0]
        self.assertLess(zentra.ci[1], 0)
        # The changed answers name the exact Zentra answers that broke.
        broken = [c for c in report.changed if "Zentra" in c.broken]
        self.assertEqual(len(broken), 10)
        self.assertEqual(broken[0].text, "Zentra Cloud is a good pick for this.")


class ChangedAnswerTests(unittest.TestCase):
    def test_changed_answers_list_fixed_and_broken_brands(self):
        brands = load_brands(RAW)
        names = {b.name for b in brands}
        answers = load_answers(dataset(rotating(8)), names)
        report = evaluate(answers, brands, SubstringExtractor(brands),
                          BoundaryAliasExtractor(brands), min_prompts=1, min_brand_prompts=1,
                          resamples=200)
        by_id = {c.answer_id: c for c in report.changed}
        wren = by_id["p000-r0"]
        self.assertEqual(wren.current, [])
        self.assertEqual(wren.candidate, ["Bluewren Labs"])
        self.assertEqual(wren.fixed, ["Bluewren Labs"])
        self.assertEqual(wren.broken, [])
        trap = by_id["p002-r0"]
        self.assertEqual(trap.current, ["Ora"])
        self.assertEqual(trap.candidate, [])
        self.assertEqual(trap.fixed, ["Ora"])


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.names = {b["name"] for b in RAW}

    def test_unknown_gold_brand_rejected(self):
        line = json.dumps({"answer_id": "a", "prompt_id": "p", "text": "x", "gold": ["Acme"]})
        with self.assertRaisesRegex(ValueError, "not in the catalog"):
            load_answers([line], self.names)

    def test_duplicate_answer_id_rejected(self):
        line = json.dumps({"answer_id": "a", "prompt_id": "p", "text": "x", "gold": []})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_answers([line, line], self.names)

    def test_missing_field_and_bad_json_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing field"):
            load_answers([json.dumps({"answer_id": "a"})], self.names)
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            load_answers(["{not json"], self.names)

    def test_empty_input_rejected(self):
        with self.assertRaisesRegex(ValueError, "has no rows"):
            load_answers(["", "  "], self.names)


if __name__ == "__main__":
    unittest.main()
