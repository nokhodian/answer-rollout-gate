"""Every malformed input exits 2 with a message that names the line or field.

Each case writes the bad file to a temporary folder and runs the CLI. A
traceback is a failure: stderr must not contain "Traceback".
"""

import contextlib
import io
import json
import os
import random
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Tuple, Union

from rollout_gate.__main__ import main

GOOD_BRANDS = [{"name": "Zentra", "aliases": ["Zentra Cloud"]}, {"name": "Ora", "aliases": []}]
GOOD_ROW = {"answer_id": "a1", "prompt_id": "p1", "text": "Zentra is a fit.", "gold": ["Zentra"]}


def row(**changes: Any) -> str:
    data: Dict[str, Any] = dict(GOOD_ROW)
    data.update(changes)
    return json.dumps(data)


class InputCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, name: str, content: Union[str, bytes]) -> str:
        path = os.path.join(self.dir, name)
        if isinstance(content, bytes):
            with open(path, "wb") as fh:
                fh.write(content)
        else:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)
        return path

    def answers(self, lines: Union[str, List[str]]) -> str:
        text = "\n".join(lines) if isinstance(lines, list) else lines
        return self.write("answers.jsonl", text)

    def brands(self, content: Any = None) -> str:
        return self.write("brands.json", json.dumps(GOOD_BRANDS if content is None else content))

    def run_cli(self, answers: str, brands: str) -> Tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--answers", answers, "--brands", brands, "--resamples", "100"])
        return code, out.getvalue(), err.getvalue()

    def assert_rejected(self, answers: str, brands: str, *needles: str) -> None:
        code, out, err = self.run_cli(answers, brands)
        self.assertEqual(code, 2, err)
        self.assertEqual(out, "")
        self.assertNotIn("Traceback", err)
        self.assertTrue(err.startswith("error: "), err)
        for needle in needles:
            self.assertIn(needle, err)


class AnswerRowTests(InputCase):
    def test_row_not_an_object(self) -> None:
        self.assert_rejected(self.answers([row(), "5"]), self.brands(), "line 2", "must be a JSON object")

    def test_row_is_an_array(self) -> None:
        self.assert_rejected(self.answers(["[]"]), self.brands(), "line 1", "must be a JSON object")

    def test_gold_null(self) -> None:
        self.assert_rejected(self.answers([row(gold=None)]), self.brands(), "line 1", "'gold' must be a list")

    def test_gold_is_a_string(self) -> None:
        self.assert_rejected(self.answers([row(gold="Zentra")]), self.brands(), "'gold' must be a list")

    def test_gold_entry_not_a_string(self) -> None:
        self.assert_rejected(self.answers([row(gold=[5])]), self.brands(), "'gold' entries must be strings")

    def test_gold_unknown_brand_names_the_brand(self) -> None:
        self.assert_rejected(self.answers([row(gold=["Acme"])]), self.brands(), "line 1", "'Acme' is not in the catalog")

    def test_text_null(self) -> None:
        self.assert_rejected(self.answers([row(text=None)]), self.brands(), "'text' must be a string")

    def test_missing_gold_field(self) -> None:
        data = dict(GOOD_ROW)
        del data["gold"]
        self.assert_rejected(self.answers([json.dumps(data)]), self.brands(), "missing field 'gold'")

    def test_empty_answer_id(self) -> None:
        self.assert_rejected(self.answers([row(answer_id="  ")]), self.brands(), "'answer_id' must be a non-empty string")

    def test_numeric_prompt_id(self) -> None:
        self.assert_rejected(self.answers([row(prompt_id=7)]), self.brands(), "'prompt_id' must be a non-empty string")

    def test_bad_json_names_the_line(self) -> None:
        self.assert_rejected(self.answers([row(), "{not json"]), self.brands(), "line 2", "invalid JSON")

    def test_duplicate_answer_id_names_the_line(self) -> None:
        self.assert_rejected(self.answers([row(), row()]), self.brands(), "line 2", "duplicate answer_id 'a1'")

    def test_empty_file(self) -> None:
        self.assert_rejected(self.answers(""), self.brands(), "answers file has no rows")

    def test_whitespace_only_file(self) -> None:
        self.assert_rejected(self.answers("\n   \n"), self.brands(), "answers file has no rows")

    def test_non_utf8_bytes(self) -> None:
        path = self.write("answers.jsonl", row().encode("utf-8") + b"\xff\xfe\n")
        self.assert_rejected(path, self.brands(), "answers file is not valid UTF-8")

    def test_missing_file(self) -> None:
        self.assert_rejected(os.path.join(self.dir, "nope.jsonl"), self.brands(), "cannot read answers file")

    def test_path_is_a_directory(self) -> None:
        self.assert_rejected(self.dir, self.brands(), "cannot read answers file")


class BrandCatalogTests(InputCase):
    def test_catalog_is_an_object_not_a_list(self) -> None:
        self.assert_rejected(self.answers([row()]), self.brands({"name": "Zentra"}), "must be a JSON list")

    def test_catalog_empty(self) -> None:
        self.assert_rejected(self.answers([row()]), self.brands([]), "brands file has no brands")

    def test_entry_missing_name(self) -> None:
        self.assert_rejected(self.answers([row()]), self.brands([{"aliases": ["Z"]}]), "brands[0]: missing field 'name'")

    def test_entry_not_an_object(self) -> None:
        self.assert_rejected(self.answers([row()]), self.brands(["Zentra"]), "brands[0]: must be an object")

    def test_name_not_a_string(self) -> None:
        self.assert_rejected(self.answers([row()]), self.brands([{"name": 3}]), "'name' must be a non-empty string")

    def test_blank_name(self) -> None:
        self.assert_rejected(self.answers([row()]), self.brands([{"name": "  "}]), "'name' must be a non-empty string")

    def test_aliases_not_a_list(self) -> None:
        self.assert_rejected(self.answers([row()]), self.brands([{"name": "Zentra", "aliases": "Z"}]), "'aliases' must be a list of strings")

    def test_alias_not_a_string(self) -> None:
        self.assert_rejected(self.answers([row()]), self.brands([{"name": "Zentra", "aliases": [1]}]), "'aliases' must be a list of strings")

    def test_duplicate_brand_name(self) -> None:
        self.assert_rejected(self.answers([row()]), self.brands([{"name": "Zentra"}, {"name": "zentra"}]), "brands[1]", "duplicate brand name")

    def test_brands_bad_json(self) -> None:
        path = self.write("brands.json", "[{'name': 'Zentra'}]")
        self.assert_rejected(self.answers([row()]), path, "brands file is not valid JSON")

    def test_brands_non_utf8(self) -> None:
        path = self.write("brands.json", b'[{"name": "Zentra\xff"}]')
        self.assert_rejected(self.answers([row()]), path, "brands file is not valid UTF-8")

    def test_brands_missing_file(self) -> None:
        self.assert_rejected(self.answers([row()]), os.path.join(self.dir, "nope.json"), "cannot read brands file")


class ArgumentTests(InputCase):
    def test_min_prompts_zero_is_rejected_by_the_parser(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            main(["--answers", self.answers([row()]), "--brands", self.brands(), "--min-prompts", "0"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--min-prompts must be at least 1", err.getvalue())

    def test_resamples_too_small_is_rejected_by_the_parser(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            main(["--answers", self.answers([row()]), "--brands", self.brands(), "--resamples", "5"])
        self.assertEqual(ctx.exception.code, 2)


SURROGATE = "\ud83d"  # half of an emoji; json.dumps writes it as an escape


class UnencodableTextTests(InputCase):
    def test_every_answer_field(self) -> None:
        for field, changes in (
            ("answer_id", {"answer_id": SURROGATE}),
            ("prompt_id", {"prompt_id": "p" + SURROGATE}),
            ("text", {"text": "Zentra " + SURROGATE}),
            ("gold[0]", {"gold": [SURROGATE]}),
            ("note.tags[1]", {"note": {"tags": ["ok", SURROGATE]}}),
        ):
            with self.subTest(field=field):
                self.assert_rejected(self.answers([row(), row(**changes)]), self.brands(),
                                     "line 2", "'%s'" % field, "lone surrogate")

    def test_answer_keys(self) -> None:
        for changes in ({SURROGATE: 1}, {"note": {SURROGATE: 1}}):
            self.assert_rejected(self.answers([row(**changes)]), self.brands(), "line 1", "key '\\ud83d'")

    def test_every_brand_field_and_key(self) -> None:
        for entry in (
            {"name": SURROGATE},
            {"name": "Nova", "aliases": [SURROGATE]},
            {"name": "Nova", "note": SURROGATE},
            {"name": "Nova", SURROGATE: 1},
        ):
            with self.subTest(entry=ascii(entry)):
                self.assert_rejected(self.answers([row()]), self.brands(GOOD_BRANDS + [entry]),
                                     "brands[2]", "lone surrogate")

    def test_paired_surrogates_are_ordinary_text(self) -> None:
        code, _, err = self.run_cli(self.answers([row(text="Zentra \U0001f600")]), self.brands())
        self.assertEqual(code, 0, err)

    def test_deep_nesting_names_where(self) -> None:
        deep = "[" * 100000 + "]" * 100000
        self.assert_rejected(self.answers([deep]), self.brands(), "line 1", "nested too deeply")
        self.assert_rejected(self.answers([row()]), self.write("brands.json", deep), "nested too deeply")


class LineSplittingTests(InputCase):
    def test_unicode_line_separators_inside_a_row(self) -> None:
        for separator in ("\u2028", "\u2029", "\x85"):
            with self.subTest(separator=ascii(separator)):
                line = json.dumps(dict(GOOD_ROW, text="Zentra" + separator + "fits."), ensure_ascii=False)
                self.assertIn(separator, line)
                code, _, err = self.run_cli(self.answers([line]), self.brands())
                self.assertEqual(code, 0, err)

    def test_crlf_line_endings(self) -> None:
        path = self.write("answers.jsonl", (row() + "\r\n" + row(answer_id="a2") + "\r\n").encode("utf-8"))
        code, _, err = self.run_cli(path, self.brands())
        self.assertEqual(code, 0, err)


class OutputEncodingTests(InputCase):
    def test_ascii_stdout_escapes_instead_of_crashing(self) -> None:
        # The candidate finds "Zentra Cloud" and the current does not find "Zen", so the text is printed.
        brands = self.brands([{"name": "Zentra", "aliases": ["Zen"]}])
        answers = self.answers([row(text="Zen caf\u00e9")])
        for extra in ([], ["--json"]):
            raw = io.BytesIO()
            with contextlib.redirect_stdout(io.TextIOWrapper(raw, encoding="ascii")):
                code = main(["--answers", answers, "--brands", brands, "--resamples", "100"] + extra)
                sys.stdout.flush()
                data = raw.getvalue()
            self.assertEqual(code, 0)
            self.assertIn(b"caf\\", data)
            if extra:
                self.assertEqual(json.loads(data)["changed_answers"][0]["text"], "Zen caf\u00e9")


class RandomHostileInputTests(InputCase):
    def test_seeded_random_files_exit_0_or_2(self) -> None:
        rng = random.Random(532)
        strings = ["Zentra", "Ora", "Zen", "a1", "p1", "", "  ", SURROGATE, "\udc00x", "\u2028", "\x85",
                   "\x00", "\x1b[2J", "\ufeff", "\U0001f600", "%s %d {0}", "(*[", "x" * 500]
        keys = ["answer_id", "prompt_id", "text", "gold", "name", "aliases"]
        scalars: List[Any] = [None, True, 0, -1, 10 ** 400, 1.5, float("nan")]

        def junk(depth: int = 0) -> Any:
            kind = rng.randrange(4 if depth < 3 else 2)
            if kind == 0:
                return rng.choice(strings)
            if kind == 1:
                return rng.choice(scalars)
            if kind == 2:
                return [junk(depth + 1) for _ in range(rng.randrange(4))]
            return {rng.choice(strings + keys): junk(depth + 1) for _ in range(rng.randrange(4))}

        def mostly(good: Any) -> Any:
            return junk() if rng.random() < 0.06 else good

        def encode(value: Any) -> str:
            try:
                raw = json.dumps(value, ensure_ascii=rng.random() < 0.5)
                raw.encode("utf-8")
            except UnicodeEncodeError:
                raw = json.dumps(value)
            if rng.random() < 0.03:
                cut = rng.randrange(len(raw) + 1)
                raw = raw[:cut] + rng.choice(["", "{", '"', "\\", "\n", "\r"]) + raw[cut + 1:]
            return raw

        def word() -> str:
            return rng.choice(strings) if rng.random() < 0.3 else "Zentra"

        codes = []
        for number in range(600):
            catalog = [mostly({"name": mostly(name), "aliases": mostly([mostly(word())])}) for name in ("Zentra", "Ora")]
            lines = [encode(mostly({"answer_id": mostly("a%d" % i), "prompt_id": mostly(word()),
                                    "text": mostly(word() + " " + word()),
                                    "gold": mostly([mostly("Zentra")]),
                                    **({rng.choice(strings): junk()} if rng.random() < 0.1 else {})}))
                     for i in range(rng.randrange(1, 4))]
            answers = self.answers(lines)
            brands = self.write("brands.json", encode(mostly(catalog)))
            # A real UTF-8 stream: StringIO would accept text that a terminal cannot.
            out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
            err = io.StringIO()
            with self.subTest(case=number):
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = main(["--answers", answers, "--brands", brands, "--resamples", "100"]
                                + (["--json"] if number % 2 else []))
                    out.flush()
                self.assertIn(code, (0, 2), err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())
                self.assertNotIn("invalid input (", err.getvalue())  # the last-resort handler
                codes.append(code)
        self.assertGreater(codes.count(0), 50)
        self.assertGreater(codes.count(2), 50)


class GoodInputStillWorks(InputCase):
    def test_valid_small_file_exits_zero(self) -> None:
        code, out, err = self.run_cli(self.answers([row()]), self.brands())
        self.assertEqual(code, 0, err)
        self.assertTrue(out.startswith("decision: "))


if __name__ == "__main__":
    unittest.main()
