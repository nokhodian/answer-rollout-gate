"""Command line: python -m rollout_gate --answers FILE --brands FILE [--json]."""

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from .gate import run_gate


def _format(report_dict: Dict[str, Any]) -> str:
    lines = [
        "decision: %s" % report_dict["decision"].upper(),
        "current: %s  candidate: %s" % (report_dict["current"], report_dict["candidate"]),
        "answers: %d  prompts: %d" % (report_dict["answers"], report_dict["prompts"]),
        "overall mean change: %.3f  CI95 [%.3f, %.3f]"
        % (
            report_dict["overall"]["mean_change"],
            report_dict["overall"]["ci95"][0],
            report_dict["overall"]["ci95"][1],
        ),
        "reasons:",
    ]
    lines += ["  - " + r for r in report_dict["reasons"]]
    lines.append("brands:")
    for b in report_dict["brands"]:
        lines.append(
            "  %-16s prompts=%-3d change=%+.3f CI95 [%+.3f, %+.3f]"
            % (b["brand"], b["prompts"], b["mean_change"], b["ci95"][0], b["ci95"][1])
        )
    lines.append("changed answers: %d" % len(report_dict["changed_answers"]))
    for c in report_dict["changed_answers"]:
        lines.append(
            "  %s (prompt %s) current=%s candidate=%s gold=%s"
            % (c["answer_id"], c["prompt_id"], c["current"], c["candidate"], c["gold"])
        )
        lines.append("    text: %s" % c["text"])
    return "\n".join(lines)


def _read_text(path: str, label: str) -> str:
    """Read a UTF-8 file; raise ValueError (not a traceback) for bad bytes."""
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except UnicodeDecodeError as exc:
        raise ValueError("%s file is not valid UTF-8 (byte offset %d)" % (label, exc.start))
    except OSError as exc:
        raise ValueError("cannot read %s file '%s': %s" % (label, path, exc.strerror or exc))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="rollout_gate")
    parser.add_argument("--answers", required=True, help="JSONL of stored answers")
    parser.add_argument("--brands", required=True, help="JSON list of {name, aliases}")
    parser.add_argument("--min-prompts", type=int, default=30)
    parser.add_argument("--min-brand-prompts", type=int, default=10)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    if args.min_prompts < 1:
        parser.error("--min-prompts must be at least 1")
    if args.min_brand_prompts < 0:
        parser.error("--min-brand-prompts must be 0 or more")
    if args.resamples < 100:
        parser.error("--resamples must be at least 100")
    try:
        brands_text = _read_text(args.brands, "brands")
        try:
            brands_raw = json.loads(brands_text)
        except ValueError as exc:
            raise ValueError("brands file is not valid JSON (%s)" % exc)
        except RecursionError:
            raise ValueError("brands file is not valid JSON (nested too deeply)")
        answers_text = _read_text(args.answers, "answers")
        report = run_gate(
            answers_text.split("\n"),  # not splitlines(): U+2028 is legal inside a JSON string
            brands_raw,
            min_prompts=args.min_prompts,
            min_brand_prompts=args.min_brand_prompts,
            resamples=args.resamples,
            seed=args.seed,
        )
    except ValueError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:  # safety net: a malformed input must never print a traceback
        print("error: invalid input (%s: %s)" % (type(exc).__name__, exc), file=sys.stderr)
        return 2
    data = report.to_dict()
    output = json.dumps(data, indent=2, ensure_ascii=False) if args.json else _format(data)
    try:
        print(output)
    except UnicodeEncodeError:
        # The terminal or pipe is not UTF-8: escape what it cannot show. JSON stays valid JSON.
        if args.json:
            print(json.dumps(data, indent=2))
        else:
            encoding = sys.stdout.encoding or "ascii"
            print(output.encode(encoding, "backslashreplace").decode(encoding))
    return 0


if __name__ == "__main__":
    sys.exit(main())
