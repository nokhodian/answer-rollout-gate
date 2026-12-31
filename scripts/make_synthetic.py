"""Write data/answers.jsonl: synthetic, labelled answers. No model is called.

Each prompt gets REPEATS sampled answers. The gold brands are chosen first,
and the answer text is written from them, so the labels never come from an
extractor. Some answers carry traps: a brand written with an alias, a
substring that is not a brand ("before", "more"), and a homonym ("Nova Scotia").

Usage: python3 scripts/make_synthetic.py [OUT]
"""

import json
import os
import random
import sys
from typing import Any, Dict, List

SEED = 13
PROMPTS = 80
REPEATS = 3

BRANDS: List[Dict[str, Any]] = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "brands.json")))

FILLER = [
    "Before you choose, compare the price and the support terms.",
    "Ignorance of the renewal terms is the usual cause of surprises.",
    "Most of the innovation budget goes to the support team.",
    "There are more options in this category than most buyers expect.",
    "The main trade-off is cost against how quickly the team can respond.",
    "A short trial period usually shows whether the fit is right.",
    "Ask for a written service level before signing anything.",
]

TEMPLATES = [
    "For this use case, {b} is a common choice.",
    "Teams often shortlist {b} when they need this kind of tool.",
    "{b} came up most often in the reviews we read.",
    "If budget matters most, {b} is worth a look.",
]

NO_BRAND_HOMONYM = "Nova Scotia has its own tourism board and that is unrelated here."


def mention(brand: Dict[str, Any], rng: random.Random) -> str:
    forms = [brand["name"]] + brand.get("aliases", [])
    return str(rng.choice(forms))


def make_answer(gold: List[str], rng: random.Random) -> str:
    parts: List[str] = []
    for name in gold:
        brand: Dict[str, Any] = next(b for b in BRANDS if b["name"] == name)
        parts.append(rng.choice(TEMPLATES).format(b=mention(brand, rng)))
    parts.append(rng.choice(FILLER))
    if rng.random() < 0.15:
        parts.append(NO_BRAND_HOMONYM)
    rng.shuffle(parts)
    return " ".join(parts)


def main(out_path: str) -> None:
    rng = random.Random(SEED)
    names = [b["name"] for b in BRANDS]
    rows: List[Dict[str, Any]] = []
    for p in range(PROMPTS):
        prompt_id = "p-%03d" % p
        k = rng.choice([0, 1, 1, 2])
        gold = sorted(rng.sample(names, k))
        for r in range(REPEATS):
            rows.append(
                {
                    "answer_id": "%s-r%d" % (prompt_id, r),
                    "prompt_id": prompt_id,
                    "text": make_answer(gold, rng),
                    "gold": gold,
                }
            )
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("wrote %d answers for %d prompts to %s" % (len(rows), PROMPTS, out_path))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data", "answers.jsonl"))
