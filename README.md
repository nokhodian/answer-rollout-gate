# answer-rollout-gate

A small rollout gate for a brand-mention extractor that runs on AI answers. It replays the same stored answers through a current and a candidate extractor, compares them pairwise and per brand, and returns `promote`, `hold` or `reject` with reasons and the exact answers whose brand mentions changed.

This is an independent prototype written as a work sample. It is not affiliated with, endorsed by, or connected to Bluefish AI or any company it names.

## The problem

Source: the public Greenhouse posting for Staff AI Engineer at Bluefish AI, https://job-boards.greenhouse.io/bluefishai/jobs/5014109008 (checked 2026-12-31). The responsibility quoted from it:

> "Incrementally scale pipelines and systems: design safe rollout plans and north star data-quality metrics to handle customer and traffic growth without impacting production."

The posting asks for "safe rollout plans and north star data-quality metrics" as pipelines and systems scale, and for evals and observability across LLM-powered products. It describes Bluefish's product as tools "to manage AI brand safety"; it does not mention brand-mention extraction or measurement. This tool is the author's reading of the rollout part of that work, not something the posting specifies: before a change to an extractor goes out, did the candidate make fewer wrong brand decisions on the same stored answers, for every brand, with enough independent evidence?

## How to run

Requires Python 3.9 or later. Standard library only, no installs.

```sh
cd answer-rollout-gate

# Regenerate the synthetic labelled answers (deterministic, seed 13). Optional:
python3 scripts/make_synthetic.py

# Run the gate on the shipped synthetic data
python3 -m rollout_gate --answers data/answers.jsonl --brands data/brands.json

# Same, as JSON
python3 -m rollout_gate --answers data/answers.jsonl --brands data/brands.json --json

# Tests (unittest, standard library)
python3 -m unittest -v tests.test_extract tests.test_stats tests.test_gate tests.test_cli tests.test_inputs
```

Exit status: `0` when the run completes (the decision is in the output, not the exit code). `2` for any invalid input: a bad JSON line, a row that is not an object, a missing or mistyped field, an unknown gold brand, a non-UTF-8 or unreadable file, any string or key holding a lone surrogate (such as `\ud83d`, half an emoji), or a bad option. The message names the line or field and never prints a traceback. If standard output cannot show a character, it is escaped.

Type check (optional, uses mypy, not a dependency of the tool):

```sh
python3 -m pip install mypy==1.11.2
python3 -m mypy --strict --python-version 3.9 rollout_gate scripts/make_synthetic.py
python3 -m mypy --python-version 3.9 rollout_gate tests scripts/make_synthetic.py
```

## Inputs

- `--brands`: a JSON list of `{"name": "...", "aliases": ["..."]}`. Names must be unique, case-insensitively.
- `--answers`: JSONL, one stored answer per line:
  `{"answer_id": "...", "prompt_id": "...", "text": "...", "gold": ["Brand", ...]}`.
  `gold` lists the brands a human labeller says the answer mentions. Every gold name must be a catalog name. Rows with a missing field, invalid JSON or a duplicate `answer_id` are rejected.

## Extractors

The tool compares two extractors. Both are deterministic and make no model call.

- **current (v1, `SubstringExtractor`)**: a brand is mentioned if its canonical name occurs anywhere in the answer as a case-insensitive substring. It has no alias table. So "Bluewren" alone is missed, and "Ora" is found inside "ignorance".
- **candidate (v2, `BoundaryAliasExtractor`)**: a brand is mentioned if any of its surface forms (name or alias) occurs as a whole word or phrase, case-insensitively. Whitespace inside a phrase matches any run of whitespace. Possessives like "Zentra's" match.

Both return canonical brand names, so an alias resolves to its brand and a brand mentioned twice counts once.

## Method

1. **Decisions per answer and brand.** For each answer and each catalog brand, the tool records whether the extractor's output agrees with the gold label. A wrong decision is an error for that brand. Per answer, the loss is the number of wrong brand decisions.
2. **Paired difference.** For each answer, the change is `loss_current - loss_candidate`. Positive means the candidate is better. The same per-brand difference is computed for each brand.
3. **Prompts are the unit of independence.** Answers sampled from the same prompt are not independent. The differences are averaged within each prompt first, and the interval is taken over prompt means. Ten repeats of one prompt count as one observation.
4. **Interval.** A percentile bootstrap over prompt means: 2000 resamples by default, 95% level, fixed seed (7), so a run is reproducible.
5. **Decision rules**, in order:
   1. Fewer than `--min-prompts` (default 30) prompts: **hold**. It never promotes on too little data.
   2. Overall interval entirely below zero: **reject**.
   3. Any brand whose interval is entirely below zero: **reject**, and the reason names the brand. This catches a regression that a good average hides.
   4. Any brand present in fewer than `--min-brand-prompts` (default 10) prompts: **hold**.
   5. Overall interval entirely above zero: **promote**.
   6. Otherwise: **hold** (the interval includes zero).

The report lists every answer whose brand set differs between the two extractors, with the exact text, the gold brands, both outputs, and which brands were fixed or broken.

## Synthetic data

`data/answers.jsonl` and `data/brands.json` are synthetic. The brands (Zentra, Bluewren Labs, Ora, Nova, Kestrel) are invented, and the answers are short template sentences. `scripts/make_synthetic.py` writes the answers from the gold labels, so the labels never come from an extractor. The sentences include the traps the tool is meant to catch: aliases such as "Bluewren", substrings such as "ignorance" and "innovation", and a homonym ("Nova Scotia").

No real model answers, no customer data and no live model call are used anywhere in this repository.

## Limits

- The gold labels are synthetic, set by the generator script, not by a human panel. Agreement with real labels is not measured here.
- The gate compares two extractors on stored answers. It does not measure production traffic, latency, cost or any effect on users.
- The extractor family is small: exact surface forms only. It does not do coreference, sentiment, negation or disambiguation. v2 still matches "Nova Scotia" as Nova, which is a known false positive that this gate reports as an error, not one it fixes.
- Per-brand evidence needs at least 10 prompts by default. Brands with rarer mentions keep the gate in **hold**. That is deliberate, but it means a small catalog is needed for a promotion.
- The percentile bootstrap is an approximation. With few prompts it can be too narrow; the minimum-prompt rules are the guard against that.
- No benchmark or accuracy figure is claimed. The numbers printed by the demo describe the synthetic file only.

## Licence

Licence: MIT (see LICENSE).
