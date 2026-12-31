"""Rollout gate: replay stored answers through two extractors and decide.

Decision rules, in order:
1. Fewer prompt clusters than min_prompts            -> hold (never promote)
2. Overall CI entirely below zero                    -> reject
3. Any brand whose CI is entirely below zero         -> reject, naming the brand
4. Any brand seen in fewer than min_brand_prompts    -> hold (never promote)
5. Overall CI entirely above zero                    -> promote
6. Otherwise                                         -> hold
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

from .extract import Brand, BoundaryAliasExtractor, SubstringExtractor, check_utf8, load_brands
from .stats import bootstrap_interval, cluster_means, mean


@dataclass
class Answer:
    answer_id: str
    prompt_id: str
    text: str
    gold: Set[str]


@dataclass
class BrandResult:
    brand: str
    prompts: int  # prompt clusters in which the brand is gold at least once
    mean_change: float  # >0 means the candidate makes fewer wrong decisions
    ci: Tuple[float, float]


@dataclass
class ChangedAnswer:
    answer_id: str
    prompt_id: str
    text: str
    gold: List[str]
    current: List[str]
    candidate: List[str]
    fixed: List[str]  # brands the candidate gets right and the current gets wrong
    broken: List[str]  # brands the candidate gets wrong and the current gets right


@dataclass
class Report:
    decision: str
    reasons: List[str]
    current: str
    candidate: str
    answers: int
    prompts: int
    overall_mean_change: float
    overall_ci: Tuple[float, float]
    brands: List[BrandResult]
    changed: List[ChangedAnswer] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "reasons": self.reasons,
            "current": self.current,
            "candidate": self.candidate,
            "answers": self.answers,
            "prompts": self.prompts,
            "overall": {
                "mean_change": self.overall_mean_change,
                "ci95": list(self.overall_ci),
            },
            "brands": [
                {
                    "brand": b.brand,
                    "prompts": b.prompts,
                    "mean_change": b.mean_change,
                    "ci95": list(b.ci),
                }
                for b in self.brands
            ],
            "changed_answers": [c.__dict__ for c in self.changed],
        }


def load_answers(lines: Iterable[str], brand_names: Set[str]) -> List[Answer]:
    """Parse and validate JSONL rows. Every error names the line and the field."""
    lower_names = {n.lower(): n for n in brand_names}
    rows: List[Answer] = []
    seen_ids: Set[str] = set()
    for number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        where = "line %d" % number
        try:
            raw = json.loads(line)
        except ValueError as exc:
            raise ValueError("%s: invalid JSON (%s)" % (where, exc))
        except RecursionError:
            raise ValueError("%s: invalid JSON (nested too deeply)" % where)
        if not isinstance(raw, dict):
            raise ValueError("%s: row must be a JSON object" % where)
        check_utf8(raw, where)
        for key in ("answer_id", "prompt_id", "text", "gold"):
            if key not in raw:
                raise ValueError("%s: missing field '%s'" % (where, key))
        for key in ("answer_id", "prompt_id"):
            if not isinstance(raw[key], str) or not raw[key].strip():
                raise ValueError("%s: '%s' must be a non-empty string" % (where, key))
        if not isinstance(raw["text"], str):
            raise ValueError("%s: 'text' must be a string" % where)
        if not isinstance(raw["gold"], list):
            raise ValueError("%s: 'gold' must be a list of brand names" % where)
        answer_id = raw["answer_id"].strip()
        prompt_id = raw["prompt_id"].strip()
        if answer_id in seen_ids:
            raise ValueError("%s: duplicate answer_id '%s'" % (where, answer_id))
        seen_ids.add(answer_id)
        gold: Set[str] = set()
        for name in raw["gold"]:
            if not isinstance(name, str):
                raise ValueError("%s: 'gold' entries must be strings" % where)
            key = name.strip().lower()
            if key not in lower_names:
                raise ValueError("%s: gold brand '%s' is not in the catalog" % (where, name))
            gold.add(lower_names[key])
        rows.append(Answer(answer_id, prompt_id, raw["text"], gold))
    if not rows:
        raise ValueError("answers file has no rows")
    return rows


def evaluate(
    answers: Sequence[Answer],
    brands: Sequence[Brand],
    current: Any,
    candidate: Any,
    min_prompts: int = 30,
    min_brand_prompts: int = 10,
    resamples: int = 2000,
    seed: int = 7,
) -> Report:
    brand_names = [b.name for b in brands]
    overall: Dict[str, List[float]] = {}
    per_brand: Dict[str, Dict[str, List[float]]] = {b: {} for b in brand_names}
    brand_prompt_sets: Dict[str, Set[str]] = {b: set() for b in brand_names}
    changed: List[ChangedAnswer] = []

    for ans in answers:
        cur = current.extract(ans.text)
        cand = candidate.extract(ans.text)
        loss_cur = 0
        loss_cand = 0
        fixed: List[str] = []
        broken: List[str] = []
        for name in brand_names:
            is_gold = name in ans.gold
            if is_gold:
                brand_prompt_sets[name].add(ans.prompt_id)
            err_cur = int((name in cur) != is_gold)
            err_cand = int((name in cand) != is_gold)
            loss_cur += err_cur
            loss_cand += err_cand
            per_brand[name].setdefault(ans.prompt_id, []).append(float(err_cur - err_cand))
            if err_cur and not err_cand:
                fixed.append(name)
            elif err_cand and not err_cur:
                broken.append(name)
        overall.setdefault(ans.prompt_id, []).append(float(loss_cur - loss_cand))
        if cur != cand:
            changed.append(
                ChangedAnswer(
                    answer_id=ans.answer_id,
                    prompt_id=ans.prompt_id,
                    text=ans.text,
                    gold=sorted(ans.gold),
                    current=sorted(cur),
                    candidate=sorted(cand),
                    fixed=fixed,
                    broken=broken,
                )
            )

    overall_clusters = cluster_means(overall)
    prompts = len(overall_clusters)
    overall_mean = mean(overall_clusters)
    overall_ci = bootstrap_interval(overall_clusters, resamples=resamples, seed=seed)

    brand_results: List[BrandResult] = []
    for name in brand_names:
        clusters = cluster_means(per_brand[name])
        ci = bootstrap_interval(clusters, resamples=resamples, seed=seed)
        brand_results.append(
            BrandResult(
                brand=name,
                prompts=len(brand_prompt_sets[name]),
                mean_change=mean(clusters),
                ci=ci,
            )
        )

    reasons: List[str] = []
    decision = "hold"
    if prompts < min_prompts:
        reasons.append(
            "too few prompts: %d independent prompts, need %d" % (prompts, min_prompts)
        )
    else:
        if overall_ci[1] < 0:
            decision = "reject"
            reasons.append(
                "overall regression: mean change %.3f, CI [%.3f, %.3f]"
                % (overall_mean, overall_ci[0], overall_ci[1])
            )
        regressed = [b for b in brand_results if b.ci[1] < 0]
        for b in regressed:
            decision = "reject"
            reasons.append(
                "brand regression: %s mean change %.3f, CI [%.3f, %.3f]"
                % (b.brand, b.mean_change, b.ci[0], b.ci[1])
            )
        if decision != "reject":
            thin = [b for b in brand_results if b.prompts < min_brand_prompts]
            for b in thin:
                reasons.append(
                    "too few prompts for brand %s: %d, need %d"
                    % (b.brand, b.prompts, min_brand_prompts)
                )
            if thin:
                decision = "hold"
            elif overall_ci[0] > 0:
                decision = "promote"
                reasons.append(
                    "overall improvement: mean change %.3f, CI [%.3f, %.3f]"
                    % (overall_mean, overall_ci[0], overall_ci[1])
                )
            else:
                reasons.append(
                    "CI includes zero: mean change %.3f, CI [%.3f, %.3f]"
                    % (overall_mean, overall_ci[0], overall_ci[1])
                )

    return Report(
        decision=decision,
        reasons=reasons,
        current=current.name,
        candidate=candidate.name,
        answers=len(answers),
        prompts=prompts,
        overall_mean_change=overall_mean,
        overall_ci=overall_ci,
        brands=brand_results,
        changed=changed,
    )


def run_gate(
    answers_lines: Iterable[str],
    brands_raw: Iterable[Dict[str, object]],
    min_prompts: int = 30,
    min_brand_prompts: int = 10,
    resamples: int = 2000,
    seed: int = 7,
) -> Report:
    """Load data, build both extractors, and evaluate. v1 is the current."""
    brands = load_brands(brands_raw)
    answers = load_answers(answers_lines, {b.name for b in brands})
    current = SubstringExtractor(brands)
    candidate = BoundaryAliasExtractor(brands)
    return evaluate(
        answers,
        brands,
        current,
        candidate,
        min_prompts=min_prompts,
        min_brand_prompts=min_brand_prompts,
        resamples=resamples,
        seed=seed,
    )
