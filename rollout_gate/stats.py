"""Paired comparison over prompt clusters.

Answers that were sampled from the same prompt are not independent, so the
per-answer differences are first averaged within each prompt, and the
interval is taken over prompts. The interval is a percentile bootstrap with
a fixed seed, so a run is reproducible.
"""

import random
from typing import Dict, List, Sequence, Tuple


def cluster_means(diffs_by_prompt: Dict[str, List[float]]) -> List[float]:
    """One mean per prompt, in sorted prompt order (deterministic)."""
    means = []
    for prompt_id in sorted(diffs_by_prompt):
        values = diffs_by_prompt[prompt_id]
        means.append(sum(values) / len(values))
    return means


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return sum(values) / len(values)


def bootstrap_interval(
    cluster_values: Sequence[float],
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 7,
) -> Tuple[float, float]:
    """Percentile bootstrap CI for the mean of cluster values."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if resamples < 100:
        raise ValueError("use at least 100 resamples")
    n = len(cluster_values)
    if n == 0:
        raise ValueError("no clusters to bootstrap")
    if all(v == cluster_values[0] for v in cluster_values):
        return (float(cluster_values[0]), float(cluster_values[0]))
    rng = random.Random(seed)
    stats = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += cluster_values[rng.randrange(n)]
        stats.append(total / n)
    stats.sort()
    alpha = (1 - confidence) / 2
    lo_idx = int(alpha * resamples)
    hi_idx = min(resamples - 1, int((1 - alpha) * resamples) - 1)
    return (stats[lo_idx], stats[hi_idx])
