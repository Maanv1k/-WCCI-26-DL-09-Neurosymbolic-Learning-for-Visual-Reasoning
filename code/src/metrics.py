"""Evaluation metrics including Explanation Stability under Linguistic Perturbation (ESLP)."""

from collections import Counter
from typing import Sequence
import math


def stepwise_similarity(trace_0: Sequence[str], trace_i: Sequence[str]) -> float:
    """Compute step-wise consistency Sim(R_0, R_i) = |R_0 ∩ R_i| / |R_0| in [0, 1].

    Uses multiset (Counter) intersection so repeated symbolic operators such as
    multiple ``filter_color`` calls are accounted for accurately.
    """
    if not trace_0:
        return 1.0 if not trace_i else 0.0
    counts_0 = Counter(trace_0)
    counts_i = Counter(trace_i)
    overlap = sum((counts_0 & counts_i).values())
    return min(1.0, overlap / len(trace_0))


def compute_eslp(
    original_trace: Sequence[str],
    paraphrase_traces: Sequence[Sequence[str]],
) -> float:
    """Compute ESLP = (1 / K) * sum_{i=1}^K Sim(R_0, R_i)."""
    if not paraphrase_traces:
        return 0.0
    sims = [stepwise_similarity(original_trace, t) for t in paraphrase_traces]
    return sum(sims) / len(sims)


def summarize_scores(scores: Sequence[float]) -> dict[str, float]:
    """Return mean, variance, standard deviation, min, max, and count for a metric."""
    n = len(scores)
    if n == 0:
        return {"mean": 0.0, "variance": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "count": 0}
    mean = sum(scores) / n
    variance = sum((x - mean) ** 2 for x in scores) / n
    return {
        "mean": mean,
        "variance": variance,
        "std": math.sqrt(variance),
        "min": min(scores),
        "max": max(scores),
        "count": n,
    }


def compute_accuracy(predictions: Sequence[str], targets: Sequence[str]) -> float:
    """Compute exact-match answer accuracy in [0, 1]."""
    if not targets:
        return 0.0
    correct = sum(
        str(p).strip().lower() == str(t).strip().lower()
        for p, t in zip(predictions, targets)
    )
    return correct / len(targets)
