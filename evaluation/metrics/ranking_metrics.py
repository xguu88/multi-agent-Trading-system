from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Hashable


def precision_at_k(ranked: Sequence[Hashable], relevant: Iterable[Hashable], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    relevant_set = set(relevant)
    return sum(item in relevant_set for item in ranked[:k]) / k


def recall_at_k(ranked: Sequence[Hashable], relevant: Iterable[Hashable], k: int) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        return 1.0 if not ranked[:k] else 0.0
    return len(set(ranked[:k]) & relevant_set) / len(relevant_set)


def hit_rate_at_k(ranked: Sequence[Hashable], relevant: Iterable[Hashable], k: int) -> float:
    return float(bool(set(ranked[:k]) & set(relevant)))


def ndcg_at_k(ranked: Sequence[Hashable], relevance: Mapping[Hashable, float], k: int) -> float:
    def dcg(values: Sequence[float]) -> float:
        return sum((2 ** value - 1) / math.log2(index + 2) for index, value in enumerate(values))

    actual = [float(relevance.get(item, 0.0)) for item in ranked[:k]]
    ideal = sorted((float(value) for value in relevance.values()), reverse=True)[:k]
    ideal_score = dcg(ideal)
    return dcg(actual) / ideal_score if ideal_score else 1.0


def ranking_metrics(ranked: Sequence[Hashable], relevance: Mapping[Hashable, float], ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, float]:
    relevant = {item for item, grade in relevance.items() if grade > 0}
    result: dict[str, float] = {}
    for k in ks:
        result[f"precision_at_{k}"] = precision_at_k(ranked, relevant, k)
        result[f"recall_at_{k}"] = recall_at_k(ranked, relevant, k)
        result[f"hit_rate_at_{k}"] = hit_rate_at_k(ranked, relevant, k)
        result[f"ndcg_at_{k}"] = ndcg_at_k(ranked, relevance, k)
    return result
