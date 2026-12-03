from collections.abc import Sequence
import math


def retrieval_metrics(
    retrieved: Sequence[str], relevant: set[str], k: int
) -> dict[str, float]:
    if k <= 0:
        raise ValueError("k must be positive")
    ranked = list(retrieved[:k])
    hits = [1.0 if item in relevant else 0.0 for item in ranked]
    relevant_found = sum(hits)
    reciprocal_rank = next(
        (1.0 / rank for rank, hit in enumerate(hits, start=1) if hit),
        0.0,
    )
    dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, start=1))
    ideal_hits = min(len(relevant), k)
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    return {
        f"precision@{k}": relevant_found / k,
        f"recall@{k}": relevant_found / len(relevant) if relevant else 0.0,
        f"hit_rate@{k}": 1.0 if relevant_found else 0.0,
        "mrr": reciprocal_rank,
        f"ndcg@{k}": dcg / ideal_dcg if ideal_dcg else 0.0,
    }
