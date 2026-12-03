import pytest

from src.evaluator import retrieval_metrics


def test_metrics_calculate_precision_recall_mrr_and_ndcg() -> None:
    metrics = retrieval_metrics(["wrong", "hit", "also-hit"], {"hit", "also-hit"}, 3)

    assert metrics["precision@3"] == pytest.approx(2 / 3)
    assert metrics["recall@3"] == 1
    assert metrics["hit_rate@3"] == 1
    assert metrics["mrr"] == 0.5
    assert metrics["ndcg@3"] < 1


def test_metrics_handle_no_relevant_items_and_invalid_k() -> None:
    assert retrieval_metrics(["a"], set(), 2)["recall@2"] == 0
    with pytest.raises(ValueError, match="positive"):
        retrieval_metrics([], set(), 0)
