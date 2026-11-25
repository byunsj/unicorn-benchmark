import math

import pytest

from unicorn.metrics import ranking_stats


def ndcg(ranked, gold, top_k=5):
    return ranking_stats(ranked, ranked, set(gold), top_k)["rerank_ndcg"]


def test_ndcg_perfect_and_missing():
    assert ndcg(["a", "b", "c"], ["a"]) == 1.0
    assert ndcg(["a", "b", "c"], ["z"]) == 0.0


def test_ndcg_rank_and_cutoff():
    assert ndcg(["x", "a"], ["a"]) == pytest.approx(1 / math.log2(3))
    assert ndcg(["x", "y", "a"], ["a"], top_k=2) == 0.0


def test_ndcg_multiple_gold():
    ideal = 1 + 1 / math.log2(3)
    assert ndcg(["a", "x", "b"], ["a", "b"]) == pytest.approx((1 + 0.5) / ideal)
