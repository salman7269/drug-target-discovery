import numpy as np
import pytest

from drug_target import evaluation as ev


def test_auc_on_separable_scores():
    assert ev.roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert ev.roc_auc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_auc_with_all_ties_is_a_coin_flip():
    assert ev.roc_auc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_auc_with_one_class_present():
    assert ev.roc_auc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9])) == 0.5


def test_auc_matches_a_direct_pairwise_count():
    rng = np.random.default_rng(5)
    labels = rng.integers(0, 2, size=60)
    scores = rng.normal(size=60)
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives)
    expected = wins / (positives.size * negatives.size)
    assert ev.roc_auc(labels, scores) == pytest.approx(expected, abs=1e-9)


def test_ndcg_rewards_the_ideal_order():
    relevances = np.array([2, 1, 0, 0])
    ideal = np.array([4.0, 3.0, 2.0, 1.0])
    assert ev.ndcg_at_k(relevances, ideal, k=4) == pytest.approx(1.0)
    assert ev.ndcg_at_k(relevances, -ideal, k=4) < 1.0


def test_ndcg_is_zero_when_nothing_is_relevant():
    assert ev.ndcg_at_k(np.array([0, 0, 0]), np.array([3.0, 2.0, 1.0]), k=3) == 0.0


def test_ndcg_respects_the_cutoff():
    relevances = np.array([0, 0, 0, 2])
    scores = np.array([4.0, 3.0, 2.0, 1.0])
    assert ev.ndcg_at_k(relevances, scores, k=2) == 0.0
    assert ev.ndcg_at_k(relevances, scores, k=4) > 0.0


def test_average_precision_known_value():
    # Relevant items land at ranks 1 and 3: (1/1 + 2/3) / 2
    relevances = np.array([1, 0, 1])
    scores = np.array([3.0, 2.0, 1.0])
    assert ev.average_precision(relevances, scores) == pytest.approx((1.0 + 2 / 3) / 2)


def test_hits_at_k_counts_graded_relevance():
    relevances = np.array([2, 0, 1, 0])
    scores = np.array([4.0, 3.0, 2.0, 1.0])
    assert ev.hits_at_k(relevances, scores, k=2) == pytest.approx(0.5)
    assert ev.hits_at_k(relevances, scores, k=4) == pytest.approx(0.5)


def test_grouped_metrics_skip_groups_with_nothing_relevant():
    # First group has no relevant candidate and is excluded; the second ranks
    # its relevant candidate top, so the reported mean is that group's 1.0.
    labels = np.array([0, 0, 1, 0])
    scores = np.array([1.0, 2.0, 4.0, 3.0])
    result = ev.grouped_ranking_metrics(labels, scores, groups=[2, 2])
    assert result["groups"] == 1
    assert result["ndcg@10"] == pytest.approx(1.0)


def test_grouped_metrics_average_over_groups():
    # One perfect slate, one inverted slate, averaged.
    labels = np.array([1, 0, 0, 1])
    scores = np.array([2.0, 1.0, 2.0, 1.0])
    result = ev.grouped_ranking_metrics(labels, scores, groups=[2, 2])
    assert result["groups"] == 2
    assert 0.0 < result["ndcg@10"] < 1.0


def test_grouped_metrics_on_an_entirely_irrelevant_slate():
    result = ev.grouped_ranking_metrics(np.zeros(4), np.arange(4.0), groups=[4])
    assert result["groups"] == 0
    assert result["ndcg@10"] == 0.0
