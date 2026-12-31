"""Metrics for both tasks."""

from __future__ import annotations

import numpy as np


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC, ties averaged. Returns 0.5 when one class is absent."""
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    positives = labels > 0.5
    n_pos = int(positives.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=float)
    ranks[order] = np.arange(1, scores.size + 1, dtype=float)

    # Average ranks within tied score groups.
    sorted_scores = scores[order]
    start = 0
    for end in range(1, scores.size + 1):
        if end == scores.size or sorted_scores[end] != sorted_scores[start]:
            if end - start > 1:
                ranks[order[start:end]] = ranks[order[start:end]].mean()
            start = end

    rank_sum = ranks[positives].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def accuracy(labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> float:
    labels = np.asarray(labels).reshape(-1) > 0.5
    predicted = np.asarray(probabilities).reshape(-1) >= threshold
    return float((labels == predicted).mean())


def dcg(relevances: np.ndarray, k: int) -> float:
    relevances = np.asarray(relevances, dtype=float)[:k]
    if relevances.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, relevances.size + 2))
    return float(((2.0**relevances - 1.0) * discounts).sum())


def ndcg_at_k(relevances: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    """Graded nDCG for one ranked list. Returns 0.0 when nothing is relevant."""
    relevances = np.asarray(relevances, dtype=float)
    order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
    ideal = dcg(np.sort(relevances)[::-1], k)
    if ideal <= 0.0:
        return 0.0
    return dcg(relevances[order], k) / ideal


def hits_at_k(relevances: np.ndarray, scores: np.ndarray, k: int = 5) -> float:
    """Fraction of the top k that is relevant at all (grade >= 1)."""
    relevances = np.asarray(relevances)
    order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")[:k]
    if order.size == 0:
        return 0.0
    return float((relevances[order] >= 1).mean())


def average_precision(relevances: np.ndarray, scores: np.ndarray) -> float:
    """Binary AP, treating grade >= 1 as relevant."""
    relevances = np.asarray(relevances) >= 1
    order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
    ordered = relevances[order]
    total = int(ordered.sum())
    if total == 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for position, is_relevant in enumerate(ordered, start=1):
        if is_relevant:
            hits += 1
            precision_sum += hits / position
    return float(precision_sum / total)


def grouped_ranking_metrics(
    labels: np.ndarray, scores: np.ndarray, groups: list[int], k: int = 10
) -> dict[str, float]:
    """Average the ranking metrics over groups, each group weighted equally.

    A group with no relevant candidate contributes nothing and is excluded, so a
    slate of all-zero labels cannot quietly drag the mean toward zero.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    ndcgs, aps, hits = [], [], []
    offset = 0
    for size in groups:
        chunk_labels = labels[offset : offset + size]
        chunk_scores = scores[offset : offset + size]
        offset += size
        if chunk_labels.size == 0 or int((chunk_labels >= 1).sum()) == 0:
            continue
        ndcgs.append(ndcg_at_k(chunk_labels, chunk_scores, k=k))
        aps.append(average_precision(chunk_labels, chunk_scores))
        hits.append(hits_at_k(chunk_labels, chunk_scores, k=5))

    if not ndcgs:
        return {f"ndcg@{k}": 0.0, "map": 0.0, "hits@5": 0.0, "groups": 0}
    return {
        f"ndcg@{k}": float(np.mean(ndcgs)),
        "map": float(np.mean(aps)),
        "hits@5": float(np.mean(hits)),
        "groups": len(ndcgs),
    }
