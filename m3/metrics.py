"""Classification and service ranking metrics; ranks start at one."""

from __future__ import annotations

import numpy as np


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(labels.sum())
    if positives == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    ranked = labels[order].astype(bool)
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    cumulative = np.cumsum(ranked)[ends]
    precision = cumulative / (ends + 1)
    recalled = np.diff(np.r_[0, cumulative]) / positives
    return float(np.sum(precision * recalled))


def _f1(labels, probabilities, threshold):
    predicted = probabilities >= threshold
    tp = float(((predicted == 1) & (labels == 1)).sum())
    fp = float(((predicted == 1) & (labels == 0)).sum())
    fn = float(((predicted == 0) & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate(y, root, p=None, q=None, threshold=None):
    """Select a threshold on validation only. Joint hits include missed alarms."""
    if p is None and q is None:
        raise ValueError("Supply risk or ranking predictions")
    valid = (y == 1) & (root >= 0)
    result = {"n": len(y), "positive": int(y.sum()), "root_n": int(valid.sum())}
    if p is not None:
        if (
            p.shape != y.shape
            or not np.isfinite(p).all()
            or not np.isin(y, [0, 1]).all()
        ):
            raise ValueError("Invalid risk scores or labels")
        if threshold is None:
            threshold = max(np.linspace(0.05, 0.95, 91), key=lambda t: _f1(y, p, t))
        alarms = p >= threshold
        tp = int(alarms[y == 1].sum())
        result.update(
            ap=average_precision(y, p),
            threshold=float(threshold),
            accuracy=float((alarms == y).mean()),
            precision=tp / max(1, int(alarms.sum())),
            recall=tp / max(1, int(y.sum())),
            f1=_f1(y, p, threshold),
            fpr=float(alarms[y == 0].mean()) if (y == 0).any() else None,
        )
    if q is not None and valid.any():
        if (
            q.ndim != 2
            or len(q) != len(y)
            or not np.isfinite(q).all()
            or root[valid].max() >= q.shape[1]
        ):
            raise ValueError("Invalid service scores or labels")
        ranks = (q[valid] >= q[valid, root[valid]][:, None]).sum(1)
        result["mrr"] = float(np.mean(1 / ranks))
        for k in (1, 3, 5):
            result[f"hit{k}"] = float(np.mean(ranks <= k))
            if p is not None:
                result[f"alarm_root{k}"] = float(np.mean(alarms[valid] & (ranks <= k)))
    return result
