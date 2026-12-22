"""Evaluation metrics and the Diebold-Mariano test."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def diebold_mariano(y_true, p_a, p_b, h: int = 1) -> tuple[float, float]:
    """DM test on squared error with a Newey-West (Bartlett) HAC variance.

    Returns (statistic, two-sided p-value). Negative statistic means ``p_a``
    has lower squared error than ``p_b``.
    """
    y = np.asarray(y_true, float)
    d = (y - np.asarray(p_a, float)) ** 2 - (y - np.asarray(p_b, float)) ** 2
    T = len(d)
    dbar = d.mean()
    lags = max(h - 1, 0)
    gamma0 = np.mean((d - dbar) ** 2)
    var = gamma0
    for k in range(1, lags + 1):
        gk = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        var += 2 * (1 - k / (lags + 1)) * gk
    if var <= 0:
        return 0.0, 1.0
    stat = dbar / np.sqrt(var / T)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def score(y_true, p) -> dict[str, float]:
    y = np.asarray(y_true, int)
    p = np.asarray(p, float)
    clim = y.mean() * (1 - y.mean())
    brier = brier_score_loss(y, p)
    return {
        "n": int(len(y)),
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier),
        "bss": float(1 - brier / clim) if clim > 0 else np.nan,
        "ap": float(average_precision_score(y, p)),
    }


def f1_at(y_true, p, threshold: float) -> dict[str, float]:
    y = np.asarray(y_true, int)
    pred = (np.asarray(p, float) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": float(f1_score(y, pred, zero_division=0))}


def best_f1_threshold(y_true, p, grid: np.ndarray) -> float:
    """F1-optimal threshold on the given (already resolved) predictions.

    Vectorised over the grid; ties go to the lowest threshold.
    """
    y = np.asarray(y_true, int).astype(bool)
    p = np.asarray(p, float)
    grid = np.asarray(grid, float)
    pred = p[None, :] >= grid[:, None]
    tp = (pred & y).sum(1)
    fp = (pred & ~y).sum(1)
    fn = (~pred & y).sum(1)
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(grid[int(np.argmax(f1))])
