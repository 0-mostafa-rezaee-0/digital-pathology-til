"""Agreement measures: cell matching, Dice, rank correlation, ICC and patient-level bootstrap."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def match_points(pred, truth, radius):
    """One-to-one matching of points within `radius`. Returns index arrays (pred, truth).

    Solved as an assignment problem, so the result does not depend on the order of the points.
    """
    pred, truth = np.asarray(pred, float).reshape(-1, 2), np.asarray(truth, float).reshape(-1, 2)
    if len(pred) == 0 or len(truth) == 0:
        return np.empty(0, int), np.empty(0, int)
    near = cKDTree(pred).query_ball_point(truth, radius)
    if not any(near):
        return np.empty(0, int), np.empty(0, int)
    big = 1e6
    rows = [t for t, n in enumerate(near) if n]
    cols = sorted({p for n in near for p in n})
    d = np.linalg.norm(truth[rows][:, None] - pred[cols][None], axis=2)
    cost = np.where(d <= radius, d, big)
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] < big
    return np.array(cols)[c[ok]], np.array(rows)[r[ok]]


def f1(tp, n_pred, n_true):
    return 2 * tp / (n_pred + n_true) if n_pred + n_true else float("nan")


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else float("nan")


def icc21(x, y):
    """ICC(2,1): two-way random effects, absolute agreement, single measurement (Shrout and Fleiss)."""
    m = np.c_[np.asarray(x, float), np.asarray(y, float)]
    n, k = m.shape
    grand = m.mean()
    msr = k * ((m.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((m.mean(0) - grand) ** 2).sum() / (k - 1)
    sse = ((m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + grand) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def bootstrap(fn, n, reps=2000, seed=0, level=0.95):
    """Percentile interval of fn(index array), resampling the n independent units (patients or slides)."""
    rng = np.random.default_rng(seed)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(reps)], float)
    v = v[np.isfinite(v)]
    a = (1 - level) / 2
    return float(np.quantile(v, a)), float(np.quantile(v, 1 - a))
