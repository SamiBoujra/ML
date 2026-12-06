"""Combining two calibrated class distributions (Phase 2, architectures D and E).

All inputs are probability matrices (N, C) that are already temperature-scaled. See docs/phase2_hybrid.md.
"""

from __future__ import annotations

import numpy as np

from .evaluation import EPS, fit_temperature, nll, softmax


def entropy(P: np.ndarray) -> np.ndarray:
    """H(p) = -sum_c p_c log p_c per row (nats)."""
    return -(P * np.log(np.clip(P, EPS, None))).sum(1)


def linear_pool(Pa: np.ndarray, Pb: np.ndarray, w: float) -> np.ndarray:
    return w * Pa + (1 - w) * Pb


def loglinear_logits(Pa: np.ndarray, Pb: np.ndarray, w: float) -> np.ndarray:
    """w log Pa + (1 - w) log Pb: logits of the weighted product of experts (before T_D)."""
    return w * np.log(np.clip(Pa, EPS, None)) + (1 - w) * np.log(np.clip(Pb, EPS, None))


def select(Pa: np.ndarray, Pb: np.ndarray, use_a: np.ndarray) -> np.ndarray:
    """Row i from Pa where use_a[i], else from Pb."""
    return np.where(use_a[:, None], Pa, Pb)


def fit_linear(Pa, Pb, y, grid=np.linspace(0, 1, 51)) -> float:
    """w minimising validation NLL of the linear pool."""
    return float(min(grid, key=lambda w: nll(linear_pool(Pa, Pb, w), y)))


def fit_loglinear(Pa, Pb, y, grid=np.linspace(0, 1, 51)) -> tuple[float, float]:
    """(w, T_D): w on the grid with T_D re-fitted for each w; minimises validation NLL."""
    best = None
    for w in grid:
        z = loglinear_logits(Pa, Pb, w)
        T = fit_temperature(z, y)
        v = nll(softmax(z, T), y)
        if best is None or v < best[0]:
            best = (v, float(w), T)
    return best[1], best[2]


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """P(score of a positive > score of a negative), ties count 1/2 (Mann-Whitney U / (n_pos n_neg))."""
    score = np.asarray(score, float)
    pos = np.asarray(positive, bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):                       # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
