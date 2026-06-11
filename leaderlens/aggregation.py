"""Rank-aggregation operators (paper Section VI-A).

A leaderboard collapses the per-metric rank matrix ``{r_{d,mu}(m)}`` (Eq. 7)
into a single ranking with a rank-aggregation operator ``Psi``.  The published
winner is ``argmin_m Psi(m)``.  The central problem the paper raises is that
the winner depends on *which* ``Psi`` is chosen -- an Arrow-style social-choice
decision that leaderboards leave implicit.  We therefore expose a whole
*family* ``F`` and report robustness across it (Eq. 8).

Each operator takes a rank matrix ``R`` (rows = models, cols = metrics; entry
= rank with 1 = best) and returns an ordering of model indices (best first).
"""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np


def per_metric_ranks(values: np.ndarray) -> np.ndarray:
    """Compute the rank matrix from a value matrix (Eq. 7), lower-is-better.

    ``values`` has rows = models, cols = metrics, with ``np.nan`` for refused
    cells.  A model with a refused cell on a metric receives the worst
    (largest) rank on that metric, computed only among the models that *are*
    defined there, so refusal never silently helps a model.
    """
    n_models, n_metrics = values.shape
    ranks = np.full_like(values, np.nan, dtype=float)
    for c in range(n_metrics):
        col = values[:, c]
        defined = ~np.isnan(col)
        order = np.argsort(col[defined], kind="mergesort")
        # rank 1..k for the defined entries
        defined_idx = np.where(defined)[0]
        rk = np.empty(defined.sum())
        rk[order] = np.arange(1, defined.sum() + 1)
        ranks[defined_idx, c] = rk
        # undefined entries get the worst rank + 1
        ranks[~defined, c] = defined.sum() + 1
    return ranks


# --------------------------------------------------------------------------
# Score-based operators (return a per-model score, lower = better).
# --------------------------------------------------------------------------

def _mean(ranks: np.ndarray) -> np.ndarray:
    return ranks.mean(axis=1)


def _median(ranks: np.ndarray) -> np.ndarray:
    return np.median(ranks, axis=1)


def _geomean(ranks: np.ndarray) -> np.ndarray:
    return np.exp(np.mean(np.log(ranks), axis=1))


def _borda_scores(ranks: np.ndarray) -> np.ndarray:
    # Borda points = (n_models - rank); summed across metrics; higher better.
    n_models = ranks.shape[0]
    points = (n_models - ranks).sum(axis=1)
    return -points  # negate so lower = better, matching the others


# --------------------------------------------------------------------------
# Pairwise (Condorcet) operators.
# --------------------------------------------------------------------------

def _pairwise_wins(ranks: np.ndarray) -> np.ndarray:
    """``wins[a, b]`` = number of metrics on which model a outranks model b."""
    n_models, n_metrics = ranks.shape
    wins = np.zeros((n_models, n_models))
    for a in range(n_models):
        for b in range(n_models):
            if a == b:
                continue
            wins[a, b] = np.sum(ranks[a] < ranks[b])
    return wins


def _copeland_scores(ranks: np.ndarray) -> np.ndarray:
    wins = _pairwise_wins(ranks)
    n = ranks.shape[0]
    score = np.zeros(n)
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            if wins[a, b] > wins[b, a]:
                score[a] += 1
            elif wins[a, b] < wins[b, a]:
                score[a] -= 1
    return -score  # higher Copeland is better -> negate


def _schulze_scores(ranks: np.ndarray) -> np.ndarray:
    """Schulze beatpath method; returns a lower-is-better score."""
    wins = _pairwise_wins(ranks)
    n = ranks.shape[0]
    # strongest-path strengths
    p = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a != b and wins[a, b] > wins[b, a]:
                p[a, b] = wins[a, b]
    for i in range(n):
        for a in range(n):
            if a == i:
                continue
            for b in range(n):
                if b == i or b == a:
                    continue
                p[a, b] = max(p[a, b], min(p[a, i], p[i, b]))
    # Schulze winner count: number of opponents a beats on strongest path
    score = np.array([np.sum(p[a] > p[:, a]) for a in range(n)], dtype=float)
    return -score  # more beaten opponents = better -> negate


# A score-producing operator: rank matrix -> per-model score (lower = better).
ScoreOperator = Callable[[np.ndarray], np.ndarray]

#: The aggregation family ``F`` used in the paper's experiments.
FAMILY: Dict[str, ScoreOperator] = {
    "mean": _mean,
    "median": _median,
    "geo-mean": _geomean,
    "Borda": _borda_scores,
    "Copeland": _copeland_scores,
    "Schulze": _schulze_scores,
}


def ordering(ranks: np.ndarray, operator: str) -> np.ndarray:
    """Return the model ordering (indices, best first) under an operator."""
    scores = FAMILY[operator](ranks)
    return np.argsort(scores, kind="mergesort")


def winner(ranks: np.ndarray, operator: str) -> int:
    """Return the winning model index ``argmin_m Psi(m)``."""
    return int(ordering(ranks, operator)[0])
