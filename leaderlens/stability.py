"""Ranking stability as a first-class query result (paper Section VI).

The published "top-1" claim is replaced by an ``(epsilon, delta)``-stability
operator that returns three things (Definition 2):

  * ``alpha``  aggregation-robustness over the operator family ``F`` (Eq. 8),
  * ``gamma``  hierarchical-bootstrap top-1 confidence (Eq. 9 / Eq. 12),
  * ``[Delta-, Delta+]``  the false-prosperity interval (Eq. 10).

Two implementation points from the paper are made executable here:

  * **Theorem 3** -- the per-instance metric values ``g_i`` are computed once
    (during :func:`leaderlens.view.materialize`); the entire bootstrap is then
    a *reweighting* of those values via the Hajek ratio estimator (Eq. 13),
    i.e. one ``B x |A|`` matrix-vector product, with *no* further metric calls.

  * **Theorem 2** -- validity and resampling do not separate.  The honest
    confidence ``gamma^K`` (Eq. 12) only counts a resample on which the cell is
    *both defined* (resample-conditional admitted count ``nu_b >= n_min``,
    Eq. 11) *and* winning.  The bolt-on ``gamma^perp`` that validity-filters
    once and then resamples the admitted values treats every resample as
    defined and is shown to overstate confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import aggregation
from .view import Leaderboard


# --------------------------------------------------------------------------
# Hierarchical bootstrap multiplicities (Eq. 9, Eq. 11).
# --------------------------------------------------------------------------

def hierarchical_multiplicities(
    instance_keys: List[Tuple[int, int]],
    n_resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a ``B x N`` multiplicity matrix for a nested (series, seed) design.

    ``instance_keys`` is the ordered list of ``(series, seed)`` pairs.  Each
    resample draws series with replacement, then seeds with replacement within
    each drawn series (paper Eq. 9).  Returns integer multiplicities stored in
    the ``M`` coordinate of the VLR semiring.
    """
    series = sorted({s for (s, _seed) in instance_keys})
    seeds_by_series: Dict[int, List[int]] = {}
    index: Dict[Tuple[int, int], int] = {}
    for j, (s, sd) in enumerate(instance_keys):
        index[(s, sd)] = j
        seeds_by_series.setdefault(s, []).append(sd)

    n = len(instance_keys)
    W = np.zeros((n_resamples, n), dtype=int)
    series_arr = np.array(series)
    for b in range(n_resamples):
        drawn_series = rng.choice(series_arr, size=len(series_arr), replace=True)
        for s in drawn_series:
            seeds = seeds_by_series[s]
            drawn_seeds = rng.choice(seeds, size=len(seeds), replace=True)
            for sd in drawn_seeds:
                W[b, index[(s, sd)]] += 1
    return W


def _instance_axis(board: Leaderboard, dataset: str) -> List[Tuple[int, int]]:
    """The shared (series, seed) instance axis of a dataset."""
    pairs = set()
    for (m, d, _mu), cell in board.cells.items():
        if d != dataset:
            continue
        for (mm, dd, seed, series) in cell.instance_keys:
            pairs.add((series, seed))
        # also include refused-cell coverage info via any model's keys
    # fall back: if all cells refused we still want the full axis -> use store?
    return sorted(pairs)


def _cell_resampled(
    cell,
    axis_index: Dict[Tuple[int, int], int],
    W: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hajek ratio estimator (Eq. 13) for one cell across all resamples.

    Returns ``(values_b, nu_b)`` where ``values_b[b]`` is the resampled cell
    value and ``nu_b[b]`` is the resample-conditional admitted count (Eq. 11).
    Pure reweighting of the precomputed ``g_i`` -- no metric evaluation.
    """
    B = W.shape[0]
    if cell is None or cell.refused or len(cell.instance_values) == 0:
        return np.full(B, np.nan), np.zeros(B, dtype=int)

    # map this cell's admitted instances onto the shared axis
    cols = np.array(
        [axis_index[(series, seed)] for (_m, _d, seed, series) in cell.instance_keys]
    )
    g = cell.instance_values  # shape (|A|,)
    w = W[:, cols]  # shape (B, |A|), the multiplicities of admitted instances

    num = w @ g  # <w_.b, g>
    den = w.sum(axis=1)  # <w_.b, 1> = resample-conditional admitted count nu_b
    nu = den  # nu_b (Eq. 11): admitted draws on this resample, comparable to n_valid
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = np.where(den > 0, num / den, np.nan)
    return vals, nu


@dataclass
class StabilityReport:
    """Output of the stability operator (Definition 2)."""

    dataset: str
    metric_set: List[str]
    operator: str
    claimed_winner: str
    gamma: float  # honest bootstrap top-1 confidence gamma^K (Eq. 12)
    gamma_naive: float  # bolt-on gamma^perp (validity as one-shot prefilter)
    alpha: float  # aggregation-robustness over F (Eq. 8)
    winner_refusal_rate: float = 0.0  # fraction of resamples with nu_b < n_min
    # for the claimed winner's cells -- the fragility the bolt-on hides.
    false_prosperity: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    # mapping model -> (Delta, Delta-, Delta+)

    @property
    def is_stable(self, epsilon: float = 0.5, delta: float = 0.5) -> bool:
        return self.alpha >= 1 - epsilon and self.gamma >= 1 - delta


def _value_matrix_from_resample(
    board: Leaderboard,
    dataset: str,
    metric_names: List[str],
    models: List[str],
    axis_index: Dict[Tuple[int, int], int],
    W: np.ndarray,
    sample_floor: int,
    enforce_floor: bool,
) -> np.ndarray:
    """Resampled value tensor of shape (B, n_models, n_metrics).

    If ``enforce_floor`` (the honest ``gamma^K`` path), a cell whose
    resample-conditional admitted count ``nu_b < n_min`` is set to nan on that
    resample (refused on the resample).  Otherwise (the bolt-on ``gamma^perp``)
    every resample is treated as defined.
    """
    B = W.shape[0]
    tensor = np.full((B, len(models), len(metric_names)), np.nan)
    for r, m in enumerate(models):
        for c, mu in enumerate(metric_names):
            cell = board.get(m, dataset, mu)
            vals, nu = _cell_resampled(cell, axis_index, W)
            if enforce_floor:
                vals = np.where(nu >= sample_floor, vals, np.nan)
            tensor[:, r, c] = vals
    return tensor


def stability(
    board: Leaderboard,
    dataset: str,
    metric_names: List[str],
    operator: str = "mean",
    n_resamples: int = 2000,
    structural_winner_for_fp: Optional[str] = None,
    seed: int = 0,
) -> StabilityReport:
    """Run the stability operator for a (dataset, metric set, operator).

    Returns a :class:`StabilityReport` with bootstrap confidence (both the
    honest ``gamma^K`` and the bolt-on ``gamma^perp``), aggregation robustness
    over the operator family, and false-prosperity intervals.
    """
    rng = np.random.default_rng(seed)
    models = board.models(dataset)
    sample_floor = board.sample_floor

    # observed ranking and claimed winner under the published operator
    _, base_values = board.value_matrix(dataset, metric_names)
    base_ranks = aggregation.per_metric_ranks(base_values)
    claimed_idx = aggregation.winner(base_ranks, operator)
    claimed = models[claimed_idx]

    # aggregation-robustness alpha over the family F (Eq. 8)
    fam = list(aggregation.FAMILY)
    wins = sum(
        1 for op in fam if models[aggregation.winner(base_ranks, op)] == claimed
    )
    alpha = wins / len(fam)

    # shared (series, seed) axis + multiplicity matrix (built once; Theorem 3)
    axis = _instance_axis(board, dataset)
    axis_index = {pair: j for j, pair in enumerate(axis)}
    W = hierarchical_multiplicities(axis, n_resamples, rng)

    # honest gamma^K: enforce the floor inside every resample
    tensor_k = _value_matrix_from_resample(
        board, dataset, metric_names, models, axis_index, W, sample_floor, True
    )
    # bolt-on gamma^perp: treat every resample as defined
    tensor_perp = _value_matrix_from_resample(
        board, dataset, metric_names, models, axis_index, W, sample_floor, False
    )

    gamma_k = _bootstrap_top1_confidence(tensor_k, operator, claimed_idx, sample_floor)
    gamma_perp = _bootstrap_top1_confidence(
        tensor_perp, operator, claimed_idx, sample_floor, count_undefined=True
    )

    # fragility diagnostic: how often is the claimed winner's cell refused
    # (nu_b < n_min) under resampling?  The bolt-on path silently keeps these.
    refusal_flags = np.zeros(W.shape[0], dtype=bool)
    for mu in metric_names:
        cell = board.get(claimed, dataset, mu)
        _, nu = _cell_resampled(cell, axis_index, W)
        refusal_flags |= nu < sample_floor
    winner_refusal_rate = float(refusal_flags.mean())

    report = StabilityReport(
        dataset=dataset,
        metric_set=list(metric_names),
        operator=operator,
        claimed_winner=claimed,
        gamma=gamma_k,
        gamma_naive=gamma_perp,
        alpha=alpha,
        winner_refusal_rate=winner_refusal_rate,
    )

    # false-prosperity intervals against the structural winner (Eq. 10)
    if structural_winner_for_fp is not None:
        report.false_prosperity = _false_prosperity(
            board, dataset, metric_names, models, axis_index, W,
            structural_winner_for_fp, sample_floor,
        )
    return report


def _bootstrap_top1_confidence(
    tensor: np.ndarray,
    operator: str,
    claimed_idx: int,
    sample_floor: int,
    count_undefined: bool = False,
) -> float:
    """Fraction of resamples on which the claimed model is the top-1 winner.

    For ``gamma^K`` (``count_undefined=False``) a resample only counts toward
    the denominator if the claimed winner's row is defined on it; the bolt-on
    ``gamma^perp`` counts every resample.
    """
    B = tensor.shape[0]
    counted = 0
    won = 0
    for b in range(B):
        values_b = tensor[b]
        # is the claimed winner defined on this resample?
        defined = not np.all(np.isnan(values_b[claimed_idx]))
        if not defined and not count_undefined:
            continue
        counted += 1
        ranks_b = aggregation.per_metric_ranks(values_b)
        if aggregation.winner(ranks_b, operator) == claimed_idx:
            won += 1
    denom = counted if counted > 0 else B
    return won / denom


def _false_prosperity(
    board: Leaderboard,
    dataset: str,
    metric_names: List[str],
    models: List[str],
    axis_index: Dict[Tuple[int, int], int],
    W: np.ndarray,
    structural_winner: str,
    sample_floor: int,
    alpha_ci: float = 0.05,
) -> Dict[str, Tuple[float, float, float]]:
    """False-prosperity gap and hierarchical-bootstrap CI (Eq. 10).

    The structural score of a model is the mean of its structural-metric cells
    after min-max normalisation across models (so heterogeneous metric scales
    are comparable).  ``Delta(m) = S(m) - S(m*_str)``; a 95% interval bounded
    away from zero is a false-prosperity verdict.
    """
    n_models = len(models)
    win_idx = models.index(structural_winner)

    # per-resample structural score per model
    B = W.shape[0]
    scores = np.full((B, n_models), np.nan)
    # precompute resampled values per (model, metric)
    resampled: Dict[Tuple[int, int], np.ndarray] = {}
    for r, m in enumerate(models):
        for c, mu in enumerate(metric_names):
            vals, nu = _cell_resampled(board.get(m, dataset, mu), axis_index, W)
            vals = np.where(nu >= sample_floor, vals, np.nan)
            resampled[(r, c)] = vals

    for b in range(B):
        col_vals = np.full((n_models, len(metric_names)), np.nan)
        for r in range(n_models):
            for c in range(len(metric_names)):
                col_vals[r, c] = resampled[(r, c)][b]
        # min-max normalise each metric column across models
        for c in range(len(metric_names)):
            col = col_vals[:, c]
            with np.errstate(invalid="ignore"):
                if np.all(np.isnan(col)):
                    continue
                lo, hi = np.nanmin(col), np.nanmax(col)
            if np.isfinite(lo) and hi > lo:
                col_vals[:, c] = (col - lo) / (hi - lo)
        with np.errstate(invalid="ignore"):
            row_all_nan = np.all(np.isnan(col_vals), axis=1)
            row_mean = np.nanmean(np.where(row_all_nan[:, None], 0.0, col_vals), axis=1)
            scores[b] = np.where(row_all_nan, np.nan, row_mean)

    out: Dict[str, Tuple[float, float, float]] = {}
    for r, m in enumerate(models):
        gap = scores[:, r] - scores[:, win_idx]
        gap = gap[np.isfinite(gap)]
        if gap.size == 0:
            continue
        lo = float(np.quantile(gap, alpha_ci / 2))
        hi = float(np.quantile(gap, 1 - alpha_ci / 2))
        out[m] = (float(np.mean(gap)), lo, hi)
    return out
