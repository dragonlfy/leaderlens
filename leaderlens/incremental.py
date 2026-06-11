"""Incremental audit (paper Section VII).

Benchmarks are not static: a new seed is added for variance, a new model is
submitted, or a new (e.g. structural) metric is introduced.  Recomputing the
whole audit each time is wasteful because most cells are unaffected.  The
lineage coordinate ``h_L`` tells us exactly which cells change.

The affected set (Eq. 15) is::

    Aff(delta) = { c in L : vars(P_c) cap X_delta != {} }  union  delta_metric

and Theorem 4 says re-deriving only ``Aff(delta)`` (leaving the rest untouched)
yields the same view as full recomputation.  :func:`incremental_audit`
implements Algorithm 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import numpy as np

from .metrics import Metric
from .store import PredictionRecord, PredictionStore
from .view import Cell, Leaderboard, compute_cell, materialize


ChangeKind = Literal["seed", "model", "metric"]


@dataclass
class Change:
    """A streaming update ``delta`` to the prediction store / metric catalogue.

    Exactly one of the three kinds, mirroring Section VII:

      * ``seed``   -- new records for one seed across (model, series),
      * ``model``  -- new records for one model across (series, seed),
      * ``metric`` -- a new column whose cells depend on existing instances
                      but a new validity predicate.
    """

    kind: ChangeKind
    records: List[PredictionRecord] | None = None  # for seed / model
    metric: Optional[Metric] = None  # for metric


def affected_cells(
    board: Leaderboard, store: PredictionStore, change: Change
) -> List[Tuple[str, str, str]]:
    """Compute ``Aff(delta)`` (Eq. 15): the cell keys a change touches.

    Because each cell's lineage polynomial ``P_c`` records exactly the base
    tuples it consumes, the affected set is the cells whose provenance
    intersects the fresh lineage variables of the change.
    """
    if change.kind == "metric":
        # a new column: all (model, dataset) cells for the new metric
        assert change.metric is not None
        out = []
        for d in store.datasets:
            models = sorted({r.model for r in store if r.dataset == d})
            for m in models:
                out.append((m, d, change.metric.name))
        return out

    assert change.records is not None
    # fresh lineage variables X_delta = the keys of the new records' cells
    touched_models = {r.model for r in change.records}
    touched_datasets = {r.dataset for r in change.records}
    out = []
    for (m, d, mu) in board.cells:
        if d in touched_datasets and m in touched_models:
            out.append((m, d, mu))
    # a new seed/model adds cells that may not yet exist: include them
    for r in change.records:
        for mu in board.metrics(r.dataset) or []:
            key = (r.model, r.dataset, mu)
            if key not in out:
                out.append(key)
    return sorted(set(out))


def incremental_audit(
    board: Leaderboard,
    store: PredictionStore,
    change: Change,
    metrics: List[Metric],
) -> Tuple[Leaderboard, List[Tuple[str, str, str]]]:
    """Apply Algorithm 2: re-derive only ``Aff(delta)``.

    Returns the updated board and the list of recomputed cell keys.  The store
    is mutated in place to include the change's new records (the caller passes
    the live store).
    """
    # 1. ingest the change into the store
    if change.records:
        store.extend(change.records)

    aff = affected_cells(board, store, change)

    metric_by_name = {m.name: m for m in metrics}
    if change.kind == "metric" and change.metric is not None:
        metric_by_name[change.metric.name] = change.metric

    # 2. recompute exactly the affected cells (validity pushdown on each)
    for (m, d, mu) in aff:
        metric = metric_by_name.get(mu)
        if metric is None:
            continue
        board.cells[(m, d, mu)] = compute_cell(
            store, m, d, metric, board.coverage_floor, board.sample_floor
        )
    return board, aff


@dataclass
class CostModel:
    """Cost-model accounting (Proposition 2)."""

    n_affected: int
    n_total: int

    @property
    def speedup(self) -> float:
        """Predicted ``Theta(|L| / |Aff(delta)|)`` speedup."""
        return (self.n_total / self.n_affected) if self.n_affected else float("inf")


def cost_model(board: Leaderboard, affected: List[Tuple[str, str, str]]) -> CostModel:
    return CostModel(n_affected=len(affected), n_total=len(board.cells))


def full_recompute(
    store: PredictionStore, metrics: List[Metric], board: Leaderboard
) -> Leaderboard:
    """Reference full recomputation, for verifying Theorem 4 / timing Q5."""
    return materialize(
        store,
        metrics,
        coverage_floor=board.coverage_floor,
        sample_floor=board.sample_floor,
    )
