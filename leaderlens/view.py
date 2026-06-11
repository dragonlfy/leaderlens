"""The leaderboard as a provenance-tracked materialized view (Section III, V).

A leaderboard cell is the validity-weighted aggregate of Eq. (4)::

    C[m, d, mu] = ( sum_i phi_mu(i) * mu(y_i, yhat_i) ) / ( sum_i phi_mu(i) )

admitted only if it clears the coverage floor and the effective-sample floor
of Eq. (5); otherwise the cell is *refused* (the typed null ``REFUSED``).

``materialize`` implements Algorithm 1 (ValidityAwareMaterialize): it pushes
the validity selection ``sigma_phi`` below the aggregate ``gamma`` (Theorem 1),
so the metric ``mu`` is only ever evaluated on its domain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .metrics import Metric
from .store import PredictionRecord, PredictionStore

#: Sentinel for a refused (ill-defined) cell.  Distinct from "missing data":
#: it is the *statement* "this metric has no defined value here".
REFUSED = None


@dataclass
class Cell:
    """One leaderboard cell ``C[m, d, mu]`` with its audit annotations.

    A refused cell has ``value is None`` and a populated ``reason``.
    """

    model: str
    dataset: str
    metric: str
    value: Optional[float]
    coverage: float
    n_valid: int
    n_total: int
    reason: Optional[str] = None
    # per-instance state retained for the stability operator (Theorem 3):
    # the metric values computed once on the admitted set, plus the lineage
    # keys of the contributing tuples.
    instance_values: np.ndarray = field(default_factory=lambda: np.array([]))
    instance_keys: List[Tuple[str, str, int, int]] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return self.value is None


@dataclass
class Leaderboard:
    """A materialized leaderboard view ``L``.

    Cells are keyed by ``(model, dataset, metric)``.  This object is what the
    stability operator and incremental-maintenance routines consume.
    """

    cells: Dict[Tuple[str, str, str], Cell] = field(default_factory=dict)
    coverage_floor: float = 0.5
    sample_floor: int = 30

    def get(self, model: str, dataset: str, metric: str) -> Optional[Cell]:
        return self.cells.get((model, dataset, metric))

    def models(self, dataset: str) -> List[str]:
        return sorted({m for (m, d, _mu) in self.cells if d == dataset})

    def metrics(self, dataset: str) -> List[str]:
        return sorted({mu for (_m, d, mu) in self.cells if d == dataset})

    def datasets(self) -> List[str]:
        return sorted({d for (_m, d, _mu) in self.cells})

    def value_matrix(
        self, dataset: str, metric_names: List[str]
    ) -> Tuple[List[str], np.ndarray]:
        """Return ``(models, matrix)`` of cell values for the chosen metrics.

        Refused cells are encoded as ``np.nan``.  Rows = models, cols = metrics.
        """
        models = self.models(dataset)
        mat = np.full((len(models), len(metric_names)), np.nan)
        for r, m in enumerate(models):
            for c, mu in enumerate(metric_names):
                cell = self.get(m, dataset, mu)
                if cell is not None and not cell.refused:
                    mat[r, c] = cell.value
        return models, mat


def _instances_for(
    store: PredictionStore, model: str, dataset: str
) -> List[PredictionRecord]:
    """Instances ``I_d`` for a (model, dataset): one tuple per (series, seed).

    The validity-weighted cell of Eq. (4) averages over series (and seeds);
    we treat each (series, seed) pair as a scored instance, which is also the
    granularity the hierarchical bootstrap resamples.
    """
    return store.select(model=model, dataset=dataset)


def compute_cell(
    store: PredictionStore,
    model: str,
    dataset: str,
    metric: Metric,
    coverage_floor: float = 0.5,
    sample_floor: int = 30,
) -> Cell:
    """Materialize one cell with validity pushdown (Algorithm 1).

    The validity selection ``sigma_phi`` is applied *before* the metric is
    evaluated, so ``mu`` runs only on ``dom(mu)`` (a strict work reduction,
    Theorem 1).
    """
    records = _instances_for(store, model, dataset)
    n_total = len(records)

    # push sigma_phi below gamma: keep only instances on mu's domain.
    valid = [r for r in records if metric.is_valid_on(r.effective_horizon)]
    n_valid = len(valid)
    coverage = (n_valid / n_total) if n_total else 0.0

    # admission test (Eq. 5)
    if coverage < coverage_floor or n_valid < sample_floor:
        triggers = []
        if coverage < coverage_floor:
            triggers.append(f"coverage={coverage:.2f} < c_min={coverage_floor}")
        if n_valid < sample_floor:
            triggers.append(f"n_valid={n_valid} < n_min={sample_floor}")
        return Cell(
            model=model,
            dataset=dataset,
            metric=metric.name,
            value=REFUSED,
            coverage=coverage,
            n_valid=n_valid,
            n_total=n_total,
            reason=(
                f"insufficient valid support for lambda_mu={metric.horizon_demand} "
                f"({100 * (1 - coverage):.0f}% of series have H_eff < lambda_mu): "
                + "; ".join(triggers)
            ),
        )

    # evaluate the metric once per admitted instance (cost dominated here).
    values = np.empty(n_valid)
    keys: List[Tuple[str, str, int, int]] = []
    for k, r in enumerate(valid):
        y_obs, yhat_obs = r.observed()
        v = metric.evaluate(y_obs, yhat_obs)
        values[k] = v if v is not None else np.nan
        keys.append(r.key)

    cell_value = float(np.nanmean(values))
    return Cell(
        model=model,
        dataset=dataset,
        metric=metric.name,
        value=cell_value,
        coverage=coverage,
        n_valid=n_valid,
        n_total=n_total,
        instance_values=values,
        instance_keys=keys,
    )


def materialize(
    store: PredictionStore,
    metrics: List[Metric],
    datasets: Optional[List[str]] = None,
    coverage_floor: float = 0.5,
    sample_floor: int = 30,
) -> Leaderboard:
    """Materialize the validity-aware view ``L`` (Algorithm 1).

    Parameters mirror the paper's floors ``c_min`` and ``n_min``.
    """
    datasets = datasets if datasets is not None else store.datasets
    board = Leaderboard(coverage_floor=coverage_floor, sample_floor=sample_floor)
    for d in datasets:
        models = sorted({r.model for r in store if r.dataset == d})
        for m in models:
            for mu in metrics:
                cell = compute_cell(
                    store, m, d, mu, coverage_floor, sample_floor
                )
                board.cells[(m, d, mu.name)] = cell
    return board
