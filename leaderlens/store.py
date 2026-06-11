"""The prediction store ``S(m, d, s, i, o, y, yhat)``.

This module implements the base relation that every benchmark actually
produces but discards: the saved predictions.  A leaderboard is then a
materialized view over this relation (see :mod:`leaderlens.view`).

Reference: paper Section III-A, Eq. (1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np


@dataclass(frozen=True)
class PredictionRecord:
    """One scored forecast: a single tuple of the prediction store.

    Attributes
    ----------
    model, dataset, seed, series:
        The composite key ``(m, d, s, i)``.
    mask:
        Observation mask ``o in {0, 1}^T`` of the forecast window.
    target:
        (Masked) targets ``y in R^T``.
    prediction:
        Predictions ``yhat in R^T``.
    """

    model: str
    dataset: str
    seed: int
    series: int
    mask: np.ndarray
    target: np.ndarray
    prediction: np.ndarray

    def __post_init__(self) -> None:
        mask = np.asarray(self.mask)
        target = np.asarray(self.target, dtype=float)
        prediction = np.asarray(self.prediction, dtype=float)
        if not (mask.shape == target.shape == prediction.shape):
            raise ValueError(
                "mask, target and prediction must share the same shape; got "
                f"{mask.shape}, {target.shape}, {prediction.shape}"
            )
        if mask.ndim != 1:
            raise ValueError("records are 1-D forecast windows")
        # store normalised arrays (dataclass is frozen -> use object.__setattr__)
        object.__setattr__(self, "mask", mask.astype(int))
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "prediction", prediction)

    @property
    def key(self) -> tuple[str, str, int, int]:
        """The composite key ``(m, d, s, i)`` of the tuple."""
        return (self.model, self.dataset, self.seed, self.series)

    @property
    def effective_horizon(self) -> int:
        """Effective horizon ``H_eff(i) = sum_t o_{i,t}`` (Eq. 1).

        The number of target points actually scored.  This is the quantity
        that decides whether a metric is even *defined* on the tuple.
        """
        return int(self.mask.sum())

    def observed(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(y_obs, yhat_obs)`` restricted to observed positions.

        The temporal ordering of the observed points is preserved, which is
        what finite-difference (slope / curvature / turning-point) and
        spectral metrics require.
        """
        idx = self.mask.astype(bool)
        return self.target[idx], self.prediction[idx]


class PredictionStore:
    """An in-memory prediction store: a collection of :class:`PredictionRecord`.

    The store is the base ``K``-relation of the audit.  It is deliberately a
    thin wrapper around a list of records so that the relational view in
    :mod:`leaderlens.view` stays explicit and easy to read.
    """

    def __init__(self, records: Iterable[PredictionRecord] | None = None) -> None:
        self._records: list[PredictionRecord] = list(records or [])

    # -- construction ----------------------------------------------------
    def add(self, record: PredictionRecord) -> None:
        self._records.append(record)

    def extend(self, records: Iterable[PredictionRecord]) -> None:
        self._records.extend(records)

    # -- relational accessors -------------------------------------------
    def __iter__(self) -> Iterator[PredictionRecord]:
        return iter(self._records)

    def __len__(self) -> int:
        return len(self._records)

    @property
    def models(self) -> list[str]:
        return sorted({r.model for r in self._records})

    @property
    def datasets(self) -> list[str]:
        return sorted({r.dataset for r in self._records})

    @property
    def seeds(self) -> list[int]:
        return sorted({r.seed for r in self._records})

    def select(
        self,
        *,
        model: str | None = None,
        dataset: str | None = None,
        seed: int | None = None,
        series: int | None = None,
    ) -> list[PredictionRecord]:
        """Relational selection ``sigma`` over the key attributes."""
        out = self._records
        if model is not None:
            out = [r for r in out if r.model == model]
        if dataset is not None:
            out = [r for r in out if r.dataset == dataset]
        if seed is not None:
            out = [r for r in out if r.seed == seed]
        if series is not None:
            out = [r for r in out if r.series == series]
        return list(out)

    def series_ids(self, dataset: str) -> list[int]:
        return sorted({r.series for r in self._records if r.dataset == dataset})

    def effective_horizons(self, dataset: str) -> np.ndarray:
        """Per-series effective horizons of a dataset (one value per series)."""
        seen: dict[int, int] = {}
        for r in self._records:
            if r.dataset == dataset and r.series not in seen:
                seen[r.series] = r.effective_horizon
        return np.array([seen[i] for i in sorted(seen)], dtype=int)
