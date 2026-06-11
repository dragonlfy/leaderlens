"""LeaderLens: validity-aware, provenance-tracked ranking audit for forecasting
benchmarks.

A reference implementation of the paper *"Leaderboards Are Materialized Views:
Validity-Aware, Provenance-Tracked Ranking Audit for Forecasting Benchmarks."*

It treats a leaderboard as a materialized view ``L = pi gamma sigma(S)`` over a
prediction store and exposes three audit behaviours as the three coordinate
homomorphisms of one validity-lineage-resampling (VLR) semiring:

  * **validity pushdown** (``h_V``)   -- refuse ill-defined cells (Sec. V),
  * **ranking stability** (``h_M``)   -- bootstrap top-1 confidence, aggregation
    robustness and false-prosperity intervals (Sec. VI),
  * **incremental maintenance** (``h_L``) -- re-derive only affected cells (Sec. VII).
"""

from . import (
    aggregation,
    incremental,
    metrics,
    semiring,
    stability,
    store,
    synthetic,
    view,
)
from .metrics import CATALOGUE, POINTWISE, STRUCTURAL, Metric
from .stability import StabilityReport, stability as run_stability
from .store import PredictionRecord, PredictionStore
from .view import Cell, Leaderboard, materialize

__version__ = "0.1.0"

__all__ = [
    "PredictionRecord",
    "PredictionStore",
    "Metric",
    "CATALOGUE",
    "STRUCTURAL",
    "POINTWISE",
    "materialize",
    "Leaderboard",
    "Cell",
    "run_stability",
    "StabilityReport",
    "aggregation",
    "incremental",
    "metrics",
    "semiring",
    "stability",
    "store",
    "synthetic",
    "view",
    "__version__",
]
