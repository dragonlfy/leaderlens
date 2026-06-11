"""Metrics as typed partial functions (paper Section III-B).

A metric is conventionally typed as a *total* function ``mu : R^T x R^T -> R``.
The paper argues this typing is wrong: a curvature metric reads the second
difference of the trajectory and is *undefined* (not merely noisy) when fewer
than three target points exist.  We therefore type a metric as a **partial
function** whose domain is governed by its horizon demand ``lambda_mu``::

    lambda_mu = d(mu) + 1          for difference-based metrics
    lambda_mu = ceil(2 * b)        for a spectral metric of analysis band b

and the per-series validity predicate (Eq. 3) is::

    phi_mu(i) = 1[ H_eff(i) >= lambda_mu ].

Outside its domain a metric returns the typed null ``None`` (the ``BOT`` of the
paper) rather than a number.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

# Lower-is-better is the convention throughout: every metric returns an
# *error* (so the per-metric order ``<`` of Eq. (7) is the natural one).


@dataclass(frozen=True)
class Metric:
    """A typed partial metric.

    Parameters
    ----------
    name:
        Human-readable identifier used as a leaderboard column.
    family:
        One of ``pointwise``, ``range``, ``slope``, ``curvature``,
        ``turning-point``, ``spectral`` (informational; used for grouping).
    horizon_demand:
        ``lambda_mu`` of Eq. (2): the minimum effective horizon on which the
        metric is statistically defined.
    fn:
        The pointwise evaluator ``fn(y_obs, yhat_obs) -> float``.  It is only
        ever called on series that satisfy the validity predicate, so it may
        assume ``len(y_obs) >= horizon_demand``.
    """

    name: str
    family: str
    horizon_demand: int
    fn: Callable[[np.ndarray, np.ndarray], float]

    def is_valid_on(self, effective_horizon: int) -> bool:
        """Validity predicate ``phi_mu(i)`` (Eq. 3)."""
        return effective_horizon >= self.horizon_demand

    def evaluate(self, y_obs: np.ndarray, yhat_obs: np.ndarray) -> Optional[float]:
        """Evaluate the metric, returning ``None`` (typed null) off-domain."""
        if len(y_obs) < self.horizon_demand:
            return None
        return float(self.fn(np.asarray(y_obs, float), np.asarray(yhat_obs, float)))


# --------------------------------------------------------------------------
# Concrete metric evaluators.  Each assumes its horizon demand is satisfied.
# --------------------------------------------------------------------------

def _mse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean((y - yhat) ** 2))


def _mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))


def _mase(y: np.ndarray, yhat: np.ndarray) -> float:
    # Mean absolute scaled error using the in-sample naive (lag-1) scale.
    denom = np.mean(np.abs(np.diff(y)))
    denom = denom if denom > 1e-12 else 1e-12
    return float(np.mean(np.abs(y - yhat)) / denom)


def _slope_err(y: np.ndarray, yhat: np.ndarray) -> float:
    # First-difference (slope) error: how well the prediction tracks change.
    return float(np.mean((np.diff(y) - np.diff(yhat)) ** 2))


def _curvature_err(y: np.ndarray, yhat: np.ndarray) -> float:
    # Second-difference (curvature) error.
    return float(np.mean((np.diff(y, 2) - np.diff(yhat, 2)) ** 2))


def _turning_point_err(y: np.ndarray, yhat: np.ndarray) -> float:
    # Disagreement rate of the *sign* of the second difference: i.e. whether
    # the prediction puts a turning point where the target has one.
    sy = np.sign(np.diff(y, 2))
    sh = np.sign(np.diff(yhat, 2))
    if len(sy) == 0:
        return 0.0
    return float(np.mean(sy != sh))


def _spectral_band_err(y: np.ndarray, yhat: np.ndarray, band: int = 2) -> float:
    # Error in the power carried by the high-frequency band.  Structure that
    # smoothing destroys lives here.  Requires >= 2*band samples (Nyquist).
    n = len(y)
    fy = np.abs(np.fft.rfft(y)) ** 2
    fh = np.abs(np.fft.rfft(yhat)) ** 2
    # use the top `band` frequency bins (excluding DC) as the analysis band
    hi = slice(max(1, len(fy) - band), len(fy))
    py = fy[hi].sum() / max(n, 1)
    ph = fh[hi].sum() / max(n, 1)
    return float((py - ph) ** 2)


# --------------------------------------------------------------------------
# The metric catalogue (paper Table III).
# --------------------------------------------------------------------------

MSE = Metric("MSE", "pointwise", 1, _mse)
MAE = Metric("MAE", "pointwise", 1, _mae)
MASE = Metric("MASE", "range", 2, _mase)
SLOPE = Metric("slope", "slope", 2, _slope_err)
CURVATURE = Metric("curvature", "curvature", 3, _curvature_err)
TURNING_POINT = Metric("turning-point", "turning-point", 3, _turning_point_err)
SPECTRAL = Metric("spectral", "spectral", 4, lambda y, h: _spectral_band_err(y, h, band=2))

#: The full catalogue used in the paper's experiments.
CATALOGUE: list[Metric] = [MSE, MAE, MASE, SLOPE, CURVATURE, TURNING_POINT, SPECTRAL]

#: The structural metric set ``{slope, curvature, turning-point, spectral}``.
STRUCTURAL: list[Metric] = [SLOPE, CURVATURE, TURNING_POINT, SPECTRAL]

#: The conventional point-error set.
POINTWISE: list[Metric] = [MSE, MAE]


def by_name(name: str) -> Metric:
    """Look up a catalogue metric by name."""
    for m in CATALOGUE:
        if m.name == name:
            return m
    raise KeyError(name)
