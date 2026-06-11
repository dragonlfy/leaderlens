"""Metrics are typed partial functions: they must refuse off their domain."""

import numpy as np

from leaderlens.metrics import (
    CATALOGUE,
    CURVATURE,
    MSE,
    MASE,
    SLOPE,
    SPECTRAL,
    STRUCTURAL,
    TURNING_POINT,
    by_name,
)


def test_horizon_demands_match_catalogue():
    # Table III of the paper.
    assert MSE.horizon_demand == 1
    assert MASE.horizon_demand == 2
    assert SLOPE.horizon_demand == 2
    assert CURVATURE.horizon_demand == 3
    assert TURNING_POINT.horizon_demand == 3
    assert SPECTRAL.horizon_demand == 4


def test_validity_predicate_is_threshold_on_effective_horizon():
    # phi_mu(i) = 1[H_eff(i) >= lambda_mu]  (Eq. 3)
    assert CURVATURE.is_valid_on(3)
    assert not CURVATURE.is_valid_on(2)
    assert MSE.is_valid_on(1)
    assert not MSE.is_valid_on(0)


def test_metric_returns_none_off_domain():
    # A length-2 observation cannot support a curvature (2nd-difference) metric.
    y = np.array([1.0, 2.0])
    yhat = np.array([1.1, 1.9])
    assert CURVATURE.evaluate(y, yhat) is None
    # ... but MSE is defined on it.
    assert MSE.evaluate(y, yhat) is not None


def test_pointwise_metrics_are_nonnegative_and_zero_on_perfect():
    y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    assert MSE.evaluate(y, y) == 0.0
    assert by_name("MAE").evaluate(y, y) == 0.0


def test_structural_set_membership():
    names = {m.name for m in STRUCTURAL}
    assert names == {SLOPE.name, CURVATURE.name, TURNING_POINT.name, SPECTRAL.name}
    assert MSE not in STRUCTURAL


def test_catalogue_names_unique_and_resolvable():
    names = [m.name for m in CATALOGUE]
    assert len(names) == len(set(names))
    for m in CATALOGUE:
        assert by_name(m.name) is m
