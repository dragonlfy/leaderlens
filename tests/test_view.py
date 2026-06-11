"""The leaderboard view must refuse (typed null) rather than silently impute."""

import numpy as np

from leaderlens import materialize, CATALOGUE
from leaderlens.metrics import CURVATURE, MSE
from leaderlens.synthetic import PlantedConfig, build_planted_store
from leaderlens.view import compute_cell


def _store(**kw):
    cfg = PlantedConfig(n_series=60, n_seeds=5, **kw)
    store, meta = build_planted_store(cfg, seed=0)
    return store, meta


def test_well_posed_cells_are_admitted():
    store, _ = _store()
    lb = materialize(store, CATALOGUE)
    d = store.datasets[0]
    cell = lb.get("S1", d, MSE.name)
    assert cell is not None and not cell.refused
    assert cell.coverage == 1.0


def test_ill_posed_structural_cells_are_refused():
    # rho of the series are masked to H_eff = 2, below curvature's lambda = 3.
    store, _ = _store(ill_posed_fraction=0.7)
    lb = materialize(store, CATALOGUE)
    d = store.datasets[0]
    curv = lb.get("S1", d, CURVATURE.name)
    assert curv.refused
    assert curv.coverage < lb.coverage_floor
    # MSE (lambda = 1) still survives on the same store.
    assert not lb.get("S1", d, MSE.name).refused


def test_refusal_reason_names_triggered_floor():
    store, _ = _store(ill_posed_fraction=0.7)
    lb = materialize(store, CATALOGUE)
    d = store.datasets[0]
    reason = lb.get("S1", d, CURVATURE.name).reason
    assert "coverage" in reason and "c_min" in reason


def test_sample_floor_refuses_thin_cells():
    store, _ = _store()
    d = store.datasets[0]
    # an absurdly high sample floor refuses everything.
    cell = compute_cell(store, "S1", d, MSE, coverage_floor=0.5, sample_floor=10 ** 9)
    assert cell.refused
    assert "n_min" in cell.reason


def test_refused_cells_are_nan_in_value_matrix():
    store, _ = _store(ill_posed_fraction=0.7)
    lb = materialize(store, CATALOGUE)
    d = store.datasets[0]
    models, mat = lb.value_matrix(d, [CURVATURE.name])
    assert np.isnan(mat).all()  # every model refused on curvature here
