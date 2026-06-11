"""The planted-ranking control: the flip is installed in the data-generating
process, the audit recovers it, and the null regime produces no flip."""

import numpy as np

from leaderlens import CATALOGUE, STRUCTURAL, aggregation as agg, materialize
from leaderlens.metrics import CURVATURE, MSE
from leaderlens.stability import stability
from leaderlens.synthetic import PlantedConfig, build_planted_store, kendall_tau


def _order(lb, dataset, metrics, operator="mean"):
    models, mat = lb.value_matrix(dataset, [m.name for m in metrics])
    ranks = agg.per_metric_ranks(mat)
    return [models[i] for i in agg.ordering(ranks, operator)]


def test_point_and_structural_orders_flip():
    store, meta = build_planted_store(PlantedConfig(), seed=0)
    d = store.datasets[0]
    lb = materialize(store, CATALOGUE)
    mse_order = _order(lb, d, [MSE])
    struct_order = _order(lb, d, STRUCTURAL)
    # the planted flip: best point predictor != best structural predictor
    assert mse_order[0] == meta["planted_point_top1"]
    assert struct_order[0] == meta["planted_struct_top1"]
    assert mse_order[0] != struct_order[0]


def test_audit_recovers_planted_structural_order():
    store, meta = build_planted_store(PlantedConfig(), seed=0)
    d = store.datasets[0]
    lb = materialize(store, CATALOGUE)
    struct_order = _order(lb, d, STRUCTURAL)
    tau = kendall_tau(struct_order, meta["planted_struct_order"])
    assert tau == 1.0  # perfect recovery on the clean regime


def test_null_regime_has_no_flip():
    store, _ = build_planted_store(PlantedConfig(null_regime=True), seed=3)
    d = store.datasets[0]
    lb = materialize(store, CATALOGUE)
    # all predictors share the structure -> point and structural top-1 coincide
    assert _order(lb, d, [MSE])[0] == _order(lb, d, STRUCTURAL)[0]


def test_relabel_tracks_generative_property_not_identity():
    # moving the structure-preserver role to a different name moves the winner
    base, base_meta = build_planted_store(PlantedConfig(), seed=0)
    perm = (5, 4, 3, 2, 1, 0)  # reverse the g assignment
    rel, rel_meta = build_planted_store(PlantedConfig(relabel=perm), seed=0)
    assert base_meta["planted_struct_top1"] != rel_meta["planted_struct_top1"]
    lb = materialize(rel, CATALOGUE)
    d = rel.datasets[0]
    struct_order = _order(lb, d, STRUCTURAL)
    assert struct_order[0] == rel_meta["planted_struct_top1"]


def test_stability_reports_aggregation_robustness():
    store, _ = build_planted_store(PlantedConfig(), seed=0)
    d = store.datasets[0]
    lb = materialize(store, CATALOGUE)
    rep = stability(lb, d, [m.name for m in STRUCTURAL], n_resamples=300, seed=0)
    assert 0.0 <= rep.alpha <= 1.0
    assert 0.0 <= rep.gamma <= 1.0
    # on the clean, well-separated regime the winner is unanimous across F
    assert rep.alpha == 1.0


def test_honest_confidence_never_exceeds_one_and_refusal_rate_bounded():
    store, _ = build_planted_store(
        PlantedConfig(n_series=80, borderline_model=5, borderline_fraction=0.40),
        seed=5,
    )
    d = store.datasets[0]
    lb = materialize(store, CATALOGUE, coverage_floor=0.5, sample_floor=228)
    rep = stability(lb, d, [CURVATURE.name], n_resamples=800, seed=0)
    # the borderline winner is refused on a positive fraction of resamples,
    # the diagnostic the bolt-on path hides.
    assert rep.winner_refusal_rate > 0.0
    assert 0.0 <= rep.winner_refusal_rate <= 1.0
