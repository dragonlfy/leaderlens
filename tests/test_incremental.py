"""Incremental maintenance (Algorithm 2) must agree with full recomputation
(Theorem 4) while touching only the affected cells (Proposition 2)."""

from leaderlens import CATALOGUE, materialize
from leaderlens.incremental import (
    Change,
    affected_cells,
    cost_model,
    incremental_audit,
)
from leaderlens.synthetic import PlantedConfig, build_planted_store


def _split_off_one_seed():
    """Build a store missing seed 4, plus the held-out seed-4 records."""
    store, _ = build_planted_store(PlantedConfig(n_series=40, n_seeds=5), seed=0)
    base = type(store)()
    held = []
    for r in store:
        (held if r.seed == 4 else base.add).__call__(r) if False else None
    # explicit partition (clearer than the trick above)
    base = type(store)()
    held = []
    for r in store:
        if r.seed == 4:
            held.append(r)
        else:
            base.add(r)
    return base, held


def test_incremental_matches_full_recompute():
    base, held = _split_off_one_seed()
    board = materialize(base, CATALOGUE)
    change = Change(kind="seed", records=held)
    updated, aff = incremental_audit(board, base, change, CATALOGUE)

    # the live store now contains every record; full recompute is the oracle
    full = materialize(base, CATALOGUE)
    for key, cell in full.cells.items():
        got = updated.get(*key)
        assert got is not None
        if cell.refused:
            assert got.refused
        else:
            assert not got.refused
            assert abs(got.value - cell.value) < 1e-9


def test_affected_set_is_a_strict_subset_for_a_local_change():
    store, _ = build_planted_store(PlantedConfig(n_series=40, n_seeds=5), seed=0)
    board = materialize(store, CATALOGUE)
    d = store.datasets[0]
    # a model-scoped change touches only that model's row
    one_model = [r for r in store if r.model == "S1"][:10]
    change = Change(kind="model", records=one_model)
    aff = affected_cells(board, store, change)
    assert all(m == "S1" for (m, _d, _mu) in aff)
    assert len(aff) < len(board.cells)


def test_cost_model_speedup_is_at_least_one():
    store, _ = build_planted_store(PlantedConfig(n_series=40), seed=0)
    board = materialize(store, CATALOGUE)
    one_model = [r for r in store if r.model == "S1"][:10]
    change = Change(kind="model", records=one_model)
    aff = affected_cells(board, store, change)
    cm = cost_model(board, aff)
    assert cm.speedup >= 1.0
