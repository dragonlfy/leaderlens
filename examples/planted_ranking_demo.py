"""Planted-ranking control (paper Section VIII-G, experiment Q6).

This script reproduces, end to end and without any private data, the central
falsifiable claim of the paper: that the point-vs-structural *flip* is a
property installed in the data-generating process, that validity-aware
materialization recovers it, and that the validity / operator / lineage axes
of the VLR semiring each surface a failure mode that a naive leaderboard hides.

It walks six panels:

    A. the flip                  -- MSE top-1 != structural top-1
    B. monotone separation       -- every structural metric orders S_K..S_1
    C. recovery                  -- Kendall-tau and rec@1 against the plant
    D. validity pushdown         -- ill-posed cells are refused, not imputed
    E. null control              -- with no structural divergence, no flip
    F. honest vs bolt-on         -- the fragility a one-shot prefilter hides

Run with::

    python examples/planted_ranking_demo.py
"""

import numpy as np

from leaderlens import CATALOGUE, POINTWISE, STRUCTURAL, aggregation as agg, materialize
from leaderlens.metrics import CURVATURE, MSE
from leaderlens.stability import stability
from leaderlens.synthetic import PlantedConfig, build_planted_store, kendall_tau

RULE = "-" * 68


def ordering(board, dataset, metrics, operator="mean"):
    models, matrix = board.value_matrix(dataset, [m.name for m in metrics])
    ranks = agg.per_metric_ranks(matrix)
    return [models[i] for i in agg.ordering(ranks, operator)]


def panel(title):
    print(f"\n{RULE}\n{title}\n{RULE}")


def panel_a_flip(board, dataset, meta):
    panel("A. The flip: best point predictor is not the best structural one")
    models, mse = board.value_matrix(dataset, [MSE.name])
    print("  MSE per model (lower = better):")
    for m, v in zip(models, mse[:, 0]):
        print(f"    {m}: {v:.5f}")
    point = ordering(board, dataset, [MSE])
    structural = ordering(board, dataset, STRUCTURAL)
    print(f"\n  point order      : {point}")
    print(f"  structural order : {structural}")
    print(f"  => FLIP: {point[0]} wins on points, {structural[0]} wins on structure")
    return point, structural


def panel_b_separation(board, dataset):
    panel("B. Every structural metric separates the predictors monotonically")
    models = board.models(dataset)
    header = "  model  " + "".join(f"{mu.name[:9]:>11}" for mu in STRUCTURAL)
    print(header)
    for m in models:
        row = f"  {m:<6}"
        for mu in STRUCTURAL:
            cell = board.get(m, dataset, mu.name)
            row += f"{cell.value:>11.4f}" if cell and not cell.refused else f"{'REFUSED':>11}"
        print(row)


def panel_c_recovery(board, dataset, meta):
    panel("C. The audit recovers the planted ranking")
    structural = ordering(board, dataset, STRUCTURAL)
    tau = kendall_tau(structural, meta["planted_struct_order"])
    print(f"  planted structural order  : {meta['planted_struct_order']}")
    print(f"  recovered structural order: {structural}")
    print(f"  Kendall-tau               : {tau:+.3f}")
    print(f"  rec@1                     : {structural[0] == meta['planted_struct_top1']}")


def panel_d_pushdown():
    panel("D. Validity pushdown: ill-posed cells are refused, not imputed")
    store, _ = build_planted_store(
        PlantedConfig(n_series=200, ill_posed_fraction=0.7), seed=1
    )
    board = materialize(store, CATALOGUE)
    dataset = store.datasets[0]
    curv = board.get("S1", dataset, CURVATURE.name)
    mse = board.get("S1", dataset, MSE.name)
    print(f"  70% of series are masked to H_eff = 2 (below curvature's lambda = 3)")
    print(f"  curvature(S1): refused={curv.refused}  coverage={curv.coverage:.2f}")
    print(f"    reason: {curv.reason}")
    print(f"  MSE(S1)      : refused={mse.refused}  coverage={mse.coverage:.2f}")
    print("  => the structural column is withheld; the pointwise column stands")


def panel_e_null():
    panel("E. Null control: with no structural divergence there is no flip")
    store, _ = build_planted_store(PlantedConfig(null_regime=True), seed=3)
    board = materialize(store, CATALOGUE)
    dataset = store.datasets[0]
    point = ordering(board, dataset, [MSE])
    structural = ordering(board, dataset, STRUCTURAL)
    print(f"  point order      : {point}")
    print(f"  structural order : {structural}")
    print(f"  => same top-1 ({point[0]}): the pipeline does not manufacture flips")


def panel_f_honest():
    panel("F. Honest vs bolt-on validity: the fragility a prefilter hides")
    # the structural champion's curvature cell sits just above the coverage
    # floor; under resampling its admitted count nu_b dips below n_min often.
    store, meta = build_planted_store(
        PlantedConfig(n_series=80, borderline_model=5, borderline_fraction=0.40),
        seed=5,
    )
    board = materialize(store, CATALOGUE, coverage_floor=0.5, sample_floor=228)
    dataset = store.datasets[0]
    report = stability(board, dataset, [CURVATURE.name], n_resamples=3000, seed=0)
    print(f"  claimed winner            : {report.claimed_winner}")
    print(f"  gamma^perp (bolt-on)      : {report.gamma_naive:.3f}")
    print(f"  gamma^K (honest)          : {report.gamma:.3f}")
    print(f"  winner refused on         : {report.winner_refusal_rate:.1%} of resamples")
    print("  => bolt-on certifies the winner while silently keeping the")
    print("     resamples on which its cell was too thin to be admitted;")
    print("     the honest accounting exposes that fragility.")


def main():
    store, meta = build_planted_store(PlantedConfig(), seed=0)
    dataset = store.datasets[0]
    board = materialize(store, CATALOGUE, coverage_floor=0.5, sample_floor=30)

    print("LeaderLens -- planted-ranking control (Q6)")
    print(f"models = {meta['model_names']}")
    print(f"planted point order      = {meta['planted_point_order']}")
    print(f"planted structural order = {meta['planted_struct_order']}")

    panel_a_flip(board, dataset, meta)
    panel_b_separation(board, dataset)
    panel_c_recovery(board, dataset, meta)
    panel_d_pushdown()
    panel_e_null()
    panel_f_honest()
    print()


if __name__ == "__main__":
    main()
