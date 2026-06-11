"""LeaderLens quickstart.

A 60-second tour of the library on the planted-ranking synthetic control:

    1. build a prediction store,
    2. materialize a validity-aware leaderboard view,
    3. read off the point vs structural rankings (the flip),
    4. run the stability operator (robustness, confidence, fragility).

Run with::

    python examples/quickstart.py
"""

from leaderlens import CATALOGUE, STRUCTURAL, aggregation as agg, materialize
from leaderlens.metrics import MSE
from leaderlens.stability import stability
from leaderlens.synthetic import PlantedConfig, build_planted_store


def ordering(board, dataset, metrics, operator="mean"):
    """Model names, best first, under a rank-aggregation operator."""
    models, matrix = board.value_matrix(dataset, [m.name for m in metrics])
    ranks = agg.per_metric_ranks(matrix)
    return [models[i] for i in agg.ordering(ranks, operator)]


def main():
    # 1. a synthetic prediction store with a ground-truth ranking baked in.
    store, meta = build_planted_store(PlantedConfig(), seed=0)
    dataset = store.datasets[0]
    print(f"store: {len(store)} records, models={store.models}, dataset={dataset!r}")

    # 2. materialize the leaderboard view L = pi gamma sigma(S).
    board = materialize(store, CATALOGUE, coverage_floor=0.5, sample_floor=30)

    # 3. the flip: best point predictor is not the best structural predictor.
    point = ordering(board, dataset, [MSE])
    structural = ordering(board, dataset, STRUCTURAL)
    print(f"\nMSE ranking        : {point}")
    print(f"structural ranking : {structural}")
    print(f"flip               : {point[0]} (point) vs {structural[0]} (structural)")

    # 4. stability of the structural top-1 under hierarchical resampling.
    report = stability(
        board,
        dataset,
        [m.name for m in STRUCTURAL],
        operator="mean",
        n_resamples=2000,
        seed=0,
    )
    print(f"\nclaimed structural winner : {report.claimed_winner}")
    print(f"alpha (robustness over F) : {report.alpha:.2f}")
    print(f"gamma^K  (honest)         : {report.gamma:.3f}")
    print(f"gamma^perp (bolt-on)      : {report.gamma_naive:.3f}")


if __name__ == "__main__":
    main()
