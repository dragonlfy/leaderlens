# LeaderLens

**Leaderboards are materialized views.** This is a reference implementation of
*"Leaderboards Are Materialized Views: Validity-Aware, Provenance-Tracked
Ranking Audit for Forecasting Benchmarks."* It treats a forecasting
leaderboard not as a table of numbers but as a **view** `L = π γ σ(S)` over a
prediction store `S` — and then does what databases have always done to views:
track validity, track provenance, and maintain them incrementally.

The payoff is an audit that can say three things a normal leaderboard cannot:

1. **"This cell is undefined."** A metric that needs three observations to be
   computable is a *typed partial function*; on a series with two observations
   it returns a typed null `⊥`, never a silently-imputed number.
2. **"This winner is an artifact of the operator."** The published #1 often
   depends on whether you aggregated ranks by mean, median, Borda, Copeland, or
   Schulze. LeaderLens reports the winner's robustness across that whole family.
3. **"This winner is an artifact of the sample."** Hierarchical bootstrap
   confidence, computed *honestly* — re-checking the admission floor inside
   every resample rather than once, up front.

> **Scope.** This repository reproduces the paper's fully self-contained
> **planted-ranking control (Q6)** — a synthetic benchmark whose ground-truth
> ranking is fixed by construction. The real-data experiments in the paper run
> the *same* code over private clinical and climate prediction logs; to
> reproduce those you supply your own prediction store (see
> [Bring your own data](#bring-your-own-data)).

---

## The one-minute version

A leaderboard reports, per (model, dataset, metric), an aggregate score. Three
things silently go wrong:

| Failure | What a normal leaderboard does | What LeaderLens does |
|---|---|---|
| The metric is undefined on some series | imputes / drops silently | refuses the cell with a typed null and a reason |
| The winner depends on the aggregation rule | hides the choice | reports robustness `α` over an operator family |
| The winner depends on the exact sample | bootstraps naively | reports honest confidence `γ^K` and a fragility rate |

These three correspond exactly to the three coordinates of the paper's **VLR
semiring** `K = V × L × M` (Validity × Lineage × resampling-Multiplicity), and
to the three projection homomorphisms `h_V`, `h_L`, `h_M`.

---

## Install

```bash
git clone <your-fork-url> leaderlens
cd leaderlens
pip install -e .
```

The core depends only on **NumPy**. Python 3.10+.

```bash
pip install -e ".[dev]"   # adds pytest for the test suite
```

## Quickstart

```python
from leaderlens import CATALOGUE, STRUCTURAL, materialize, aggregation as agg
from leaderlens.metrics import MSE
from leaderlens.stability import stability
from leaderlens.synthetic import PlantedConfig, build_planted_store

# 1. a prediction store with a ground-truth ranking baked in
store, meta = build_planted_store(PlantedConfig(), seed=0)
dataset = store.datasets[0]

# 2. materialize the validity-aware leaderboard view
board = materialize(store, CATALOGUE, coverage_floor=0.5, sample_floor=30)

# 3. read the rankings — they flip
def order(metrics):
    models, mat = board.value_matrix(dataset, [m.name for m in metrics])
    return [models[i] for i in agg.ordering(agg.per_metric_ranks(mat), "mean")]

print(order([MSE]))      # ['S1', 'S2', 'S3', 'S4', 'S5', 'S6']  -> point winner S1
print(order(STRUCTURAL)) # ['S6', 'S5', 'S4', 'S3', 'S2', 'S1']  -> structural winner S6

# 4. audit the structural winner's stability
report = stability(board, dataset, [m.name for m in STRUCTURAL], n_resamples=2000)
print(report.claimed_winner, report.alpha, report.gamma)
```

Then run the two scripts:

```bash
python examples/quickstart.py
python examples/planted_ranking_demo.py   # the full Q6 walkthrough, six panels
```

## Reproducing the planted-ranking control

`examples/planted_ranking_demo.py` is the centrepiece. It constructs a
synthetic benchmark whose ranking is installed in the data-generating process
and carries **no model-architecture label**, so it separates *"the audit
recovers a real signal"* from *"the structural metrics merely flatter a model
class."*

Each predictor `S_j` emits

```
ŷ_j = low(t) + g_j · H(t) + l_j · E_low(t) + σ₀ · noise
```

with two deliberately **orthogonal** knobs:

- `g_j` — the **structure-preservation** fraction (the paper's `1 − smoothing`).
  Larger `g_j` keeps more of the high-frequency component `H`, so `g` increasing
  in `j` makes `S_K` the best **structural** predictor.
- `l_j` — a **point-error** applied on a *low-frequency* basis `E_low` whose
  second difference is ≈ 0. It moves MSE/MAE while staying nearly invisible to
  curvature / turning-point / spectral metrics, so `l` increasing in `j` makes
  `S_1` the best **point** predictor.

The broadband `σ₀` is held *fixed* across predictors so the structural metrics'
noise floor is a constant offset that cannot by itself create an ordering. The
flip — `MSE top-1 = S_1`, `structural top-1 = S_K` — is therefore a property of
the construction, not of any estimator.

The demo prints six panels:

| Panel | Claim demonstrated |
|---|---|
| **A** | the flip: MSE top-1 ≠ structural top-1 |
| **B** | every structural metric separates `S_K … S_1` monotonically |
| **C** | the audit recovers the plant (Kendall-`τ` = 1, rec@1 = ✓) |
| **D** | validity pushdown refuses ill-posed structural cells |
| **E** | the **null control**: with `g_j ≡ 1` there is no flip |
| **F** | honest `γ^K` vs bolt-on `γ^⊥`, and the fragility rate it exposes |

Panel **E** is the discipline that keeps the result honest: when the generative
divergence is switched off, the pipeline does **not** manufacture a flip.

## How the paper maps onto the code

| Paper | Module | What lives there |
|---|---|---|
| Prediction store `S`, effective horizon `H_eff` (Eq. 1) | `store.py` | `PredictionRecord`, `PredictionStore` |
| Typed partial metrics, demand `λ_μ`, predicate `φ_μ` (Eqs. 2–3, Table III) | `metrics.py` | `Metric`, the catalogue, `STRUCTURAL` set |
| VLR semiring `K = V×L×M`, homomorphisms (Def. 1, Prop. 1) | `semiring.py` | `VLR`, `h_V` / `h_L` / `h_M` |
| Cell admission, refusal `⊥`, the view `L = π γ σ(S)` (Eqs. 4–6) | `view.py` | `Cell`, `Leaderboard`, `materialize`, `compute_cell` |
| Validity pushdown (Theorem 1, Algorithm 1) | `view.py` | `compute_cell` (σ_φ pushed below γ) |
| Rank aggregation family `F`, robustness `α` (Eqs. 7–8) | `aggregation.py` | `per_metric_ranks`, `FAMILY`, `ordering` |
| Honest bootstrap `γ^K`, Hájek reweighting, false prosperity (Eqs. 9–13, Thms 2–3) | `stability.py` | `stability`, `StabilityReport` |
| Incremental audit `Aff(δ)`, cost model (Eq. 15, Theorem 4, Prop. 2) | `incremental.py` | `Change`, `affected_cells`, `incremental_audit` |
| Planted-ranking control (Section VIII-G, Q6) | `synthetic.py` | `build_planted_store`, `PlantedConfig` |

## The three audit axes in a bit more depth

**Validity (`h_V`).** A metric `μ` carries a horizon demand `λ_μ` and is valid on
a series only when `H_eff(i) ≥ λ_μ`. `compute_cell` pushes that selection
*below* the aggregation (Theorem 1): the metric is evaluated only on its domain,
which is both a correctness guarantee and a strict work reduction. A cell that
clears neither the coverage floor `c_min` nor the sample floor `n_min` is
**refused** — returned as a typed null with a human-readable reason — instead of
contributing a number computed from too little support.

**Operators (`h_M`, robustness).** The published winner is `argmin_m Ψ(m)` for
*some* rank-aggregation operator `Ψ`. LeaderLens evaluates the whole family
`F = {mean, median, geo-mean, Borda, Copeland, Schulze}` and reports
`α` = the fraction of `F` that agrees on the winner. `α = 1` is an unambiguous
result; `α` near `1/|F|` is a social-choice coin-flip dressed up as a ranking.

**Resampling (`h_M`, confidence).** Top-1 confidence `γ` is the bootstrap
probability that the claimed winner stays #1. The subtlety the paper insists on:
validity must be re-checked *inside every resample*. The honest `γ^K` refuses a
cell on any resample whose admitted count `ν_b` drops below `n_min`; the bolt-on
`γ^⊥` prefilters once and then treats every resample as fully admitted. When a
winner's support is thin, `γ^⊥` quietly counts resamples on which that winner's
cell should never have been admitted. `StabilityReport.winner_refusal_rate`
reports exactly that hidden fraction.

## Bring your own data

The audit is data-agnostic — it consumes a `PredictionStore`. To run it on real
runs, populate the store with one record per (model, dataset, seed, series):

```python
from leaderlens import PredictionRecord, PredictionStore, materialize, CATALOGUE

store = PredictionStore()
store.add(PredictionRecord(
    model="my-model",
    dataset="my-dataset",
    seed=0,
    series=12,
    mask=observation_mask,   # 1 = observed, 0 = missing; sets H_eff
    target=y_true,           # shape (T,)
    prediction=y_hat,        # shape (T,)
))
# ... add the rest ...

board = materialize(store, CATALOGUE, coverage_floor=0.5, sample_floor=30)
```

Everything downstream — refusal, robustness, honest confidence, incremental
maintenance — then works unchanged.

## Project layout

```
leaderlens/
├── leaderlens/
│   ├── store.py         # prediction store S, effective horizon
│   ├── metrics.py       # typed partial metrics + catalogue (Table III)
│   ├── semiring.py      # VLR semiring K = V x L x M, homomorphisms
│   ├── view.py          # validity-aware materialization, refusal
│   ├── aggregation.py   # rank-aggregation operator family F
│   ├── stability.py     # honest bootstrap, robustness, false prosperity
│   ├── incremental.py   # affected-set maintenance, cost model
│   └── synthetic.py     # planted-ranking control (Q6)
├── examples/
│   ├── quickstart.py
│   └── planted_ranking_demo.py
└── tests/               # metrics, view, semiring, stability, incremental
```

## Running the tests

```bash
pip install -e ".[dev]"
pytest -q
```

The suite checks the typed-partial-function contract, validity-pushdown refusal,
the VLR homomorphism laws (Proposition 1), incremental-vs-full agreement
(Theorem 4), and the planted flip / null control.

## Citation

If you use this code, please cite the paper. **Fill in the author and venue
details for your submission:**

```bibtex
@inproceedings{leaderlens,
  title     = {Leaderboards Are Materialized Views: Validity-Aware,
               Provenance-Tracked Ranking Audit for Forecasting Benchmarks},
  author    = {TODO: Author Names},
  booktitle = {TODO: Venue},
  year      = {TODO}
}
```

## License

Released under the MIT License — see [LICENSE](LICENSE).

## Disclaimer

This is a **reference implementation** meant to make the paper's claims
inspectable and reproducible, not a production benchmarking service. The
synthetic control is deterministic given its seed; the real-data numbers in the
paper depend on prediction logs that are not redistributed here.
