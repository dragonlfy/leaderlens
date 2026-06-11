"""Planted-ranking synthetic control (paper Section VIII-G, Q6).

The real-data flip admits a sceptical reading: maybe the structural metric set
merely rewards the inductive bias of continuous-time models.  To separate
"the flip is a true signal the audit recovers" from "the metric set favours a
model class", we build a synthetic benchmark whose ground-truth ordering is
fixed *by construction* and carries no architecture label.

Construction.  We draw irregularly sampled ground-truth series
``y = low(t) + H(t)`` where ``low`` is a trend + slow-seasonal component and
``H`` is a small high-frequency component carrying the curvature / turning-point
/ spectral *structure*.  We then define ``K = 6`` synthetic predictors
``S_1, ..., S_K``, each emitting

    yhat_j = low(t) + g_j * H(t) + l_j * E_low(t) + sigma0 * noise .

Two knobs dissociate the error families (this is the paper's ``beta`` / ``sigma``
pair, instantiated so the two axes are cleanly orthogonal):

  * ``g_j`` is the **structure-preservation fraction** (the paper's
    ``1 - smoothing strength``).  A small ``g_j`` is heavy smoothing: it
    suppresses the high-frequency structure ``H`` and thus the curvature,
    turning-point and spectral scores.  ``g`` increasing in ``j`` makes
    ``S_K`` the best structural predictor.

  * ``l_j`` is the **point-error** knob, applied through a *low-frequency*
    error basis ``E_low`` whose second difference is ~0.  It therefore moves
    MSE/MAE while being almost invisible to the higher-order metrics, so the
    point order can be planted independently of the structural order.  ``l``
    increasing in ``j`` makes ``S_1`` the best point predictor.

The broadband ``sigma0`` is held *fixed* across predictors so the structural
metrics' noise floor is a constant offset that does not by itself create an
ordering.  The flip ``MSE top-1 = S_1`` / ``structural top-1 = S_K`` is thus a
property installed in the data-generating process, independent of any model
identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .store import PredictionRecord, PredictionStore


@dataclass
class PlantedConfig:
    """Parameters of the planted-ranking generator.

    The defaults reproduce a clean, well-separated flip across all four
    structural metrics with comfortable margins.
    """

    n_series: int = 300
    series_len: int = 24
    n_seeds: int = 5
    n_predictors: int = 6
    # structure-preservation g_j (increasing -> S_K best structure).
    structure_preservation: Tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    # point-error l_j on a low-frequency basis (increasing -> S_1 best MSE).
    point_error: Tuple[float, ...] = (0.04, 0.088, 0.136, 0.184, 0.232, 0.28)
    noise: float = 0.025  # sigma0, fixed across predictors
    curvature_amp: float = 0.10  # amplitude A of the structural component H
    curvature_freq: float = 11.0  # frequency of H (cycles over the window)
    lowfreq_err_freq: float = 0.5  # frequency of the point-error basis E_low
    ill_posed_fraction: float = 0.0  # rho: fraction of series masked to H_eff<=2
    null_regime: bool = False  # if True, all g_j = 1 (no structural divergence)
    relabel: Optional[Tuple[int, ...]] = None  # permutation of the g assignment
    # Optional per-model borderline support: the chosen predictor has its
    # higher-order (structural) support removed on a fraction of otherwise
    # well-posed series, so its structural cell is *admitted on the full
    # sample* (coverage just above c_min) yet *refused on resamples* whose
    # admitted count nu_b falls below n_min.  This is the regime that
    # separates the honest gamma^K from the bolt-on gamma^perp; it leaves
    # every other predictor at full support.  Defaults keep it disabled.
    borderline_model: Optional[int] = None
    borderline_fraction: float = 0.0


def _low(t: np.ndarray) -> np.ndarray:
    """Low-frequency content: trend + slow seasonal (preserved by everyone)."""
    return 1.5 * t + np.sin(2 * np.pi * 1.5 * t)


def build_planted_store(
    config: PlantedConfig, seed: int = 0
) -> Tuple[PredictionStore, dict]:
    """Generate a planted-ranking prediction store.

    Returns ``(store, meta)`` where ``meta`` records the planted point and
    structural orders (by model name) for scoring recovery.
    """
    rng = np.random.default_rng(seed)
    K = config.n_predictors
    T = config.series_len

    g = np.array(config.structure_preservation[:K], dtype=float)
    if config.null_regime:
        g = np.ones(K)  # no structural divergence -> point & structure coincide
    l = np.array(config.point_error[:K], dtype=float)

    # relabel moves the structure-preserver role onto a different predictor
    # while keeping the predictor *names* S1..SK fixed.
    if config.relabel is not None:
        g = g[np.array(config.relabel)]

    model_names = [f"S{j + 1}" for j in range(K)]
    store = PredictionStore()

    n_ill = int(round(config.ill_posed_fraction * config.n_series))
    ill_series = set(rng.choice(config.n_series, size=n_ill, replace=False).tolist())

    # series on which the borderline model loses its higher-order support
    border_series: set = set()
    if config.borderline_model is not None and config.borderline_fraction > 0:
        well_posed = [i for i in range(config.n_series) if i not in ill_series]
        n_border = int(round(config.borderline_fraction * len(well_posed)))
        if n_border:
            border_series = set(
                int(x) for x in rng.choice(well_posed, size=n_border, replace=False)
            )

    for i in range(config.n_series):
        t = np.linspace(0, 1, T)
        low = _low(t)
        H = config.curvature_amp * np.sin(
            2 * np.pi * config.curvature_freq * t + rng.uniform(0, 2 * np.pi)
        )
        y = low + H + 0.01 * rng.standard_normal(T)
        # per-series low-frequency error basis (near-zero second difference)
        e_low = np.sin(2 * np.pi * config.lowfreq_err_freq * t + rng.uniform(0, 2 * np.pi))

        if i in ill_series:
            mask = np.zeros(T, dtype=int)
            mask[rng.choice(T, size=2, replace=False)] = 1  # H_eff = 2
        else:
            keep_p = rng.uniform(0.7, 1.0)
            mask = (rng.random(T) < keep_p).astype(int)
            if mask.sum() < 5:  # keep higher-order metrics defined on good series
                mask[:] = 1

        # the borderline model's thin mask on selected well-posed series
        thin_mask = None
        if i in border_series:
            thin_mask = np.zeros(T, dtype=int)
            thin_mask[rng.choice(T, size=2, replace=False)] = 1  # H_eff = 2

        for j in range(K):
            pred_clean = low + g[j] * H + l[j] * e_low
            m_j = mask
            if thin_mask is not None and j == config.borderline_model:
                m_j = thin_mask
            for s in range(config.n_seeds):
                yhat = pred_clean + config.noise * rng.standard_normal(T)
                store.add(
                    PredictionRecord(
                        model=model_names[j],
                        dataset="synthetic",
                        seed=s,
                        series=i,
                        mask=m_j,
                        target=y,
                        prediction=yhat,
                    )
                )

    # planted truth on the well-posed regime: best MSE = smallest l,
    # best structure = largest g.
    point_order = [model_names[j] for j in np.argsort(l)]
    struct_order = [model_names[j] for j in np.argsort(-g)]
    meta = {
        "model_names": model_names,
        "planted_point_top1": point_order[0],
        "planted_struct_top1": struct_order[0],
        "planted_point_order": point_order,
        "planted_struct_order": struct_order,
        "g": g,
        "l": l,
        "null_regime": config.null_regime,
        "ill_posed_fraction": config.ill_posed_fraction,
        "borderline_model": (
            model_names[config.borderline_model]
            if config.borderline_model is not None
            else None
        ),
    }
    return store, meta


def kendall_tau(order_a: List[str], order_b: List[str]) -> float:
    """Kendall-tau rank correlation between two orderings of the same items."""
    items = list(order_a)
    rank_a = {x: i for i, x in enumerate(order_a)}
    rank_b = {x: i for i, x in enumerate(order_b)}
    n = len(items)
    concordant = discordant = 0
    for i in range(n):
        for k in range(i + 1, n):
            x, y = items[i], items[k]
            sa = np.sign(rank_a[x] - rank_a[y])
            sb = np.sign(rank_b[x] - rank_b[y])
            if sa * sb > 0:
                concordant += 1
            elif sa * sb < 0:
                discordant += 1
    total = n * (n - 1) / 2
    return (concordant - discordant) / total if total else 1.0
