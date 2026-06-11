"""The validity-lineage-resampling (VLR) semiring (paper Section IV).

Treating validity, stability and maintenance as three separate features would
reproduce the module-stacking the paper criticises.  Instead all three are
bookkeeping over the *same* base tuples and are carried by a single annotation.

We extend the provenance-semiring framework to the direct product

    K = V x L x M

where

  * ``V`` is the Boolean validity lattice ``({BOT, TOP}, OR, AND)``,
  * ``L`` is the provenance-polynomial semiring ``N[X]`` (one indeterminate
    per base tuple), with ordinary ``+`` and ``x``, and
  * ``M`` is the resampling semiring of bootstrap-multiplicity vectors
    ``(N^B, +, elementwise-product)``.

The three audit behaviours are the three coordinate homomorphisms
``h_V``, ``h_L``, ``h_M`` (Proposition 1).

This module gives an *executable* version of the algebra so the homomorphism
property of Proposition 1 can be checked directly (see ``tests/``).  The
numeric pipeline elsewhere uses the efficient specialisations the semiring
licenses (e.g. the reweighting estimator of Theorem 3); this module is the
ground truth those specialisations are derived from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

# A provenance polynomial is represented as a dict mapping a monomial to its
# coefficient.  A monomial is a frozenset-like sorted tuple of (var, power).
Monomial = Tuple[Tuple[str, int], ...]
Polynomial = Dict[Monomial, int]


def _poly_add(a: Polynomial, b: Polynomial) -> Polynomial:
    out: Polynomial = dict(a)
    for mon, coef in b.items():
        out[mon] = out.get(mon, 0) + coef
        if out[mon] == 0:
            del out[mon]
    return out


def _mono_mul(a: Monomial, b: Monomial) -> Monomial:
    powers: Dict[str, int] = {}
    for var, p in a:
        powers[var] = powers.get(var, 0) + p
    for var, p in b:
        powers[var] = powers.get(var, 0) + p
    return tuple(sorted(powers.items()))


def _poly_mul(a: Polynomial, b: Polynomial) -> Polynomial:
    out: Polynomial = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            mon = _mono_mul(ma, mb)
            out[mon] = out.get(mon, 0) + ca * cb
            if out[mon] == 0:
                del out[mon]
    return out


@dataclass(frozen=True)
class VLR:
    """An element of the VLR semiring ``K = V x L x M``.

    Attributes
    ----------
    validity:
        Boolean (``True`` = TOP = valid).
    lineage:
        Provenance polynomial in ``N[X]`` (dict monomial -> coefficient).
    multiplicity:
        Bootstrap-multiplicity vector in ``N^B`` (a numpy int array).
    """

    validity: bool
    lineage: Polynomial = field(default_factory=dict)
    multiplicity: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))

    # -- semiring operations --------------------------------------------
    def __add__(self, other: "VLR") -> "VLR":  # the ``+`` of K = (OR, +, +)
        return VLR(
            validity=self.validity or other.validity,
            lineage=_poly_add(self.lineage, other.lineage),
            multiplicity=_add_vec(self.multiplicity, other.multiplicity),
        )

    def __mul__(self, other: "VLR") -> "VLR":  # the ``x`` of K = (AND, x, elementwise)
        return VLR(
            validity=self.validity and other.validity,
            lineage=_poly_mul(self.lineage, other.lineage),
            multiplicity=_hadamard(self.multiplicity, other.multiplicity),
        )

    # -- coordinate homomorphisms (Proposition 1) -----------------------
    def h_V(self) -> bool:
        """Validity projection ``h_V : K -> V``."""
        return self.validity

    def h_L(self) -> Polynomial:
        """Lineage projection ``h_L : K -> L``."""
        return self.lineage

    def h_M(self) -> np.ndarray:
        """Resampling-multiplicity projection ``h_M : K -> M``."""
        return self.multiplicity


def _add_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0:
        return np.array(b, dtype=int)
    if b.size == 0:
        return np.array(a, dtype=int)
    return a + b


def _hadamard(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0:
        return np.array(b, dtype=int)
    if b.size == 0:
        return np.array(a, dtype=int)
    return a * b


def zero(num_resamples: int = 0) -> VLR:
    """The additive identity ``0 = (BOT, 0, 0)`` of ``K``."""
    return VLR(False, {}, np.zeros(num_resamples, dtype=int))


def one(num_resamples: int = 0) -> VLR:
    """The multiplicative identity ``1 = (TOP, 1, 1)`` of ``K``."""
    return VLR(True, {(): 1}, np.ones(num_resamples, dtype=int))


def base_annotation(
    var: str,
    valid: bool,
    multiplicity: np.ndarray | None = None,
    num_resamples: int = 0,
) -> VLR:
    """Annotation ``kappa(t) = (v_t, x_t, w_t)`` of a base tuple ``t``.

    ``var`` is the lineage indeterminate ``x_t in X``.
    """
    if multiplicity is None:
        multiplicity = np.ones(num_resamples, dtype=int)
    return VLR(validity=valid, lineage={((var, 1),): 1}, multiplicity=np.asarray(multiplicity, int))


def lineage_vars(poly: Polynomial) -> set[str]:
    """``vars(P)``: the set of base-tuple indeterminates a polynomial consumes."""
    out: set[str] = set()
    for mon in poly:
        for var, _ in mon:
            out.add(var)
    return out
