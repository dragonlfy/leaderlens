"""The VLR semiring K = V x L x M and its coordinate homomorphisms (Prop. 1).

A coordinate projection ``h`` is a semiring homomorphism iff it commutes with
both operations and preserves the identities:

    h(a + b) = h(a) (+) h(b),   h(a * b) = h(a) (x) h(b),
    h(0) = 0,                   h(1) = 1.
"""

import numpy as np

from leaderlens.semiring import VLR, base_annotation, lineage_vars, one, zero


def _samples():
    B = 4
    a = base_annotation("x1", valid=True, multiplicity=np.array([1, 2, 0, 1]))
    b = base_annotation("x2", valid=False, multiplicity=np.array([0, 1, 3, 2]))
    return a, b, B


def test_h_V_is_a_homomorphism():
    a, b, _ = _samples()
    # V is the Boolean semiring (OR, AND); validity is the TOP element.
    assert (a + b).h_V() == (a.h_V() or b.h_V())
    assert (a * b).h_V() == (a.h_V() and b.h_V())
    assert zero().h_V() is False
    assert one().h_V() is True


def test_h_M_is_a_homomorphism():
    a, b, _ = _samples()
    # M is (N^B, +, elementwise *).
    assert np.array_equal((a + b).h_M(), a.h_M() + b.h_M())
    assert np.array_equal((a * b).h_M(), a.h_M() * b.h_M())


def test_h_L_tracks_provenance():
    a, b, _ = _samples()
    # product lineage consumes both base indeterminates; sum keeps both monomials
    assert lineage_vars((a * b).h_L()) == {"x1", "x2"}
    assert lineage_vars((a + b).h_L()) == {"x1", "x2"}


def test_identities():
    a, _, B = _samples()
    # additive identity
    assert (a + zero(len(a.multiplicity))).h_V() == a.h_V()
    assert np.array_equal((a + zero(len(a.multiplicity))).h_M(), a.h_M())
    # multiplicative identity
    prod = a * one(len(a.multiplicity))
    assert prod.h_V() == a.h_V()
    assert np.array_equal(prod.h_M(), a.h_M())


def test_distributivity():
    a, b, B = _samples()
    c = base_annotation("x3", valid=True, multiplicity=np.array([2, 0, 1, 1]))
    left = a * (b + c)
    right = (a * b) + (a * c)
    assert left.h_V() == right.h_V()
    assert np.array_equal(left.h_M(), right.h_M())
    assert lineage_vars(left.h_L()) == lineage_vars(right.h_L())
