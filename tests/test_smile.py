"""Tests for the smile engine that turns a listed-market smile into token strike vols."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pricer.models import ewma_vol  # noqa: E402
from pricer.smile import (build_curve, curve_iv, shape_multiplier, smile_vols,  # noqa: E402
                          tenor_weights)

K_GRID = np.linspace(-0.6, 0.6, 25)


def skewed_curve(atm=0.45):
    # puts richer than calls: classic downside skew plus some convexity
    return build_curve(K_GRID, atm - 0.10 * K_GRID + 0.25 * K_GRID ** 2)


def test_build_curve_needs_both_sides_of_atm():
    assert build_curve(np.linspace(0.05, 0.5, 10), np.full(10, 0.5)) is None


def test_build_curve_removes_single_outlier():
    v = np.full(len(K_GRID), 0.5)
    v[10] = 3.0  # one bad mark
    c = build_curve(K_GRID, v)
    assert max(c[1]) == pytest.approx(0.5)


def test_flat_market_gives_flat_token_vols():
    flat = build_curve(K_GRID, np.full(len(K_GRID), 0.45))
    vols = smile_vols([70, 100, 150], 100, 0.60, [(flat, 1.0)])
    assert vols == pytest.approx([0.60, 0.60, 0.60])


def test_skew_carries_over():
    vols = smile_vols([70, 100, 130], 100, 0.60, [(skewed_curve(), 1.0)])
    assert vols[1] == pytest.approx(0.60, abs=1e-9)      # ATM unchanged
    assert vols[0] > vols[1] and vols[0] > vols[2]        # OTM put richest


def test_moneyness_scaled_by_vol_ratio():
    c = skewed_curve(atm=0.45)
    # token twice as volatile: its -0.4 log-moneyness maps to -0.2 on the reference smile
    m = shape_multiplier([(c, 1.0)], -0.4, 0.90)
    assert m == pytest.approx(curve_iv(c, -0.2) / curve_iv(c, 0.0), rel=1e-9)


def test_no_curves_means_flat():
    assert smile_vols([80, 120], 100, 0.5, []) == [0.5, 0.5]


@pytest.mark.parametrize("target,expect", [(5, [(0, 1.0)]), (200, [(2, 1.0)]), (30, [(1, 1.0)])])
def test_tenor_weights_edges_and_exact(target, expect):
    assert tenor_weights([7, 30, 90], target) == expect


def test_tenor_weights_interpolate_linearly():
    (i0, w0), (i1, w1) = tenor_weights([7, 30, 90], 60)
    assert (i0, i1) == (1, 2) and w0 + w1 == pytest.approx(1) and w1 == pytest.approx(0.5)


def test_ewma_matches_constant_vol():
    rng = np.random.default_rng(3)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, 2000)))
    assert ewma_vol(prices) == pytest.approx(0.03 * np.sqrt(365), rel=0.25)
