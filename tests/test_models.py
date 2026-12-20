"""Sanity checks for the pricing models: identities every correct pricer must satisfy."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pricer.models import (black_scholes, compute_greeks, historical_volatility,  # noqa: E402
                    merton_jump_diffusion, monte_carlo_price, simulate_snowball)

S, K, T, R, SIG = 100.0, 110.0, 0.5, 0.05, 0.8


def test_bs_known_value():
    # Hull-style reference: S=K=100, T=1, r=5%, vol=20% -> call 10.4506
    assert black_scholes(100, 100, 1, 0.05, 0.2, "call") == pytest.approx(10.4506, abs=1e-3)


def test_put_call_parity():
    c = black_scholes(S, K, T, R, SIG, "call")
    p = black_scholes(S, K, T, R, SIG, "put")
    assert c - p == pytest.approx(S - K * math.exp(-R * T), abs=1e-9)


def test_merton_without_jumps_is_bs():
    assert merton_jump_diffusion(S, K, T, R, SIG, lam=0.0) == pytest.approx(
        black_scholes(S, K, T, R, SIG), rel=1e-9)


def test_merton_parity():
    c = merton_jump_diffusion(S, K, T, R, SIG, 0.8, -0.1, 0.25, "call")
    p = merton_jump_diffusion(S, K, T, R, SIG, 0.8, -0.1, 0.25, "put")
    assert c - p == pytest.approx(S - K * math.exp(-R * T), rel=1e-6)


def test_mc_converges_to_bs():
    price, se, _ = monte_carlo_price(S, K, T, R, SIG, "call", n_sims=400_000, seed=1)
    assert abs(price - black_scholes(S, K, T, R, SIG)) < 4 * se


def test_mc_jumps_converges_to_merton():
    lam, mu, sj = 0.8, -0.1, 0.25
    price, se, _ = monte_carlo_price(S, K, T, R, SIG, "call", n_sims=400_000, seed=2,
                                     jump=True, lam=lam, mu_j=mu, sigma_j=sj)
    assert abs(price - merton_jump_diffusion(S, K, T, R, SIG, lam, mu, sj)) < 4 * se


def test_delta_matches_finite_difference():
    h = 1e-3
    fd = (black_scholes(S + h, K, T, R, SIG) - black_scholes(S - h, K, T, R, SIG)) / (2 * h)
    assert compute_greeks(S, K, T, R, SIG, "call")["delta"] == pytest.approx(fd, abs=1e-4)


def test_hv_uses_window():
    rng = np.random.default_rng(0)
    calm = np.cumsum(rng.normal(0, 0.01, 100))
    wild = calm[-1] + np.cumsum(rng.normal(0, 0.05, 30))
    prices = np.exp(np.concatenate([calm, wild]))
    assert historical_volatility(prices, 30) > 1.5 * historical_volatility(prices, 120)


def test_snowball_fair_coupon_prices_to_par():
    base = simulate_snowball(1.0, 100, 70, 0.05, 4, 1.0, 0.05, 0.9, 20_000, 7)
    fair = simulate_snowball(1.0, 100, 70, base["fair_coupon"], 4, 1.0, 0.05, 0.9, 20_000, 7)
    assert fair["pv"] == pytest.approx(1.0, abs=1e-9)


def test_snowball_lower_knock_in_is_worth_more():
    hi = simulate_snowball(1.0, 100, 90, 0.05, 4, 1.0, 0.05, 0.9, 20_000, 7)
    lo = simulate_snowball(1.0, 100, 50, 0.05, 4, 1.0, 0.05, 0.9, 20_000, 7)
    assert lo["pv"] > hi["pv"] and lo["p_loss"] < hi["p_loss"]
