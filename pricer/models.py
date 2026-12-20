"""
Pricing models for the OTC options pricer (pure functions, no Streamlit).

Black-Scholes, Merton jump-diffusion, Greeks, realised vol, Monte Carlo
(with optional jumps) and the snowball / autocallable simulator.
"""
import math

import numpy as np
from scipy.stats import norm


def black_scholes(S, K, T, r, sigma, option_type='call'):
    """Standard Black-Scholes pricing."""
    if T <= 0 or sigma <= 0:
        intrinsic = max(S - K, 0) if option_type == 'call' else max(K - S, 0)
        return intrinsic
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return max(price, 0)


def merton_jump_diffusion(S, K, T, r, sigma, lam=0.5, mu_j=-0.1, sigma_j=0.2, option_type='call', n_terms=50):
    """Merton (1976) Jump-Diffusion — critical for crypto/illiquid OTC."""
    price = 0.0
    for n in range(n_terms):
        r_n = r - lam * (np.exp(mu_j + 0.5 * sigma_j**2) - 1) + n * (mu_j + 0.5 * sigma_j**2) / T if T > 0 else r
        sigma_n = np.sqrt(sigma**2 + n * sigma_j**2 / T) if T > 0 else sigma
        lam_prime = lam * np.exp(mu_j + 0.5 * sigma_j**2)
        poisson_weight = np.exp(-lam_prime * T) * (lam_prime * T)**n / math.factorial(min(n, 50))
        bs = black_scholes(S, K, T, r_n, sigma_n, option_type)
        price += poisson_weight * bs
    return price


def compute_greeks(S, K, T, r, sigma, option_type='call'):
    """Compute all first/second order Greeks."""
    if T <= 0 or sigma <= 0:
        return {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0, 'rho': 0}
    
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega  = S * norm.pdf(d1) * np.sqrt(T) / 100  # per 1% vol move
    
    if option_type == 'call':
        delta = norm.cdf(d1)
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
                 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        rho   = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        delta = norm.cdf(d1) - 1
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
                 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
        rho   = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100
    
    return {
        'delta': round(delta, 4),
        'gamma': round(gamma, 6),
        'theta': round(theta, 4),
        'vega':  round(vega, 4),
        'rho':   round(rho, 4)
    }


def historical_volatility(prices, window=30):
    """Annualised close-to-close HV over the last `window` daily returns."""
    prices = np.asarray(prices, dtype=float)[-(window + 1):]
    log_returns = np.log(prices[1:] / prices[:-1])
    if len(log_returns) < 2:
        return 0.6
    return np.std(log_returns) * np.sqrt(365)


# ─────────────────────────────────────────────
#  STRUCTURED PRODUCT PAYOFFS
# ─────────────────────────────────────────────

def snowball_payoff(S_path, K, barrier, coupon_rate, T_periods):
    """
    Autocallable Snowball:
    - Each period: if S >= barrier → autocall + accumulated coupon
    - At maturity: if S < K → loss = S/K - 1 (put exposure)
    """
    accumulated = 0
    for t, s in enumerate(S_path):
        accumulated += coupon_rate
        if s >= barrier:
            return accumulated  # Autocalled
    final = S_path[-1]
    if final < K:
        return final / K - 1  # Capital loss on put
    return coupon_rate * T_periods  # Full coupon, no autocall


def simulate_snowball(spot, autocall_pct, ki_pct, coupon, n_periods, T, r, sigma,
                      n_sims=10_000, seed=42):
    """
    Snowball / autocallable note, per 1 unit invested, under the risk-neutral measure.
    - Autocall observed at each period end: if S >= autocall level, redeem 1 + coupon * k.
    - Knock-in (KI) monitored daily: if S ever trades <= KI level and the note is not
      called, the investor takes the loss S_T/S_0 - 1 when S_T < S_0 at maturity.
    - Otherwise at maturity the investor gets 1 + coupon * n_periods.
    Returns net returns (%), the PV of the note (fair = 1.0) and the fair coupon per
    period that makes the note worth exactly par.
    """
    rng = np.random.default_rng(seed)
    steps_per_p = max(1, int(round(T * 365 / n_periods)))
    n_steps = steps_per_p * n_periods
    dt = T / n_steps
    Z = rng.standard_normal((n_sims, n_steps), dtype=np.float32)
    paths = spot * np.exp(np.cumsum((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z, axis=1))
    obs = paths[:, steps_per_p - 1::steps_per_p]                  # period-end fixings
    ac_level, ki_level = spot * autocall_pct / 100, spot * ki_pct / 100
    called = obs >= ac_level
    any_call = called.any(axis=1)
    call_k = np.where(any_call, called.argmax(axis=1) + 1, 0)     # 1-based period of autocall
    knocked_in = (paths.min(axis=1) <= ki_level) & ~any_call
    final = paths[:, -1]
    loss = knocked_in & (final < spot)
    survive = ~any_call & ~loss

    t_exit = np.where(any_call, call_k * T / n_periods, T)
    df = np.exp(-r * t_exit)
    # PV(c) = c * A + B, linear in the coupon c
    A = np.mean(df * np.where(any_call, call_k, 0) + df * np.where(survive, n_periods, 0))
    B = np.mean(df * np.where(loss, final / spot, 0) + df * np.where(any_call | survive, 1.0, 0))
    pv = coupon * A + B
    fair_coupon = (1.0 - B) / A if A > 0 else float("nan")

    net = np.where(any_call, coupon * call_k, np.where(loss, final / spot - 1, coupon * n_periods))
    return {
        "returns_pct": net * 100,
        "pv": float(pv),
        "fair_coupon": float(fair_coupon),
        "p_autocall": float(any_call.mean()),
        "p_knock_in": float((paths.min(axis=1) <= ki_level).mean()),
        "p_loss": float(loss.mean()),
    }


def ladder_payoff(S_final, K, rungs):
    """
    Ladder: locks in gains at each rung (level above strike).
    rungs = list of (level, locked_return) pairs sorted ascending.
    """
    payoff = 0
    for level, locked in sorted(rungs):
        if S_final >= level:
            payoff = max(payoff, locked)
    if S_final > rungs[-1][0]:
        payoff = max(payoff, S_final / K - 1)
    return payoff


def monte_carlo_price(S, K, T, r, sigma, option_type='call', n_sims=50000, seed=42,
                      jump=False, lam=0.3, mu_j=-0.05, sigma_j=0.15):
    """Monte Carlo with optional jump-diffusion."""
    np.random.seed(seed)
    dt = T
    Z = np.random.standard_normal(n_sims)
    
    if jump:
        # Poisson jumps
        N_jumps = np.random.poisson(lam * T, n_sims)
        jump_sizes = mu_j * N_jumps + sigma_j * np.sqrt(N_jumps) * np.random.standard_normal(n_sims)
        adj_r = r - lam * (np.exp(mu_j + 0.5 * sigma_j**2) - 1)
        S_T = S * np.exp((adj_r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z + jump_sizes)
    else:
        S_T = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    
    if option_type == 'call':
        payoffs = np.maximum(S_T - K, 0)
    else:
        payoffs = np.maximum(K - S_T, 0)
    
    price = np.exp(-r * T) * np.mean(payoffs)
    std_err = np.exp(-r * T) * np.std(payoffs) / np.sqrt(n_sims)
    return price, std_err, S_T


def ewma_vol(prices, lam=0.94):
    """Annualised RiskMetrics EWMA volatility of daily log returns (seeded with the first 5 returns)."""
    prices = np.asarray(prices, dtype=float)
    rets = np.log(prices[1:] / prices[:-1])
    if len(rets) < 6:
        return float("nan")
    var = np.var(rets[:5])
    for x in rets[5:]:
        var = lam * var + (1 - lam) * x * x
    return float(np.sqrt(var * 365))
