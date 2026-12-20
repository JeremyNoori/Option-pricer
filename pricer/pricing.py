"""Strike grid pricing shared by the Matrix, Payoffs, Greeks and Structures sections."""
import warnings

import streamlit as st

warnings.filterwarnings("ignore")
from pricer.config import CACHE_TTL_COMPUTATION  # noqa: F401
from pricer.models import black_scholes, compute_greeks, merton_jump_diffusion, monte_carlo_price  # noqa: F401




@st.cache_data(ttl=CACHE_TTL_COMPUTATION, show_spinner=False)
def _compute_strike_grid(_spot, _strikes_tuple, _T, _r, _sigma, _model_choice, _lam_j, _mu_j, _sig_j):
    """Compute call/put prices and Greeks for the strike grid. Cached to avoid reruns."""
    _call_prices, _put_prices, _call_greeks, _put_greeks = [], [], [], []
    for K in _strikes_tuple:
        if _model_choice == "Black-Scholes":
            cp = black_scholes(_spot, K, _T, _r, _sigma, 'call')
            pp = black_scholes(_spot, K, _T, _r, _sigma, 'put')
        elif _model_choice == "Jump-Diffusion (Merton)":
            cp = merton_jump_diffusion(_spot, K, _T, _r, _sigma, _lam_j, _mu_j, _sig_j, 'call')
            pp = merton_jump_diffusion(_spot, K, _T, _r, _sigma, _lam_j, _mu_j, _sig_j, 'put')
        elif _model_choice == "Monte Carlo":
            cp, _, _ = monte_carlo_price(_spot, K, _T, _r, _sigma, 'call')
            pp, _, _ = monte_carlo_price(_spot, K, _T, _r, _sigma, 'put')
        else:  # MC + Jumps
            cp, _, _ = monte_carlo_price(_spot, K, _T, _r, _sigma, 'call', jump=True, lam=_lam_j, mu_j=_mu_j, sigma_j=_sig_j)
            pp, _, _ = monte_carlo_price(_spot, K, _T, _r, _sigma, 'put',  jump=True, lam=_lam_j, mu_j=_mu_j, sigma_j=_sig_j)
        _call_prices.append(cp)
        _put_prices.append(pp)
        _call_greeks.append(compute_greeks(_spot, K, _T, _r, _sigma, 'call'))
        _put_greeks.append(compute_greeks(_spot, K, _T, _r, _sigma, 'put'))
    return _call_prices, _put_prices, _call_greeks, _put_greeks


def build_strike_grid(ctx):
    spot, T, r, sigma = ctx['spot'], ctx['T'], ctx['r'], ctx['sigma']
    model_choice, lam_j, mu_j, sig_j = ctx['model_choice'], ctx['lam_j'], ctx['mu_j'], ctx['sig_j']

    # ─────────────────────────────────────────────
    #  STRIKE GRID: 30 / 40 / 50% OTM
    # ─────────────────────────────────────────────

    strike_offsets = [0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.40, 1.50]
    strike_labels  = ["-30%", "-20%", "-10%", "ATM", "+10%", "+20%", "+30%", "+40%", "+50%"]
    strikes        = [spot * x for x in strike_offsets]


    call_prices, put_prices, call_greeks_list, put_greeks_list = _compute_strike_grid(
        spot, tuple(strikes), T, r, sigma, model_choice, lam_j, mu_j, sig_j
    )

    return {'strike_offsets': strike_offsets, 'strike_labels': strike_labels, 'strikes': strikes,
            'call_prices': call_prices, 'put_prices': put_prices,
            'call_greeks_list': call_greeks_list, 'put_greeks_list': put_greeks_list}
