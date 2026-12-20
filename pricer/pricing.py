"""Strike grid pricing shared by the Matrix, Payoffs, Greeks and Structures sections."""
import streamlit as st

from pricer.config import CACHE_TTL_COMPUTATION
from pricer.models import black_scholes, compute_greeks, merton_jump_diffusion, monte_carlo_price
from pricer.smile import smile_vols
from pricer.vol import smile_currency_for, smile_for_tenor

STRIKE_OFFSETS = [0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.40, 1.50]
STRIKE_LABELS = ["-30%", "-20%", "-10%", "ATM", "+10%", "+20%", "+30%", "+40%", "+50%"]


def price_option(spot, K, T, r, vol, otype, model_choice, lam_j=0.5, mu_j=-0.10, sig_j=0.20):
    """Price one option with the selected model at a given (strike-specific) vol."""
    if model_choice == "Black-Scholes":
        return black_scholes(spot, K, T, r, vol, otype)
    if model_choice == "Jump-Diffusion (Merton)":
        return merton_jump_diffusion(spot, K, T, r, vol, lam_j, mu_j, sig_j, otype)
    if model_choice == "Monte Carlo":
        return monte_carlo_price(spot, K, T, r, vol, otype)[0]
    return monte_carlo_price(spot, K, T, r, vol, otype, jump=True, lam=lam_j, mu_j=mu_j, sigma_j=sig_j)[0]


@st.cache_data(ttl=CACHE_TTL_COMPUTATION, show_spinner=False)
def _compute_strike_grid(_spot, _strikes_tuple, _T, _r, _vols_tuple, _model_choice, _lam_j, _mu_j, _sig_j):
    """Prices and Greeks for each strike at its own vol. Cached on all inputs."""
    calls, puts, call_g, put_g = [], [], [], []
    for K, vol in zip(_strikes_tuple, _vols_tuple):
        calls.append(price_option(_spot, K, _T, _r, vol, "call", _model_choice, _lam_j, _mu_j, _sig_j))
        puts.append(price_option(_spot, K, _T, _r, vol, "put", _model_choice, _lam_j, _mu_j, _sig_j))
        call_g.append(compute_greeks(_spot, K, _T, _r, vol, "call"))
        put_g.append(compute_greeks(_spot, K, _T, _r, vol, "put"))
    return calls, puts, call_g, put_g


def make_vol_at(ctx):
    """vol_at(K, spot, T_days): the app's vol for any strike and tenor (smile or flat)."""
    atm, ccy, market = ctx["sigma"], smile_currency_for(ctx.get("token_ticker") or "XDC"), \
        ctx.get("smile_mode", "Market (Deribit)") == "Market (Deribit)"

    def vol_at(K, spot=None, T_days=None):
        spot = spot or ctx["spot"]
        if not market:
            return float(atm)
        cw = smile_for_tenor(ccy, T_days or ctx["T_days"])["curves_weights"]
        return smile_vols([K], spot, atm, cw)[0]
    return vol_at


def build_strike_grid(ctx):
    spot, T, r, sigma = ctx["spot"], ctx["T"], ctx["r"], ctx["sigma"]
    strikes = [spot * x for x in STRIKE_OFFSETS]

    market = ctx.get("smile_mode", "Market (Deribit)") == "Market (Deribit)"
    ccy = smile_currency_for(ctx.get("token_ticker") or "XDC")
    smile = smile_for_tenor(ccy, ctx["T_days"]) if market else \
        {"curves_weights": [], "label": "flat", "ref_atm": None}
    strike_vols = smile_vols(strikes, spot, sigma, smile["curves_weights"])
    smile_label = smile["label"] if market else "flat"

    call_prices, put_prices, call_greeks_list, put_greeks_list = _compute_strike_grid(
        spot, tuple(strikes), T, r, tuple(round(v, 8) for v in strike_vols),
        ctx["model_choice"], ctx["lam_j"], ctx["mu_j"], ctx["sig_j"],
    )
    return {
        "strike_offsets": STRIKE_OFFSETS, "strike_labels": STRIKE_LABELS, "strikes": strikes,
        "strike_vols": strike_vols, "smile_label": smile_label, "smile_ref_atm": smile["ref_atm"],
        "call_prices": call_prices, "put_prices": put_prices,
        "call_greeks_list": call_greeks_list, "put_greeks_list": put_greeks_list,
        "vol_at": make_vol_at(ctx),
        "smile_vols_for": lambda Ks, T_days=None: smile_vols(
            Ks, spot, sigma, smile_for_tenor(ccy, T_days or ctx["T_days"])["curves_weights"] if market else []),
    }
