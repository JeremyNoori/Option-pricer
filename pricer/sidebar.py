"""Sidebar inputs. Returns the pricing context used by every section."""
import warnings

import numpy as np
import streamlit as st

warnings.filterwarnings("ignore")
from pricer.cache import _cache_clear_all, _request_live_refresh, cache_stats  # noqa: F401
from pricer.data import cached_api_health, cached_coin_history, cached_coin_price  # noqa: F401
from pricer.models import historical_volatility  # noqa: F401


def render_sidebar():


    # ─────────────────────────────────────────────
    #  SIDEBAR — INPUTS
    # ─────────────────────────────────────────────

    with st.sidebar:
        st.markdown('<div class="brand">⬡ OTC PRICER</div>', unsafe_allow_html=True)

        # ── Theme toggle + Refresh ──────────────────────────────
        if 'dark_mode' not in st.session_state:
            st.session_state['dark_mode'] = True
        _tb1, _tb2 = st.columns(2)
        with _tb1:
            _mode_label = "Light mode" if st.session_state['dark_mode'] else "Dark mode"
            if st.button(_mode_label, key="theme_toggle", use_container_width=True):
                st.session_state['dark_mode'] = not st.session_state['dark_mode']
                st.rerun()
        with _tb2:
            if st.button("↻ Refresh", key="global_refresh", use_container_width=True, type="primary",
                         help="Fetch fresh market data from the APIs. Data never refreshes on its own."):
                _cache_clear_all()
                _request_live_refresh()
                for k in list(st.session_state.keys()):
                    if k.startswith("vs_"):
                        del st.session_state[k]
                st.rerun()

        # ── API Health ──────────────────────────────────────
        _health = cached_api_health()
        _health_html = "".join(
            f'<span class="{"up" if ok else "down"}">{"●" if ok else "○"} {name}</span>'
            for name, ok in _health.items()
        )
        st.markdown(f'<div class="health">{_health_html}</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-header">UNDERLYING</div>', unsafe_allow_html=True)

        # ── Token selector ──────────────────────────────────
        TOKENS = {
            "XDC  — XDC Network":    ("xdce-crowd-sale",        "XDC",   0.035),
            "BTC  — Bitcoin":        ("bitcoin",                "BTC",   65000.0),
            "ETH  — Ethereum":       ("ethereum",               "ETH",   3500.0),
            "HYPE — Hyperliquid":    ("hyperliquid",            "HYPE",  20.0),
            "Custom / Manual Entry": (None,                     "CUSTOM", 1.0),
        }

        token_choice = st.selectbox("Token", list(TOKENS.keys()), index=0, key="token_choice")
        coin_id, token_ticker, token_default_price = TOKENS[token_choice]

        if coin_id is not None:
            live_price = cached_coin_price(coin_id, token_ticker)
            if live_price:
                st.success(f"Live {token_ticker}: ${live_price:,.4f}")
                spot = st.number_input("Spot Override ($)", value=float(live_price),
                                       format="%.6f" if live_price < 1 else "%.2f")
            else:
                st.warning("Price API unavailable — enter manually")
                spot = st.number_input("Spot Price ($)", value=float(token_default_price),
                                       format="%.6f" if token_default_price < 1 else "%.2f")
        else:
            spot = st.number_input("Spot Price ($)", value=1.0, format="%.6f")

        # Store coin_id in session for tabs that need history (vol, market dynamics)
        st.session_state["active_coin_id"]     = coin_id or "custom"
        st.session_state["active_token_ticker"] = token_ticker

        st.markdown('<div class="section-header">VOLATILITY</div>', unsafe_allow_html=True)
    
        vol_mode = st.selectbox("Vol Source", ["Manual Input", f'Auto from {st.session_state.get("active_token_ticker","Token")} History', "GARCH (EWMA)"])
    
        if vol_mode == "Manual Input":
            hv = st.slider("Historical Vol (annual)", 0.10, 2.50, 0.80, 0.05)
            iv_spread = st.slider("OTC IV Spread (add to HV)", 0.0, 0.30, 0.10, 0.01)
            sigma = hv + iv_spread
        elif "Auto from" in vol_mode:
            _cid_vol = st.session_state.get("active_coin_id", "xdce-crowd-sale")
            _cid_vol = _cid_vol if _cid_vol != "custom" else "xdce-crowd-sale"
            _ticker_vol = st.session_state.get("active_token_ticker", "XDC")
            price_hist = cached_coin_history(_cid_vol, _ticker_vol, 90)
            if price_hist:
                hv_30 = historical_volatility(price_hist[-31:], 30)
                hv_90 = historical_volatility(price_hist, 90)
                st.metric("30d HV", f"{hv_30:.1%}")
                st.metric("90d HV", f"{hv_90:.1%}")
                hv = hv_30
            else:
                st.warning("Could not fetch history")
                hv = 0.80
            iv_spread = st.slider("OTC Spread", 0.0, 0.30, 0.10, 0.01)
            sigma = hv + iv_spread
        else:  # EWMA
            _cid_vol = st.session_state.get("active_coin_id", "xdce-crowd-sale")
            _cid_vol = _cid_vol if _cid_vol != "custom" else "xdce-crowd-sale"
            _ticker_vol = st.session_state.get("active_token_ticker", "XDC")
            price_hist = cached_coin_history(_cid_vol, _ticker_vol, 90)
            if price_hist and len(price_hist) > 5:
                log_rets = np.log(np.array(price_hist[1:]) / np.array(price_hist[:-1]))
                lam_ewma = 0.94
                ewma_var = np.var(log_rets[:5])
                for r in log_rets[5:]:
                    ewma_var = lam_ewma * ewma_var + (1 - lam_ewma) * r**2
                hv = np.sqrt(ewma_var * 365)
                st.metric("EWMA Vol (λ=0.94)", f"{hv:.1%}")
            else:
                hv = 0.80
            iv_spread = st.slider("OTC Spread", 0.0, 0.30, 0.10, 0.01)
            sigma = hv + iv_spread

        st.markdown('<div class="section-header">CONTRACT TERMS</div>', unsafe_allow_html=True)
    
        T_days = st.slider("Expiry (days)", 7, 365, 90)
        T = T_days / 365
        r_pct = st.slider("Risk-Free Rate (%)", 0.0, 15.0, 5.25, 0.25)
        r = r_pct / 100
        notional = st.number_input("Notional (USD)", value=100_000, step=10_000)

        st.markdown('<div class="section-header">MODEL</div>', unsafe_allow_html=True)
        model_choice = st.selectbox("Pricing Model", ["Black-Scholes", "Jump-Diffusion (Merton)", "Monte Carlo", "Monte Carlo + Jumps"])
    
        use_jump = model_choice in ["Jump-Diffusion (Merton)", "Monte Carlo + Jumps"]
    
        if use_jump:
            with st.expander("Jump Parameters"):
                lam_j  = st.slider("Jump Intensity (λ)", 0.0, 5.0, 0.5, 0.1)
                mu_j   = st.slider("Mean Jump Size", -0.5, 0.2, -0.10, 0.01)
                sig_j  = st.slider("Jump Vol", 0.01, 0.80, 0.20, 0.01)
        else:
            lam_j, mu_j, sig_j = 0.5, -0.10, 0.20

        # Snowball params moved to Structures tab (tab4)

        # ── CACHE STATUS ──────────────────────────────────────
        st.markdown('<div class="section-header">CACHE STATUS</div>', unsafe_allow_html=True)
        _ss_stats = cache_stats()
        _ss_active = sum(1 for v in _ss_stats.values() if v['alive'])
        _ss_total  = len(_ss_stats)
        st.caption(f"Session entries: {_ss_active}/{_ss_total} | Streamlit @cache_data: active")

        if st.button("🗑️ Clear All Caches", key="clear_cache_btn"):
            _cache_clear_all()
            _request_live_refresh()
            st.rerun()

    _l = locals()
    return {k: _l.get(k) for k in ['spot', 'sigma', 'T', 'T_days', 'r', 'hv', 'notional', 'model_choice', 'lam_j', 'mu_j', 'sig_j', 'use_jump', 'coin_id', 'token_ticker', 'vol_mode', 'iv_spread', 'price_hist', 'hv_30', 'hv_90', 'live_price']}
