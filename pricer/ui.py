"""Shared UI pieces."""
import warnings

import streamlit as st

warnings.filterwarnings("ignore")
from pricer.config import esc  # noqa: F401


def render_topbar(ctx):
    spot, sigma, T_days, r, model_choice = ctx['spot'], ctx['sigma'], ctx['T_days'], ctx['r'], ctx['model_choice']


    # ─────────────────────────────────────────────
    #  MAIN CONTENT
    # ─────────────────────────────────────────────

    _tkr = esc(st.session_state.get("active_token_ticker", "XDC"))
    _spot_fmt = f"{spot:,.6f}" if spot < 1 else f"{spot:,.2f}"
    st.markdown(f'''
    <div class="topbar">
      <div>
        <div class="topbar-title">OTC Structured Options Pricer · <span class="tkr">{_tkr}</span></div>
        <div class="topbar-sub">Vanilla and structured option pricing · Black-Scholes, Merton jump-diffusion, Monte Carlo</div>
      </div>
      <div class="chips">
        <div class="chip"><div class="chip-k">Spot</div><div class="chip-v">${_spot_fmt}</div></div>
        <div class="chip"><div class="chip-k">Vol σ</div><div class="chip-v" style="color:#f0a500">{sigma:.1%}</div></div>
        <div class="chip"><div class="chip-k">Tenor</div><div class="chip-v">{T_days}d</div></div>
        <div class="chip"><div class="chip-k">Rate</div><div class="chip-v">{r:.2%}</div></div>
        <div class="chip"><div class="chip-k">Model</div><div class="chip-v" style="color:#b388ff;font-size:12px">{esc(model_choice)}</div></div>
      </div>
    </div>''', unsafe_allow_html=True)
