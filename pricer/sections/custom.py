"""Section: custom."""
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

warnings.filterwarnings("ignore")
from pricer.config import CACHE_TTL_COMPUTATION  # noqa: F401
from pricer.models import black_scholes, compute_greeks, merton_jump_diffusion, monte_carlo_price  # noqa: F401
from pricer.theme import _next_chart_key  # noqa: F401


def render(ctx):
    sigma = ctx['sigma']
    _PLT_BDR = ctx['_PLT_BDR']
    _PLT_BG = ctx['_PLT_BG']
    _PLT_GRID = ctx['_PLT_GRID']
    _PLT_LEG = ctx['_PLT_LEG']
    _PLT_TXT = ctx['_PLT_TXT']
    spot = ctx['spot']
    st.markdown('<div class="section-header">CUSTOM OPTION PRICER — ALL MODELS SIDE BY SIDE</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:11px;color:#8d9fb5;margin-bottom:16px;">Enter any strike and expiry date. Every model prices it independently so you can see the spread of fair values.</div>', unsafe_allow_html=True)

    # ── Inputs ──────────────────────────────────────────
    cp_col1, cp_col2, cp_col3 = st.columns(3)

    with cp_col1:
        st.markdown('<div class="section-header">CONTRACT</div>', unsafe_allow_html=True)
        cp_option_type = st.selectbox("Option Type", ["Call", "Put", "Both"], key='cp_type')
        cp_strike_mode = st.selectbox("Strike Input", ["Price ($)", "% of Spot"], key='cp_smode')
        if cp_strike_mode == "Price ($)":
            cp_strike = st.number_input("Strike Price ($)", value=float(spot), format="%.6f", key='cp_strike_abs')
        else:
            cp_strike_pct = st.number_input("Strike (% of Spot)", value=100.0, min_value=1.0, max_value=500.0, key='cp_strike_pct')
            cp_strike = spot * cp_strike_pct / 100
            st.caption(f"= ${cp_strike:.6f}")
        cp_expiry = st.date_input("Expiry Date", value=(datetime.today() + timedelta(days=90)).date(), key='cp_expiry')
        cp_T = max((cp_expiry - datetime.today().date()).days, 1) / 365
        st.caption(f"T = {(cp_expiry - datetime.today().date()).days} days = {cp_T:.4f} years")

    with cp_col2:
        st.markdown('<div class="section-header">MARKET INPUTS</div>', unsafe_allow_html=True)
        cp_spot    = st.number_input("Spot Price ($)", value=float(spot), format="%.6f", key='cp_spot')
        cp_r       = st.number_input("Risk-Free Rate (%)", value=5.25, key='cp_r') / 100
        cp_sigma   = st.number_input("Base Vol / HV (%)", value=float(sigma*100), key='cp_sigma') / 100
        cp_notional = st.number_input("Notional (USD)", value=100_000, step=10_000, key='cp_notional')

    with cp_col3:
        st.markdown('<div class="section-header">JUMP PARAMETERS</div>', unsafe_allow_html=True)
        cp_lam   = st.slider("Jump Intensity (λ)", 0.0, 5.0, 0.5, 0.1, key='cp_lam')
        cp_mu_j  = st.slider("Mean Jump Size",     -0.5, 0.2, -0.10, 0.01, key='cp_muj')
        cp_sig_j = st.slider("Jump Vol (σⱼ)",      0.01, 0.80, 0.20, 0.01, key='cp_sigj')
        cp_sims  = st.select_slider("MC Simulations", options=[10_000, 50_000, 100_000, 200_000], value=50_000, key='cp_sims')

    st.markdown("---")

    # ── Run all models ──────────────────────────────────
    K  = cp_strike
    S  = cp_spot
    T_ = cp_T
    r_ = cp_r
    v_ = cp_sigma

    @st.cache_data(ttl=CACHE_TTL_COMPUTATION, show_spinner=False)
    def run_all_models(S, K, T, r, sigma, otype, lam, mu_j, sig_j, n_sims):
        results = {}

        # 1. Black-Scholes
        results['Black-Scholes'] = {
            'price': black_scholes(S, K, T, r, sigma, otype),
            'greeks': compute_greeks(S, K, T, r, sigma, otype),
            'color': '#00d4ff', 'desc': 'Analytical closed-form. Assumes lognormal, no jumps.'
        }

        # 2. Merton Jump-Diffusion
        results['Merton Jump-Diffusion'] = {
            'price': merton_jump_diffusion(S, K, T, r, sigma, lam, mu_j, sig_j, otype),
            'greeks': compute_greeks(S, K, T, r, sigma, otype),
            'color': '#f0a500', 'desc': f'GBM + Poisson jumps (λ={lam}, μⱼ={mu_j}, σⱼ={sig_j}). Better for crypto fat tails.'
        }

        # 3. Monte Carlo (GBM)
        mc_price, mc_se, _ = monte_carlo_price(S, K, T, r, sigma, otype, n_sims=n_sims)
        results['Monte Carlo (GBM)'] = {
            'price': mc_price, 'std_err': mc_se,
            'greeks': compute_greeks(S, K, T, r, sigma, otype),
            'color': '#00e676', 'desc': f'Simulation ({n_sims:,} paths). GBM dynamics. Std err: ±${mc_se:.6f}'
        }

        # 4. Monte Carlo + Jumps
        mcj_price, mcj_se, _ = monte_carlo_price(S, K, T, r, sigma, otype, n_sims=n_sims,
                                                   jump=True, lam=lam, mu_j=mu_j, sigma_j=sig_j)
        results['Monte Carlo + Jumps'] = {
            'price': mcj_price, 'std_err': mcj_se,
            'greeks': compute_greeks(S, K, T, r, sigma, otype),
            'color': '#b388ff', 'desc': f'Simulation ({n_sims:,} paths) + jump-diffusion. Most realistic for illiquid tokens.'
        }

        # 5. Binomial Tree (American-style capable)
        dt   = T / 500
        u    = np.exp(sigma * np.sqrt(dt))
        d    = 1 / u
        p    = (np.exp(r * dt) - d) / (u - d)
        disc = np.exp(-r * dt)
        ST = S * (u ** np.arange(500, -1, -1)) * (d ** np.arange(0, 501, 1))
        if otype == 'call':
            V = np.maximum(ST - K, 0)
        else:
            V = np.maximum(K - ST, 0)
        for i in range(499, -1, -1):
            V = disc * (p * V[:-1] + (1 - p) * V[1:])
            S_i = S * (u ** np.arange(i, -1, -1)) * (d ** np.arange(0, i + 1))
            V = np.maximum(V, (S_i - K) if otype == 'call' else (K - S_i))   # early exercise

        results['Binomial Tree (500 steps)'] = {
            'price': float(V[0]),
            'greeks': compute_greeks(S, K, T, r, sigma, otype),
            'color': '#ff8a65', 'desc': 'CRR binomial tree, 500 steps, American exercise (early exercise checked at every node).'
        }

        # 6. Bachelier (Normal model — useful when S close to 0)
        sigma_abs = sigma * S
        if sigma_abs <= 0 or T <= 0:
            bach_price = max(S-K, 0) if otype == 'call' else max(K-S, 0)
        else:
            d_bach = (S - K) / (sigma_abs * np.sqrt(T))
            if otype == 'call':
                bach_price = np.exp(-r*T) * ((S-K)*norm.cdf(d_bach) + sigma_abs*np.sqrt(T)*norm.pdf(d_bach))
            else:
                bach_price = np.exp(-r*T) * ((K-S)*norm.cdf(-d_bach) + sigma_abs*np.sqrt(T)*norm.pdf(d_bach))

        results['Bachelier (Normal)'] = {
            'price': float(bach_price),
            'greeks': compute_greeks(S, K, T, r, sigma, otype),
            'color': '#e040fb', 'desc': 'Normal model. Better when spot is near zero (micro-cap tokens). Allows negative prices.'
        }

        return results

    types_to_run = []
    if cp_option_type in ['Call', 'Both']:
        types_to_run.append('call')
    if cp_option_type in ['Put', 'Both']:
        types_to_run.append('put')

    all_results = {}
    for ot in types_to_run:
        all_results[ot] = run_all_models(S, K, T_, r_, v_, ot, cp_lam, cp_mu_j, cp_sig_j, cp_sims)

    # ── Summary cards ────────────────────────────────────
    moneyness = (S / K - 1) * 100
    moneyness_label = "ITM" if moneyness > 0 else ("OTM" if moneyness < 0 else "ATM")
    st.markdown(f'''
    <div style="background:#121821;border:1px solid #1f2834;border-radius:8px;padding:12px 20px;
                margin-bottom:18px;font-size:11px;color:#8d9fb5;display:flex;gap:40px;">
        <span>Spot: <strong style="color:#e8f4fd">${S:.6f}</strong></span>
        <span>Strike: <strong style="color:#e8f4fd">${K:.6f}</strong></span>
        <span>Moneyness: <strong style="color:{"#00e676" if moneyness > 0 else "#ff4b6e"}">{moneyness:+.2f}% {moneyness_label}</strong></span>
        <span>T: <strong style="color:#e8f4fd">{T_*365:.0f}d ({T_:.4f}y)</strong></span>
        <span>σ: <strong style="color:#f0a500">{v_:.1%}</strong></span>
        <span>r: <strong style="color:#e8f4fd">{r_:.2%}</strong></span>
        <span>Notional: <strong style="color:#e8f4fd">${cp_notional:,.0f}</strong></span>
    </div>
    ''', unsafe_allow_html=True)

    for otype_label, ot_key in [('CALL', 'call'), ('PUT', 'put')]:
        if ot_key not in all_results:
            continue
        st.markdown(f'<div class="section-header">{otype_label} — ALL MODEL PRICES</div>', unsafe_allow_html=True)

        res = all_results[ot_key]
        model_names = list(res.keys())
        prices = [res[m]['price'] for m in model_names]
        colors = [res[m]['color'] for m in model_names]

        # Price cards
        card_cols = st.columns(len(model_names))
        for i, (mname, col) in enumerate(zip(model_names, card_cols)):
            p = res[mname]['price']
            pct_spot = p / S * 100 if S > 0 else 0
            usd_prem = p * cp_notional / S if S > 0 else 0
            se_str   = f"±${res[mname].get('std_err', 0):.6f}" if 'std_err' in res[mname] else ""
            col.markdown(f'''
            <div class="metric-card {'call' if ot_key=='call' else 'put'}" style="border-top-color:{res[mname]["color"]}">
                <div class="metric-label" style="font-size:9px;">{mname.upper()}</div>
                <div class="metric-value" style="font-size:18px;">${p:.6f}</div>
                <div class="metric-sub">{pct_spot:.3f}% spot &nbsp;|&nbsp; ${usd_prem:,.0f} USD {se_str}</div>
            </div>
            ''', unsafe_allow_html=True)

        # Model comparison bar chart
        fig_cp = go.Figure()
        fig_cp.add_trace(go.Bar(
            x=model_names, y=prices,
            marker_color=colors, marker_line_width=0,
            text=[f"${p:.6f}" for p in prices],
            textposition='outside', textfont=dict(size=10, color='#8fb3d0')
        ))
        # Spread band
        if len(prices) > 1:
            fig_cp.add_hrect(
                y0=min(prices), y1=max(prices),
                fillcolor='rgba(0,212,255,0.04)',
                line_width=0, annotation_text=f"Model spread: ${max(prices)-min(prices):.6f}",
                annotation_font_color=_PLT_TXT, annotation_font_size=10
            )
        fig_cp.update_layout(
            plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
            font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
            xaxis=dict(gridcolor=_PLT_GRID),
            yaxis=dict(gridcolor=_PLT_GRID, title='Price ($)'),
            height=280, margin=dict(t=20, b=60, l=20, r=20),
            showlegend=False
        )
        st.plotly_chart(fig_cp, use_container_width=True, key=_next_chart_key())

        # Greeks table
        st.markdown(f'<div class="section-header">{otype_label} GREEKS</div>', unsafe_allow_html=True)
        greek_rows = []
        for mname in model_names:
            g = res[mname]['greeks']
            greek_rows.append({
                'Model': mname,
                'Delta': f"{g['delta']:.4f}",
                'Gamma': f"{g['gamma']:.6f}",
                'Theta ($/day)': f"{g['theta']:.6f}",
                'Vega (per 1% vol)': f"{g['vega']:.6f}",
                'Rho': f"{g['rho']:.6f}",
            })
        st.dataframe(pd.DataFrame(greek_rows), use_container_width=True, hide_index=True)

        # Model descriptions
        with st.expander(f"ℹ️ Model descriptions — {otype_label}"):
            for mname in model_names:
                color = res[mname]['color']
                desc  = res[mname]['desc']
                st.markdown(f'<span style="color:{color};font-family:IBM Plex Sans,sans-serif;font-weight:600;font-size:12px;">▸ {mname}</span><br>'
                            f'<span style="font-size:11px;color:#8d9fb5;">{desc}</span><br><br>', unsafe_allow_html=True)

    # ── Payoff diagram ───────────────────────────────────
    st.markdown('<div class="section-header">PAYOFF AT EXPIRY — ALL MODELS</div>', unsafe_allow_html=True)
    S_range = np.linspace(S * 0.30, S * 2.50, 500)

    fig_cpay = go.Figure()
    for ot_key, otype_label in [('call', 'Call'), ('put', 'Put')]:
        if ot_key not in all_results:
            continue
        res = all_results[ot_key]
        for mname in list(res.keys())[:3]:  # top 3 models only for clarity
            p    = res[mname]['price']
            pnl  = (np.maximum(S_range - K, 0) if ot_key == 'call' else np.maximum(K - S_range, 0)) - p
            fig_cpay.add_trace(go.Scatter(
                x=S_range, y=pnl,
                name=f"{otype_label} / {mname}",
                line=dict(color=res[mname]['color'], width=1.8,
                          dash='solid' if ot_key == 'call' else 'dot')
            ))
    fig_cpay.add_hline(y=0, line_color='#7b8ea6', line_dash='dot')
    fig_cpay.add_vline(x=S, line_color='#ffffff', line_dash='dash', annotation_text='SPOT')
    fig_cpay.add_vline(x=K, line_color='#f0a500', line_dash='dash', annotation_text='STRIKE')
    fig_cpay.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
        xaxis=dict(gridcolor=_PLT_GRID, title='Spot at Expiry ($)'),
        yaxis=dict(gridcolor=_PLT_GRID, title='P&L ($)'),
        legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR, font=dict(size=9)),
        height=360, margin=dict(t=20, b=50)
    )
    st.plotly_chart(fig_cpay, use_container_width=True, key=_next_chart_key())
