"""Section: dynamics."""
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore")
from pricer.analytics import compute_btc_xdc_beta, compute_conditional_distributions, compute_log_returns, compute_model_conviction, compute_price_scenarios, detect_regime, ensemble_distribution, fit_garch11, fit_gbm, project_distributions_30d_enhanced  # noqa: F401
from pricer.data import cached_coin_history, cached_coin_market_data, cached_fear_greed  # noqa: F401
from pricer.theme import _next_chart_key  # noqa: F401


def render(ctx):
    _PLT_BDR = ctx['_PLT_BDR']
    _PLT_BG = ctx['_PLT_BG']
    _PLT_GRID = ctx['_PLT_GRID']
    _PLT_LEG = ctx['_PLT_LEG']
    _PLT_TXT = ctx['_PLT_TXT']
    spot = ctx['spot']
    st.markdown(f'<div class="section-header">{st.session_state.get("active_token_ticker","XDC")} 30-DAY PROBABILITY ENGINE — SIX INDEPENDENT MODELS</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:11px;color:#8d9fb5;margin-bottom:16px;line-height:1.8;">'
        'Six models — three historical (GBM, Student-t, GARCH+Skew) and three market-proxy '
        '(Regime+FearGreed, BTC β, ETH β) — are fitted independently and blended. '
        f'Conditional distributions show {st.session_state.get("active_token_ticker","XDC")} behaviour under different BTC scenarios. '
        'Never rely on a single model.</div>',
        unsafe_allow_html=True
    )

    # ── DATA LOADING (all cached — no blocking on reruns) ──
    _cid_md = st.session_state.get("active_coin_id", "xdce-crowd-sale")
    _cid_md = _cid_md if _cid_md != "custom" else "xdce-crowd-sale"
    _ticker_md = st.session_state.get("active_token_ticker", "XDC")

    xdc_prices_ext = cached_coin_history(_cid_md, _ticker_md, 180)
    xdc_volumes    = None  # volumes only from CoinGecko extended endpoint
    if xdc_prices_ext is None:
        xdc_volumes = None
    else:
        xdc_volumes = [1e6] * len(xdc_prices_ext)  # placeholder volumes

    btc_prices  = cached_coin_history("bitcoin", "BTC", 90)
    eth_prices  = cached_coin_history("ethereum", "ETH", 90)
    mkt_data    = cached_coin_market_data(_cid_md)
    fg_data     = cached_fear_greed(30)

    data_ok = xdc_prices_ext is not None and len(xdc_prices_ext) > 30

    if not data_ok:
        st.warning("Live data unavailable — using synthetic demo data")
        np.random.seed(1)
        xdc_prices_ext = list(spot * np.cumprod(np.exp(np.random.normal(0.0005, 0.04, 180))))
        xdc_volumes    = [1e6] * 180
        btc_prices     = list(60000 * np.cumprod(np.exp(np.random.normal(0.0008, 0.025, 90))))
        eth_prices     = list(3000  * np.cumprod(np.exp(np.random.normal(0.0006, 0.030, 90))))

    log_rets_xdc = compute_log_returns(xdc_prices_ext)
    mu_hist, sigma_hist_dyn = fit_gbm(log_rets_xdc)

    # BTC stats
    if btc_prices and len(btc_prices) > 10:
        log_rets_btc = compute_log_returns(btc_prices)
        mu_btc, _    = fit_gbm(log_rets_btc)
        btc_beta, btc_corr = compute_btc_xdc_beta(xdc_prices_ext, btc_prices)
    else:
        log_rets_btc = None
        mu_btc, btc_beta, btc_corr = 0.20, 1.20, 0.65

    # ETH stats (second independent proxy)
    if eth_prices and len(eth_prices) > 10:
        log_rets_eth = compute_log_returns(eth_prices)
        mu_eth, _    = fit_gbm(log_rets_eth)
        eth_beta, eth_corr = compute_btc_xdc_beta(xdc_prices_ext, eth_prices)
    else:
        log_rets_eth = None
        mu_eth, eth_beta, eth_corr = 0.18, 1.10, 0.55

    # Fear & Greed
    fg_current = None
    fg_label   = "N/A"
    fg_trend   = None
    if fg_data and len(fg_data) > 0:
        fg_current = fg_data[0][1]   # most recent
        fg_label   = fg_data[0][2]
        fg_7d_avg  = np.mean([x[1] for x in fg_data[:7]])
        fg_trend   = "↑ Improving" if fg_current > fg_7d_avg else "↓ Deteriorating"

    # GARCH(1,1) vol model
    garch_result = fit_garch11(log_rets_xdc, horizon=30)

    # Regime detection
    regime, regime_conf, regime_stats, regime_color = detect_regime(xdc_prices_ext)

    # ─── REGIME + FEAR/GREED BANNER ───
    fg_color = (
        '#ff4b6e' if fg_current and fg_current < 25 else
        '#f0a500' if fg_current and fg_current < 50 else
        '#b3ff00' if fg_current and fg_current < 75 else '#00e676'
    ) if fg_current else '#8d9fb5'

    banner_cols = st.columns([3, 1])
    with banner_cols[0]:
        st.markdown(f'''
        <div style="background:linear-gradient(135deg,#0d1a14,#091008);border:1px solid #1a3020;
                    border-left:4px solid {regime_color};border-radius:8px;padding:16px 22px;">
            <div style="font-size:10px;letter-spacing:3px;color:#7b8ea6;text-transform:uppercase;margin-bottom:4px;">Market Regime</div>
            <div style="font-family:IBM Plex Sans,sans-serif;font-weight:600;font-size:20px;color:{regime_color};margin-bottom:6px;">{regime}</div>
            <div style="font-size:11px;color:#8d9fb5;line-height:1.9;">
                Confidence: <span style="color:{regime_color}">{regime_conf:.0%}</span>
                &nbsp;|&nbsp; HV(180d): <span style="color:#f0a500">{sigma_hist_dyn:.0%}</span>
                &nbsp;|&nbsp; GARCH Current Vol: <span style="color:#b388ff">{garch_result["current_vol"]:.0%}</span>
                &nbsp;|&nbsp; GARCH LR Vol: <span style="color:#b388ff">{garch_result["long_run_vol"]:.0%}</span>
                &nbsp;|&nbsp; RSI(14): <span style="color:#b388ff">{regime_stats.get("rsi", 50):.0f}</span><br>
                BTC β: <span style="color:#00d4ff">{btc_beta:.2f}</span>
                &nbsp;|&nbsp; BTC ρ: <span style="color:#00d4ff">{btc_corr:.2f}</span>
                &nbsp;|&nbsp; ETH β: <span style="color:#f0a500">{eth_beta:.2f}</span>
                &nbsp;|&nbsp; ETH ρ: <span style="color:#f0a500">{eth_corr:.2f}</span>
                &nbsp;|&nbsp; GARCH Persist: <span style="color:#b388ff">{garch_result["persistence"]:.3f}</span>
            </div>
        </div>
        ''', unsafe_allow_html=True)
    with banner_cols[1]:
        fg_display = fg_current if fg_current is not None else "N/A"
        fg_display_label = fg_label if fg_current is not None else "API Unavailable"
        st.markdown(f'''
        <div style="background:#121821;border:1px solid {fg_color};border-radius:8px;
                    padding:16px;text-align:center;height:100%;">
            <div style="font-size:10px;letter-spacing:2px;color:#7b8ea6;margin-bottom:8px;">FEAR & GREED</div>
            <div style="font-family:IBM Plex Sans,sans-serif;font-weight:600;font-size:36px;color:{fg_color};">{fg_display}</div>
            <div style="font-size:11px;color:{fg_color};margin-top:4px;">{fg_display_label}</div>
            <div style="font-size:10px;color:#7b8ea6;margin-top:6px;">{fg_trend or "Source: alternative.me"}</div>
        </div>
        ''', unsafe_allow_html=True)

    # Fear & Greed 30-day trend chart
    if fg_data and len(fg_data) > 1:
        fg_dates = [datetime.fromtimestamp(e[0]) for e in fg_data]
        fg_vals  = [e[1] for e in fg_data]
        fig_fg = go.Figure()
        fig_fg.add_trace(go.Scatter(
            x=fg_dates, y=fg_vals, name='Fear & Greed',
            line=dict(width=2),
            marker=dict(
                color=[
                    '#ff4b6e' if v < 25 else '#f0a500' if v < 50 else '#b3ff00' if v < 75 else '#00e676'
                    for v in fg_vals
                ],
                size=6
            ),
            mode='lines+markers',
            fill='tozeroy', fillcolor='rgba(0,212,255,0.03)',
            hovertemplate='Date: %{x}<br>Score: %{y}<extra></extra>'
        ))
        fig_fg.add_hline(y=50, line_color='#7b8ea6', line_dash='dot')
        fig_fg.add_hline(y=25, line_color='#ff4b6e', line_dash='dot',
                          annotation_text='Extreme Fear', annotation_font_size=9)
        fig_fg.add_hline(y=75, line_color='#00e676', line_dash='dot',
                          annotation_text='Extreme Greed', annotation_font_size=9)
        fig_fg.update_layout(
            plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
            font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
            xaxis=dict(gridcolor=_PLT_GRID), yaxis=dict(gridcolor=_PLT_GRID, title='F&G Score', range=[0, 100]),
            height=200, margin=dict(t=10, b=30), showlegend=False,
            title=dict(text='Fear & Greed — 30 Day Trend', font=dict(size=10, color='#6fb8dd'))
        )
        st.plotly_chart(fig_fg, use_container_width=True, key=_next_chart_key())

    # ── GARCH VOL FORECAST ──
    st.markdown('<div class="section-header" style="margin-top:20px;">GARCH(1,1) VOL FORECAST — NEXT 30 DAYS</div>', unsafe_allow_html=True)

    fig_garch = make_subplots(rows=1, cols=2, 
        subplot_titles=["CONDITIONAL VOL FORECAST (annualised)", "GARCH σ² TIME SERIES"])

    # Forward vol forecast
    forecast_days = list(range(1, 31))
    fig_garch.add_trace(go.Scatter(
        x=forecast_days, y=[v * 100 for v in garch_result['forecasts']],
        name='GARCH Forecast', line=dict(color='#b388ff', width=2.5)
    ), row=1, col=1)
    fig_garch.add_hline(y=garch_result['long_run_vol'] * 100, line_color='#f0a500', 
                         line_dash='dash', annotation_text='Long-run vol', row=1, col=1)
    fig_garch.add_hline(y=sigma_hist_dyn * 100, line_color='#6fb8dd', 
                         line_dash='dot', annotation_text='HV baseline', row=1, col=1)

    # Historical conditional variance
    sig_series = np.sqrt(garch_result['sigma2_series'] * 365) * 100
    fig_garch.add_trace(go.Scatter(
        x=list(range(len(sig_series))), y=sig_series,
        name='Historical σ', line=dict(color='#6fb8dd', width=1.5), opacity=0.7
    ), row=1, col=2)

    fig_garch.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
        height=280, showlegend=False, margin=dict(t=40, b=40)
    )
    for c in [1, 2]:
        fig_garch.update_xaxes(gridcolor=_PLT_GRID, row=1, col=c)
        fig_garch.update_yaxes(gridcolor=_PLT_GRID, title_text='Vol (%)', row=1, col=c)
    st.plotly_chart(fig_garch, use_container_width=True, key=_next_chart_key())

    # ── MODEL WEIGHTS ──
    with st.expander("⚙️  Adjust Model Weights & Parameters"):
        wcols = st.columns(6)
        w1 = wcols[0].slider("Hist GBM",    0.0, 1.0, 0.15, 0.05, key='w1')
        w2 = wcols[1].slider("Regime+F&G",  0.0, 1.0, 0.20, 0.05, key='w2')
        w3 = wcols[2].slider("Student-t",   0.0, 1.0, 0.20, 0.05, key='w3')
        w4 = wcols[3].slider("BTC Proxy",   0.0, 1.0, 0.20, 0.05, key='w4')
        w5 = wcols[4].slider("ETH Proxy",   0.0, 1.0, 0.15, 0.05, key='w5')
        w6 = wcols[5].slider("GARCH+Skew",  0.0, 1.0, 0.10, 0.05, key='w6')
        total_w6 = w1 + w2 + w3 + w4 + w5 + w6
        if abs(total_w6 - 1.0) > 0.01:
            st.info(f"Weights sum to {total_w6:.2f} — auto-normalised")
        raw_w = [w1, w2, w3, w4, w5, w6]
        weights = [w / total_w6 for w in raw_w]

    # ── RUN 6 DISTRIBUTIONS ──
    with st.spinner("Running 100k simulations across 6 models..."):
        distributions = project_distributions_30d_enhanced(
            spot, log_rets_xdc, mu_hist, sigma_hist_dyn,
            regime, regime_conf,
            btc_beta, mu_btc, eth_beta, mu_eth,
            fg_score=fg_current,
            garch_result=garch_result,
            n_sims=100_000
        )
        ensemble = ensemble_distribution(distributions, weights)
        distributions['Ensemble (Blended)'] = ensemble
        scenarios  = compute_price_scenarios(spot, distributions)
        conviction = compute_model_conviction(
            {k: v for k, v in distributions.items() if k != 'Ensemble (Blended)'}, spot
        )

    model_colors = {
        'Historical GBM':        '#6fb8dd',
        'Regime + Fear/Greed':   regime_color,
        'Fat-Tail (Student-t)':  '#b388ff',
        'BTC Market Proxy':      '#f0a500',
        'ETH Market Proxy':      '#ff8a65',
        'GARCH(1,1) + Skew':     '#e040fb',
        'Ensemble (Blended)':    '#00d4ff',
    }

    # ── CONVICTION METER ──
    st.markdown('<div class="section-header">MODEL CONVICTION DASHBOARD</div>', unsafe_allow_html=True)

    conv_cols = st.columns(5)
    conv_c = conviction
    with conv_cols[0]:
        st.markdown(f'''<div class="metric-card" style="border-top-color:{conviction["dir_color"]}">
            <div class="metric-label">DIRECTION</div>
            <div class="metric-value" style="font-size:20px;color:{conviction["dir_color"]};">{conviction["direction"]}</div>
            <div class="metric-sub">Conviction: {conviction["conviction"]:.0f}/100</div>
        </div>''', unsafe_allow_html=True)
    with conv_cols[1]:
        st.markdown(f'''<div class="metric-card" style="border-top-color:#00e676">
            <div class="metric-label">BULL MODELS</div>
            <div class="metric-value" style="font-size:20px;color:#00e676;">{conviction["bull_models"]}/6</div>
            <div class="metric-sub">Median &gt; spot +5%</div>
        </div>''', unsafe_allow_html=True)
    with conv_cols[2]:
        st.markdown(f'''<div class="metric-card" style="border-top-color:#ff4b6e">
            <div class="metric-label">BEAR MODELS</div>
            <div class="metric-value" style="font-size:20px;color:#ff4b6e;">{conviction["bear_models"]}/6</div>
            <div class="metric-sub">Median &lt; spot -5%</div>
        </div>''', unsafe_allow_html=True)
    with conv_cols[3]:
        st.markdown(f'''<div class="metric-card" style="border-top-color:#f0a500">
            <div class="metric-label">MEDIAN SPREAD</div>
            <div class="metric-value" style="font-size:20px;color:#f0a500;">{conviction["median_spread_pct"]:.1f}%</div>
            <div class="metric-sub">Range of model medians</div>
        </div>''', unsafe_allow_html=True)
    with conv_cols[4]:
        fg_str = f"{fg_current:.0f} ({fg_label})" if fg_current else "N/A"
        st.markdown(f'''<div class="metric-card" style="border-top-color:{fg_color}">
            <div class="metric-label">FEAR & GREED</div>
            <div class="metric-value" style="font-size:20px;color:{fg_color};">{fg_str}</div>
            <div class="metric-sub">{fg_trend or "alternative.me index"}</div>
        </div>''', unsafe_allow_html=True)

    # Model medians bar chart
    med_names = list(conviction['medians'].keys())
    med_vals  = [(v/spot - 1)*100 for v in conviction['medians'].values()]
    med_colors_bar = [model_colors.get(n, '#888') for n in med_names]
    fig_conv = go.Figure(go.Bar(
        x=med_names, y=med_vals,
        marker_color=med_colors_bar, marker_line_width=0,
        text=[f"{v:+.1f}%" for v in med_vals],
        textposition='outside', textfont=dict(size=10, color=_PLT_TXT)
    ))
    fig_conv.add_hline(y=0, line_color='#7b8ea6', line_dash='dot')
    fig_conv.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
        xaxis=dict(gridcolor=_PLT_GRID),
        yaxis=dict(gridcolor=_PLT_GRID, title='30d Median Return (%)'),
        height=260, margin=dict(t=30, b=60),
        title=dict(text='Model Median 30-Day Return Forecasts', font=dict(size=11, color='#6fb8dd'))
    )
    st.plotly_chart(fig_conv, use_container_width=True, key=_next_chart_key())

    # ── MAIN PDF CHART ──
    st.markdown('<div class="section-header">30-DAY PRICE PROBABILITY DENSITY — ALL MODELS</div>', unsafe_allow_html=True)

    fig_dist = go.Figure()
    price_range = np.linspace(spot * 0.50, spot * 2.5, 800)
    _tok_label = st.session_state.get("active_token_ticker", "XDC")

    # Add non-ensemble models first (background), then ensemble on top
    _sorted_models = sorted(distributions.keys(), key=lambda m: (m == 'Ensemble (Blended)',))
    for model_name in _sorted_models:
        sims = distributions[model_name]
        try:
            kde = gaussian_kde(sims, bw_method='scott')
            density = kde(price_range)
            is_ens = model_name == 'Ensemble (Blended)'
            _mc = model_colors.get(model_name, '#aaa')
            # Convert hex to rgba for fill
            _r, _g, _b = int(_mc[1:3], 16), int(_mc[3:5], 16), int(_mc[5:7], 16)
            fig_dist.add_trace(go.Scatter(
                x=price_range, y=density, name=model_name,
                line=dict(
                    color=_mc,
                    width=3.5 if is_ens else 2.0,
                    dash='solid' if is_ens else 'dot',
                    shape='spline',
                ),
                fill='tozeroy',
                fillcolor=f'rgba({_r},{_g},{_b},0.10)' if is_ens else f'rgba({_r},{_g},{_b},0.03)',
                opacity=1.0 if is_ens else 0.8,
                hovertemplate=f"<b>{model_name}</b><br>Price: $%{{x:.5f}}<br>Density: %{{y:.4f}}<extra></extra>"
            ))
        except Exception:
            pass

    for label, price, color, lw in [
        ("SPOT", spot, '#ffffff', 1.5), ("+50%", spot*1.50, '#00e676', 1),
        ("+30%", spot*1.30, '#44cc77', 1), ("-30%", spot*0.70, '#ff6688', 1),
        ("-50%", spot*0.50, '#ff4b6e', 1),
    ]:
        fig_dist.add_vline(x=price, line_color=color, line_dash='dash', line_width=lw,
                           annotation_text=label, annotation_font_color=color, annotation_font_size=11)

    fig_dist.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=11),
        xaxis=dict(gridcolor=_PLT_GRID, title=f'{_tok_label} Price at Day 30 ($)',
                   tickformat='.5f', zeroline=False, showgrid=True,
                   gridwidth=1, minor=dict(gridcolor='rgba(58,90,120,0.15)', gridwidth=1)),
        yaxis=dict(gridcolor=_PLT_GRID, title='Probability Density',
                   zeroline=False, showgrid=True, gridwidth=1),
        legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR, font=dict(size=11),
                    orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5),
        height=540, margin=dict(t=50, b=60, l=60, r=30), hovermode='x unified'
    )
    st.plotly_chart(fig_dist, use_container_width=True, key=_next_chart_key())

    # ── SCENARIO PROBABILITY TABLE ──
    st.markdown('<div class="section-header">SCENARIO PROBABILITY TABLE — 6 MODELS + ENSEMBLE</div>', unsafe_allow_html=True)

    scenario_keys   = ['P(>+50%)', 'P(>+30%)', 'P(>+10%)', 'P(flat±5%)', 'P(<-10%)', 'P(<-30%)', 'P(<-50%)']
    scenario_labels = ['+50% 🚀', '+30% 📈', '+10% ↗', '±5% ➡', '-10% ↘', '-30% 📉', '-50% 💥']

    rows = []
    for key, label in zip(scenario_keys, scenario_labels):
        row = {'Scenario': label}
        for model_name in distributions:
            val = scenarios[model_name][key]
            row[model_name] = f"{val:.1%}"
        rows.append(row)
    scen_df = pd.DataFrame(rows)
    st.dataframe(scen_df, use_container_width=True, hide_index=True)

    # ── ENSEMBLE SUMMARY CARDS ──
    st.markdown('<div class="section-header">ENSEMBLE DISTRIBUTION SUMMARY</div>', unsafe_allow_html=True)

    ens_sc = scenarios['Ensemble (Blended)']

    def stat_card(label, value, sub, color='#00d4ff'):
        return f'''<div class="metric-card" style="border-top-color:{color}">
            <div class="metric-label">{label}</div>
            <div class="metric-value" style="font-size:18px;">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>'''

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.markdown(stat_card("MEDIAN 30D", f"${ens_sc['Median']:.5f}",
            f"vs spot: {(ens_sc['Median']/spot-1)*100:+.1f}%", '#00d4ff'), unsafe_allow_html=True)
    with sc2:
        st.markdown(stat_card("P(BULL >+30%)", f"{ens_sc['P(>+30%)']:.1%}",
            f"P(>+50%): {ens_sc['P(>+50%)']:.1%}", '#00e676'), unsafe_allow_html=True)
    with sc3:
        st.markdown(stat_card("P(BEAR <-30%)", f"{ens_sc['P(<-30%)']:.1%}",
            f"P(<-50%): {ens_sc['P(<-50%)']:.1%}", '#ff4b6e'), unsafe_allow_html=True)
    with sc4:
        st.markdown(stat_card("90% BAND",
            f"${ens_sc['P5']:.4f}–${ens_sc['P95']:.4f}",
            f"IQR: ${ens_sc['P25']:.4f}–${ens_sc['P75']:.4f}", '#f0a500'), unsafe_allow_html=True)

    # ── FAN CHART ──
    st.markdown('<div class="section-header">ENSEMBLE FAN CHART — 30-DAY PATHS</div>', unsafe_allow_html=True)

    days_fwd = np.arange(1, 31)
    n_paths  = 8000
    np.random.seed(55)

    regime_drift_map = {
        "BULL TREND": 0.30, "BEAR TREND": -0.30, "HIGH VOL / CRISIS": -0.15,
        "LOW VOL / ACCUMULATION": 0.10, "SIDEWAYS / CONSOLIDATION": 0.0, "UNKNOWN": 0.0
    }
    daily_mu_fan    = (mu_hist * (1 - regime_conf) + regime_drift_map.get(regime, 0) * regime_conf) / 365
    # Use GARCH day-1 vol for fan chart
    garch_day1_vol  = garch_result['forecasts'][0] / np.sqrt(365)
    daily_sigma_fan = garch_day1_vol

    paths = np.zeros((n_paths, 30))
    _rng_fan = np.random.default_rng(42)
    _t_scale = np.sqrt((4 - 2) / 4)   # Student-t(4) has variance 2: rescale to unit variance
    Z_fan = np.where(
        _rng_fan.random(n_paths) < 0.25,
        _rng_fan.standard_t(df=4, size=n_paths) * _t_scale,
        _rng_fan.standard_normal(n_paths)
    )
    paths[:, 0] = spot * np.exp(daily_mu_fan + daily_sigma_fan * Z_fan)
    for d in range(1, 30):
        # GARCH vol decays toward long-run
        garch_vol_d = garch_result['forecasts'][d] / np.sqrt(365)
        Z_day = np.where(
            _rng_fan.random(n_paths) < 0.25,
            _rng_fan.standard_t(df=4, size=n_paths) * _t_scale,
            _rng_fan.standard_normal(n_paths)
        )
        paths[:, d] = paths[:, d-1] * np.exp(daily_mu_fan + garch_vol_d * Z_day)

    pcts = {pct: np.percentile(paths, pct, axis=0) for pct in [5, 10, 25, 50, 75, 90, 95]}

    _active_tok_fan = st.session_state.get("active_token_ticker", "XDC")
    _is_dark_fan    = st.session_state.get("dark_mode", True)
    _bg_fan  = "#10151d" if _is_dark_fan else "#ffffff"
    _bg2_fan = "#0c1118" if _is_dark_fan else "#f5f7fa"
    _grid_fan = "#1a2535" if _is_dark_fan else "#e0e6ed"
    _txt_fan  = "#8d9fb5" if _is_dark_fan else "#444455"

    fig_fan = go.Figure()

    # ── All individual MC paths (thin, semi-transparent) ──
    # Colour-code by terminal return: green = above spot, red = below
    _show = paths[_rng_fan.choice(n_paths, size=min(n_paths, 400), replace=False)]
    for _mask, path_col in [
        (_show[:, -1] > spot * 1.10, 'rgba(0,230,118,0.10)'),
        (_show[:, -1] < spot * 0.90, 'rgba(255,75,110,0.10)'),
        ((_show[:, -1] >= spot * 0.90) & (_show[:, -1] <= spot * 1.10), 'rgba(0,212,255,0.07)'),
    ]:
        _grp = _show[_mask]
        if len(_grp) == 0:
            continue
        _xs = np.tile(np.append(np.asarray(days_fwd, dtype=float), np.nan), len(_grp))
        _ys = np.hstack([_grp, np.full((len(_grp), 1), np.nan)]).ravel()
        fig_fan.add_trace(go.Scattergl(
            x=_xs, y=_ys, mode='lines', line=dict(color=path_col, width=0.6),
            showlegend=False, hoverinfo='skip', connectgaps=False,
        ))

    # ── Percentile bands (subtle fills) ──
    for lo, hi, col, name in [
        (pcts[5],  pcts[95], 'rgba(0,212,255,0.03)', '5–95th pct'),
        (pcts[10], pcts[90], 'rgba(0,212,255,0.05)', '10–90th pct'),
        (pcts[25], pcts[75], 'rgba(0,212,255,0.09)', '25–75th pct'),
    ]:
        fig_fan.add_trace(go.Scatter(
            x=np.concatenate([days_fwd, days_fwd[::-1]]),
            y=np.concatenate([hi, lo[::-1]]),
            fill='toself', fillcolor=col, line=dict(width=0), name=name,
            hoverinfo='skip'
        ))

    # ── Orbital median: large glowing markers on key days ──
    orbital_days  = [0, 5, 10, 15, 20, 25, 29]
    orbital_x     = [days_fwd[d] for d in orbital_days]
    orbital_y     = [pcts[50][d] for d in orbital_days]
    # Outer glow ring
    fig_fan.add_trace(go.Scatter(
        x=orbital_x, y=orbital_y,
        mode='markers', name='Median path',
        marker=dict(
            color='rgba(0,212,255,0.15)',
            size=22,
            line=dict(color='rgba(0,212,255,0.5)', width=2)
        ),
        showlegend=False, hoverinfo='skip'
    ))
    # Inner bright dot
    fig_fan.add_trace(go.Scatter(
        x=orbital_x, y=orbital_y,
        mode='markers+lines',
        name=f'Median ({_active_tok_fan})',
        marker=dict(color='#00d4ff', size=10,
                    line=dict(color='#ffffff', width=1.5)),
        line=dict(color='#00d4ff', width=2.5)
    ))

    # ── Reference levels ──
    for label, price, color in [
        ('+50%', spot*1.50, '#00e676'),
        ('+30%', spot*1.30, '#44cc77'),
        ('-30%', spot*0.70, '#ff6688'),
        ('Spot', spot,      '#ffffff'),
    ]:
        fig_fan.add_hline(y=price, line_color=color, line_dash='dash', line_width=1,
                          annotation_text=label, annotation_font_color=color,
                          annotation_font_size=10)

    fig_fan.update_layout(
        plot_bgcolor=_bg_fan, paper_bgcolor=_bg_fan,
        font=dict(family='IBM Plex Sans', color=_txt_fan, size=10),
        xaxis=dict(gridcolor=_grid_fan, title='Days Forward'),
        yaxis=dict(gridcolor=_grid_fan, title=f'{_active_tok_fan} Price ($)', tickformat='.5f'),
        legend=dict(bgcolor=_bg_fan, bordercolor=_grid_fan),
        height=480, margin=dict(t=20, b=50)
    )
    st.plotly_chart(fig_fan, use_container_width=True, key=_next_chart_key())

    # ── CONDITIONAL DISTRIBUTIONS (BTC SCENARIO ANALYSIS) ──
    st.markdown('<div class="section-header">CONDITIONAL DISTRIBUTIONS — BTC SCENARIO ANALYSIS</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:11px;color:#8d9fb5;margin-bottom:12px;">How XDC price distribution shifts under different BTC outcomes in 30 days. Based on empirical BTC↔XDC correlation.</div>', unsafe_allow_html=True)

    with st.spinner("Computing conditional distributions..."):
        cond_dists, rho_btc = compute_conditional_distributions(
            spot, log_rets_xdc,
            log_rets_btc if log_rets_btc is not None else None,
            log_rets_eth if log_rets_eth is not None else None,
            sigma_hist_dyn, n_sims=50_000
        )

    cond_colors = {
        'BTC Bull (+20%)':  '#00e676',
        'BTC Flat (±2%)':   '#6fb8dd',
        'BTC Bear (-20%)':  '#f0a500',
        'BTC Crash (-40%)': '#ff4b6e',
    }

    fig_cond = go.Figure()
    for scenario_label, sims in cond_dists.items():
        try:
            kde = gaussian_kde(sims, bw_method='scott')
            density = kde(price_range)
            fig_cond.add_trace(go.Scatter(
                x=price_range, y=density,
                name=scenario_label,
                line=dict(color=cond_colors.get(scenario_label, '#888'), width=2.5),
                fill='tozeroy',
                fillcolor=f"rgba({','.join(str(int(cond_colors.get(scenario_label,'#888').lstrip('#')[i:i+2],16)) for i in (0,2,4))},0.04)",
                hovertemplate=f"<b>{scenario_label}</b><br>${{x:.5f}}<extra></extra>"
            ))
        except Exception:
            pass

    fig_cond.add_vline(x=spot, line_color='#ffffff', line_dash='dash',
                       annotation_text='SPOT', annotation_font_color='#ffffff')

    fig_cond.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
        xaxis=dict(gridcolor=_PLT_GRID, title='XDC Price at Day 30 ($)', tickformat='.5f'),
        yaxis=dict(gridcolor=_PLT_GRID, title='Probability Density'),
        legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR, font=dict(size=11)),
        height=360, margin=dict(t=20, b=50),
        hovermode='x unified'
    )
    st.plotly_chart(fig_cond, use_container_width=True, key=_next_chart_key())

    # Conditional scenario probability table
    cond_rows = []
    for sc_label, sc_sims in cond_dists.items():
        cond_rows.append({
            'BTC Scenario': sc_label,
            f'P({st.session_state.get("active_token_ticker","TOKEN")} >+30%)': f"{np.mean(sc_sims > spot*1.30):.1%}",
            f'P({st.session_state.get("active_token_ticker","TOKEN")} >+10%)': f"{np.mean(sc_sims > spot*1.10):.1%}",
            f'P({st.session_state.get("active_token_ticker","TOKEN")} flat±5%)': f"{np.mean((sc_sims > spot*0.95) & (sc_sims < spot*1.05)):.1%}",
            f'P({st.session_state.get("active_token_ticker","TOKEN")} <-10%)': f"{np.mean(sc_sims < spot*0.90):.1%}",
            f'P({st.session_state.get("active_token_ticker","TOKEN")} <-30%)': f"{np.mean(sc_sims < spot*0.70):.1%}",
            f'{st.session_state.get("active_token_ticker","TOKEN")} Median': f"${np.median(sc_sims):.5f}",
            f'{st.session_state.get("active_token_ticker","TOKEN")} P5': f"${np.percentile(sc_sims, 5):.5f}",
            f'{st.session_state.get("active_token_ticker","TOKEN")} P95': f"${np.percentile(sc_sims, 95):.5f}",
        })
    st.dataframe(pd.DataFrame(cond_rows), use_container_width=True, hide_index=True)

    st.markdown(f'''
    <div class="warning-box">
        BTC↔{st.session_state.get('active_token_ticker','TOKEN')} empirical correlation (ρ): <strong>{rho_btc:.2f}</strong>
        &nbsp;|&nbsp; BTC β: <strong>{btc_beta:.2f}</strong>
        &nbsp;|&nbsp; ETH β: <strong>{eth_beta:.2f}</strong>
        &nbsp;|&nbsp; F&G today: <strong>{fg_current if fg_current else "N/A"} ({fg_label})</strong>
        &nbsp;|&nbsp; Use BTC scenario → {st.session_state.get('active_token_ticker','TOKEN')} distribution to price barrier/knock-in options.
    </div>
    ''', unsafe_allow_html=True)

    # ── RETURN HISTOGRAM ──
    st.markdown('<div class="section-header">30D RETURN HISTOGRAM — ALL MODELS OVERLAID</div>', unsafe_allow_html=True)
    fig_ret = go.Figure()
    # Draw non-ensemble first, ensemble last so it layers on top
    _sorted_ret = sorted(distributions.keys(), key=lambda m: (m == 'Ensemble (Blended)',))
    for model_name in _sorted_ret:
        sims = distributions[model_name]
        returns_pct = (sims / spot - 1) * 100
        is_ens = model_name == 'Ensemble (Blended)'
        _mc = model_colors.get(model_name, '#888')
        _r, _g, _b = int(_mc[1:3], 16), int(_mc[3:5], 16), int(_mc[5:7], 16)
        fig_ret.add_trace(go.Histogram(
            x=returns_pct, nbinsx=120, name=model_name,
            marker=dict(
                color=f'rgba({_r},{_g},{_b},0.55)' if is_ens else f'rgba({_r},{_g},{_b},0.25)',
                line=dict(color=_mc, width=1.0 if is_ens else 0.5),
            ),
            opacity=0.85 if is_ens else 0.50,
            histnorm='probability density'
        ))
    fig_ret.add_vline(x=0,    line_color='#ffffff', line_dash='dot', line_width=1.5,
                      annotation_text='0%', annotation_font_size=11, annotation_font_color='#ffffff')
    fig_ret.add_vline(x=30,   line_color='#00e676', line_dash='dash', line_width=1,
                      annotation_text='+30%', annotation_font_size=10, annotation_font_color='#00e676')
    fig_ret.add_vline(x=-30,  line_color='#ff4b6e', line_dash='dash', line_width=1,
                      annotation_text='-30%', annotation_font_size=10, annotation_font_color='#ff4b6e')
    fig_ret.update_layout(
        barmode='overlay', plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=11),
        xaxis=dict(gridcolor=_PLT_GRID, title='30-Day Return (%)', range=[-100, 250],
                   zeroline=False, showgrid=True, gridwidth=1,
                   minor=dict(gridcolor='rgba(58,90,120,0.15)', gridwidth=1)),
        yaxis=dict(gridcolor=_PLT_GRID, title='Probability Density',
                   zeroline=False, showgrid=True, gridwidth=1),
        legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR, font=dict(size=11),
                    orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5),
        height=480, margin=dict(t=50, b=60, l=60, r=30)
    )
    st.plotly_chart(fig_ret, use_container_width=True, key=_next_chart_key())

    # ── LIVE MARKET CONTEXT ──
    if mkt_data:
        st.markdown('<div class="section-header">LIVE MARKET CONTEXT (COINGECKO)</div>', unsafe_allow_html=True)
        mkt_cols2 = st.columns(4)
        for i, (lbl, val, col) in enumerate([
            ("7D CHANGE",  f"{(mkt_data.get('price_change_7d') or 0):.1f}%",  '#00d4ff' if (mkt_data.get('price_change_7d') or 0) > 0 else '#ff4b6e'),
            ("30D CHANGE", f"{(mkt_data.get('price_change_30d') or 0):.1f}%", '#00d4ff' if (mkt_data.get('price_change_30d') or 0) > 0 else '#ff4b6e'),
            ("ATH DD",     f"{(mkt_data.get('ath_change_pct') or 0):.1f}%",   '#ff4b6e'),
            ("SENTIMENT",  f"{float(mkt_data.get('sentiment_up') or 50):.0f}%", '#00e676'),
        ]):
            with mkt_cols2[i]:
                st.markdown(stat_card(lbl, val, "CoinGecko live", col), unsafe_allow_html=True)

    # ── MODEL METHODOLOGY ──
    st.markdown(f'''
    <div style="background:#121821;border:1px solid #1f2834;border-radius:8px;padding:16px 20px;
                margin-top:20px;font-size:11px;color:#8d9fb5;line-height:1.9;">
    <div style="color:#00d4ff;font-family:IBM Plex Sans,sans-serif;font-weight:600;font-size:12px;margin-bottom:10px;">
        SIX-MODEL METHODOLOGY
    </div>
    <strong style="color:#6fb8dd;">① Historical GBM</strong> — GBM fitted to XDC's own 180d log-returns. Backward-looking baseline only.<br>
    <strong style="color:{regime_color}">② Regime + Fear/Greed</strong> — Regime via SMA crossover + RSI + vol ratio. Drift tilted by regime × confidence. Fear & Greed Index (alternative.me) shifts drift ±8% at extremes (0=extreme fear → bear tilt; 100=extreme greed → bull tilt).<br>
    <strong style="color:#b388ff">③ Fat-Tail (Student-t)</strong> — Gaussian replaced with Student-t (fitted degrees-of-freedom). Correct weighting on crypto crashes and moonshots that GBM systematically underestimates.<br>
    <strong style="color:#f0a500">④ BTC Market Proxy</strong> — BTC's 90d realised drift × XDC's historical beta to BTC. Captures macro crypto risk-on/risk-off independent of XDC-specific dynamics.<br>
    <strong style="color:#ff8a65">⑤ ETH Market Proxy</strong> — ETH's 90d realised drift × XDC's beta to ETH. Second independent market proxy — ETH and BTC often diverge; this provides non-redundant information.<br>
    <strong style="color:#e040fb">⑥ GARCH(1,1) + Skew-Normal</strong> — Vol clustering model. Captures the phenomenon where high-vol days cluster together (persistence={garch_result["persistence"]:.3f}). Shocks drawn from fitted skew-normal to match the actual asymmetric return distribution.<br>
    <strong style="color:#00d4ff">Ensemble</strong> — Weighted blend. Adjustable weights above. Default: {w1:.0%}/{w2:.0%}/{w3:.0%}/{w4:.0%}/{w5:.0%}/{w6:.0%}.<br>
    <strong style="color:#44cc77">Conditional</strong> — BTC scenario → XDC using empirical correlation structure. Critical for pricing barrier, knock-in, or binary options where BTC direction matters.
    </div>
    ''', unsafe_allow_html=True)
