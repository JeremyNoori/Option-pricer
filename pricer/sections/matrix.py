"""Section: matrix."""
import warnings

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")
from pricer.theme import _next_chart_key  # noqa: F401


def render(ctx):
    _PLT_BDR = ctx['_PLT_BDR']
    _PLT_BG = ctx['_PLT_BG']
    _PLT_GRID = ctx['_PLT_GRID']
    _PLT_LEG = ctx['_PLT_LEG']
    _PLT_TXT = ctx['_PLT_TXT']
    call_greeks_list = ctx['call_greeks_list']
    call_prices = ctx['call_prices']
    model_choice = ctx['model_choice']
    notional = ctx['notional']
    put_greeks_list = ctx['put_greeks_list']
    put_prices = ctx['put_prices']
    sigma = ctx['sigma']
    spot = ctx['spot']
    strike_labels = ctx['strike_labels']
    strikes = ctx['strikes']
    cols = st.columns(3)
    
    with cols[0]:
        atm_idx = 3
        st.markdown(f'''
        <div class="metric-card call">
            <div class="metric-label">ATM CALL</div>
            <div class="metric-value">${call_prices[atm_idx]:.5f}</div>
            <div class="metric-sub">{call_prices[atm_idx]/spot*100:.2f}% of spot &nbsp;|&nbsp; {notional*call_prices[atm_idx]/spot:,.0f} USD notional premium</div>
        </div>
        ''', unsafe_allow_html=True)
    
    with cols[1]:
        st.markdown(f'''
        <div class="metric-card put">
            <div class="metric-label">ATM PUT</div>
            <div class="metric-value">${put_prices[atm_idx]:.5f}</div>
            <div class="metric-sub">{put_prices[atm_idx]/spot*100:.2f}% of spot &nbsp;|&nbsp; {notional*put_prices[atm_idx]/spot:,.0f} USD notional premium</div>
        </div>
        ''', unsafe_allow_html=True)
    
    with cols[2]:
        pcr = put_prices[atm_idx] / call_prices[atm_idx] if call_prices[atm_idx] > 0 else 0
        st.markdown(f'''
        <div class="metric-card neutral">
            <div class="metric-label">PUT/CALL RATIO (ATM)</div>
            <div class="metric-value">{pcr:.3f}</div>
            <div class="metric-sub">σ (effective) = {sigma:.1%} &nbsp;|&nbsp; {model_choice}</div>
        </div>
        ''', unsafe_allow_html=True)

    st.markdown('<div class="section-header" style="margin-top:24px;">FULL STRIKE GRID</div>', unsafe_allow_html=True)
    
    df = pd.DataFrame({
        'Strike': strike_labels,
        'Strike ($)': strikes,
        'Call ($)': call_prices,
        'Call % spot': [p / spot * 100 for p in call_prices],
        'Put ($)': put_prices,
        'Put % spot': [p / spot * 100 for p in put_prices],
        'Call Δ': [g['delta'] for g in call_greeks_list],
        'Put Δ': [g['delta'] for g in put_greeks_list],
    })
    _px_fmt = "%.6f" if spot < 1 else "%.2f"
    _atm_style = df.style.apply(
        lambda row: ['background-color: rgba(0,212,255,0.09); font-weight:600' if row['Strike'] == 'ATM' else '' for _ in row],
        axis=1)
    st.dataframe(
        _atm_style,
        use_container_width=True,
        hide_index=True,
        column_config={
            'Strike ($)': st.column_config.NumberColumn(format=_px_fmt),
            'Call ($)': st.column_config.NumberColumn(format=_px_fmt),
            'Put ($)': st.column_config.NumberColumn(format=_px_fmt),
            'Call % spot': st.column_config.NumberColumn(format="%.2f%%"),
            'Put % spot': st.column_config.NumberColumn(format="%.2f%%"),
            'Call Δ': st.column_config.NumberColumn(format="%.3f"),
            'Put Δ': st.column_config.NumberColumn(format="%.3f"),
        },
    )
    
    st.markdown('<div class="section-header" style="margin-top:24px;">NOTIONAL PREMIUM BREAKDOWN</div>', unsafe_allow_html=True)
    
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        name='Call Premium', x=strike_labels,
        y=[p * notional / spot for p in call_prices],
        marker_color='#00d4ff', marker_line_width=0, opacity=0.85
    ))
    fig_bar.add_trace(go.Bar(
        name='Put Premium', x=strike_labels,
        y=[p * notional / spot for p in put_prices],
        marker_color='#ff4b6e', marker_line_width=0, opacity=0.85
    ))
    fig_bar.update_layout(
        barmode='group', plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Mono', color=_PLT_TXT, size=11),
        xaxis=dict(gridcolor=_PLT_GRID, title='Strike Level'),
        yaxis=dict(gridcolor=_PLT_GRID, title='Premium (USD)'),
        legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR),
        margin=dict(t=20, b=40),
        height=320
    )
    st.plotly_chart(fig_bar, use_container_width=True, key=_next_chart_key())
