"""Section: payoff."""
import warnings

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")
from pricer.theme import _next_chart_key  # noqa: F401


def render(ctx):
    _PLT_BDR = ctx['_PLT_BDR']
    _PLT_BG = ctx['_PLT_BG']
    _PLT_GRID = ctx['_PLT_GRID']
    _PLT_LEG = ctx['_PLT_LEG']
    _PLT_TXT = ctx['_PLT_TXT']
    call_prices = ctx['call_prices']
    hv = ctx['hv']
    put_prices = ctx['put_prices']
    sigma = ctx['sigma']
    spot = ctx['spot']
    strike_labels = ctx['strike_labels']
    strikes = ctx['strikes']
    selected_strikes_idx = st.multiselect(
        "Select strikes to chart",
        options=list(range(len(strike_labels))),
        default=[0, 3, 6, 8],  # -30%, ATM, +30%, +50%
        format_func=lambda i: f"{strike_labels[i]} (${strikes[i]:.5f})"
    )
    
    if not selected_strikes_idx:
        selected_strikes_idx = [3]
    
    S_range = np.linspace(spot * 0.3, spot * 2.5, 500)
    
    fig_payoff = make_subplots(rows=1, cols=2, subplot_titles=["CALL PAYOFFS AT EXPIRY", "PUT PAYOFFS AT EXPIRY"])
    
    colors_call = ['#00d4ff', '#00e676', '#f0a500', '#b388ff', '#ff8a65']
    colors_put  = ['#ff4b6e', '#ff7043', '#ff8a65', '#ffb74d', '#ffd54f']
    
    for idx_pos, i in enumerate(selected_strikes_idx):
        K_sel = strikes[i]
        premium_c = call_prices[i]
        premium_p = put_prices[i]
        
        pnl_call = np.maximum(S_range - K_sel, 0) - premium_c
        pnl_put  = np.maximum(K_sel - S_range, 0) - premium_p
        
        fig_payoff.add_trace(go.Scatter(
            x=S_range, y=pnl_call, name=f"Call {strike_labels[i]}",
            line=dict(color=colors_call[idx_pos % 5], width=2),
            hovertemplate="Spot: $%{x:.5f}<br>P&L: $%{y:.5f}"
        ), row=1, col=1)
        
        fig_payoff.add_trace(go.Scatter(
            x=S_range, y=pnl_put, name=f"Put {strike_labels[i]}",
            line=dict(color=colors_put[idx_pos % 5], width=2),
            hovertemplate="Spot: $%{x:.5f}<br>P&L: $%{y:.5f}"
        ), row=1, col=2)
    
    for col in [1, 2]:
        fig_payoff.add_hline(y=0, line_dash="dot", line_color="#7b8ea6", row=1, col=col)
        fig_payoff.add_vline(x=spot, line_dash="dash", line_color="#f0a500",
                             annotation_text="SPOT", annotation_font_color="#f0a500", row=1, col=col)
    
    fig_payoff.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Mono', color=_PLT_TXT, size=10),
        xaxis=dict(gridcolor=_PLT_GRID, title='Spot at Expiry'),
        yaxis=dict(gridcolor=_PLT_GRID, title='P&L ($)'),
        xaxis2=dict(gridcolor=_PLT_GRID, title='Spot at Expiry'),
        yaxis2=dict(gridcolor=_PLT_GRID, title='P&L ($)'),
        legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR),
        height=440,
        margin=dict(t=40, b=40)
    )
    st.plotly_chart(fig_payoff, use_container_width=True, key=_next_chart_key())

    # Vol smile — scrollable container to avoid oversized chart at top bracket
    st.markdown('<div class="section-header">IMPLIED VOL SMILE (OTC PRICING)</div>', unsafe_allow_html=True)

    # Expanded strike range for higher-resolution smile
    smile_offsets = np.arange(0.50, 1.81, 0.05)
    smile_labels  = [f"{(o-1)*100:+.0f}%" for o in smile_offsets]
    iv_smile = [sigma * (1 + 0.08 * abs(o - 1)**1.2 + 0.04 * (o - 1)) for o in smile_offsets]

    fig_smile = go.Figure()
    fig_smile.add_trace(go.Scatter(
        x=smile_labels, y=[v * 100 for v in iv_smile],
        line=dict(color='#00d4ff', width=2.5),
        fill='tozeroy', fillcolor='rgba(0,212,255,0.05)',
        name='OTC IV',
        hovertemplate="Strike: %{x}<br>IV: %{y:.1f}%<extra></extra>"
    ))
    fig_smile.add_hline(y=hv * 100, line_dash="dot", line_color="#f0a500",
                         annotation_text=f"HV {hv:.0%}", annotation_font_color="#f0a500")
    fig_smile.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Mono', color=_PLT_TXT, size=11),
        xaxis=dict(gridcolor=_PLT_GRID, title='Strike (% from ATM)',
                   rangeslider=dict(visible=True, thickness=0.08)),
        yaxis=dict(gridcolor=_PLT_GRID, title='Implied Vol (%)',
                   fixedrange=False),
        height=360, margin=dict(t=10, b=40),
        dragmode='pan',
    )
    config_smile = {'scrollZoom': True, 'displayModeBar': True}
    st.plotly_chart(fig_smile, use_container_width=True, key=_next_chart_key(),
                    config=config_smile)
