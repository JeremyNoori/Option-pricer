"""Section: greeks."""
import warnings

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")
from pricer.theme import _next_chart_key  # noqa: F401


def render(ctx):
    _PLT_BG = ctx['_PLT_BG']
    _PLT_GRID = ctx['_PLT_GRID']
    _PLT_TXT = ctx['_PLT_TXT']
    call_greeks_list = ctx['call_greeks_list']
    put_greeks_list = ctx['put_greeks_list']
    strike_labels = ctx['strike_labels']
    strikes = ctx['strikes']
    greek_df = pd.DataFrame([
        {
            'Strike': strike_labels[i],
            'Strike ($)': f"${strikes[i]:.6f}",
            'C Delta': call_greeks_list[i]['delta'],
            'C Gamma': call_greeks_list[i]['gamma'],
            'C Theta': call_greeks_list[i]['theta'],
            'C Vega':  call_greeks_list[i]['vega'],
            'P Delta': put_greeks_list[i]['delta'],
            'P Gamma': put_greeks_list[i]['gamma'],
            'P Theta': put_greeks_list[i]['theta'],
            'P Vega':  put_greeks_list[i]['vega'],
        }
        for i in range(len(strikes))
    ])
    st.dataframe(greek_df, use_container_width=True, hide_index=True)

    fig_greeks = make_subplots(rows=2, cols=2,
        subplot_titles=["DELTA", "GAMMA", "THETA (daily)", "VEGA (per 1% vol)"])
    
    greek_keys = ['delta', 'gamma', 'theta', 'vega']
    positions = [(1,1),(1,2),(2,1),(2,2)]
    
    for (row, col), gk in zip(positions, greek_keys):
        fig_greeks.add_trace(go.Scatter(
            x=strike_labels,
            y=[g[gk] for g in call_greeks_list],
            name=f'Call {gk}', line=dict(color='#00d4ff', width=2)
        ), row=row, col=col)
        fig_greeks.add_trace(go.Scatter(
            x=strike_labels,
            y=[g[gk] for g in put_greeks_list],
            name=f'Put {gk}', line=dict(color='#ff4b6e', width=2)
        ), row=row, col=col)
    
    fig_greeks.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Mono', color=_PLT_TXT, size=10),
        height=500, showlegend=False,
        margin=dict(t=40, b=20)
    )
    for i in range(1, 5):
        fig_greeks.update_xaxes(gridcolor=_PLT_GRID, row=(i-1)//2+1, col=(i-1)%2+1)
        fig_greeks.update_yaxes(gridcolor=_PLT_GRID, row=(i-1)//2+1, col=(i-1)%2+1)
    
    st.plotly_chart(fig_greeks, use_container_width=True, key=_next_chart_key())
