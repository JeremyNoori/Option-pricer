"""Section: price matrix — vanilla calls and puts across the strike grid, each at its own vol."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from pricer.theme import _next_chart_key
from pricer.ui import callout, card, fmt_price, header


def render(ctx):
    spot, notional, sigma = ctx["spot"], ctx["notional"], ctx["sigma"]
    strikes, labels, vols = ctx["strikes"], ctx["strike_labels"], ctx["strike_vols"]
    calls, puts = ctx["call_prices"], ctx["put_prices"]
    cg, pg = ctx["call_greeks_list"], ctx["put_greeks_list"]
    atm = labels.index("ATM")
    flat = ctx["smile_label"] == "flat"

    c1, c2, c3 = st.columns(3)
    with c1:
        card("ATM call", fmt_price(calls[atm], spot),
             f"{calls[atm] / spot:.2%} of spot · ${notional * calls[atm] / spot:,.0f} on ${notional:,.0f} notional",
             "call")
    with c2:
        card("ATM put", fmt_price(puts[atm], spot),
             f"{puts[atm] / spot:.2%} of spot · ${notional * puts[atm] / spot:,.0f} on ${notional:,.0f} notional",
             "put")
    with c3:
        wing = (f"−30% put wing {vols[0]:.1%} · +50% call wing {vols[-1]:.1%}" if not flat
                else "Flat: every strike priced at the ATM vol")
        card("ATM vol", f"{sigma:.1%}", f"{wing}<br>Shape: {ctx['smile_label']}", "warn")

    if not flat and ctx["smile_label"].startswith("flat"):
        callout("Deribit is unavailable, so every strike uses the ATM vol.", "warn")

    header("Strike grid", "Each strike is priced at its own vol from the smile. ATM row highlighted.")
    df = pd.DataFrame({
        "Strike": labels,
        "Strike ($)": strikes,
        "Vol": [v * 100 for v in vols],
        "Call ($)": calls,
        "Call % spot": [p / spot * 100 for p in calls],
        "Call Δ": [g["delta"] for g in cg],
        "Put ($)": puts,
        "Put % spot": [p / spot * 100 for p in puts],
        "Put Δ": [g["delta"] for g in pg],
    })
    px_fmt = "%.6f" if spot < 1 else "%.2f"
    styled = df.style.apply(
        lambda row: ["background-color: rgba(0,212,255,0.09); font-weight:600" if row["Strike"] == "ATM" else ""
                     for _ in row], axis=1)
    st.dataframe(
        styled, use_container_width=True, hide_index=True,
        column_config={
            "Strike ($)": st.column_config.NumberColumn(format=px_fmt),
            "Vol": st.column_config.NumberColumn(format="%.1f%%"),
            "Call ($)": st.column_config.NumberColumn(format=px_fmt),
            "Put ($)": st.column_config.NumberColumn(format=px_fmt),
            "Call % spot": st.column_config.NumberColumn(format="%.2f%%"),
            "Put % spot": st.column_config.NumberColumn(format="%.2f%%"),
            "Call Δ": st.column_config.NumberColumn(format="%.3f"),
            "Put Δ": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    header("Premium and vol by strike", f"USD premium on ${notional:,.0f} notional (bars) and the vol each strike is priced at (line).")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(name="Call premium", x=labels, y=[p * notional / spot for p in calls],
                         marker_color="#00d4ff", opacity=0.85), secondary_y=False)
    fig.add_trace(go.Bar(name="Put premium", x=labels, y=[p * notional / spot for p in puts],
                         marker_color="#ff5c7a", opacity=0.85), secondary_y=False)
    fig.add_trace(go.Scatter(name="Vol", x=labels, y=[v * 100 for v in vols], mode="lines+markers",
                             line=dict(color="#f0a500", width=2), marker=dict(size=6)), secondary_y=True)
    fig.update_layout(barmode="group", height=340, legend=dict(orientation="h", y=1.12, x=0),
                      hovermode="x unified")
    fig.update_yaxes(title_text="Premium (USD)", secondary_y=False, tickprefix="$")
    fig.update_yaxes(title_text="Vol", secondary_y=True, ticksuffix="%", showgrid=False)
    st.plotly_chart(fig, use_container_width=True, key=_next_chart_key())
