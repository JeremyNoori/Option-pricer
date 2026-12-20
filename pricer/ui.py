"""Shared UI components. Sections build their screens from these so the look stays consistent."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from pricer.config import esc

TONES = {"call": "#00d4ff", "put": "#ff5c7a", "warn": "#f0a500", "ok": "#22d38a", "violet": "#b388ff",
         "neutral": "#8fa3b8"}


def fmt_price(x, spot=None):
    """Price formatting that adapts to sub-dollar tokens."""
    ref = spot if spot is not None else x
    return f"${x:,.6f}" if abs(ref) < 1 else f"${x:,.2f}"


def card(label, value, sub="", tone="call"):
    """KPI card. label/value/sub are trusted strings built by the app (escape user text first)."""
    st.markdown(
        f'<div class="metric-card" style="border-top-color:{TONES.get(tone, tone)}">'
        f'<div class="metric-label">{label}</div><div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def header(title, sub=None):
    """Section heading with an optional one-line explanation."""
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="section-sub">{sub}</div>', unsafe_allow_html=True)


def callout(text, kind="info"):
    """Inline note: kind is info | warn | ok."""
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)


def register_plot_template(dark):
    """One Plotly template for every chart: fonts, colours, hover and margins."""
    bg = "#10151d" if dark else "#ffffff"
    grid = "#1c2531" if dark else "#e6ebf1"
    txt = "#9fb0c3" if dark else "#4b5b6d"
    pio.templates["pricer"] = go.layout.Template(layout=dict(
        font=dict(family="IBM Plex Sans, sans-serif", color=txt, size=12),
        paper_bgcolor=bg, plot_bgcolor=bg,
        colorway=["#00d4ff", "#ff5c7a", "#f0a500", "#22d38a", "#b388ff", "#6fb8dd", "#ff8a65"],
        xaxis=dict(gridcolor=grid, zerolinecolor=grid, linecolor=grid, tickfont=dict(family="IBM Plex Mono")),
        yaxis=dict(gridcolor=grid, zerolinecolor=grid, linecolor=grid, tickfont=dict(family="IBM Plex Mono")),
        hoverlabel=dict(bgcolor="#0b1018" if dark else "#ffffff", bordercolor=grid,
                        font=dict(family="IBM Plex Mono", size=12, color="#e6edf5" if dark else "#18212c")),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        margin=dict(t=30, b=40, l=50, r=20),
    ))
    pio.templates.default = "plotly_dark+pricer" if dark else "plotly_white+pricer"


def render_topbar(ctx):
    spot, sigma, T_days, r = ctx["spot"], ctx["sigma"], ctx["T_days"], ctx["r"]
    tkr = esc(st.session_state.get("active_token_ticker", "XDC"))
    smile = "Market smile" if ctx.get("smile_mode", "Market (Deribit)").startswith("Market") else "Flat vol"
    chips = [
        ("Spot", fmt_price(spot), None),
        ("ATM vol", f"{sigma:.1%}", "#f0a500"),
        ("Tenor", f"{T_days}d", None),
        ("Rate", f"{r:.2%}", None),
        ("Model", esc(ctx["model_choice"]), "#b388ff"),
        ("Vol shape", smile, None),
    ]
    chip_html = "".join(
        f'<div class="chip"><div class="chip-k">{k}</div>'
        f'<div class="chip-v"{f" style=color:{c}" if c else ""}>{v}</div></div>' for k, v, c in chips
    )
    st.markdown(f'''
    <div class="topbar">
      <div>
        <div class="topbar-title">OTC Options Pricer <span class="tkr">{tkr}</span></div>
        <div class="topbar-sub">Vanilla and structured options · strike-dependent vol from the listed market</div>
      </div>
      <div class="chips">{chip_html}</div>
    </div>''', unsafe_allow_html=True)
