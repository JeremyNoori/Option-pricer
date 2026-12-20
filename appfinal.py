"""
OTC Structured Options Pricer — Streamlit entrypoint.

The app lives in the `pricer` package:
    pricer/config.py      keys, endpoints, cache TTLs
    pricer/cache.py       Supabase + session cache, manual-refresh switch
    pricer/data.py        market data APIs
    pricer/models.py      pricing models (unit-tested)
    pricer/vol.py         Deribit surface, skew, smile
    pricer/analytics.py   return fits, regimes, GARCH, projections
    pricer/strategies.py  recommendations and the Strategy Lab library
    pricer/theme.py       palette, CSS, chart colours
    pricer/sidebar.py     inputs -> pricing context
    pricer/pricing.py     strike grid
    pricer/ui.py          shared UI pieces
    pricer/sections/      one module per section, each with render(ctx)
"""
import os
import sys

import streamlit as st

st.set_page_config(
    page_title="OTC Options Pricer",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="auto",
)

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from pricer.pricing import build_strike_grid  # noqa: E402
from pricer.sections import (custom, data, dynamics, greeks, lab, matrix,  # noqa: E402
                             payoff, reverse, structures, surface)
from pricer.sidebar import render_sidebar  # noqa: E402
from pricer.theme import apply_theme, reset_chart_keys  # noqa: E402
from pricer.ui import register_plot_template, render_topbar  # noqa: E402

# Section registry: key -> (label, module). Only the selected section runs, so a
# click or a slider move recomputes one view instead of all ten.
SECTIONS = {
    "matrix":     ("Matrix", matrix),
    "payoff":     ("Payoffs", payoff),
    "greeks":     ("Greeks", greeks),
    "structures": ("Structures", structures),
    "custom":     ("Custom", custom),
    "reverse":    ("Quote Check", reverse),
    "surface":    ("Vol Surface", surface),
    "dynamics":   ("Dynamics", dynamics),
    "lab":        ("Strategy Lab", lab),
    "data":       ("Data", data),
}

reset_chart_keys()
ctx = dict(apply_theme())
register_plot_template(ctx["_dark"])
ctx.update(render_sidebar())
render_topbar(ctx)
ctx.update(build_strike_grid(ctx))

_qp_view = st.query_params.get("view")
if "nav_view" not in st.session_state:
    st.session_state["nav_view"] = _qp_view if _qp_view in SECTIONS else "matrix"
view = st.segmented_control(
    "Section", options=list(SECTIONS), format_func=lambda k: SECTIONS[k][0] if k in SECTIONS else str(k),
    key="nav_view", label_visibility="collapsed",
) or "matrix"
if st.query_params.get("view") != view:
    st.query_params["view"] = view

SECTIONS[view][1].render(ctx)

# End of run: later reruns read cached data again until the next Refresh click.
st.session_state["_force_live"] = False
