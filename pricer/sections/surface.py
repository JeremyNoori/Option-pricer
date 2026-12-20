"""Section: surface."""
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")
from pricer.cache import _cache_clear_all, _request_live_refresh  # noqa: F401
from pricer.config import CACHE_TTL_COMPUTATION, CACHE_TTL_DERIBIT  # noqa: F401
from pricer.data import cached_coin_history, cached_deribit_book, cached_deribit_dvol, cached_deribit_index  # noqa: F401
from pricer.models import black_scholes  # noqa: F401
from pricer.theme import _next_chart_key  # noqa: F401
from pricer.vol import compute_skew_metrics, estimate_xdc_iv, parse_book_summary  # noqa: F401


def render(ctx):
    sigma = ctx['sigma']
    _PLT_BDR = ctx['_PLT_BDR']
    _PLT_BG = ctx['_PLT_BG']
    _PLT_BG2 = ctx['_PLT_BG2']
    _PLT_GRID = ctx['_PLT_GRID']
    _PLT_LEG = ctx['_PLT_LEG']
    _PLT_TXT = ctx['_PLT_TXT']
    r = ctx['r']
    spot = ctx['spot']
    st.markdown('<div class="section-header">LIVE VOLATILITY SURFACE — DERIBIT</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:11px;color:#8d9fb5;margin-bottom:16px;line-height:1.8;">'
        'Live implied vol surfaces from Deribit (BTC, ETH, SOL). '
        'All data is public — no API key required. '
        'XDC has no listed options: its vol is estimated as a proxy from BTC/ETH surface '
        'with a micro-cap illiquidity premium applied.</div>',
        unsafe_allow_html=True
    )

    # ── Controls ────────────────────────────────────────────────────
    ctrl_cols = st.columns([2, 2, 2, 3])
    with ctrl_cols[0]:
        # Default to sidebar token if it has a Deribit surface (BTC/ETH/SOL) or XDC proxy
        _sidebar_tok = st.session_state.get("active_token_ticker", "BTC")
        _surface_tokens = ["BTC", "ETH", "SOL", "XDC"]
        _default_vs = _sidebar_tok if _sidebar_tok in _surface_tokens else "BTC"
        surface_asset = st.selectbox("Primary Asset", _surface_tokens,
                                     index=_surface_tokens.index(_default_vs), key="vs_asset")
    with ctrl_cols[1]:
        iv_col_choice = st.selectbox("IV Type", ["mark_iv", "mid_iv", "bid_iv", "ask_iv"], key="vs_ivcol")
    with ctrl_cols[2]:
        opt_type_filter = st.selectbox("Option Type", ["Both", "call", "put"], key="vs_opttype")
    with ctrl_cols[3]:
        xdc_T_days_vs   = st.slider("XDC Tenor for IV Proxy (days)", 7, 180, 30, key="vs_xdcT")
        xdc_moneyness_vs = st.slider("XDC Moneyness for IV Proxy", 0.5, 2.0, 1.0, 0.05, key="vs_xdcmon")

    # ── XDC uses BTC/ETH proxy — override surface_asset for Deribit calls ──
    _is_xdc_surface = (surface_asset == "XDC")
    _deribit_asset  = "BTC" if _is_xdc_surface else surface_asset

    refresh_btn = st.button("🔄  Refresh Live Data", key="vs_refresh")

    # All Deribit data now uses @st.cache_data — no manual session_state needed
    if refresh_btn:
        _cache_clear_all()
        _request_live_refresh()
        st.rerun()

    idx_price = cached_deribit_index(_deribit_asset)
    book_raw  = cached_deribit_book(_deribit_asset)
    last_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")

    # Parse
    df_surface = parse_book_summary(book_raw, idx_price)

    # BTC/ETH for XDC proxy
    btc_idx  = cached_deribit_index("BTC")
    eth_idx  = cached_deribit_index("ETH")
    df_btc   = parse_book_summary(cached_deribit_book("BTC"), btc_idx)
    df_eth   = parse_book_summary(cached_deribit_book("ETH"), eth_idx)

    # ── Live index prices banner ─────────────────────────────────────
    price_cols = st.columns(5)
    prices_map = {
        "BTC": (btc_idx, "#f0a500"),
        "ETH": (eth_idx, "#b388ff"),
        "XDC": (spot,    "#00d4ff"),
    }
    if surface_asset == "SOL":
        sol_idx = cached_deribit_index("SOL")
        prices_map["SOL"] = (sol_idx, "#00e676")

    for i, (asset, (px_val, col)) in enumerate(prices_map.items()):
        with price_cols[i]:
            st.markdown(f'''
            <div class="metric-card" style="border-top-color:{col};padding:12px 16px;">
                <div class="metric-label">{asset} INDEX</div>
                <div class="metric-value" style="font-size:20px;color:{col};">
                    {"${:,.2f}".format(px_val) if px_val else "N/A"}
                </div>
                <div class="metric-sub">Deribit live</div>
            </div>''', unsafe_allow_html=True)

    with price_cols[-1]:
        st.markdown(f'''
        <div style="font-size:10px;color:#7b8ea6;padding:12px 0;">
            Last fetch:<br><span style="color:#6fb8dd">{last_time}</span><br>
            Instruments: <span style="color:#6fb8dd">{len(df_surface)}</span>
        </div>''', unsafe_allow_html=True)

    if df_surface.empty:
        st.warning("⚠️  No data returned from Deribit. Check your internet connection or click Refresh.")
        st.stop()

    # Apply option type filter
    if opt_type_filter != "Both":
        df_surface = df_surface[df_surface["option_type"] == opt_type_filter]

    # ── DVOL History ─────────────────────────────────────────────────
    st.markdown('<div class="section-header" style="margin-top:20px;">DVOL INDEX — 30-DAY HISTORY (BTC & ETH)</div>', unsafe_allow_html=True)

    dvol_btc = cached_deribit_dvol("BTC", 30)
    dvol_eth = cached_deribit_dvol("ETH", 30)

    fig_dvol = go.Figure()
    if dvol_btc:
        ts_btc = [datetime.fromtimestamp(t/1000) for t, v in dvol_btc]
        vl_btc = [v for t, v in dvol_btc]
        fig_dvol.add_trace(go.Scatter(
            x=ts_btc, y=vl_btc, name="BTC DVOL",
            line=dict(color="#f0a500", width=2),
            fill="tozeroy", fillcolor="rgba(240,165,0,0.06)"
        ))
    if dvol_eth:
        ts_eth = [datetime.fromtimestamp(t/1000) for t, v in dvol_eth]
        vl_eth = [v for t, v in dvol_eth]
        fig_dvol.add_trace(go.Scatter(
            x=ts_eth, y=vl_eth, name="ETH DVOL",
            line=dict(color="#b388ff", width=2),
            fill="tozeroy", fillcolor="rgba(179,136,255,0.05)"
        ))

    if dvol_btc or dvol_eth:
        fig_dvol.update_layout(
            plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
            font=dict(family="IBM Plex Sans", color=_PLT_TXT, size=10),
            xaxis=dict(gridcolor=_PLT_GRID),
            yaxis=dict(gridcolor=_PLT_GRID, title="DVOL (%)"),
            legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR),
            height=240, margin=dict(t=10, b=40)
        )
        st.plotly_chart(fig_dvol, use_container_width=True, key=_next_chart_key())
    else:
        st.info("DVOL history unavailable — Deribit may be rate-limiting. Try Refresh.")

    # ── 3D VOL SURFACE ────────────────────────────────────────────────
    if _is_xdc_surface:
        st.info("XDC has no listed options on Deribit. Showing BTC surface as reference — "
                "scroll down for the XDC proxy IV curve with illiquidity premium applied.")
    st.markdown(f'<div class="section-header">{surface_asset} VOLATILITY SURFACE — 3D{"  (BTC REFERENCE)" if _is_xdc_surface else ""}</div>', unsafe_allow_html=True)

    # Build surface grid
    df_for_surface = df_surface[df_surface[iv_col_choice].notna()].copy()
    expiries_uniq  = sorted(df_for_surface["T_days"].unique())
    mon_grid       = np.linspace(0.55, 1.65, 45)

    if len(expiries_uniq) >= 2:
        surface_z = np.full((len(expiries_uniq), len(mon_grid)), np.nan)
        for i, T in enumerate(expiries_uniq):
            sl = df_for_surface[df_for_surface["T_days"] == T].sort_values("moneyness")
            if len(sl) >= 2:
                try:
                    surface_z[i, :] = np.interp(
                        mon_grid, sl["moneyness"].values,
                        sl[iv_col_choice].values, left=np.nan, right=np.nan
                    )
                except Exception:
                    pass

        fig_3d = go.Figure(data=[go.Surface(
            x=mon_grid,
            y=expiries_uniq,
            z=surface_z,
            colorscale=[
                [0.0,  "#0d1117"],
                [0.2,  "#003d5c"],
                [0.4,  "#005580"],
                [0.6,  "#00d4ff"],
                [0.8,  "#f0a500"],
                [1.0,  "#ff4b6e"],
            ],
            opacity=0.92,
            colorbar=dict(
                title=dict(text="IV (%)", font=dict(color="#8d9fb5", size=10)),
                tickfont=dict(color="#8d9fb5", size=9),
                len=0.6
            ),
            hovertemplate=(
                "Moneyness: %{x:.2f}<br>"
                "Tenor: %{y}d<br>"
                "IV: %{z:.1f}%<extra></extra>"
            )
        )])

        fig_3d.update_layout(
            scene=dict(
                xaxis=dict(title="Moneyness (K/S)", gridcolor=_PLT_GRID,
                           backgroundcolor=_PLT_BG2, color="#8d9fb5"),
                yaxis=dict(title="Tenor (days)", gridcolor=_PLT_GRID,
                           backgroundcolor=_PLT_BG2, color="#8d9fb5"),
                zaxis=dict(title="IV (%)", gridcolor=_PLT_GRID,
                           backgroundcolor=_PLT_BG2, color="#8d9fb5"),
                bgcolor="#0a0c10",
            ),
            paper_bgcolor=_PLT_BG,
            font=dict(family="IBM Plex Sans", color=_PLT_TXT, size=10),
            height=520,
            margin=dict(t=20, b=0, l=0, r=0)
        )
        st.plotly_chart(fig_3d, use_container_width=True, key=_next_chart_key())
    else:
        st.info("Need at least 2 expiries to render 3D surface. Data may be loading.")

    # ── 2D SMILE SLICES ───────────────────────────────────────────────
    st.markdown(f'<div class="section-header">{surface_asset} VOL SMILE — BY EXPIRY</div>', unsafe_allow_html=True)

    # Let user pick which expiries to show
    expiry_labels = {}
    for T in expiries_uniq:
        grp = df_for_surface[df_for_surface["T_days"] == T]
        if not grp.empty:
            expiry_labels[T] = f"{grp['expiry_str'].iloc[0]} ({T}d)"

    selected_expiries = st.multiselect(
        "Select expiries to plot",
        options=list(expiry_labels.keys()),
        default=list(expiry_labels.keys())[:min(5, len(expiry_labels))],
        format_func=lambda t: expiry_labels.get(t, str(t)),
        key="vs_expiry_sel"
    )

    smile_palette = ["#00d4ff", "#f0a500", "#00e676", "#b388ff",
                     "#ff4b6e", "#ff8a65", "#e040fb", "#44cc77"]

    fig_smile2d = go.Figure()
    for i, T in enumerate(selected_expiries):
        sl = df_for_surface[df_for_surface["T_days"] == T].sort_values("moneyness")
        col_s = smile_palette[i % len(smile_palette)]
        lbl   = expiry_labels.get(T, f"{T}d")

        # Mark IV line
        sl_iv = sl[sl[iv_col_choice].notna()]
        if not sl_iv.empty:
            fig_smile2d.add_trace(go.Scatter(
                x=sl_iv["moneyness"], y=sl_iv[iv_col_choice],
                name=lbl, line=dict(color=col_s, width=2),
                hovertemplate=f"<b>{lbl}</b><br>Mon: %{{x:.3f}}<br>IV: %{{y:.1f}}%<extra></extra>"
            ))

        # Bid/ask shading
        sl_ba = sl[sl["bid_iv"].notna() & sl["ask_iv"].notna()]
        if not sl_ba.empty:
            fig_smile2d.add_trace(go.Scatter(
                x=pd.concat([sl_ba["moneyness"], sl_ba["moneyness"].iloc[::-1]]),
                y=pd.concat([sl_ba["ask_iv"], sl_ba["bid_iv"].iloc[::-1]]),
                fill="toself",
                fillcolor=col_s.replace(")", ",0.07)").replace("rgb", "rgba") if "rgb" in col_s
                          else f"rgba({int(col_s[1:3],16)},{int(col_s[3:5],16)},{int(col_s[5:7],16)},0.07)",
                line=dict(width=0), showlegend=False, hoverinfo="skip"
            ))

    fig_smile2d.add_vline(x=1.0, line_color="#ffffff", line_dash="dot",
                          annotation_text="ATM", annotation_font_color="#ffffff")
    fig_smile2d.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family="IBM Plex Sans", color=_PLT_TXT, size=10),
        xaxis=dict(gridcolor=_PLT_GRID, title="Moneyness (K/S)"),
        yaxis=dict(gridcolor=_PLT_GRID, title=f"{iv_col_choice} (%)"),
        legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR),
        height=400, margin=dict(t=10, b=50),
        hovermode="x unified"
    )
    st.plotly_chart(fig_smile2d, use_container_width=True, key=_next_chart_key())

    # ── TERM STRUCTURE ────────────────────────────────────────────────
    st.markdown(f'<div class="section-header">ATM TERM STRUCTURE — {surface_asset} vs BTC vs ETH</div>', unsafe_allow_html=True)

    def get_atm_term_structure(df, iv_col):
        """Extract ATM IV (moneyness closest to 1.0) per expiry."""
        pts = []
        for T, grp in df[df[iv_col].notna()].groupby("T_days"):
            atm_idx = (grp["moneyness"] - 1.0).abs().idxmin()
            pts.append((T, grp.loc[atm_idx, iv_col]))
        return sorted(pts)

    fig_ts = go.Figure()
    for asset_name, df_ts, col_ts in [
        (surface_asset, df_surface, "#00d4ff"),
        ("BTC",         df_btc,     "#f0a500"),
        ("ETH",         df_eth,     "#b388ff"),
    ]:
        if df_ts.empty:
            continue
        pts = get_atm_term_structure(df_ts, iv_col_choice if iv_col_choice in df_ts.columns else "mark_iv")
        if pts:
            xs, ys = zip(*pts)
            fig_ts.add_trace(go.Scatter(
                x=xs, y=ys, name=f"{asset_name} ATM",
                line=dict(color=col_ts, width=2.5),
                mode="lines+markers",
                marker=dict(size=5, color=col_ts),
                hovertemplate=f"<b>{asset_name}</b> %{{x}}d: %{{y:.1f}}%<extra></extra>"
            ))

    fig_ts.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family="IBM Plex Sans", color=_PLT_TXT, size=10),
        xaxis=dict(gridcolor=_PLT_GRID, title="Tenor (days)"),
        yaxis=dict(gridcolor=_PLT_GRID, title="ATM IV (%)"),
        legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR),
        height=300, margin=dict(t=10, b=50)
    )
    st.plotly_chart(fig_ts, use_container_width=True, key=_next_chart_key())

    # ── SKEW & METRICS TABLE ─────────────────────────────────────────
    st.markdown(f'<div class="section-header">{surface_asset} SKEW METRICS BY EXPIRY</div>', unsafe_allow_html=True)

    skew_df = compute_skew_metrics(df_surface, iv_col_choice)
    if not skew_df.empty:
        st.dataframe(skew_df, use_container_width=True, hide_index=True)

        # Skew term structure plot
        fig_skew = make_subplots(rows=1, cols=2,
            subplot_titles=["ATM IV Term Structure", "25-Delta Skew Term Structure"])

        valid_atm  = skew_df[skew_df["ATM IV %"].notna()]
        valid_skew = skew_df[skew_df["25d Skew"].notna()]

        if not valid_atm.empty:
            fig_skew.add_trace(go.Scatter(
                x=valid_atm["T_days"], y=valid_atm["ATM IV %"],
                line=dict(color="#00d4ff", width=2.5),
                mode="lines+markers", name="ATM IV"
            ), row=1, col=1)

        if not valid_skew.empty:
            colors_skew = ["#ff4b6e" if v > 0 else "#00e676"
                           for v in valid_skew["25d Skew"]]
            fig_skew.add_trace(go.Bar(
                x=valid_skew["T_days"], y=valid_skew["25d Skew"],
                marker_color=colors_skew, name="25d Skew"
            ), row=1, col=2)
            fig_skew.add_hline(y=0, line_color="#7b8ea6",
                                line_dash="dot", row=1, col=2)

        fig_skew.update_layout(
            plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
            font=dict(family="IBM Plex Sans", color=_PLT_TXT, size=10),
            height=280, showlegend=False, margin=dict(t=40, b=40)
        )
        for c in [1, 2]:
            fig_skew.update_xaxes(gridcolor=_PLT_GRID, title_text="Tenor (days)", row=1, col=c)
            fig_skew.update_yaxes(gridcolor=_PLT_GRID, title_text="IV (%)", row=1, col=c)
        st.plotly_chart(fig_skew, use_container_width=True, key=_next_chart_key())

    # ── XDC HISTORICAL VOLATILITY SURFACE ─────────────────────────────
    _active_tok_vs = st.session_state.get("active_token_ticker", "XDC")
    st.markdown(f'<div class="section-header">{_active_tok_vs} HISTORICAL VOL ANALYSIS</div>', unsafe_allow_html=True)

    # Fetch historical data for vol computation (Streamlit-cached)
    _cid_vs = st.session_state.get("active_coin_id", "xdce-crowd-sale")
    _cid_vs = _cid_vs if _cid_vs != "custom" else "xdce-crowd-sale"
    _ticker_vs = st.session_state.get("active_token_ticker", "XDC")
    xdc_hist_prices = cached_coin_history(_cid_vs, _ticker_vs, 365)

    if xdc_hist_prices and len(xdc_hist_prices) > 30:
        xdc_log_rets_vs = np.log(np.array(xdc_hist_prices[1:]) / np.array(xdc_hist_prices[:-1]))

        # Compute rolling HV for multiple windows (cached)
        @st.cache_data(ttl=CACHE_TTL_COMPUTATION, show_spinner=False)
        def _compute_rolling_hv(_log_rets_tuple, _windows):
            log_rets_arr = np.array(_log_rets_tuple)
            result = {}
            for w in _windows:
                if len(log_rets_arr) >= w:
                    # Vectorized rolling std
                    rolling = []
                    for i in range(w, len(log_rets_arr)):
                        rolling.append(float(np.std(log_rets_arr[i-w:i]) * np.sqrt(365) * 100))
                    result[w] = rolling
            return result

        windows = [7, 14, 30, 60, 90, 180]
        hv_series = _compute_rolling_hv(tuple(xdc_log_rets_vs.tolist()), tuple(windows))

        # Plot rolling HV
        hv_palette = ['#00d4ff', '#00e676', '#f0a500', '#b388ff', '#ff8a65', '#e040fb']
        fig_xdc_hv = go.Figure()
        for i, (w, series) in enumerate(hv_series.items()):
            fig_xdc_hv.add_trace(go.Scatter(
                x=list(range(len(series))), y=series,
                name=f'{w}d HV', line=dict(color=hv_palette[i % len(hv_palette)], width=2 if w == 30 else 1.2),
                opacity=1.0 if w == 30 else 0.7,
                hovertemplate=f'{w}d HV: %{{y:.1f}}%<extra></extra>'
            ))
        fig_xdc_hv.update_layout(
            plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
            font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
            xaxis=dict(gridcolor=_PLT_GRID, title='Days (most recent right)'),
            yaxis=dict(gridcolor=_PLT_GRID, title='Annualised HV (%)'),
            legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR),
            height=320, margin=dict(t=10, b=40),
            title=dict(text=f'{_active_tok_vs} Rolling Historical Volatility', font=dict(size=11, color='#6fb8dd'))
        )
        st.plotly_chart(fig_xdc_hv, use_container_width=True, key=_next_chart_key())

        # HV metrics cards
        hv_cards = st.columns(len(windows))
        for i, w in enumerate(windows):
            if w in hv_series and len(hv_series[w]) > 0:
                current_hv = hv_series[w][-1]
                with hv_cards[i]:
                    st.markdown(f'''<div class="metric-card" style="border-top-color:{hv_palette[i % len(hv_palette)]}">
                        <div class="metric-label">{w}D HV</div>
                        <div class="metric-value" style="font-size:18px;color:{hv_palette[i % len(hv_palette)]};">{current_hv:.1f}%</div>
                        <div class="metric-sub">Annualised</div>
                    </div>''', unsafe_allow_html=True)

        # Synthetic XDC vol term structure from historical windows
        st.markdown(f'<div class="section-header">{_active_tok_vs} SYNTHETIC VOL TERM STRUCTURE</div>', unsafe_allow_html=True)
        tenor_days_ts = [7, 14, 30, 60, 90, 180]
        xdc_hv_ts = []
        for w in tenor_days_ts:
            if w in hv_series and len(hv_series[w]) > 0:
                xdc_hv_ts.append(hv_series[w][-1])
            else:
                xdc_hv_ts.append(None)

        fig_xdc_ts = go.Figure()
        valid_tenors = [t for t, v in zip(tenor_days_ts, xdc_hv_ts) if v is not None]
        valid_hvs = [v for v in xdc_hv_ts if v is not None]
        if valid_tenors:
            fig_xdc_ts.add_trace(go.Scatter(
                x=valid_tenors, y=valid_hvs,
                name=f'{_active_tok_vs} HV Term Structure',
                line=dict(color='#00d4ff', width=3),
                mode='lines+markers', marker=dict(size=8, color='#00d4ff')
            ))
        fig_xdc_ts.update_layout(
            plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
            font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
            xaxis=dict(gridcolor=_PLT_GRID, title='Tenor (days)'),
            yaxis=dict(gridcolor=_PLT_GRID, title='HV (%)'),
            height=260, margin=dict(t=10, b=40), showlegend=False
        )
        st.plotly_chart(fig_xdc_ts, use_container_width=True, key=_next_chart_key())
    else:
        st.info(f"Could not fetch {_active_tok_vs} price history for vol calculation.")

    # ── XDC VOL PROXY ─────────────────────────────────────────────────
    st.markdown(f'<div class="section-header">{st.session_state.get("active_token_ticker","XDC")} IMPLIED VOL PROXY — FROM BTC/ETH SURFACE</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:11px;color:#8d9fb5;margin-bottom:14px;line-height:1.8;">'
        'The token has no listed options. Its curve is the <strong style="color:#f0a500">vol used for pricing</strong>: '
        'your ATM vol (base + liquidity premium) times the shape of the BTC smile at the same tenor, with '
        'moneyness scaled by the vol ratio. BTC and ETH surfaces are shown for reference.</div>',
        unsafe_allow_html=True
    )

    # Compute proxy across a range of moneynesses for the chosen tenor (cached)
    @st.cache_data(ttl=CACHE_TTL_DERIBIT, show_spinner=False)
    def _compute_xdc_proxy_curve(_df_btc_hash, _df_eth_hash, _tenor, _df_btc, _df_eth, _token_atm):
        mon_range = np.arange(0.60, 1.61, 0.05)
        btc_ivs, eth_ivs, xdc_ivs = [], [], []
        for mon in mon_range:
            b_iv, e_iv, x_iv = estimate_xdc_iv(_df_btc, _df_eth, mon, _tenor, _token_atm)
            btc_ivs.append(b_iv)
            eth_ivs.append(e_iv)
            xdc_ivs.append(x_iv)
        return mon_range, btc_ivs, eth_ivs, xdc_ivs

    _btc_hash = hash(str(len(df_btc))) if df_btc is not None and len(df_btc) > 0 else 0
    _eth_hash = hash(str(len(df_eth))) if df_eth is not None and len(df_eth) > 0 else 0
    mon_range, btc_ref_ivs, eth_ref_ivs, xdc_proxy_ivs = _compute_xdc_proxy_curve(
        _btc_hash, _eth_hash, xdc_T_days_vs, df_btc, df_eth, round(sigma, 6)
    )

    fig_xdc_proxy = go.Figure()
    if any(v is not None for v in btc_ref_ivs):
        btc_clean = [v if v is not None else np.nan for v in btc_ref_ivs]
        fig_xdc_proxy.add_trace(go.Scatter(
            x=mon_range, y=btc_clean, name="BTC Surface",
            line=dict(color="#f0a500", width=1.5, dash="dot")
        ))
    if any(v is not None for v in eth_ref_ivs):
        eth_clean = [v if v is not None else np.nan for v in eth_ref_ivs]
        fig_xdc_proxy.add_trace(go.Scatter(
            x=mon_range, y=eth_clean, name="ETH Surface",
            line=dict(color="#b388ff", width=1.5, dash="dot")
        ))
    if any(v is not None for v in xdc_proxy_ivs):
        xdc_clean = [v if v is not None else np.nan for v in xdc_proxy_ivs]
        fig_xdc_proxy.add_trace(go.Scatter(
            x=mon_range, y=xdc_clean, name=f"{st.session_state.get('active_token_ticker','XDC')} pricing vol",
            line=dict(color="#00d4ff", width=3),
            fill="tozeroy", fillcolor="rgba(0,212,255,0.05)"
        ))

    # Mark ATM + user's chosen moneyness
    fig_xdc_proxy.add_vline(x=1.0, line_color="#ffffff", line_dash="dot",
                             annotation_text="ATM", annotation_font_color="#ffffff")
    fig_xdc_proxy.add_vline(x=xdc_moneyness_vs, line_color="#00e676", line_dash="dash",
                             annotation_text=f"Your strike ({xdc_moneyness_vs:.2f}×)",
                             annotation_font_color="#00e676")

    fig_xdc_proxy.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family="IBM Plex Sans", color=_PLT_TXT, size=10),
        xaxis=dict(gridcolor=_PLT_GRID, title="Moneyness (Strike / Spot)"),
        yaxis=dict(gridcolor=_PLT_GRID, title="Implied Vol (%)"),
        legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR),
        height=340, margin=dict(t=10, b=50)
    )
    st.plotly_chart(fig_xdc_proxy, use_container_width=True, key=_next_chart_key())

    # Point estimate for user's chosen tenor + moneyness
    btc_pt, eth_pt, xdc_pt = estimate_xdc_iv(df_btc, df_eth, xdc_moneyness_vs, xdc_T_days_vs, sigma)

    proxy_cols = st.columns(4)
    def vs_card(label, val, sub, color):
        v = f"{val:.1f}%" if val is not None else "N/A"
        return f'''<div class="metric-card" style="border-top-color:{color}">
            <div class="metric-label">{label}</div>
            <div class="metric-value" style="font-size:20px;color:{color};">{v}</div>
            <div class="metric-sub">{sub}</div>
        </div>'''

    with proxy_cols[0]:
        st.markdown(vs_card("BTC IV (ref)", btc_pt,
            f"Mon={xdc_moneyness_vs:.2f}, T={xdc_T_days_vs}d", "#f0a500"), unsafe_allow_html=True)
    with proxy_cols[1]:
        st.markdown(vs_card("ETH IV (ref)", eth_pt,
            f"Mon={xdc_moneyness_vs:.2f}, T={xdc_T_days_vs}d", "#b388ff"), unsafe_allow_html=True)
    with proxy_cols[2]:
        st.markdown(vs_card(f"{st.session_state.get('active_token_ticker','XDC')} PRICING VOL", xdc_pt,
            f"ATM {sigma:.0%} × BTC smile shape", "#00d4ff"), unsafe_allow_html=True)
    with proxy_cols[3]:
        # Price the option at proxy IV
        if xdc_pt is not None:
            proxy_sigma_frac = xdc_pt / 100
            K_proxy  = spot * xdc_moneyness_vs
            T_proxy  = xdc_T_days_vs / 365
            call_proxy = black_scholes(spot, K_proxy, T_proxy, r, proxy_sigma_frac, "call")
            put_proxy  = black_scholes(spot, K_proxy, T_proxy, r, proxy_sigma_frac, "put")
            st.markdown(f'''<div class="metric-card" style="border-top-color:#00e676">
                <div class="metric-label">BS PRICE AT PRICING VOL</div>
                <div style="font-size:13px;color:#00e676;margin-top:6px;">
                    Call: ${call_proxy:.6f} ({call_proxy/spot*100:.2f}% spot)<br>
                    Put:  ${put_proxy:.6f}  ({put_proxy/spot*100:.2f}% spot)
                </div>
                <div class="metric-sub">K={xdc_moneyness_vs:.2f}× spot, T={xdc_T_days_vs}d</div>
            </div>''', unsafe_allow_html=True)
        else:
            st.markdown(vs_card("XDC BS PRICE", None, "Need Deribit BTC data", "#7b8ea6"),
                        unsafe_allow_html=True)

    # ── RAW DATA TABLE ────────────────────────────────────────────────
    with st.expander(f"📋  Raw {surface_asset} Option Data ({len(df_surface)} instruments)"):
        display_cols = ["instrument", "expiry_str", "T_days", "strike",
                        "option_type", "moneyness", "mark_iv", "bid_iv",
                        "ask_iv", "mark_price", "volume_usd", "open_interest",
                        "delta", "gamma", "vega", "theta"]
        display_cols = [c for c in display_cols if c in df_surface.columns]
        st.dataframe(
            df_surface[display_cols].sort_values(["T_days", "moneyness"]),
            use_container_width=True, hide_index=True
        )

    # ── METHODOLOGY NOTE ─────────────────────────────────────────────
    st.markdown('''
    <div style="background:#121821;border:1px solid #1f2834;border-radius:8px;
                padding:16px 20px;margin-top:20px;font-size:11px;color:#8d9fb5;line-height:1.9;">
        <div style="color:#00d4ff;font-family:IBM Plex Sans,sans-serif;font-weight:600;font-size:12px;margin-bottom:10px;">
            DATA SOURCES & METHODOLOGY
        </div>
        <strong style="color:#f0a500;">Deribit API</strong> — Public endpoint, no API key required.
        All prices are mark prices (Deribit's fair value model). bid/ask IVs reflect the live order book.
        Data refreshes on demand (click Refresh).<br>
        <strong style="color:#b388ff;">DVOL Index</strong> — Deribit's proprietary 30-day forward-looking
        implied vol index for BTC and ETH. Analogous to VIX for crypto. Computed from the full options surface.<br>
        <strong style="color:#00d4ff;">XDC Proxy</strong> — No listed options exist for XDC.
        Proxy method: (1) interpolate BTC and ETH IV at same moneyness/tenor,
        (2) average the two, (3) apply 1.5× liquidity premium for micro-cap illiquidity,
        (4) apply wing steepening (OTM options get proportionally higher premium).
        Use the proxy as your OTC anchor — expect counterparties to quote 1.2–2.0× BTC ATM vol.<br>
        <strong style="color:#00e676;">Skew</strong> — 25-delta skew = OTM put IV minus OTM call IV.
        Positive skew = put premium (fear of downside). Crypto typically shows positive skew during risk-off.
    </div>
    ''', unsafe_allow_html=True)
