"""Section: structures."""
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")
from pricer.config import CACHE_TTL_COMPUTATION  # noqa: F401
from pricer.models import ladder_payoff, simulate_snowball  # noqa: F401
from pricer.strategies import recommend_structure  # noqa: F401
from pricer.theme import _next_chart_key  # noqa: F401
from pricer.vol import market_skew_signal  # noqa: F401


def render(ctx):
    T = ctx['T']
    T_days = ctx['T_days']
    _PLT_BG = ctx['_PLT_BG']
    _PLT_GRID = ctx['_PLT_GRID']
    _PLT_LEG = ctx['_PLT_LEG']
    _PLT_TXT = ctx['_PLT_TXT']
    call_prices = ctx['call_prices']
    hv = ctx['hv']
    notional = ctx['notional']
    put_prices = ctx['put_prices']
    r = ctx['r']
    sigma = ctx['sigma']
    spot = ctx['spot']
    strikes = ctx['strikes']
    _skew_pts, _skew_src = market_skew_signal("BTC", T_days)
    recs = recommend_structure(hv, spot, call_prices, put_prices, strikes, T, _skew_pts, _skew_src)
    if _skew_pts is not None:
        st.caption(f"Market skew input: {_skew_pts:+.1f} vol pts (OTM put IV − OTM call IV, {_skew_src}, Deribit).")

    st.markdown('<div class="section-header">STRATEGY RECOMMENDATION ENGINE</div>', unsafe_allow_html=True)

    for rec in recs:
        st.markdown(f'''
        <div class="recommendation-box" style="border-top-color:{rec["color"]}">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <div style="font-family:IBM Plex Sans,sans-serif;font-weight:600;font-size:15px;color:{rec["color"]}">{rec["name"]}</div>
                <div style="font-size:11px;color:#7b8ea6;">SCORE: <span style="color:{rec["color"]}">{rec["score"]}/100</span></div>
            </div>
            <div style="font-size:12px;color:#8fb3d0;margin-bottom:6px;">{rec["rationale"]}</div>
            <div style="font-size:11px;color:#8d9fb5;">⚠ Risk: {rec["risk"]}</div>
        </div>
        ''', unsafe_allow_html=True)

    # ── SNOWBALL AUTOCALLABLE — parameters now in Structures tab
    st.markdown('<div class="section-header" style="margin-top:28px;">SNOWBALL AUTOCALLABLE</div>', unsafe_allow_html=True)

    sb_param_cols = st.columns(4)
    with sb_param_cols[0]:
        barrier_pct = st.slider("Autocall Barrier (%)", 80, 130, 100, key="sb_barrier")
    with sb_param_cols[1]:
        ki_pct = st.slider("Knock-in Barrier (%)", 40, 100, 70, key="sb_ki",
                           help="Daily-monitored. Capital is at risk only if this level trades. Set 100 for no protection.")
    with sb_param_cols[2]:
        coupon_rate = st.slider("Coupon / Period (%)", 1.0, 20.0, 8.0, 0.5, key="sb_coupon") / 100
    with sb_param_cols[3]:
        T_periods = st.slider("Snowball Periods", 1, 12, 4, key="sb_periods")

    barrier = spot * barrier_pct / 100

    snowball_cols = st.columns(3)
    with snowball_cols[0]:
        st.markdown(f'''<div class="metric-card neutral">
            <div class="metric-label">COUPON / PERIOD</div>
            <div class="metric-value">{coupon_rate*100:.1f}%</div>
            <div class="metric-sub">Max return if autocalled period 1: {coupon_rate*100:.1f}%</div>
        </div>''', unsafe_allow_html=True)
    with snowball_cols[1]:
        max_coupon = coupon_rate * T_periods * 100
        st.markdown(f'''<div class="metric-card call">
            <div class="metric-label">MAX COUPON ({T_periods}P)</div>
            <div class="metric-value">{max_coupon:.1f}%</div>
            <div class="metric-sub">Annualised: {max_coupon/(T_days/365):.1f}%</div>
        </div>''', unsafe_allow_html=True)
    _sb = simulate_snowball(spot, barrier_pct, ki_pct, coupon_rate, T_periods, T, r, sigma, 10_000, 42)
    outcomes = _sb["returns_pct"]
    with snowball_cols[2]:
        _fc = _sb["fair_coupon"]
        _edge = (_sb["pv"] - 1) * 100
        _edge_col = '#00e676' if _edge >= 0 else '#ff4b6e'
        st.markdown(f'''<div class="metric-card put">
            <div class="metric-label">FAIR COUPON / PERIOD</div>
            <div class="metric-value">{_fc*100:.2f}%</div>
            <div class="metric-sub">Note PV at {coupon_rate*100:.1f}%: <span style="color:{_edge_col}">{_sb["pv"]*100:.1f}% of par ({_edge:+.1f}%)</span> · P(knock-in) {_sb["p_knock_in"]:.0%}</div>
        </div>''', unsafe_allow_html=True)

    st.caption("Risk-neutral Monte Carlo, 10,000 paths, daily knock-in monitoring. A coupon above the fair "
               "coupon means the note is worth more than par to the investor at this volatility.")
    st.markdown("**Monte Carlo Snowball Outcomes (10,000 paths)**")

    fig_sb = go.Figure()
    fig_sb.add_trace(go.Histogram(
        x=outcomes, nbinsx=60,
        marker_color='#00d4ff', marker_line_width=0,
        opacity=0.7, name='Snowball P&L'
    ))
    fig_sb.add_vline(x=0, line_color='#ff4b6e', line_dash='dash', annotation_text='Breakeven')
    fig_sb.add_vline(x=np.mean(outcomes), line_color='#00e676', annotation_text=f'Mean: {np.mean(outcomes):.1f}%')
    fig_sb.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
        xaxis=dict(gridcolor=_PLT_GRID, title='Return (%)'),
        yaxis=dict(gridcolor=_PLT_GRID, title='Frequency'),
        height=300, margin=dict(t=20, b=40)
    )
    st.plotly_chart(fig_sb, use_container_width=True, key=_next_chart_key())

    prob_pos = np.mean(outcomes > 0) * 100
    st.markdown(f'''
    <div class="warning-box">
        Snowball stats: Mean return = <strong>{np.mean(outcomes):.1f}%</strong>
        &nbsp;|&nbsp; P(positive) = <strong>{prob_pos:.0f}%</strong>
        &nbsp;|&nbsp; Worst 5% = <strong>{np.percentile(outcomes, 5):.1f}%</strong>
        &nbsp;|&nbsp; Best 5% = <strong>{np.percentile(outcomes, 95):.1f}%</strong>
    </div>
    ''', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════
    #  MONTE CARLO SNOWBALL STRUCTURE EXPLORER
    #  Simulates different barrier/coupon/period combinations
    # ══════════════════════════════════════════════════════════════════════
    st.markdown('<div class="section-header" style="margin-top:28px;">SNOWBALL STRUCTURE EXPLORER — MONTE CARLO COMPARISON</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:11px;color:#8d9fb5;margin-bottom:14px;line-height:1.8;">'
        'Compare snowball autocallable structures with different barriers, coupons, and periods. '
        'Each configuration runs 10,000 Monte Carlo paths to compute P&L statistics.</div>',
        unsafe_allow_html=True
    )

    # Configuration controls
    mc_exp_cols = st.columns(3)
    with mc_exp_cols[0]:
        barriers_input = st.multiselect(
            "Barriers to test (%)",
            options=[80, 85, 90, 95, 100, 105, 110, 120, 130],
            default=[85, 95, 100, 110],
            key="mc_barriers"
        )
    with mc_exp_cols[1]:
        coupons_input = st.multiselect(
            "Coupons to test (%/period)",
            options=[2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0],
            default=[4.0, 8.0, 12.0],
            key="mc_coupons"
        )
    with mc_exp_cols[2]:
        periods_input = st.multiselect(
            "Periods to test",
            options=[2, 3, 4, 6, 8, 12],
            default=[3, 4, 6],
            key="mc_periods"
        )

    if barriers_input and coupons_input and periods_input:
        run_explorer = st.button("▶ Run Explorer", key="run_snowball_explorer", type="primary")

        @st.cache_data(ttl=CACHE_TTL_COMPUTATION, show_spinner=False)
        def _run_snowball_explorer(_spot, _barriers, _coupons, _periods, _T, _r, _sigma, _n_mc, _seed, _ki=70):
            results = []
            for b_pct in _barriers:
                for c_pct in _coupons:
                    for n_p in _periods:
                        _res = simulate_snowball(_spot, b_pct, _ki, c_pct / 100, n_p, _T, _r, _sigma, _n_mc, _seed)
                        outs = _res["returns_pct"]
                        results.append({
                            'Barrier (%)': b_pct, 'Coupon (%/P)': c_pct, 'Periods': n_p,
                            'Mean Return': f"{np.mean(outs):.1f}%",
                            'P(Positive)': f"{np.mean(outs > 0)*100:.0f}%",
                            'Worst 5%': f"{np.percentile(outs, 5):.1f}%",
                            'Best 5%': f"{np.percentile(outs, 95):.1f}%",
                            'Sharpe-like': f"{np.mean(outs)/max(np.std(outs),0.01):.2f}",
                            'P(Autocall)': f"{_res['p_autocall']*100:.0f}%",
                            'Fair Coupon': f"{_res['fair_coupon']*100:.2f}%",
                            'PV (% par)': f"{_res['pv']*100:.1f}%",
                            '_mean_raw': float(np.mean(outs)),
                        })
            return results

        if run_explorer or st.session_state.get("_snowball_explorer_ran"):
            if run_explorer:
                st.session_state["_snowball_explorer_ran"] = True
            with st.spinner(f"Running {len(barriers_input)*len(coupons_input)*len(periods_input)} structures × 10,000 paths..."):
                mc_explorer_results = _run_snowball_explorer(
                    spot, tuple(barriers_input), tuple(coupons_input), tuple(periods_input),
                    T, r, sigma, 10_000, 123, ki_pct
                )

            mc_exp_df = pd.DataFrame(mc_explorer_results)

            # Results table
            mc_exp_df = mc_exp_df.sort_values('_mean_raw', ascending=False)
            display_cols_mc = [c for c in mc_exp_df.columns if not c.startswith('_')]
            st.dataframe(mc_exp_df[display_cols_mc],
                          use_container_width=True, hide_index=True)

            # Heatmap of mean returns: barrier vs coupon
            if len(barriers_input) >= 2 and len(coupons_input) >= 2:
                # Use first period setting for heatmap
                p_hm = periods_input[0]
                hm_data = mc_exp_df[mc_exp_df['Periods'] == p_hm]
                if not hm_data.empty:
                    pivot = hm_data.pivot_table(
                        values='_mean_raw', index='Barrier (%)', columns='Coupon (%/P)'
                    )
                    fig_hm = go.Figure(data=go.Heatmap(
                        z=pivot.values,
                        x=[f"{c:.0f}%" for c in pivot.columns],
                        y=[f"{b}%" for b in pivot.index],
                        colorscale=[
                            [0.0, '#ff4b6e'], [0.3, '#f0a500'],
                            [0.5, '#1a2535'], [0.7, '#00d4ff'], [1.0, '#00e676']
                        ],
                        colorbar=dict(title='Mean Return %', tickfont=dict(color='#8d9fb5')),
                        hovertemplate='Barrier: %{y}<br>Coupon: %{x}<br>Mean: %{z:.1f}%<extra></extra>'
                    ))
                    fig_hm.update_layout(
                        title=dict(text=f'Mean Return Heatmap ({p_hm} periods)', font=dict(size=11, color='#6fb8dd')),
                        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
                        font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
                        xaxis=dict(title='Coupon / Period'), yaxis=dict(title='Barrier'),
                        height=320, margin=dict(t=40, b=40)
                    )
                    st.plotly_chart(fig_hm, use_container_width=True, key=_next_chart_key())

            # Best structure highlight (df already sorted by _mean_raw desc)
            best = mc_exp_df.iloc[0]
            st.markdown(f'''
            <div class="recommendation-box" style="border-top-color:#00e676">
                <div style="font-family:IBM Plex Sans,sans-serif;font-weight:600;font-size:14px;color:#00e676;margin-bottom:6px;">OPTIMAL SNOWBALL STRUCTURE</div>
                <div style="font-size:12px;color:#8fb3d0;">
                    Barrier: <strong>{best["Barrier (%)"]:.0f}%</strong> ·
                    Coupon: <strong>{best["Coupon (%/P)"]:.0f}%/period</strong> ·
                    Periods: <strong>{best["Periods"]}</strong> ·
                    Mean Return: <strong>{best["Mean Return"]}</strong> ·
                    P(Positive): <strong>{best["P(Positive)"]}</strong>
                </div>
            </div>
            ''', unsafe_allow_html=True)
        else:
            st.info("Click **Run Explorer** to simulate snowball structures.")
    else:
        st.info("Select at least one barrier, coupon, and period to run the explorer.")
    
    # ── LADDER
    st.markdown('<div class="section-header" style="margin-top:24px;">CALL LADDER (UPSIDE LOCKS)</div>', unsafe_allow_html=True)
    
    rungs = [
        (spot * 1.30, 0.15),  # +30% → lock 15%
        (spot * 1.40, 0.25),  # +40% → lock 25%
        (spot * 1.50, 0.35),  # +50% → lock 35%
    ]
    
    S_ladder = np.linspace(spot * 0.5, spot * 2.0, 400)
    ladder_payoffs = [ladder_payoff(s, spot, rungs) * 100 for s in S_ladder]
    
    fig_lad = go.Figure()
    fig_lad.add_trace(go.Scatter(
        x=S_ladder, y=ladder_payoffs,
        line=dict(color='#00e676', width=2.5),
        fill='tozeroy', fillcolor='rgba(0,230,118,0.05)',
        name='Ladder Payoff'
    ))
    
    # Vanilla call for comparison
    vanilla_call_payoff = [max(s - spot, 0) / spot * 100 for s in S_ladder]
    fig_lad.add_trace(go.Scatter(
        x=S_ladder, y=vanilla_call_payoff,
        line=dict(color='#7b8ea6', width=1.5, dash='dot'),
        name='Vanilla Call'
    ))
    
    for level, locked in rungs:
        fig_lad.add_vline(x=level, line_color='#f0a500', line_dash='dash',
                           annotation_text=f"+{locked*100:.0f}% lock", annotation_font_color='#f0a500')
    
    fig_lad.add_vline(x=spot, line_color=_PLT_TXT, line_dash='dot', annotation_text='SPOT')
    
    fig_lad.update_layout(
        plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
        font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
        xaxis=dict(gridcolor=_PLT_GRID, title='Spot at Expiry'),
        yaxis=dict(gridcolor=_PLT_GRID, title='Return (%)'),
        legend=dict(bgcolor=_PLT_LEG),
        height=320, margin=dict(t=20, b=40)
    )
    st.plotly_chart(fig_lad, use_container_width=True, key=_next_chart_key())
    
    # Ladder premium cost
    cost_30c = call_prices[6]  # +30% call
    cost_40c = call_prices[7]  # +40% call
    cost_50c = call_prices[8]  # +50% call
    ladder_cost = cost_30c - cost_40c + cost_40c - cost_50c  # simplified
    st.markdown(f'''
    <div class="warning-box">
        Ladder indicative cost (call spread 30%→50%): <strong>${cost_30c - cost_50c:.6f}</strong> per unit 
        &nbsp;|&nbsp; USD: <strong>${(cost_30c - cost_50c) * notional / spot:,.0f}</strong>
    </div>
    ''', unsafe_allow_html=True)
