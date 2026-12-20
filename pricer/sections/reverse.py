"""Section: reverse."""
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
from pricer.config import esc  # noqa: F401
from pricer.models import black_scholes, merton_jump_diffusion, monte_carlo_price, compute_greeks  # noqa: F401
from pricer.theme import _next_chart_key  # noqa: F401


def render(ctx):
    _PLT_BDR = ctx['_PLT_BDR']
    _PLT_BG = ctx['_PLT_BG']
    _PLT_GRID = ctx['_PLT_GRID']
    _PLT_LEG = ctx['_PLT_LEG']
    _PLT_TXT = ctx['_PLT_TXT']
    sigma = ctx['sigma']
    spot = ctx['spot']
    st.markdown('<div class="section-header">REVERSE ENGINEER — COUNTERPARTY QUOTE ANALYSER</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:11px;color:#8d9fb5;margin-bottom:16px;line-height:1.8;">'
        'Enter quotes you received from counterparties. The tool back-solves the implied vol '
        'and implied premium they used, compares against your fair value, and analyses all '
        'quotes together to detect patterns in counterparty pricing.</div>',
        unsafe_allow_html=True
    )

    # ── Session state memory ─────────────────────────────
    if 'quotes' not in st.session_state:
        st.session_state.quotes = []

    # ── Add new quote form ───────────────────────────────
    st.markdown('<div class="section-header">ADD A COUNTERPARTY QUOTE</div>', unsafe_allow_html=True)

    q_col1, q_col2, q_col3, q_col4 = st.columns(4)

    with q_col1:
        q_label       = st.text_input("Counterparty / Label", value=f"CP-{len(st.session_state.quotes)+1}", key='q_label', max_chars=60)
        q_option_type = st.selectbox("Option Type", ["call", "put"], key='q_type')
        q_strike_mode = st.selectbox("Strike Input", ["Price ($)", "% of Spot"], key='q_smode')
        if q_strike_mode == "Price ($)":
            q_strike = st.number_input("Strike ($)", value=float(spot), format="%.6f", key='q_strike_abs')
        else:
            q_spct   = st.number_input("Strike (% of Spot)", value=100.0, key='q_spct')
            q_strike = spot * q_spct / 100
            st.caption(f"= ${q_strike:.6f}")

    with q_col2:
        q_expiry     = st.date_input("Expiry Date", value=(datetime.today() + timedelta(days=90)).date(), key='q_expiry')
        q_T          = max((q_expiry - datetime.today().date()).days, 1) / 365
        q_T_days     = max((q_expiry - datetime.today().date()).days, 1)
        st.caption(f"T = {q_T_days} days")
        q_spot       = st.number_input("Spot at Quote Time ($)", value=float(spot), format="%.6f", key='q_spot')
        q_r          = st.number_input("Risk-Free Rate (%)", value=5.25, key='q_r') / 100

    with q_col3:
        q_quoted_price = st.number_input("Quoted Premium ($)", value=0.0, format="%.6f", key='q_qprice',
                                          help="The dollar premium the counterparty quoted")
        q_quoted_pct   = st.number_input("OR Quoted as % of Spot", value=0.0, format="%.4f", key='q_qpct',
                                          help="If quoted as %, leave dollar field as 0")
        if q_quoted_pct > 0 and q_quoted_price == 0:
            q_quoted_price = q_spot * q_quoted_pct / 100
            st.caption(f"= ${q_quoted_price:.6f}")
        q_notional = st.number_input("Notional (USD)", value=100_000, step=10_000, key='q_notional')

    with q_col4:
        q_notes = st.text_area("Notes (optional)", key='q_notes', height=80,
                                placeholder="e.g. 'Spread includes credit risk', 'negotiated verbally'")
        q_counterparty_claimed_iv = st.number_input("Counterparty Claimed IV % (if disclosed)", 
                                                      value=0.0, key='q_cp_iv',
                                                      help="Leave 0 if they didn't disclose their vol")

    add_col, clear_col = st.columns([1, 4])
    with add_col:
        if st.button("➕  Add Quote", key='q_add'):
            if q_quoted_price > 0:
                # Back-solve IV using Black-Scholes
                def bs_price_for_iv(iv, S, K, T, r, otype):
                    return black_scholes(S, K, T, r, iv, otype)

                try:
                    implied_vol = brentq(
                        lambda iv: bs_price_for_iv(iv, q_spot, q_strike, q_T, q_r, q_option_type) - q_quoted_price,
                        1e-6, 20.0, xtol=1e-6, maxiter=500
                    )
                except Exception:
                    implied_vol = None

                # Our vol at this quote's strike and tenor (smile-aware), then fair value.
                # Fair value = Black-Scholes at our vol; the other models are shown as a range,
                # not averaged in (BS and MC are the same model, so an average double-counts it).
                our_vol = ctx["vol_at"](q_strike, q_spot, q_T_days)
                fv_bs  = black_scholes(q_spot, q_strike, q_T, q_r, our_vol, q_option_type)
                fv_mjd = merton_jump_diffusion(q_spot, q_strike, q_T, q_r, our_vol,
                                               ctx["lam_j"], ctx["mu_j"], ctx["sig_j"], q_option_type)
                fv_mc, _, _ = monte_carlo_price(q_spot, q_strike, q_T, q_r, our_vol, q_option_type)
                fv_mcj, _, _ = monte_carlo_price(q_spot, q_strike, q_T, q_r, our_vol, q_option_type,
                                                  jump=True, lam=ctx["lam_j"], mu_j=ctx["mu_j"], sigma_j=ctx["sig_j"])
                fv_avg = fv_bs
                _vega = compute_greeks(q_spot, q_strike, q_T, q_r, our_vol, q_option_type)["vega"]

                moneyness_pct = (q_spot / q_strike - 1) * 100

                quote_entry = {
                    'label':           q_label,
                    'type':            q_option_type,
                    'strike':          q_strike,
                    'expiry':          str(q_expiry),
                    'T_days':          q_T_days,
                    'T':               q_T,
                    'spot':            q_spot,
                    'r':               q_r,
                    'quoted_price':    q_quoted_price,
                    'notional':        q_notional,
                    'implied_vol':     implied_vol,
                    'claimed_iv':      q_counterparty_claimed_iv if q_counterparty_claimed_iv > 0 else None,
                    'fv_bs':           fv_bs,
                    'fv_mjd':          fv_mjd,
                    'fv_mc':           fv_mc,
                    'fv_mcj':          fv_mcj,
                    'fv_avg':          fv_avg,
                    'our_sigma':       our_vol,
                    'vol_spread_pts':  (implied_vol - our_vol) * 100 if implied_vol else None,
                    'fv_range':        (min(fv_bs, fv_mjd, fv_mc, fv_mcj), max(fv_bs, fv_mjd, fv_mc, fv_mcj)),
                    'vega_per_pt':     _vega,
                    'overcharge_abs':  q_quoted_price - fv_avg,
                    'overcharge_pct':  (q_quoted_price / fv_avg - 1) * 100 if fv_avg > 0 else 0,
                    'moneyness_pct':   moneyness_pct,
                    'notes':           q_notes,
                    'usd_premium':     q_quoted_price * q_notional / q_spot if q_spot > 0 else 0,
                }
                st.session_state.quotes.append(quote_entry)
                st.success(f"✅ Quote from [{q_label}] added. Total quotes: {len(st.session_state.quotes)}")
                st.rerun()
            else:
                st.error("Enter a quoted premium greater than 0")

    with clear_col:
        if st.button("🗑️  Clear All Quotes", key='q_clear'):
            st.session_state.quotes = []
            st.rerun()

    # ── Display stored quotes ────────────────────────────
    if not st.session_state.quotes:
        st.markdown('''
        <div class="warning-box" style="margin-top:20px;">
            No quotes yet. Add your first counterparty quote above.
            You can add up to as many as you want — the analysis below updates automatically.
        </div>
        ''', unsafe_allow_html=True)
    else:
        n_quotes = len(st.session_state.quotes)
        st.markdown(f'<div class="section-header" style="margin-top:24px;">STORED QUOTES ({n_quotes})</div>', unsafe_allow_html=True)

        # ── Individual quote cards ───────────────────────
        for i, q in enumerate(st.session_state.quotes):
            iv_str      = f"{q['implied_vol']:.1%}" if q['implied_vol'] else "N/A (check premium)"
            iv_vs_ours  = ((q['implied_vol'] or 0) - q['our_sigma']) * 100
            overcharge_color = '#ff4b6e' if q['overcharge_abs'] > 0 else '#00e676'
            iv_color    = '#ff4b6e' if iv_vs_ours > 5 else ('#f0a500' if iv_vs_ours > 0 else '#00e676')
            type_color  = '#00d4ff' if q['type'] == 'call' else '#ff4b6e'

            c1, c2, c3, c4, c5 = st.columns([1.5, 1, 1, 1, 0.5])

            with c1:
                st.markdown(f'''
                <div class="metric-card" style="border-top-color:{type_color}">
                    <div class="metric-label">QUOTE #{i+1} — {esc(q["label"])}</div>
                    <div style="font-size:13px;color:{type_color};font-family:IBM Plex Sans,sans-serif;font-weight:600;">{q["type"].upper()} @ ${q["strike"]:.6f}</div>
                    <div class="metric-sub">Expiry: {q["expiry"]} ({q["T_days"]}d) &nbsp;|&nbsp; Spot: ${q["spot"]:.6f}</div>
                    <div class="metric-sub" style="margin-top:4px;color:#7b8ea6;font-size:10px;">{esc(q["notes"][:60]) if q["notes"] else ""}</div>
                </div>
                ''', unsafe_allow_html=True)
            with c2:
                st.markdown(f'''
                <div class="metric-card" style="border-top-color:{overcharge_color}">
                    <div class="metric-label">QUOTED PRICE</div>
                    <div class="metric-value" style="font-size:18px;">${q["quoted_price"]:.6f}</div>
                    <div class="metric-sub">${q["usd_premium"]:,.0f} USD notional</div>
                </div>
                ''', unsafe_allow_html=True)
            with c3:
                st.markdown(f'''
                <div class="metric-card" style="border-top-color:{iv_color}">
                    <div class="metric-label">IMPLIED VOL (BACK-SOLVED)</div>
                    <div class="metric-value" style="font-size:18px;color:{iv_color};">{iv_str}</div>
                    <div class="metric-sub">Our vol at strike: {q["our_sigma"]:.1%} &nbsp;|&nbsp; 
                    Spread: <span style="color:{iv_color}">{iv_vs_ours:+.1f}pp</span></div>
                </div>
                ''', unsafe_allow_html=True)
            with c4:
                st.markdown(f'''
                <div class="metric-card" style="border-top-color:{overcharge_color}">
                    <div class="metric-label">VS OUR FAIR VALUE (AVG)</div>
                    <div class="metric-value" style="font-size:18px;color:{overcharge_color};">{q["overcharge_pct"]:+.1f}%</div>
                    <div class="metric-sub">${q["overcharge_abs"]:+.6f} &nbsp;|&nbsp; Fair: ${q["fv_avg"]:.6f}</div>
                </div>
                ''', unsafe_allow_html=True)
            with c5:
                if st.button("❌", key=f'del_q_{i}', help="Remove this quote"):
                    st.session_state.quotes.pop(i)
                    st.rerun()

        # ── Full breakdown table ─────────────────────────
        st.markdown('<div class="section-header" style="margin-top:20px;">FULL BREAKDOWN TABLE</div>', unsafe_allow_html=True)

        table_rows = []
        for i, q in enumerate(st.session_state.quotes):
            iv_str = f"{q['implied_vol']:.1%}" if q['implied_vol'] else "N/A"
            table_rows.append({
                '#':           i + 1,
                'Label':       q['label'],
                'Type':        q['type'].upper(),
                'Strike':      f"${q['strike']:.6f}",
                'Expiry':      q['expiry'],
                'T (days)':    q['T_days'],
                'Quoted ($)':  f"${q['quoted_price']:.6f}",
                'Impl. Vol':   iv_str,
                'Our vol @K':     f"{q['our_sigma']:.1%}",
                'IV Spread':   f"{((q['implied_vol'] or 0) - q['our_sigma'])*100:+.1f}pp",
                'FV BS':       f"${q['fv_bs']:.6f}",
                'FV Jump':     f"${q['fv_mjd']:.6f}",
                'FV MC':       f"${q['fv_mc']:.6f}",
                'FV Avg':      f"${q['fv_avg']:.6f}",
                'Overcharge':  f"{q['overcharge_pct']:+.1f}%",
                'USD Delta':   f"${q['overcharge_abs'] * q['notional'] / q['spot']:+,.0f}",
                'Moneyness':   f"{q['moneyness_pct']:+.2f}%",
            })

        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        # ── Multi-quote analysis (only when >1 quote) ───
        if n_quotes >= 2:
            st.markdown('<div class="section-header" style="margin-top:24px;">MULTI-QUOTE ANALYSIS</div>', unsafe_allow_html=True)

            # Implied vol comparison chart
            fig_iv = go.Figure()
            labels_q   = [q['label'] for q in st.session_state.quotes]
            ivs        = [(q['implied_vol'] or 0)*100 for q in st.session_state.quotes]
            fv_avgs    = [q['fv_avg'] for q in st.session_state.quotes]
            quoted_ps  = [q['quoted_price'] for q in st.session_state.quotes]
            overcharges= [q['overcharge_pct'] for q in st.session_state.quotes]

            fig_iv = make_subplots(rows=1, cols=2,
                subplot_titles=["IMPLIED VOL BY QUOTE", "QUOTED vs FAIR VALUE"])

            our_vols = [q.get('our_sigma', sigma) * 100 for q in st.session_state.quotes]
            bar_colors = ['#ff4b6e' if iv > ov + 5 else '#f0a500' if iv > ov else '#00e676'
                          for iv, ov in zip(ivs, our_vols)]

            fig_iv.add_trace(go.Bar(
                x=labels_q, y=ivs, name='Implied Vol (%)',
                marker_color=bar_colors, marker_line_width=0,
                text=[f"{v:.1f}%" for v in ivs], textposition='outside'
            ), row=1, col=1)
            fig_iv.add_trace(go.Scatter(
                x=labels_q, y=our_vols, mode='markers', name='Our vol at strike',
                marker=dict(symbol='line-ew-open', size=28, color='#00d4ff', line=dict(width=3))
            ), row=1, col=1)

            fig_iv.add_trace(go.Bar(
                x=labels_q, y=quoted_ps, name='Quoted Price',
                marker_color='#f0a500', marker_line_width=0, opacity=0.8
            ), row=1, col=2)
            fig_iv.add_trace(go.Bar(
                x=labels_q, y=fv_avgs, name='Our fair value',
                marker_color='#00d4ff', marker_line_width=0, opacity=0.8
            ), row=1, col=2)

            fig_iv.update_layout(
                plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
                font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
                barmode='group', height=320,
                legend=dict(bgcolor=_PLT_LEG, bordercolor=_PLT_BDR),
                margin=dict(t=40, b=60)
            )
            for c in [1, 2]:
                fig_iv.update_xaxes(gridcolor=_PLT_GRID, row=1, col=c)
                fig_iv.update_yaxes(gridcolor=_PLT_GRID, row=1, col=c)
            st.plotly_chart(fig_iv, use_container_width=True, key=_next_chart_key())

            # Overcharge analysis
            st.markdown('<div class="section-header">OVERCHARGE ANALYSIS</div>', unsafe_allow_html=True)

            fig_oc = go.Figure(go.Bar(
                x=labels_q, y=overcharges,
                marker_color=['#ff4b6e' if o > 0 else '#00e676' for o in overcharges],
                marker_line_width=0,
                text=[f"{o:+.1f}%" for o in overcharges], textposition='outside'
            ))
            fig_oc.add_hline(y=0, line_color='#7b8ea6', line_dash='dot')
            fig_oc.update_layout(
                plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
                font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
                xaxis=dict(gridcolor=_PLT_GRID),
                yaxis=dict(gridcolor=_PLT_GRID, title='Overcharge vs Fair Value (%)'),
                height=260, margin=dict(t=20, b=60),
                title=dict(text='Quote overcharge vs our average fair value', font=dict(size=11, color='#6fb8dd'))
            )
            st.plotly_chart(fig_oc, use_container_width=True, key=_next_chart_key())

            # Summary statistics across all quotes
            valid_ivs = [q['implied_vol']*100 for q in st.session_state.quotes if q['implied_vol']]
            st.markdown('<div class="section-header">AGGREGATE STATISTICS</div>', unsafe_allow_html=True)

            ag_cols = st.columns(5)
            def ag_card(label, value, sub, color='#00d4ff'):
                return f'''<div class="metric-card" style="border-top-color:{color}">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value" style="font-size:18px;color:{color};">{value}</div>
                    <div class="metric-sub">{sub}</div>
                </div>'''

            with ag_cols[0]:
                avg_iv = np.mean(valid_ivs) if valid_ivs else 0
                _spreads = [q['vol_spread_pts'] for q in st.session_state.quotes if q.get('vol_spread_pts') is not None]
                avg_spread = float(np.mean(_spreads)) if _spreads else 0.0
                st.markdown(ag_card("AVG IMPLIED VOL", f"{avg_iv:.1f}%",
                    f"{avg_spread:+.1f} vol pts vs our vol at each strike", '#f0a500'), unsafe_allow_html=True)
            with ag_cols[1]:
                iv_range = max(valid_ivs) - min(valid_ivs) if len(valid_ivs) > 1 else 0
                st.markdown(ag_card("IV RANGE", f"{iv_range:.1f}pp",
                    f"Min: {min(valid_ivs):.1f}% | Max: {max(valid_ivs):.1f}%", '#b388ff'), unsafe_allow_html=True)
            with ag_cols[2]:
                avg_overcharge = np.mean(overcharges)
                st.markdown(ag_card("AVG OVERCHARGE", f"{avg_overcharge:+.1f}%",
                    f"Worst: {max(overcharges):+.1f}% | Best: {min(overcharges):+.1f}%",
                    '#ff4b6e' if avg_overcharge > 0 else '#00e676'), unsafe_allow_html=True)
            with ag_cols[3]:
                total_usd_overcharge = sum(
                    q['overcharge_abs'] * q['notional'] / q['spot']
                    for q in st.session_state.quotes if q['spot'] > 0
                )
                st.markdown(ag_card("TOTAL USD DELTA", f"${total_usd_overcharge:+,.0f}",
                    "Sum across all quotes vs fair value",
                    '#ff4b6e' if total_usd_overcharge > 0 else '#00e676'), unsafe_allow_html=True)
            with ag_cols[4]:
                # Best quote = closest to our fair value
                best_idx = int(np.argmin([abs(q['overcharge_pct']) for q in st.session_state.quotes]))
                best_q   = st.session_state.quotes[best_idx]
                st.markdown(ag_card("BEST QUOTE", esc(best_q['label']),
                    f"Overcharge: {best_q['overcharge_pct']:+.1f}%", '#00e676'), unsafe_allow_html=True)

            # Narrative verdict
            verdict_color = '#ff4b6e' if avg_overcharge > 15 else '#f0a500' if avg_overcharge > 5 else '#00e676'
            verdict_text  = (
                f"Counterparties are pricing significantly above fair value on average (+{avg_overcharge:.1f}%). "
                f"On average they charge {avg_spread:+.1f} vol points over our vol at the same strike — "
                "push back on the vol, not the premium. Aim for at most +5 vol points over our "
                "strike vol."
                if avg_overcharge > 10 else
                f"Quotes are broadly in line with fair value (avg overcharge: {avg_overcharge:+.1f}%). "
                f"The spread of {avg_spread:+.1f} vol points over our strike vol is within normal OTC bid/ask. "
                "Pick the quote with lowest implied vol."
                if avg_overcharge > 0 else
                f"Counterparties are quoting below your fair value ({avg_overcharge:.1f}%). "
                "Double-check your vol input — or this may be a favourable entry point."
            )
            st.markdown(f'''
            <div class="recommendation-box" style="border-top-color:{verdict_color};margin-top:16px;">
                <div style="font-family:IBM Plex Sans,sans-serif;font-weight:600;font-size:13px;color:{verdict_color};margin-bottom:8px;">
                    VERDICT
                </div>
                <div style="font-size:12px;color:#8fb3d0;line-height:1.8;">{verdict_text}</div>
            </div>
            ''', unsafe_allow_html=True)

        # ── Single quote case ────────────────────────────
        elif n_quotes == 1:
            q = st.session_state.quotes[0]
            iv_str = f"{q['implied_vol']:.1%}" if q['implied_vol'] else "N/A"
            iv_vs = ((q['implied_vol'] or 0) - q['our_sigma']) * 100
            iv_col = '#ff4b6e' if iv_vs > 5 else '#f0a500' if iv_vs > 0 else '#00e676'
            oc_col = '#ff4b6e' if q['overcharge_pct'] > 0 else '#00e676'

            st.markdown(f'''
            <div class="recommendation-box" style="border-top-color:{oc_col};margin-top:16px;">
                <div style="font-family:IBM Plex Sans,sans-serif;font-weight:600;font-size:13px;color:{oc_col};margin-bottom:10px;">
                    SINGLE QUOTE ANALYSIS — {esc(q["label"])}
                </div>
                <div style="font-size:12px;color:#8fb3d0;line-height:2.0;">
                    Quoted premium: <strong style="color:#e8f4fd">${q["quoted_price"]:.6f}</strong>
                    &nbsp;|&nbsp; Our fair value (avg 4 models): <strong style="color:#e8f4fd">${q["fv_avg"]:.6f}</strong><br>
                    Back-solved IV: <strong style="color:{iv_col}">{iv_str}</strong>
                    &nbsp;|&nbsp; Our vol at strike: <strong style="color:#e8f4fd">{q["our_sigma"]:.1%}</strong>
                    &nbsp;|&nbsp; IV spread: <strong style="color:{iv_col}">{iv_vs:+.1f}pp</strong><br>
                    Overcharge vs fair: <strong style="color:{oc_col}">{q["overcharge_pct"]:+.1f}%</strong>
                    &nbsp;|&nbsp; USD impact on ${q["notional"]:,} notional: 
                    <strong style="color:{oc_col}">${q["overcharge_abs"] * q["notional"] / q["spot"]:+,.0f}</strong><br><br>
                    <span style="color:#8d9fb5;">Add more quotes from different counterparties to get a full competitive analysis.</span>
                </div>
            </div>
            ''', unsafe_allow_html=True)

            # Model breakdown for this quote
            st.markdown('<div class="section-header">FAIR VALUE — ALL MODELS vs QUOTED</div>', unsafe_allow_html=True)
            fig_single = go.Figure()
            model_fvs = {
                'BS': q['fv_bs'], 'Jump-Diff': q['fv_mjd'],
                'MC': q['fv_mc'], 'MC+Jumps': q['fv_mcj']
            }
            fv_colors = ['#6fb8dd', '#f0a500', '#00e676', '#b388ff']
            fig_single.add_trace(go.Bar(
                x=list(model_fvs.keys()), y=list(model_fvs.values()),
                marker_color=fv_colors, name='Fair Value', opacity=0.85
            ))
            fig_single.add_hline(y=q['quoted_price'], line_color='#ff4b6e', line_dash='dash',
                                  annotation_text=f"Quoted: ${q['quoted_price']:.6f}",
                                  annotation_font_color='#ff4b6e')
            fig_single.update_layout(
                plot_bgcolor=_PLT_BG, paper_bgcolor=_PLT_BG,
                font=dict(family='IBM Plex Sans', color=_PLT_TXT, size=10),
                xaxis=dict(gridcolor=_PLT_GRID),
                yaxis=dict(gridcolor=_PLT_GRID, title='Price ($)'),
                height=280, margin=dict(t=30, b=40), showlegend=False
            )
            st.plotly_chart(fig_single, use_container_width=True, key=_next_chart_key())
