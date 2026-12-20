"""Theme: colour palette, global CSS and chart colours (recomputed every run)."""
import warnings

import streamlit as st

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
#  CHART KEY COUNTER — unique key per plotly chart per run
# ─────────────────────────────────────────────
def _next_chart_key():
    """Unique, stable-per-run key for each plotly chart (kept per session, not per process)."""
    n = st.session_state.get("_chart_key_counter", 0) + 1
    st.session_state["_chart_key_counter"] = n
    return f"ck_{n}"


def reset_chart_keys():
    st.session_state["_chart_key_counter"] = 0


def apply_theme():
    """Inject the CSS for the current light/dark mode and return the palette."""



    # ─────────────────────────────────────────────
    #  CUSTOM CSS — dark industrial / quantitative
    # ─────────────────────────────────────────────
    # ── Dynamic theme CSS ────────────────────────────────────────────
    _dark = st.session_state.get('dark_mode', True)

    # Colour palette — refined dark terminal (light kept as an alternative)
    _C = {
        'app_bg':     '#0a0d13' if _dark else '#f4f6f9',
        'card_bg':    '#10151d' if _dark else '#ffffff',
        'card_bg2':   '#121821' if _dark else '#ffffff',
        'sidebar_bg': '#080b10' if _dark else '#eceff4',
        'border':     '#1f2834' if _dark else '#d6dde6',
        'border2':    '#18202b' if _dark else '#e2e7ee',
        'text_pri':   '#d9e2ec' if _dark else '#18212c',
        'text_sec':   '#9fb0c3' if _dark else '#4b5b6d',
        'text_dim':   '#7b8ea6' if _dark else '#6b7a8c',
        'accent':     '#00d4ff',
        'tab_bg':     '#0e131a' if _dark else '#e9edf2',
        'chip_bg':    '#131b26' if _dark else '#eef2f7',
        'chip_bdr':   '#223042' if _dark else '#cfd8e3',
        'rec_bg':     '#0f1a14' if _dark else '#f1f8f3',
        'rec_bdr':    '#1d3a28' if _dark else '#b9dcc5',
        'warn_bg':    '#1a1508' if _dark else '#fdf8ec',
        'warn_bdr':   '#3d3010' if _dark else '#ead9a6',
        'btn_bg':     '#0f1b26' if _dark else '#e6f4fa',
        'btn_bdr':    '#1f3a4d' if _dark else '#a9d4e6',
        'val_color':  '#f2f6fa' if _dark else '#0b1520',
        'sec_hdr':    '#8fa3b8' if _dark else '#516173',
    }

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Space+Mono:wght@700&display=swap');

    :root {{
        --bg: {_C['app_bg']}; --surface: {_C['card_bg']}; --border: {_C['border']};
        --text: {_C['text_pri']}; --text-2: {_C['text_sec']}; --text-3: {_C['text_dim']};
        --accent: #00d4ff; --call: #00d4ff; --put: #ff5c7a; --warn: #f0a500; --ok: #22d38a;
        --mono: 'IBM Plex Mono', ui-monospace, monospace;
        --sans: 'IBM Plex Sans', system-ui, sans-serif;
    }}

    html, body, .stApp, [class*="css"] {{
        font-family: var(--sans);
        background-color: var(--bg);
        color: var(--text);
    }}
    .stApp {{ background: var(--bg); }}

    /* Chrome: hide Streamlit's deploy toolbar, tighten the page frame */
    header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
    [data-testid="stToolbar"], [data-testid="stDecoration"], footer {{ display: none !important; }}
    .block-container {{ padding-top: 1.6rem !important; padding-bottom: 3rem; max-width: 1480px; }}

    h1, h2, h3 {{ font-family: var(--sans); font-weight: 600; letter-spacing: -0.2px; color: var(--text); }}

    /* Numbers everywhere use tabular mono figures */
    .metric-value, .greek-val, [data-testid="stMetricValue"], [data-testid="stDataFrame"] {{
        font-family: var(--mono); font-variant-numeric: tabular-nums;
    }}

    /* ── Top bar ───────────────────────────────────────── */
    .topbar {{ display:flex; align-items:flex-end; justify-content:space-between; gap:16px;
              flex-wrap:wrap; padding: 4px 0 14px 0; border-bottom: 1px solid var(--border); margin-bottom: 14px; }}
    .topbar-title {{ font-family: var(--sans); font-size: 21px; font-weight: 600; color: var(--text); letter-spacing:-0.3px; }}
    .topbar-title .tkr {{ color: var(--accent); font-family: var(--mono); font-weight: 600; }}
    .topbar-sub {{ font-size: 12px; color: var(--text-3); margin-top: 2px; }}
    .chips {{ display:flex; gap:8px; flex-wrap:wrap; }}
    .chip {{ background:{_C['chip_bg']}; border:1px solid {_C['chip_bdr']}; border-radius:6px;
             padding:6px 10px; min-width:84px; }}
    .chip-k {{ font-size:10px; letter-spacing:1.2px; text-transform:uppercase; color: var(--text-3); }}
    .chip-v {{ font-family: var(--mono); font-size:14px; font-weight:600; color: var(--text); }}

    /* ── Section navigation (segmented control) ───────── */
    [data-testid="stButtonGroup"] {{ margin-bottom: 6px; }}
    [data-testid="stButtonGroup"] button {{
        font-family: var(--sans) !important; font-size: 12.5px !important; font-weight: 500; white-space: nowrap;
        background: transparent !important; color: var(--text-2) !important;
        border: 1px solid var(--border) !important; padding: 4px 10px !important; min-height: 32px;
    }}
    [data-testid="stButtonGroup"] button:hover {{ color: var(--text) !important; border-color: #2e4a60 !important; }}
    [data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
    [data-testid="stButtonGroup"] button[aria-checked="true"] {{
        background: rgba(0,212,255,0.10) !important; color: var(--accent) !important;
        border-color: rgba(0,212,255,0.55) !important;
    }}

    /* ── Cards ─────────────────────────────────────────── */
    .metric-card {{
        background: {_C['card_bg2']};
        border: 1px solid var(--border);
        border-top: 2px solid var(--accent);
        border-radius: 8px;
        padding: 14px 18px;
        margin: 6px 0;
    }}
    .metric-card.put {{ border-top-color: var(--put); }}
    .metric-card.call {{ border-top-color: var(--call); }}
    .metric-card.neutral {{ border-top-color: var(--warn); }}
    .metric-label {{ font-size: 11px; font-weight: 500; text-transform: uppercase; letter-spacing: 1.4px;
                     color: var(--text-2); margin-bottom: 6px; }}
    .metric-value {{ font-size: 26px; font-weight: 600; color: {_C['val_color']}; line-height: 1.15; }}
    .metric-sub {{ font-size: 12px; color: var(--text-3); margin-top: 6px; line-height: 1.5; }}

    .greek-row {{ display: flex; gap: 8px; margin: 8px 0; }}
    .greek-chip {{ background: {_C['chip_bg']}; border: 1px solid {_C['chip_bdr']}; border-radius: 6px;
                   padding: 8px 12px; font-size: 12px; flex: 1; text-align: center; }}
    .greek-name {{ color: var(--text-3); font-size: 10px; text-transform: uppercase; letter-spacing: 1.2px; }}
    .greek-val  {{ color: var(--accent); font-size: 15px; font-weight: 600; }}

    .section-header {{
        font-family: var(--sans); font-size: 12px; font-weight: 600; letter-spacing: 1.6px;
        text-transform: uppercase; color: {_C['sec_hdr']};
        border-bottom: 1px solid {_C['border2']}; padding-bottom: 8px; margin: 26px 0 12px 0;
    }}
    .source-chip {{ display:inline-block; background:{_C['chip_bg']}; border:1px solid {_C['chip_bdr']};
                    border-radius:4px; padding:3px 10px; font-size:11px; color:#6fb8dd; margin:3px; }}
    .recommendation-box {{ background:{_C['rec_bg']}; border:1px solid {_C['rec_bdr']}; border-left:3px solid var(--ok);
                           border-radius:8px; padding:16px 20px; margin:10px 0; }}
    .warning-box {{ background:{_C['warn_bg']}; border:1px solid {_C['warn_bdr']}; border-left:3px solid var(--warn);
                    border-radius:8px; padding:14px 20px; margin:10px 0; font-size:13px;
                    color: {'#d9b867' if _dark else '#7a5a10'}; }}

    /* ── Widgets ───────────────────────────────────────── */
    .stButton > button {{
        background: {_C['btn_bg']}; color: var(--accent); border: 1px solid {_C['btn_bdr']};
        border-radius: 6px; font-family: var(--sans); font-size: 13px; font-weight: 500;
        padding: 6px 14px; white-space: nowrap; transition: border-color .15s, background .15s;
    }}
    .stButton > button:hover {{ border-color: var(--accent); color: var(--accent); }}
    .stButton > button p {{ white-space: nowrap; }}
    [data-testid="stWidgetLabel"] p {{ font-size: 13px; color: var(--text-2); }}
    input, textarea, [data-baseweb="select"] div {{ font-family: var(--mono) !important; }}
    [data-testid="stDataFrame"] {{ border: 1px solid var(--border); border-radius: 8px; }}

    /* ── Sidebar ───────────────────────────────────────── */
    section[data-testid="stSidebar"], div[data-testid="stSidebarContent"] {{ background-color: {_C['sidebar_bg']} !important; }}
    section[data-testid="stSidebar"] {{ border-right: 1px solid var(--border); }}
    section[data-testid="stSidebar"] .block-container {{ padding-top: 1rem !important; }}
    .brand {{ font-family: 'Space Mono', monospace; font-size: 17px; font-weight: 700; color: var(--accent);
              letter-spacing: 2px; padding: 2px 0 10px 0; }}
    .health {{ display:flex; flex-wrap:wrap; gap:6px; margin: 8px 0 4px 0; }}
    .health span {{ font-size: 11px; border-radius: 999px; padding: 2px 8px; border: 1px solid var(--border); }}
    .health .up {{ color: var(--ok); border-color: rgba(34,211,138,.35); }}
    .health .down {{ color: var(--put); border-color: rgba(255,92,122,.35); }}

    /* ── Section text, callouts, vol panel ────────────── */
.section-sub {{ font-size: 13px; color: var(--text-3); margin: -4px 0 12px 0; line-height: 1.5; }}
.metric-card {{ min-height: 118px; }}
.callout {{ border-radius: 8px; padding: 10px 14px; margin: 8px 0 12px 0; font-size: 13px; line-height: 1.5;
            border: 1px solid var(--border); background: {_C['card_bg2']}; color: var(--text-2); }}
.callout.warn {{ border-left: 3px solid var(--warn); }}
.callout.ok   {{ border-left: 3px solid var(--ok); }}
.callout.info {{ border-left: 3px solid var(--accent); }}
.volpanel {{ background: {_C['chip_bg']}; border: 1px solid {_C['chip_bdr']}; border-radius: 8px;
             padding: 8px 12px; margin: 6px 0 10px 0; }}
.vrow {{ display:flex; justify-content:space-between; font-size:12.5px; color: var(--text-2); padding: 2px 0; }}
.vrow span:last-child {{ font-family: var(--mono); color: var(--text); }}
.vrow.used {{ border-top: 1px solid var(--border); margin-top: 4px; padding-top: 6px; font-weight: 600; }}
.vrow.used span:last-child {{ color: var(--warn); }}

/* ── Phones ─────────────────────────────────────────── */
@media (max-width: 640px) {{
    .block-container {{ padding: 3.2rem 0.9rem 2.5rem 0.9rem !important; }}
    .topbar {{ padding-bottom: 10px; margin-bottom: 10px; gap: 10px; }}
    .topbar-title {{ font-size: 18px; }}
    .topbar-sub {{ display: none; }}
    .chips {{ gap: 6px; }}
    .chip {{ min-width: 0; padding: 4px 8px; flex: 1 1 28%; }}
    .chip-k {{ font-size: 9px; letter-spacing: 1px; }}
    .chip-v {{ font-size: 12.5px; }}
    /* section bar: one swipeable row instead of three wrapped rows */
    [data-testid="stButtonGroup"] > div {{ flex-wrap: nowrap !important; overflow-x: auto; scrollbar-width: none;
                                          -webkit-overflow-scrolling: touch; }}
    [data-testid="stButtonGroup"] > div::-webkit-scrollbar {{ display: none; }}
    [data-testid="stButtonGroup"] button {{ flex: 0 0 auto; }}
    .metric-card {{ min-height: 0; padding: 12px 14px; margin: 4px 0; }}
    .metric-value {{ font-size: 22px; }}
    .section-header {{ margin: 18px 0 10px 0; }}
}}

/* Tabs used inside sections */
    .stTabs [data-baseweb="tab-list"] {{ background: transparent; border-bottom: 1px solid var(--border); gap: 4px; }}
    .stTabs [data-baseweb="tab"] {{ font-family: var(--sans); font-size: 13px; color: var(--text-3); }}
    .stTabs [aria-selected="true"] {{ color: var(--accent) !important; border-bottom: 2px solid var(--accent) !important; }}
    </style>
    """, unsafe_allow_html=True)


    # ─────────────────────────────────────────────
    #  THEME HELPERS (used by all plotly charts)
    # ─────────────────────────────────────────────
    _PLT_BG   = '#10151d' if _dark else '#ffffff'
    _PLT_BG2  = '#0c1118' if _dark else '#f5f7fa'
    _PLT_GRID = '#1c2531' if _dark else '#e6ebf1'
    _PLT_TXT  = '#9fb0c3' if _dark else '#445566'
    _PLT_LEG  = 'rgba(0,0,0,0)'
    _PLT_BDR  = '#1e2d40' if _dark else '#d0dae8'

    return {'_dark': _dark, '_C': _C, '_PLT_BG': _PLT_BG, '_PLT_BG2': _PLT_BG2, '_PLT_GRID': _PLT_GRID,
            '_PLT_TXT': _PLT_TXT, '_PLT_LEG': _PLT_LEG, '_PLT_BDR': _PLT_BDR}
