"""Configuration: API keys (from secrets/env), endpoints, cache TTLs, HTML escaping."""
import warnings

import streamlit as st

warnings.filterwarnings("ignore")




# Manual-refresh mode: market data never expires on a timer. It is fetched
# from the live APIs only on a cold start (empty DB) or when the user clicks
# a Refresh button, which sets st.session_state["_force_live"] for one run.
_NO_EXPIRY_S = 10 * 365 * 24 * 3600


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  API KEYS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Keys come from Streamlit secrets or environment variables, never from code.
import os as _os
import html as _html


def _secret(name):
    val = _os.environ.get(name, "")
    if not val:
        try:
            val = st.secrets.get(name, "")
        except Exception:
            val = ""
    return (val or "").strip()


COINGECKO_API_KEY = _secret("COINGECKO_API_KEY")
CMC_API_KEY       = _secret("CMC_API_KEY")

# CoinGecko: send the Demo-tier key only if one is configured; otherwise use
# the keyless public endpoint (an invalid key makes CoinGecko reject the call).
_CG_HEADERS = {"accept": "application/json"}
if COINGECKO_API_KEY:
    _CG_HEADERS["x-cg-demo-api-key"] = COINGECKO_API_KEY


def esc(value):
    """HTML-escape user-supplied text before it goes into unsafe_allow_html."""
    return _html.escape(str(value), quote=True)

# CoinMarketCap header
_CMC_HEADERS = {
    "X-CMC_PRO_API_KEY": CMC_API_KEY,
    "Accept": "application/json",
}

# CoinGecko ID → CMC slug mapping (for fallback)
_CG_TO_CMC_SLUG = {
    "bitcoin":      "BTC",
    "ethereum":     "ETH",
    "xdce-crowd-sale":  "XDC",
    "hyperliquid":  "HYPE",
    "solana":       "SOL",
}

# Deribit base URL (needed before cached_deribit_* definitions)
DERIBIT_BASE = "https://www.deribit.com/api/v2/public"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CACHING LAYER
#  TTL-based cache for all external API calls.
#  Avoids redundant network requests across Streamlit reruns.
#  Cache levels:
#    1. @st.cache_data(ttl=...)  — cross-rerun, auto-expires
#    2. session_state            — per-session persistence
#    3. Supabase                 — cross-session (optional)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Cache TTL constants (seconds)
# Market data never expires on a timer: it refreshes only on a Refresh click.
CACHE_TTL_SPOT        = _NO_EXPIRY_S
CACHE_TTL_HISTORY     = _NO_EXPIRY_S
CACHE_TTL_MARKET_DATA = _NO_EXPIRY_S
CACHE_TTL_FEAR_GREED  = _NO_EXPIRY_S
CACHE_TTL_DERIBIT     = _NO_EXPIRY_S
CACHE_TTL_COMPUTATION = _NO_EXPIRY_S   # deterministic given inputs; no need to expire
