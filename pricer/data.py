"""Market data access: CoinGecko, CoinMarketCap, Deribit, Fear & Greed, API health."""
import warnings
from datetime import datetime, timedelta

import requests
import streamlit as st

warnings.filterwarnings("ignore")
from pricer.cache import _cache_get, _cache_set, _db_get, _db_set  # noqa: F401
from pricer.config import CACHE_TTL_FEAR_GREED, CACHE_TTL_HISTORY, CACHE_TTL_MARKET_DATA, CACHE_TTL_SPOT, DERIBIT_BASE, _CG_HEADERS, _CG_TO_CMC_SLUG, _CMC_HEADERS  # noqa: F401




def deribit_get(method, params=None):
    """Generic Deribit public API — no auth needed for market data."""
    try:
        url = f"{DERIBIT_BASE}/{method}"
        r = requests.get(url, params=params or {}, timeout=10)
        data = r.json()
        if data.get("result") is not None:
            return data["result"]
        return None
    except Exception:
        return None


def _cg_get(url, timeout=8):
    """CoinGecko GET with API key header. Raises on non-200."""
    r = requests.get(url, headers=_CG_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r


def _cmc_price(symbol):
    """Fallback: fetch latest USD price from CoinMarketCap."""
    try:
        url = "https://pro-api.coinmarketcap.com/v1/cryptocurrency/quotes/latest"
        r = requests.get(url, headers=_CMC_HEADERS,
                         params={"symbol": symbol.upper(), "convert": "USD"},
                         timeout=8)
        data = r.json()
        return data["data"][symbol.upper()]["quote"]["USD"]["price"]
    except Exception:
        return None


def _cmc_history(symbol, days=90):
    """Fallback: fetch daily OHLCV history from CoinMarketCap."""
    try:
        url = "https://pro-api.coinmarketcap.com/v1/cryptocurrency/quotes/historical"
        r = requests.get(url, headers=_CMC_HEADERS,
                         params={
                             "symbol": symbol.upper(),
                             "convert": "USD",
                             "count": str(days),
                             "interval": "daily",
                         }, timeout=12)
        data = r.json()
        quotes = data["data"]["quotes"]
        return [q["quote"]["USD"]["close"] for q in quotes]
    except Exception:
        return None


def _fetch_coin_price_live(coin_id, ticker):
    """Fetch live price from APIs: CoinGecko first, CMC fallback."""
    try:
        url = f"https://api.coingecko.com/api/v3/simple/price?ids={coin_id}&vs_currencies=usd"
        r = _cg_get(url, timeout=5)
        price = r.json().get(coin_id, {}).get("usd", None)
        if price is not None:
            return price
    except Exception:
        pass
    cmc_sym = _CG_TO_CMC_SLUG.get(coin_id, ticker)
    return _cmc_price(cmc_sym)


def _fetch_coin_history_live(coin_id, ticker, days=90):
    """Fetch price history from APIs: CoinGecko first, CMC fallback."""
    try:
        url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart?vs_currency=usd&days={days}&interval=daily"
        r = _cg_get(url)
        prices = [p[1] for p in r.json().get("prices", [])]
        if len(prices) > 5:
            return prices
    except Exception:
        pass
    cmc_sym = _CG_TO_CMC_SLUG.get(coin_id, ticker)
    return _cmc_history(cmc_sym, days)


def _fetch_coin_market_data_live(coin_id):
    """Fetch detailed market data from CoinGecko."""
    try:
        url = f"https://api.coingecko.com/api/v3/coins/{coin_id}?localization=false&tickers=false&community_data=true&developer_data=false"
        r = _cg_get(url, timeout=10)
        data = r.json()
        md = data.get('market_data', {})
        return {
            'market_cap': md.get('market_cap', {}).get('usd'),
            'volume_24h': md.get('total_volume', {}).get('usd'),
            'price_change_7d': md.get('price_change_percentage_7d'),
            'price_change_30d': md.get('price_change_percentage_30d'),
            'ath': md.get('ath', {}).get('usd'),
            'ath_change_pct': md.get('ath_change_percentage', {}).get('usd'),
            'sentiment_up': data.get('sentiment_votes_up_percentage'),
        }
    except Exception:
        return {}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  THREE-TIER CACHE:  @st.cache_data → Supabase DB → Live API
#
#  Tier 1: @st.cache_data   — in-memory, sub-ms, no TTL (manual refresh)
#  Tier 2: Supabase DB      — persistent, ~100ms, survives restarts
#  Tier 3: Live API         — CoinGecko/CMC/Deribit, 1-8s
#
#  On first visit: Tier 1 miss → Tier 2 hit (instant) → done
#  On cold start:  Tier 1 miss → Tier 2 miss → Tier 3 → store in DB
#  Tier 3 is hit only on a cold start or when the user clicks Refresh.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@st.cache_data(ttl=None, show_spinner=False)
def cached_coin_price(coin_id, ticker):
    """Spot price: in-memory → DB (any age) → live API; refreshes only on Refresh click."""
    db = _db_get(f"price:{coin_id}", max_age_s=60)
    if db is not None:
        return db
    result = _fetch_coin_price_live(coin_id, ticker)
    if result is not None:
        _db_set(f"price:{coin_id}", result)
    return result


@st.cache_data(ttl=None, show_spinner=False)
def cached_coin_history(coin_id, ticker, days=90):
    """Price history: in-memory → DB (any age) → live API; refreshes only on Refresh click."""
    db = _db_get(f"history:{coin_id}:{days}", max_age_s=7200)
    if db is not None:
        return db
    result = _fetch_coin_history_live(coin_id, ticker, days)
    if result is not None:
        _db_set(f"history:{coin_id}:{days}", result)
    return result


@st.cache_data(ttl=None, show_spinner=False)
def cached_coin_market_data(coin_id):
    """Market data: in-memory → DB (any age) → live API; refreshes only on Refresh click."""
    db = _db_get(f"market_data:{coin_id}", max_age_s=7200)
    if db is not None:
        return db
    result = _fetch_coin_market_data_live(coin_id)
    if result:
        _db_set(f"market_data:{coin_id}", result)
    return result


@st.cache_data(ttl=None, show_spinner=False)
def cached_fear_greed(days=30):
    """Fear & Greed: in-memory → DB (any age) → live API; refreshes only on Refresh click."""
    db = _db_get(f"fear_greed:{days}", max_age_s=7200)
    if db is not None:
        return db
    result = _fetch_fear_greed_raw(days)
    if result is not None:
        _db_set(f"fear_greed:{days}", result)
    return result


@st.cache_data(ttl=None, show_spinner=False)
def cached_deribit_index(currency):
    """Deribit index: in-memory → DB (any age) → live API; refreshes only on Refresh click."""
    db = _db_get(f"deribit_index:{currency}", max_age_s=3600)
    if db is not None:
        return db
    try:
        result = deribit_get("get_index_price", {"index_name": f"{currency.lower()}_usd"})
        val = result.get("index_price") if result else None
        if val is not None:
            _db_set(f"deribit_index:{currency}", val)
        return val
    except Exception:
        return None


@st.cache_data(ttl=None, show_spinner=False)
def cached_deribit_book(currency):
    """Deribit book: in-memory → DB (any age) → live API; refreshes only on Refresh click."""
    db = _db_get(f"deribit_book:{currency}", max_age_s=3600)
    if db is not None:
        return db
    try:
        result = deribit_get("get_book_summary_by_currency", {
            "currency": currency.upper(), "kind": "option"
        })
        val = result or []
        if val:
            _db_set(f"deribit_book:{currency}", val)
        return val
    except Exception:
        return []


@st.cache_data(ttl=None, show_spinner=False)
def cached_deribit_dvol(currency, days=30):
    """Deribit DVOL: in-memory → DB (any age) → live API; refreshes only on Refresh click."""
    db = _db_get(f"deribit_dvol:{currency}:{days}", max_age_s=3600)
    if db is not None:
        return db
    try:
        result = deribit_get("get_volatility_index_data", {
            "currency":        currency.upper(),
            "start_timestamp": int((datetime.now() - timedelta(days=days)).timestamp() * 1000),
            "end_timestamp":   int(datetime.now().timestamp() * 1000),
            "resolution":      "3600"
        })
        if result and result.get("data"):
            val = [(row[0], row[4]) for row in result["data"]]
            _db_set(f"deribit_dvol:{currency}:{days}", val)
            return val
        return None
    except Exception:
        return None


def _api_health_check():
    """Quick health check for all APIs. Returns dict of status bools."""
    status = {}
    # CoinGecko
    try:
        r = requests.get("https://api.coingecko.com/api/v3/ping",
                         headers=_CG_HEADERS, timeout=3)
        status["CoinGecko"] = r.status_code == 200
    except Exception:
        status["CoinGecko"] = False
    # CoinMarketCap
    try:
        r = requests.get("https://pro-api.coinmarketcap.com/v1/key/info",
                         headers=_CMC_HEADERS, timeout=3)
        status["CMC"] = r.status_code == 200
    except Exception:
        status["CMC"] = False
    # Deribit
    try:
        r = requests.get("https://www.deribit.com/api/v2/public/get_time", timeout=3)
        status["Deribit"] = r.status_code == 200
    except Exception:
        status["Deribit"] = False
    # Fear & Greed
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1&format=json",
                         timeout=3, headers={'User-Agent': 'Mozilla/5.0'})
        status["Fear&Greed"] = r.status_code == 200
    except Exception:
        status["Fear&Greed"] = False
    return status


@st.cache_data(ttl=None, show_spinner=False)
def cached_api_health():
    return _api_health_check()










# ─────────────────────────────────────────────
#  MARKET DYNAMICS — PROBABILITY DISTRIBUTION
# ─────────────────────────────────────────────




def _fetch_fear_greed_raw(days=30):
    """Raw Fear & Greed fetch."""
    try:
        url = f"https://api.alternative.me/fng/?limit={days}&format=json"
        r = requests.get(url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
        if r.status_code != 200:
            return None
        data = r.json()
        entries = data.get('data', [])
        if not entries:
            return None
        result = []
        for e in entries:
            try:
                result.append((int(e['timestamp']), int(e['value']), e.get('value_classification', 'Unknown')))
            except (ValueError, KeyError):
                continue
        return result if result else None
    except Exception:
        return None











