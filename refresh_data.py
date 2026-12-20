#!/usr/bin/env python3
"""
Background data refresh for the OTC Options Pricer.

Fetches all market data from external APIs and stores it in Supabase
so that the Streamlit app loads instantly from the DB cache.

Usage:
  # One-shot refresh
  python refresh_data.py

  # Cron (every 2 hours)
  0 */2 * * * cd /path/to/Option-pricer && python refresh_data.py >> refresh.log 2>&1

  # GitHub Actions (see .github/workflows/refresh.yml)

Environment variables required:
  SUPABASE_URL   — your Supabase project URL
  SUPABASE_KEY   — your Supabase anon/public key
"""

import os
import sys
import json
import time
import requests
import numpy as np
from scipy.stats import t as student_t, skewnorm
from scipy.optimize import minimize
from datetime import datetime, timezone, timedelta

# ── API Keys ──────────────────────────────────────────────────────
COINGECKO_API_KEY = os.environ.get("COINGECKO_API_KEY", "").strip()
CMC_API_KEY       = os.environ.get("CMC_API_KEY", "").strip()

CG_HEADERS = {"accept": "application/json"}
if COINGECKO_API_KEY:
    CG_HEADERS["x-cg-demo-api-key"] = COINGECKO_API_KEY
CMC_HEADERS = {
    "X-CMC_PRO_API_KEY": CMC_API_KEY,
    "Accept": "application/json",
}
DERIBIT_BASE = "https://www.deribit.com/api/v2/public"

# ── Tokens to refresh ────────────────────────────────────────────
TOKENS = {
    "xdce-crowd-sale":  "XDC",
    "bitcoin":      "BTC",
    "ethereum":     "ETH",
    "hyperliquid":  "HYPE",
    "solana":       "SOL",
}

DERIBIT_CURRENCIES = ["BTC", "ETH", "SOL"]

# ── Supabase client ──────────────────────────────────────────────
_client = None

def get_client():
    global _client
    if _client is not None:
        return _client
    url = os.environ.get("SUPABASE_URL", "")
    key = os.environ.get("SUPABASE_KEY", "")
    if not url or not key:
        print("ERROR: SUPABASE_URL and SUPABASE_KEY must be set")
        sys.exit(1)
    from supabase import create_client
    _client = create_client(url, key)
    return _client


def db_set(cache_key, data):
    """Upsert into market_data_cache."""
    try:
        client = get_client()
        client.table("market_data_cache").upsert(
            {
                "cache_key":  cache_key,
                "data":       data,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
            on_conflict="cache_key",
        ).execute()
    except Exception as e:
        log(f"  DB write failed for {cache_key}: {e}")


def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


# ── CoinGecko helpers ────────────────────────────────────────────

def cg_get(url, timeout=10):
    r = requests.get(url, headers=CG_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def cmc_price(symbol):
    try:
        url = "https://pro-api.coinmarketcap.com/v1/cryptocurrency/quotes/latest"
        r = requests.get(url, headers=CMC_HEADERS,
                         params={"symbol": symbol, "convert": "USD"}, timeout=8)
        return r.json()["data"][symbol]["quote"]["USD"]["price"]
    except Exception:
        return None


# ── Fetch + store functions ──────────────────────────────────────

def refresh_spot_prices():
    """Fetch live spot prices for all tokens."""
    log("Refreshing spot prices...")
    for coin_id, ticker in TOKENS.items():
        price = None
        try:
            data = cg_get(
                f"https://api.coingecko.com/api/v3/simple/price?ids={coin_id}&vs_currencies=usd",
                timeout=5
            )
            price = data.get(coin_id, {}).get("usd")
        except Exception as e:
            log(f"  CoinGecko failed for {ticker}: {e}")

        if price is None:
            price = cmc_price(ticker)
            if price:
                log(f"  {ticker}: ${price:.6f} (CMC fallback)")
            else:
                log(f"  {ticker}: FAILED — both APIs down")
                continue
        else:
            log(f"  {ticker}: ${price:.6f}")

        try:
            db_set(f"price:{coin_id}", price)
        except Exception as e:
            log(f"  {ticker}: DB write failed — {e}")
        time.sleep(1.5)  # respect CoinGecko rate limit


def refresh_price_history():
    """Fetch price history (90d, 180d, 365d) for all tokens."""
    log("Refreshing price history...")
    for coin_id, ticker in TOKENS.items():
        for days in [90, 180, 365]:
            key = f"history:{coin_id}:{days}"
            prices = None
            try:
                data = cg_get(
                    f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
                    f"?vs_currency=usd&days={days}&interval=daily"
                )
                prices = [p[1] for p in data.get("prices", [])]
                if len(prices) < 5:
                    prices = None
            except Exception as e:
                log(f"  CoinGecko history {ticker}/{days}d failed: {e}")

            if prices:
                try:
                    db_set(key, prices)
                    log(f"  {ticker}/{days}d: {len(prices)} data points")
                except Exception as e:
                    log(f"  {ticker}/{days}d: DB write failed — {e}")
            else:
                log(f"  {ticker}/{days}d: FAILED")

            time.sleep(2)  # rate limit


def refresh_market_data():
    """Fetch detailed market data for all tokens."""
    log("Refreshing market data...")
    for coin_id, ticker in TOKENS.items():
        try:
            data = cg_get(
                f"https://api.coingecko.com/api/v3/coins/{coin_id}"
                f"?localization=false&tickers=false&community_data=true&developer_data=false",
                timeout=10
            )
            md = data.get("market_data", {})
            result = {
                "market_cap":       md.get("market_cap", {}).get("usd"),
                "volume_24h":       md.get("total_volume", {}).get("usd"),
                "price_change_7d":  md.get("price_change_percentage_7d"),
                "price_change_30d": md.get("price_change_percentage_30d"),
                "ath":              md.get("ath", {}).get("usd"),
                "ath_change_pct":   md.get("ath_change_percentage", {}).get("usd"),
                "sentiment_up":     data.get("sentiment_votes_up_percentage"),
            }
            db_set(f"market_data:{coin_id}", result)
            log(f"  {ticker}: OK")
        except Exception as e:
            log(f"  {ticker}: FAILED — {e}")
        time.sleep(2)


def refresh_fear_greed():
    """Fetch Fear & Greed index."""
    log("Refreshing Fear & Greed...")
    try:
        r = requests.get(
            "https://api.alternative.me/fng/?limit=30&format=json",
            timeout=10, headers={"User-Agent": "Mozilla/5.0"}
        )
        entries = r.json().get("data", [])
        result = []
        for e in entries:
            try:
                result.append((int(e["timestamp"]), int(e["value"]),
                               e.get("value_classification", "Unknown")))
            except (ValueError, KeyError):
                continue
        if result:
            db_set("fear_greed:30", result)
            log(f"  {len(result)} entries")
        else:
            log("  FAILED — no entries parsed")
    except Exception as e:
        log(f"  FAILED — {e}")


def refresh_deribit():
    """Fetch Deribit index prices, book summaries, and DVOL history."""
    log("Refreshing Deribit data...")

    for currency in DERIBIT_CURRENCIES:
        # Index price
        try:
            r = requests.get(f"{DERIBIT_BASE}/get_index_price",
                             params={"index_name": f"{currency.lower()}_usd"},
                             timeout=10)
            result = r.json().get("result", {})
            idx = result.get("index_price")
            if idx:
                db_set(f"deribit_index:{currency}", idx)
                log(f"  {currency} index: ${idx:,.2f}")
        except Exception as e:
            log(f"  {currency} index FAILED: {e}")

        # Book summary
        try:
            r = requests.get(f"{DERIBIT_BASE}/get_book_summary_by_currency",
                             params={"currency": currency, "kind": "option"},
                             timeout=10)
            result = r.json().get("result", [])
            if result:
                db_set(f"deribit_book:{currency}", result)
                log(f"  {currency} book: {len(result)} instruments")
        except Exception as e:
            log(f"  {currency} book FAILED: {e}")

        # DVOL history
        try:
            now_ms  = int(datetime.now().timestamp() * 1000)
            ago_ms  = int((datetime.now() - timedelta(days=30)).timestamp() * 1000)
            r = requests.get(f"{DERIBIT_BASE}/get_volatility_index_data",
                             params={"currency": currency,
                                     "start_timestamp": ago_ms,
                                     "end_timestamp": now_ms,
                                     "resolution": "3600"},
                             timeout=10)
            result = r.json().get("result", {})
            if result and result.get("data"):
                dvol = [(row[0], row[4]) for row in result["data"]]
                db_set(f"deribit_dvol:{currency}:30", dvol)
                log(f"  {currency} DVOL: {len(dvol)} hours")
        except Exception as e:
            log(f"  {currency} DVOL FAILED: {e}")

        time.sleep(0.5)


# ── Pre-compute distributions ────────────────────────────────────

def _compute_log_returns(prices):
    p = np.array(prices)
    return np.log(p[1:] / p[:-1])


def _fit_gbm(log_rets, annualize=365):
    mu = np.mean(log_rets) * annualize
    sigma = np.std(log_rets) * np.sqrt(annualize)
    return mu, sigma


def _fit_garch11(log_rets, horizon=30):
    n = len(log_rets)
    var_baseline = np.var(log_rets)
    def garch_loglik(params, returns):
        omega, alpha, beta = params
        n_ = len(returns)
        sigma2 = np.zeros(n_)
        sigma2[0] = var_baseline
        for i in range(1, n_):
            sigma2[i] = omega + alpha * returns[i-1]**2 + beta * sigma2[i-1]
            sigma2[i] = max(sigma2[i], 1e-12)
        ll = -0.5 * np.sum(np.log(sigma2[1:]) + returns[1:]**2 / sigma2[1:])
        return -ll
    x0 = [var_baseline * 0.05, 0.10, 0.85]
    bounds = [(1e-10, var_baseline * 5), (1e-6, 0.5), (0.3, 0.999)]
    constraints = [{'type': 'ineq', 'fun': lambda p: 0.999 - p[1] - p[2]}]
    try:
        result = minimize(garch_loglik, x0, args=(log_rets,), method='SLSQP',
                         bounds=bounds, constraints=constraints, options={'maxiter': 500, 'ftol': 1e-10})
        omega, alpha, beta = result.x if result.success else x0
    except Exception:
        omega, alpha, beta = x0
    sigma2 = np.zeros(n)
    sigma2[0] = var_baseline
    for i in range(1, n):
        sigma2[i] = omega + alpha * log_rets[i-1]**2 + beta * sigma2[i-1]
        sigma2[i] = max(sigma2[i], 1e-12)
    persist = alpha + beta
    long_run = omega / max(1 - persist, 1e-6)
    forecasts = []
    sig2_fwd = sigma2[-1]
    for h in range(1, horizon + 1):
        sig2_fwd = omega + persist * sig2_fwd
        forecasts.append(float(np.sqrt(sig2_fwd * 365)))
    return {
        'omega': float(omega), 'alpha': float(alpha), 'beta': float(beta),
        'persistence': float(persist),
        'long_run_vol': float(np.sqrt(long_run * 365)),
        'current_vol': float(np.sqrt(sigma2[-1] * 365)),
        'forecasts': forecasts,
        'sigma2_series': [float(s) for s in sigma2],
    }


def _detect_regime(prices, short_window=10, long_window=30):
    if len(prices) < long_window + 2:
        return "UNKNOWN", 0.5, {}, "#5a9abf"
    p = np.array(prices)
    log_rets = np.log(p[1:] / p[:-1])
    sma_short = np.mean(p[-short_window:])
    sma_long = np.mean(p[-long_window:])
    trend_signal = (sma_short - sma_long) / sma_long
    recent_vol = np.std(log_rets[-10:]) * np.sqrt(365)
    hist_vol = np.std(log_rets) * np.sqrt(365)
    vol_ratio = recent_vol / hist_vol if hist_vol > 0 else 1.0
    gains = np.where(log_rets[-14:] > 0, log_rets[-14:], 0)
    losses = np.where(log_rets[-14:] < 0, -log_rets[-14:], 0)
    avg_gain = np.mean(gains) if np.mean(gains) > 0 else 1e-6
    avg_loss = np.mean(losses) if np.mean(losses) > 0 else 1e-6
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    peak = np.max(p[-30:])
    drawdown = (p[-1] - peak) / peak
    if trend_signal > 0.03 and rsi > 55 and vol_ratio < 1.5:
        regime, confidence, color = "BULL TREND", min(0.45 + abs(trend_signal)*2 + (rsi-50)/200, 0.85), "#00e676"
    elif trend_signal < -0.03 and rsi < 45 and drawdown < -0.10:
        regime, confidence, color = "BEAR TREND", min(0.45 + abs(trend_signal)*2 + (50-rsi)/200, 0.85), "#ff4b6e"
    elif vol_ratio > 1.8:
        regime, confidence, color = "HIGH VOL / CRISIS", min(0.50 + (vol_ratio-1.8)*0.15, 0.80), "#f0a500"
    elif vol_ratio < 0.6:
        regime, confidence, color = "LOW VOL / ACCUMULATION", min(0.50 + (0.6-vol_ratio)*0.3, 0.75), "#b388ff"
    else:
        regime, confidence, color = "SIDEWAYS / CONSOLIDATION", 0.50 + abs(trend_signal)*0.5, "#5a9abf"
    stats = {'sma_short': float(sma_short), 'sma_long': float(sma_long),
             'trend_signal': float(trend_signal), 'vol_ratio': float(vol_ratio),
             'rsi': float(rsi), 'drawdown': float(drawdown),
             'recent_vol': float(recent_vol), 'hist_vol': float(hist_vol)}
    return regime, float(confidence), stats, color


def _compute_beta(xdc_prices, other_prices):
    min_len = min(len(xdc_prices), len(other_prices)) - 1
    if min_len < 10:
        return 1.0, 0.0
    xdc_rets = _compute_log_returns(xdc_prices[-min_len-1:])
    other_rets = _compute_log_returns(other_prices[-min_len-1:])
    min_n = min(len(xdc_rets), len(other_rets))
    xdc_rets, other_rets = xdc_rets[:min_n], other_rets[:min_n]
    cov = np.cov(xdc_rets, other_rets)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 1.0
    corr = np.corrcoef(xdc_rets, other_rets)[0, 1]
    return float(beta), float(corr)


def _project_distributions(spot, log_rets, mu_hist, sigma_hist, regime, regime_confidence,
                           btc_beta, btc_mu, eth_beta, eth_mu, fg_score, garch_result,
                           n_sims=5_000, seed=99):
    """Generate 30d price distributions using 6 models (lighter version for pre-compute)."""
    np.random.seed(seed)
    T_ann = 30 / 365
    n_days = 30
    Z = np.random.standard_normal(n_sims)
    S_hist = spot * np.exp((mu_hist - 0.5*sigma_hist**2)*T_ann + sigma_hist*np.sqrt(T_ann)*Z)
    regime_adj = {"BULL TREND": 0.30, "BEAR TREND": -0.30, "HIGH VOL / CRISIS": -0.15,
                  "LOW VOL / ACCUMULATION": 0.10, "SIDEWAYS / CONSOLIDATION": 0.0, "UNKNOWN": 0.0}.get(regime, 0.0)
    fg_adj = ((fg_score - 50) / 50 * 0.08) if fg_score is not None else 0.0
    mu_regime = (mu_hist*(1-regime_confidence) + regime_adj*regime_confidence) + fg_adj
    S_regime = spot * np.exp((mu_regime - 0.5*sigma_hist**2)*T_ann + sigma_hist*np.sqrt(T_ann)*Z)
    df_t, loc_t, scale_t = student_t.fit(log_rets)
    Z_t = student_t.rvs(df=df_t, loc=0, scale=1, size=n_sims)
    S_student = spot * np.exp((mu_hist-0.5*sigma_hist**2)*T_ann + sigma_hist*np.sqrt(T_ann)*Z_t)
    mu_btc_proxy = 0.5*mu_hist + 0.5*(btc_mu*btc_beta)
    S_btc = spot * np.exp((mu_btc_proxy - 0.5*sigma_hist**2)*T_ann + sigma_hist*np.sqrt(T_ann)*Z)
    mu_eth_proxy = 0.5*mu_hist + 0.5*(eth_mu*eth_beta)
    np.random.seed(seed+1)
    Z_eth = np.random.standard_normal(n_sims)
    S_eth = spot * np.exp((mu_eth_proxy - 0.5*sigma_hist**2)*T_ann + sigma_hist*np.sqrt(T_ann)*Z_eth)
    np.random.seed(seed+2)
    a_sn, loc_sn, scale_sn = skewnorm.fit(log_rets)
    omega_g, alpha_g, beta_g = garch_result['omega'], garch_result['alpha'], garch_result['beta']
    sig2_t = np.full(n_sims, garch_result['sigma2_series'][-1])
    S_paths = np.ones(n_sims) * spot
    daily_mu = mu_hist / 365
    prev_eps = np.zeros(n_sims)
    for d in range(n_days):
        eps = skewnorm.rvs(a=a_sn, loc=0, scale=scale_sn, size=n_sims)
        sig2_t = omega_g + alpha_g*prev_eps**2 + beta_g*sig2_t
        sig2_t = np.maximum(sig2_t, 1e-12)
        sig_t = np.sqrt(sig2_t)
        prev_eps = sig_t * eps
        S_paths *= np.exp(daily_mu - 0.5*sig_t**2 + sig_t*eps)

    def _summarize(sims):
        return {
            'mean': float(np.mean(sims)), 'median': float(np.median(sims)),
            'std': float(np.std(sims)),
            'p5': float(np.percentile(sims, 5)), 'p25': float(np.percentile(sims, 25)),
            'p75': float(np.percentile(sims, 75)), 'p95': float(np.percentile(sims, 95)),
            'P_up10': float(np.mean(sims > spot*1.10)), 'P_up30': float(np.mean(sims > spot*1.30)),
            'P_down10': float(np.mean(sims < spot*0.90)), 'P_down30': float(np.mean(sims < spot*0.70)),
        }

    return {
        'Historical GBM': _summarize(S_hist),
        'Regime + Fear/Greed': _summarize(S_regime),
        'Fat-Tail (Student-t)': _summarize(S_student),
        'BTC Market Proxy': _summarize(S_btc),
        'ETH Market Proxy': _summarize(S_eth),
        'GARCH(1,1) + Skew': _summarize(S_paths),
    }


def refresh_distributions():
    """Pre-compute GARCH, regime, betas, and distribution summaries for each token."""
    log("Pre-computing distributions...")
    # We need price history — fetch from Supabase (already stored by refresh_price_history)
    client = get_client()

    for coin_id, ticker in TOKENS.items():
        try:
            # Load 180d history from Supabase
            resp = client.table("market_data_cache").select("data").eq("cache_key", f"history:{coin_id}:180").limit(1).execute()
            if not resp.data:
                log(f"  {ticker}: no 180d history in DB, skipping")
                continue
            prices = resp.data[0]["data"]
            if not prices or len(prices) < 40:
                log(f"  {ticker}: insufficient history ({len(prices) if prices else 0} pts)")
                continue

            spot = prices[-1]
            log_rets = _compute_log_returns(prices)
            mu_hist, sigma_hist = _fit_gbm(log_rets)

            # GARCH
            garch_result = _fit_garch11(log_rets, horizon=30)
            db_set(f"precompute:garch:{coin_id}", garch_result)

            # Regime
            regime, regime_conf, regime_stats, regime_color = _detect_regime(prices)
            db_set(f"precompute:regime:{coin_id}", {
                'regime': regime, 'confidence': regime_conf,
                'stats': regime_stats, 'color': regime_color
            })

            # Betas (vs BTC and ETH)
            btc_mu, eth_mu = 0.20, 0.18
            btc_beta, btc_corr = 1.2, 0.65
            eth_beta, eth_corr = 1.1, 0.55

            for ref_id, ref_ticker in [("bitcoin", "BTC"), ("ethereum", "ETH")]:
                ref_resp = client.table("market_data_cache").select("data").eq("cache_key", f"history:{ref_id}:90").limit(1).execute()
                if ref_resp.data and ref_resp.data[0]["data"]:
                    ref_prices = ref_resp.data[0]["data"]
                    if len(ref_prices) > 10:
                        b, c = _compute_beta(prices, ref_prices)
                        ref_rets = _compute_log_returns(ref_prices)
                        ref_mu, _ = _fit_gbm(ref_rets)
                        if ref_ticker == "BTC":
                            btc_beta, btc_corr, btc_mu = b, c, ref_mu
                        else:
                            eth_beta, eth_corr, eth_mu = b, c, ref_mu

            db_set(f"precompute:betas:{coin_id}", {
                'btc_beta': btc_beta, 'btc_corr': btc_corr, 'btc_mu': btc_mu,
                'eth_beta': eth_beta, 'eth_corr': eth_corr, 'eth_mu': eth_mu,
            })

            # Fear & Greed
            fg_resp = client.table("market_data_cache").select("data").eq("cache_key", "fear_greed:30").limit(1).execute()
            fg_score = fg_resp.data[0]["data"][0][1] if fg_resp.data and fg_resp.data[0]["data"] else None

            # Distribution summaries
            dist_summary = _project_distributions(
                spot, log_rets, mu_hist, sigma_hist, regime, regime_conf,
                btc_beta, btc_mu, eth_beta, eth_mu, fg_score, garch_result
            )
            db_set(f"precompute:distributions:{coin_id}", {
                'spot_used': float(spot),
                'mu_hist': float(mu_hist), 'sigma_hist': float(sigma_hist),
                'summaries': dist_summary,
            })

            log(f"  {ticker}: GARCH + regime + betas + distributions OK")
        except Exception as e:
            log(f"  {ticker}: FAILED — {e}")


# ── Main ─────────────────────────────────────────────────────────

def refresh_all():
    """Run a full data refresh cycle."""
    start = time.time()
    log("=" * 50)
    log("Starting full data refresh")
    log("=" * 50)

    refresh_spot_prices()
    refresh_price_history()
    refresh_market_data()
    refresh_fear_greed()
    refresh_deribit()
    refresh_distributions()

    elapsed = time.time() - start
    log("=" * 50)
    log(f"Done in {elapsed:.1f}s")
    log("=" * 50)


if __name__ == "__main__":
    try:
        refresh_all()
    except Exception as e:
        log(f"FATAL: {e}")
        sys.exit(1)
