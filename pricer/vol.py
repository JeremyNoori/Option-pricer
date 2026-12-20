"""Volatility surface: Deribit option-book parsing, skew metrics, market skew signal."""
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")
from pricer.smile import build_curve, curve_iv, shape_multiplier, tenor_weights
from pricer.cache import _cache_get, _cache_set  # noqa: F401
from pricer.config import CACHE_TTL_COMPUTATION, CACHE_TTL_DERIBIT  # noqa: F401
from pricer.data import cached_deribit_book, cached_deribit_index, deribit_get  # noqa: F401





# ─────────────────────────────────────────────────────────
#  DERIBIT & VOL SURFACE FUNCTIONS
# ─────────────────────────────────────────────────────────





def parse_book_summary(book_data, index_price):
    """Parse raw book summary into structured vol surface DataFrame."""
    if not book_data:
        return pd.DataFrame()
    rows = []
    for item in book_data:
        name   = item.get("instrument_name", "")
        parts  = name.split("-")
        if len(parts) != 4:
            continue
        currency   = parts[0]
        expiry_str = parts[1]
        try:
            strike = float(parts[2])
        except ValueError:
            continue
        opt_type = "call" if parts[3] == "C" else "put"
        try:
            expiry_dt = datetime.strptime(expiry_str, "%d%b%y")
        except ValueError:
            try:
                expiry_dt = datetime.strptime(expiry_str, "%d%b%Y")
            except ValueError:
                continue

        T_days    = max((expiry_dt - datetime.now()).days, 0)
        T_years   = T_days / 365
        moneyness = strike / index_price if index_price and index_price > 0 else 1.0
        greeks    = item.get("greeks", {}) or {}
        bid_iv    = item.get("bid_iv")
        ask_iv    = item.get("ask_iv")
        mark_iv   = item.get("mark_iv")
        mid_iv    = (bid_iv + ask_iv) / 2 if bid_iv and ask_iv else mark_iv

        rows.append({
            "instrument":    name,
            "currency":      currency,
            "expiry":        expiry_dt,
            "expiry_str":    expiry_str,
            "T_days":        T_days,
            "T_years":       T_years,
            "strike":        strike,
            "option_type":   opt_type,
            "moneyness":     moneyness,
            "log_moneyness": np.log(moneyness) if moneyness > 0 else 0,
            "mark_iv":       mark_iv,
            "bid_iv":        bid_iv,
            "ask_iv":        ask_iv,
            "mid_iv":        mid_iv,
            "mark_price":    item.get("mark_price"),
            "volume_usd":    item.get("volume_usd") or 0,
            "open_interest": item.get("open_interest") or 0,
            "delta":         greeks.get("delta"),
            "gamma":         greeks.get("gamma"),
            "vega":          greeks.get("vega"),
            "theta":         greeks.get("theta"),
        })

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df[df["mark_iv"].notna() & (df["T_days"] > 0) &
            (df["moneyness"] > 0.25) & (df["moneyness"] < 4.0)]
    return df.sort_values(["T_days", "strike"])

def compute_skew_metrics(df, iv_col="mark_iv"):
    """Compute ATM vol, 25d skew, wings, and vol-of-vol per expiry."""
    metrics = []
    if df.empty:
        return pd.DataFrame()
    for T_days, grp in df[df[iv_col].notna()].groupby("T_days"):
        grp = grp.sort_values("moneyness")
        if len(grp) < 3:
            continue
        atm_idx  = (grp["moneyness"] - 1.0).abs().idxmin()
        atm_iv   = grp.loc[atm_idx, iv_col]
        otm_put  = grp[grp["moneyness"].between(0.85, 0.95)][iv_col]
        otm_call = grp[grp["moneyness"].between(1.05, 1.15)][iv_col]
        deep_put  = grp[grp["moneyness"].between(0.70, 0.80)][iv_col]
        deep_call = grp[grp["moneyness"].between(1.20, 1.30)][iv_col]
        put_iv   = otm_put.mean()  if not otm_put.empty  else np.nan
        call_iv  = otm_call.mean() if not otm_call.empty else np.nan
        skew_25  = put_iv - call_iv
        metrics.append({
            "T_days":     T_days,
            "Expiry":     grp["expiry_str"].iloc[0],
            "ATM IV %":   round(atm_iv, 2) if not np.isnan(atm_iv) else None,
            "25d Skew":   round(skew_25, 2) if not np.isnan(skew_25) else None,
            "Put Wing":   round(deep_put.mean(),  2) if not deep_put.empty  else None,
            "Call Wing":  round(deep_call.mean(), 2) if not deep_call.empty else None,
            "Vol-of-Vol": round(grp[iv_col].std(), 2),
            "# Strikes":  len(grp),
        })
    return pd.DataFrame(metrics).sort_values("T_days")

def interpolate_iv_at(df, target_moneyness, target_T_days, iv_col="mark_iv"):
    """Interpolate IV from a surface at given (moneyness, tenor)."""
    if df.empty:
        return None
    df_clean = df[df[iv_col].notna() & (df[iv_col] > 0)]
    if df_clean.empty:
        return None
    tenors     = df_clean["T_days"].unique()
    nearest_T  = tenors[np.argmin(np.abs(tenors - target_T_days))]
    slice_df   = df_clean[df_clean["T_days"] == nearest_T].sort_values("moneyness")
    if len(slice_df) < 2:
        return None
    return float(np.interp(
        target_moneyness,
        slice_df["moneyness"].values,
        slice_df[iv_col].values
    ))

def estimate_xdc_iv(df_btc, df_eth, target_moneyness, target_T_days, token_atm=None):
    """
    Token implied vol at a moneyness/tenor, in %, using the same smile engine as pricing:
    token ATM vol x BTC smile shape (moneyness scaled by the vol ratio).
    Returns (btc_iv, eth_iv, token_iv); token_iv is None when token_atm is not given.
    """
    btc_iv = interpolate_iv_at(df_btc, target_moneyness, target_T_days)
    eth_iv = interpolate_iv_at(df_eth, target_moneyness, target_T_days)
    tok_iv = None
    if token_atm:
        cw = smile_for_tenor("BTC", target_T_days)["curves_weights"]
        if cw:
            tok_iv = 100 * token_atm * shape_multiplier(cw, float(np.log(target_moneyness)), token_atm)
    return btc_iv, eth_iv, tok_iv


@st.cache_data(ttl=None, show_spinner=False)
def deribit_smile_curves(currency="BTC"):
    """OTM smile per listed expiry from Deribit mark IVs: {T_days: (k, iv)}. Cleared on Refresh."""
    try:
        idx = cached_deribit_index(currency)
        df = parse_book_summary(cached_deribit_book(currency), idx)
    except Exception:
        return {}
    if df.empty:
        return {}
    otm = df[((df["option_type"] == "put") & (df["moneyness"] < 1.0)) |
             ((df["option_type"] == "call") & (df["moneyness"] >= 1.0))]
    curves = {}
    for t_days, grp in otm.groupby("T_days"):
        if t_days < 2:
            continue  # expiring options have unstable marks
        c = build_curve(grp["log_moneyness"].values, grp["mark_iv"].values / 100.0)
        if c is not None:
            curves[int(t_days)] = (c[0].tolist(), c[1].tolist())
    return curves


def smile_for_tenor(currency, target_days):
    """Bracketing expiries and weights for a tenor. curves_weights is [] if Deribit is unavailable."""
    curves = deribit_smile_curves(currency)
    if not curves:
        return {"curves_weights": [], "label": "flat (Deribit unavailable)", "ref_atm": None}
    days = sorted(curves)
    picks = tenor_weights(days, target_days)
    cw = [((np.array(curves[days[i]][0]), np.array(curves[days[i]][1])), w) for i, w in picks]
    ref_atm = sum(w * curve_iv(c, 0.0) for c, w in cw)
    label = " / ".join(f"{days[i]}d" for i, _ in picks)
    return {"curves_weights": cw, "label": f"{currency} {label}", "ref_atm": ref_atm}


def smile_currency_for(ticker):
    """Deribit book whose smile shape is borrowed: the token's own if listed, else BTC."""
    return ticker if ticker in ("BTC", "ETH") else "BTC"


def market_skew_signal(currency="BTC", target_days=30):
    """
    Real market skew from Deribit: OTM put IV (90-95% strikes) minus OTM call IV
    (105-115% strikes) at the expiry nearest `target_days`, in vol points.
    Positive = puts richer than calls (downside fear); negative = calls richer.
    Returns (skew_pts, expiry_label) or (None, None) if Deribit is unavailable.
    """
    try:
        idx = cached_deribit_index(currency)
        book = cached_deribit_book(currency)
        df = parse_book_summary(book, idx)
        m = compute_skew_metrics(df)
        m = m[m["25d Skew"].notna()]
        if m.empty:
            return None, None
        row = m.iloc[(m["T_days"] - target_days).abs().argmin()]
        return float(row["25d Skew"]), f'{currency} {row["Expiry"]}'
    except Exception:
        return None, None
