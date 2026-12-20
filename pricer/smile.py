"""
Volatility smile maths (pure functions, no Streamlit).

The token has no listed options, so its smile is borrowed from a liquid market
(Deribit BTC, or the token's own book for BTC/ETH):

    sigma_token(K) = ATM_token * shape(k_ref)

    shape(k)  = IV_ref(k) / IV_ref(0)                 smile relative to its ATM
    k         = ln(K / S)                             token log-moneyness
    k_ref     = k * ATM_ref / ATM_token               same standardised moves:
                                                      k / (sigma*sqrt(T)) is matched
                                                      across the two assets

Expiries are blended linearly in time between the two listed expiries that
bracket the requested tenor.
"""
import numpy as np

SHAPE_FLOOR, SHAPE_CAP = 0.6, 3.0


def build_curve(log_moneyness, ivs, min_points=5):
    """Clean one expiry's OTM smile into sorted (k, iv) arrays, or None if too thin.

    Duplicate strikes are averaged and a 3-point running median removes
    single-strike outliers. IVs are in decimals (0.45 = 45%).
    """
    k = np.asarray(log_moneyness, dtype=float)
    v = np.asarray(ivs, dtype=float)
    ok = np.isfinite(k) & np.isfinite(v) & (v > 0)
    k, v = k[ok], v[ok]
    if len(k) < min_points or k.min() > -0.02 or k.max() < 0.02:
        return None  # need points on both sides of ATM
    order = np.argsort(k)
    k, v = k[order], v[order]
    uk, inv = np.unique(np.round(k, 4), return_inverse=True)
    uv = np.bincount(inv, weights=v) / np.bincount(inv)
    if len(uk) >= 3:
        padded = np.concatenate([[uv[0]], uv, [uv[-1]]])
        uv = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    if len(uk) < min_points:
        return None
    return uk, uv


def curve_iv(curve, k):
    """IV on a curve at log-moneyness k (linear inside, flat beyond the last strike)."""
    ks, vs = curve
    return float(np.interp(k, ks, vs))


def tenor_weights(expiry_days, target_days):
    """Indices and weights of the expiries bracketing target_days (linear in time)."""
    days = np.asarray(expiry_days, dtype=float)
    if len(days) == 0:
        return []
    if target_days <= days.min():
        return [(int(np.argmin(days)), 1.0)]
    if target_days >= days.max():
        return [(int(np.argmax(days)), 1.0)]
    lo = int(np.where(days <= target_days)[0][np.argmax(days[days <= target_days])])
    hi = int(np.where(days >= target_days)[0][np.argmin(days[days >= target_days])])
    if lo == hi:
        return [(lo, 1.0)]
    w_hi = (target_days - days[lo]) / (days[hi] - days[lo])
    return [(lo, 1.0 - w_hi), (hi, w_hi)]


def shape_multiplier(curves_weights, k_token, token_atm):
    """Blended smile multiplier IV(k)/IV(ATM) for a token log-moneyness."""
    m = 0.0
    for curve, w in curves_weights:
        ref_atm = curve_iv(curve, 0.0)
        k_ref = k_token * ref_atm / token_atm if token_atm > 0 else k_token
        m += w * curve_iv(curve, k_ref) / ref_atm
    return float(np.clip(m, SHAPE_FLOOR, SHAPE_CAP))


def smile_vols(strikes, spot, token_atm, curves_weights):
    """Per-strike vols for the token. Flat at token_atm when no curves are available."""
    if not curves_weights:
        return [float(token_atm)] * len(strikes)
    return [token_atm * shape_multiplier(curves_weights, np.log(K / spot), token_atm) for K in strikes]
