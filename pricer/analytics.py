"""Market analytics: return-distribution fits, regimes, GARCH, 30-day projections."""
import warnings

import numpy as np
import streamlit as st
from scipy.optimize import minimize
from scipy.stats import skewnorm

warnings.filterwarnings("ignore")
from pricer.config import CACHE_TTL_COMPUTATION  # noqa: F401



def compute_log_returns(prices):
    p = np.array(prices)
    return np.log(p[1:] / p[:-1])

def fit_gbm(log_rets, annualize=365):
    """Fit GBM (lognormal) — baseline."""
    mu = np.mean(log_rets) * annualize
    sigma = np.std(log_rets) * np.sqrt(annualize)
    return mu, sigma

def fit_student_t(log_rets):
    """Fit Student-t — heavy tails, better for crypto."""
    from scipy.stats import t as st_t
    df, loc, scale = st_t.fit(log_rets)
    return df, loc, scale



def detect_regime(prices, short_window=10, long_window=30):
    """
    Simple regime detection:
    - Trend: SMA crossover
    - Volatility: rolling std vs historical
    - Momentum: RSI-like
    Returns regime label and confidence.
    """
    if len(prices) < long_window + 2:
        return "UNKNOWN", 0.5, {}
    
    p = np.array(prices)
    log_rets = np.log(p[1:] / p[:-1])
    
    # SMA trend
    sma_short = np.mean(p[-short_window:])
    sma_long  = np.mean(p[-long_window:])
    trend_signal = (sma_short - sma_long) / sma_long  # positive = bullish
    
    # Volatility regime
    recent_vol = np.std(log_rets[-10:]) * np.sqrt(365)
    hist_vol   = np.std(log_rets) * np.sqrt(365)
    vol_ratio  = recent_vol / hist_vol if hist_vol > 0 else 1.0
    
    # Momentum (simplified RSI)
    gains  = np.where(log_rets[-14:] > 0, log_rets[-14:], 0)
    losses = np.where(log_rets[-14:] < 0, -log_rets[-14:], 0)
    avg_gain = np.mean(gains) if np.mean(gains) > 0 else 1e-6
    avg_loss = np.mean(losses) if np.mean(losses) > 0 else 1e-6
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    
    # Drawdown from recent peak
    peak = np.max(p[-30:])
    drawdown = (p[-1] - peak) / peak
    
    # Regime classification
    if trend_signal > 0.03 and rsi > 55 and vol_ratio < 1.5:
        regime = "BULL TREND"
        confidence = min(0.45 + abs(trend_signal) * 2 + (rsi - 50) / 200, 0.85)
        color = "#00e676"
    elif trend_signal < -0.03 and rsi < 45 and drawdown < -0.10:
        regime = "BEAR TREND"
        confidence = min(0.45 + abs(trend_signal) * 2 + (50 - rsi) / 200, 0.85)
        color = "#ff4b6e"
    elif vol_ratio > 1.8:
        regime = "HIGH VOL / CRISIS"
        confidence = min(0.50 + (vol_ratio - 1.8) * 0.15, 0.80)
        color = "#f0a500"
    elif vol_ratio < 0.6:
        regime = "LOW VOL / ACCUMULATION"
        confidence = min(0.50 + (0.6 - vol_ratio) * 0.3, 0.75)
        color = "#b388ff"
    else:
        regime = "SIDEWAYS / CONSOLIDATION"
        confidence = 0.50 + abs(trend_signal) * 0.5
        color = "#6fb8dd"
    
    stats = {
        'sma_short': sma_short,
        'sma_long': sma_long,
        'trend_signal': trend_signal,
        'vol_ratio': vol_ratio,
        'rsi': rsi,
        'drawdown': drawdown,
        'recent_vol': recent_vol,
        'hist_vol': hist_vol,
    }
    return regime, confidence, stats, color

def compute_btc_xdc_beta(xdc_prices, btc_prices):
    """Compute XDC beta vs BTC (market proxy)."""
    min_len = min(len(xdc_prices), len(btc_prices)) - 1
    if min_len < 10:
        return 1.0, 0.0
    xdc_rets = compute_log_returns(xdc_prices[-min_len-1:])
    btc_rets = compute_log_returns(btc_prices[-min_len-1:])
    cov = np.cov(xdc_rets, btc_rets)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 1.0
    corr = np.corrcoef(xdc_rets, btc_rets)[0, 1]
    return beta, corr


def ensemble_distribution(model_results, weights=None):
    """Blend all models into a single ensemble distribution."""
    if weights is None:
        weights = [0.25, 0.30, 0.25, 0.20]  # regime gets slightly more
    
    models = list(model_results.values())
    n = len(models[0])
    
    # Sample from each model according to weights
    ensemble = np.zeros(n)
    idx_start = 0
    for i, (model_samples, w) in enumerate(zip(models, weights)):
        n_take = int(w * n)
        perm = np.random.permutation(n)[:n_take]
        start = idx_start
        ensemble[start:start+n_take] = model_samples[perm]
        idx_start += n_take
    # Fill remainder from ensemble average
    if idx_start < n:
        avg = np.mean([m[:n-idx_start] for m in models], axis=0)
        ensemble[idx_start:] = avg
    
    return ensemble

def compute_price_scenarios(spot, distributions):
    """Return bull/base/bear scenario probabilities for key price levels."""
    scenarios = {}
    for name, sims in distributions.items():
        scenarios[name] = {
            'P(>+50%)': np.mean(sims > spot * 1.50),
            'P(>+30%)': np.mean(sims > spot * 1.30),
            'P(>+10%)': np.mean(sims > spot * 1.10),
            'P(flat±5%)': np.mean((sims > spot * 0.95) & (sims < spot * 1.05)),
            'P(<-10%)': np.mean(sims < spot * 0.90),
            'P(<-30%)': np.mean(sims < spot * 0.70),
            'P(<-50%)': np.mean(sims < spot * 0.50),
            'Median': np.median(sims),
            'Mean':   np.mean(sims),
            'P5':     np.percentile(sims, 5),
            'P25':    np.percentile(sims, 25),
            'P75':    np.percentile(sims, 75),
            'P95':    np.percentile(sims, 95),
        }
    return scenarios


@st.cache_data(ttl=CACHE_TTL_COMPUTATION, show_spinner=False)
def fit_garch11(log_rets, horizon=30):
    """
    GARCH(1,1) vol forecast with MLE parameter estimation.
    σ²(t) = ω + α*ε²(t-1) + β*σ²(t-1)
    Uses scipy.optimize.minimize to find optimal (ω, α, β).
    Returns daily vol forecast for each of `horizon` days.
    """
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
        # Negative log-likelihood (Gaussian)
        ll = -0.5 * np.sum(np.log(sigma2[1:]) + returns[1:]**2 / sigma2[1:])
        return -ll  # minimize negative LL

    # Starting values
    x0 = [var_baseline * 0.05, 0.10, 0.85]
    bounds = [(1e-10, var_baseline * 5), (1e-6, 0.5), (0.3, 0.999)]

    # Constraint: alpha + beta < 1 (stationarity)
    constraints = [{'type': 'ineq', 'fun': lambda p: 0.999 - p[1] - p[2]}]

    try:
        result = minimize(
            garch_loglik, x0, args=(log_rets,),
            method='SLSQP', bounds=bounds, constraints=constraints,
            options={'maxiter': 500, 'ftol': 1e-10}
        )
        if result.success:
            omega, alpha, beta = result.x
        else:
            omega, alpha, beta = x0
    except Exception:
        omega, alpha, beta = x0

    # Filter: compute conditional variance series with estimated params
    sigma2 = np.zeros(n)
    sigma2[0] = var_baseline
    for i in range(1, n):
        sigma2[i] = omega + alpha * log_rets[i-1]**2 + beta * sigma2[i-1]
        sigma2[i] = max(sigma2[i], 1e-12)

    # Forecast h steps ahead
    last_eps2  = log_rets[-1]**2
    last_sig2  = sigma2[-1]
    persist    = alpha + beta
    long_run   = omega / max(1 - persist, 1e-6)

    forecasts = []
    sig2_fwd = omega + alpha * last_eps2 + beta * last_sig2   # 1-step ahead
    for h in range(1, horizon + 1):
        forecasts.append(np.sqrt(sig2_fwd * 365))  # annualised
        sig2_fwd = omega + persist * sig2_fwd       # h+1 step

    return {
        'omega': omega, 'alpha': alpha, 'beta': beta,
        'persistence': persist,
        'long_run_vol': np.sqrt(long_run * 365),
        'current_vol': np.sqrt(last_sig2 * 365),
        'forecasts': forecasts,  # daily annualised vol for 30 days
        'sigma2_series': sigma2,
    }


def fit_skew_normal_params(log_rets):
    """Fit skew-normal — captures left/right skew asymmetry in returns."""
    a, loc, scale = skewnorm.fit(log_rets)
    return a, loc, scale




@st.cache_data(ttl=CACHE_TTL_COMPUTATION, show_spinner=False)
def project_distributions_30d_enhanced(
    spot, log_rets, mu_hist, sigma_hist, regime, regime_confidence,
    btc_beta, btc_mu, eth_beta, eth_mu, fg_score,
    garch_result, n_sims=100_000, seed=99
):
    """
    Generate 30d price distributions using SIX models:
    1. Historical GBM          — XDC own returns, plain GBM
    2. Regime-Adjusted GBM     — drift tilted by detected regime
    3. Student-t               — fat tails fitted to XDC returns
    4. BTC Market Proxy        — BTC drift × XDC beta
    5. ETH Market Proxy        — ETH drift × XDC eta-beta (second independent proxy)
    6. GARCH(1,1) + Skew       — vol clustering + skew-normal shocks
    """
    np.random.seed(seed)
    T_ann = 30 / 365
    n_days = 30
    
    # Shared Gaussian innovations
    Z = np.random.standard_normal(n_sims)

    # ── 1. Historical GBM
    S_hist = spot * np.exp((mu_hist - 0.5 * sigma_hist**2) * T_ann + sigma_hist * np.sqrt(T_ann) * Z)

    # ── 2. Regime-Adjusted GBM
    regime_adj = {
        "BULL TREND":             +0.30,
        "BEAR TREND":             -0.30,
        "HIGH VOL / CRISIS":      -0.15,
        "LOW VOL / ACCUMULATION": +0.10,
        "SIDEWAYS / CONSOLIDATION": 0.0,
        "UNKNOWN":                0.0,
    }.get(regime, 0.0)
    
    # Fear & Greed overlay: shift drift by ±5% based on F&G
    fg_adj = 0.0
    if fg_score is not None:
        fg_adj = (fg_score - 50) / 50 * 0.08  # ±8% annualised drift at extremes
    
    mu_regime = (mu_hist * (1 - regime_confidence) + regime_adj * regime_confidence) + fg_adj
    S_regime  = spot * np.exp((mu_regime - 0.5 * sigma_hist**2) * T_ann + sigma_hist * np.sqrt(T_ann) * Z)

    # ── 3. Student-t (fat tails)
    from scipy.stats import t as st_t
    df_t, loc_t, scale_t = fit_student_t(log_rets)
    Z_t      = st_t.rvs(df=df_t, loc=0, scale=1, size=n_sims)
    sigma_30 = sigma_hist * np.sqrt(T_ann)
    mu_30    = (mu_hist - 0.5 * sigma_hist**2) * T_ann
    S_student = spot * np.exp(mu_30 + sigma_30 * Z_t)

    # ── 4. BTC Market Proxy
    mu_btc_proxy = 0.50 * mu_hist + 0.50 * (btc_mu * btc_beta)
    S_btc = spot * np.exp((mu_btc_proxy - 0.5 * sigma_hist**2) * T_ann + sigma_hist * np.sqrt(T_ann) * Z)

    # ── 5. ETH Market Proxy (independent second proxy)
    mu_eth_proxy = 0.50 * mu_hist + 0.50 * (eth_mu * eth_beta)
    # Use different random seed for independence
    np.random.seed(seed + 1)
    Z_eth = np.random.standard_normal(n_sims)
    S_eth = spot * np.exp((mu_eth_proxy - 0.5 * sigma_hist**2) * T_ann + sigma_hist * np.sqrt(T_ann) * Z_eth)

    # ── 6. GARCH(1,1) path simulation with skew-normal shocks
    np.random.seed(seed + 2)
    a_sn, loc_sn, scale_sn = fit_skew_normal_params(log_rets)
    
    omega_g = garch_result['omega']
    alpha_g = garch_result['alpha']
    beta_g  = garch_result['beta']
    
    # Simulate n_sims paths of 30 days
    sig2_t  = np.full(n_sims, garch_result['sigma2_series'][-1])  # start from last observed
    S_paths = np.ones(n_sims) * spot
    daily_mu_garch = mu_hist / 365
    prev_eps = np.zeros(n_sims)  # previous innovation for GARCH update

    for d in range(n_days):
        # Skew-normal innovations
        eps = skewnorm.rvs(a=a_sn, loc=0, scale=scale_sn, size=n_sims)
        # GARCH vol update: σ²(t) = ω + α*ε²(t-1) + β*σ²(t-1)
        sig2_t = omega_g + alpha_g * prev_eps**2 + beta_g * sig2_t
        sig2_t = np.maximum(sig2_t, 1e-12)
        sig_t  = np.sqrt(sig2_t)
        prev_eps = sig_t * eps  # store scaled innovation for next step
        S_paths = S_paths * np.exp(daily_mu_garch - 0.5 * sig_t**2 + sig_t * eps)

    S_garch = S_paths

    return {
        'Historical GBM':        S_hist,
        'Regime + Fear/Greed':   S_regime,
        'Fat-Tail (Student-t)':  S_student,
        'BTC Market Proxy':      S_btc,
        'ETH Market Proxy':      S_eth,
        'GARCH(1,1) + Skew':     S_garch,
    }


def compute_model_conviction(distributions, spot):
    """
    Measures agreement/disagreement across models.
    Returns a conviction score (0-100) and direction agreement.
    """
    medians = {k: np.median(v) for k, v in distributions.items()}
    bull_count = sum(1 for m in medians.values() if m > spot * 1.05)
    bear_count = sum(1 for m in medians.values() if m < spot * 0.95)
    flat_count = len(medians) - bull_count - bear_count
    
    total = len(medians)
    bull_pct = bull_count / total
    bear_pct = bear_count / total
    
    # Conviction = how aligned the models are
    max_agree = max(bull_count, bear_count, flat_count)
    conviction = (max_agree / total) * 100
    
    if bull_count >= bear_count and bull_count >= flat_count:
        direction = "BULLISH"
        dir_color = "#00e676"
    elif bear_count > bull_count and bear_count >= flat_count:
        direction = "BEARISH"
        dir_color = "#ff4b6e"
    else:
        direction = "NEUTRAL"
        dir_color = "#f0a500"
    
    # Median spread (IQR of all model medians as % of spot)
    median_vals = list(medians.values())
    spread = (max(median_vals) - min(median_vals)) / spot * 100
    
    return {
        'conviction': conviction,
        'direction': direction,
        'dir_color': dir_color,
        'bull_models': bull_count,
        'bear_models': bear_count,
        'flat_models': flat_count,
        'median_spread_pct': spread,
        'medians': medians,
    }


@st.cache_data(ttl=CACHE_TTL_COMPUTATION, show_spinner=False)
def compute_conditional_distributions(spot, log_rets_xdc, btc_rets, eth_rets,
                                       sigma_hist, n_sims=50_000, seed=77):
    """
    Conditional distributions: 
    - IF BTC +20% in 30d → what does XDC distribution look like?
    - IF BTC -20% in 30d → what does XDC distribution look like?
    Uses historical correlation structure.
    """
    np.random.seed(seed)
    min_len = min(len(log_rets_xdc), len(btc_rets) if btc_rets is not None else len(log_rets_xdc)) - 1
    min_len = max(min_len, 10)
    
    xdc_r = log_rets_xdc[-min_len:]
    if btc_rets is not None and len(btc_rets) > min_len:
        btc_r = btc_rets[-min_len:]
    else:
        btc_r = xdc_r * 0.7 + np.random.normal(0, 0.01, len(xdc_r))
    
    if len(xdc_r) != len(btc_r):
        min_n = min(len(xdc_r), len(btc_r))
        xdc_r, btc_r = xdc_r[:min_n], btc_r[:min_n]
    
    # Estimate correlation
    rho = np.corrcoef(xdc_r, btc_r)[0, 1] if len(xdc_r) > 3 else 0.65
    rho = np.clip(rho, -0.95, 0.95)
    
    mu_xdc_daily = np.mean(log_rets_xdc) 
    sigma_xdc_daily = np.std(log_rets_xdc)
    mu_btc_daily    = np.mean(btc_r)
    sigma_btc_daily = np.std(btc_r)
    
    n_days = 30
    
    results = {}
    scenarios_cond = {
        'BTC Bull (+20%)': mu_btc_daily + 0.20 / n_days,
        'BTC Bear (-20%)': mu_btc_daily - 0.20 / n_days,
        'BTC Flat (±2%)':  mu_btc_daily,
        'BTC Crash (-40%)': mu_btc_daily - 0.40 / n_days,
    }
    
    for label, mu_btc_cond in scenarios_cond.items():
        # Simulate correlated BTC/XDC paths
        Z1 = np.random.standard_normal((n_sims, n_days))
        Z2 = rho * Z1 + np.sqrt(1 - rho**2) * np.random.standard_normal((n_sims, n_days))
        
        # Condition BTC on scenario by adjusting drift
        btc_drift_adj = mu_btc_cond
        xdc_drift_adj = mu_xdc_daily + rho * (sigma_xdc_daily / sigma_btc_daily) * (mu_btc_cond - mu_btc_daily)
        
        # Simulate XDC paths using conditional drift
        xdc_paths = spot * np.exp(np.cumsum(
            xdc_drift_adj + sigma_xdc_daily * Z2, axis=1
        ))
        results[label] = xdc_paths[:, -1]  # terminal price
    
    return results, rho
