"""Structure recommendations and the Strategy Lab library and scoring."""
import warnings

import numpy as np
import streamlit as st

warnings.filterwarnings("ignore")
from pricer.config import CACHE_TTL_COMPUTATION  # noqa: F401
from pricer.models import black_scholes  # noqa: F401




# ─────────────────────────────────────────────
#  RECOMMENDATION ENGINE
# ─────────────────────────────────────────────

def recommend_structure(hv, spot, call_prices, put_prices, strikes, T, skew_pts=None, skew_src=None):
    """Heuristic recommendation based on realised vol, tenor and market skew.

    skew_pts is market skew (OTM put IV - OTM call IV, vol points) from Deribit.
    The model's own put/call price ratios are not used as a skew signal: with a
    single flat vol they only reflect moneyness, rates and tenor.
    """
    
    recs = []

    # High vol → sell structured vol (snowball earns coupon)
    if hv > 0.6:
        recs.append({
            'name': 'Snowball (Autocallable)',
            'score': 90 if hv > 0.8 else 75,
            'rationale': f'High HV ({hv:.0%}) → elevated coupon. Snowball benefits from vol premium. Sell vol, earn carry.',
            'risk': 'Downside put exposure if price gaps below strike.',
            'color': '#00e676'
        })
    
    # Directional upside with protection → Ladder
    if hv > 0.4:
        recs.append({
            'name': 'Ladder (Call Spread + Locks)',
            'score': 80,
            'rationale': f'Captures upside at +30/+40/+50% while locking in gains at each rung. Good for asymmetric upside plays.',
            'risk': 'Capped upside beyond highest rung unless you own the digital.',
            'color': '#00d4ff'
        })

    # Puts rich vs calls in the listed market → sell put / buy call
    if skew_pts is not None and skew_pts > 3:
        recs.append({
            'name': 'Risk Reversal (Sell Put / Buy Call)',
            'score': 70,
            'rationale': f'Market put skew is elevated ({skew_pts:+.1f} vol pts, {skew_src}). Selling the rich OTM put to finance an OTM call is attractive.',
            'risk': 'Short put exposure; requires margin or cash collateral.',
            'color': '#f0a500'
        })

    # Low vol → buy optionality cheap
    if hv < 0.4:
        recs.append({
            'name': 'Long Straddle / Strangle',
            'score': 85,
            'rationale': f'Low HV ({hv:.0%}) means options are cheap. Buy vol before it mean-reverts.',
            'risk': 'Decay (theta) if vol stays low.',
            'color': '#b388ff'
        })

    # Long T → DCD (Dual Currency Deposit equivalent)
    if T > 180/365:
        recs.append({
            'name': 'Dual Currency Deposit (DCD)',
            'score': 65,
            'rationale': f'Tenor > 6 months. Deposit earns enhanced yield by embedding a short OTM option. Common in Islamic finance structures.',
            'risk': 'Settlement in weaker currency if option triggers.',
            'color': '#ff8a65'
        })

    return sorted(recs, key=lambda x: -x['score'])


# ═══════════════════════════════════════════════════════════════════════
#  STRATEGY DEPOSITORY — FULL DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════

STRATEGY_DEPOSITORY = {

    # ── BULLISH ─────────────────────────────────────────────────────
    "Long Call": {
        "view": "bullish", "vol_bias": "long",
        "complexity": 1, "max_loss": "limited", "max_gain": "unlimited",
        "legs": [("call", "buy", "ATM", 1)],
        "description": "Buy a call option. Profits if asset rises above strike + premium paid. Classic directional bet.",
        "best_conditions": "Strong upside conviction. Low IV (cheap premium). Sufficient time.",
        "risks": "Full premium lost if price stays below strike at expiry.",
        "tags": ["directional", "simple", "debit"],
        "breakeven_note": "Strike + premium paid",
    },
    "Long Call Spread (Bull Call Spread)": {
        "view": "bullish", "vol_bias": "neutral",
        "complexity": 2, "max_loss": "limited", "max_gain": "limited",
        "legs": [("call", "buy", "ATM", 1), ("call", "sell", "+30%", 1)],
        "description": "Buy lower-strike call, sell higher-strike call. Reduces cost vs long call. Capped upside.",
        "best_conditions": "Moderately bullish. High IV environment (reduces net debit). Clear target price.",
        "risks": "Capped profit. Net debit still at risk.",
        "tags": ["directional", "debit", "defined-risk"],
        "breakeven_note": "Lower strike + net premium",
    },
    "Bull Put Spread": {
        "view": "bullish", "vol_bias": "short",
        "complexity": 2, "max_loss": "limited", "max_gain": "limited",
        "legs": [("put", "sell", "ATM", 1), ("put", "buy", "-20%", 1)],
        "description": "Sell higher-strike put, buy lower-strike put for protection. Net credit received.",
        "best_conditions": "Mildly bullish. High IV (sell rich premium). Comfortable owning asset at lower strike.",
        "risks": "Max loss = spread width minus credit. Assigned if price falls below short put.",
        "tags": ["income", "credit", "defined-risk"],
        "breakeven_note": "Short put strike - net credit",
    },
    "Cash-Secured Put": {
        "view": "bullish", "vol_bias": "short",
        "complexity": 1, "max_loss": "large", "max_gain": "limited",
        "legs": [("put", "sell", "ATM", 1)],
        "description": "Sell a put backed by cash to buy at strike. Earn premium; acquire asset at discount if assigned.",
        "best_conditions": "Willing to own token at strike price. High IV to maximise premium income.",
        "risks": "Must buy at strike even if price falls far below.",
        "tags": ["income", "acquisition", "credit"],
        "breakeven_note": "Strike - premium received",
    },
    "Covered Call": {
        "view": "mildly bullish", "vol_bias": "short",
        "complexity": 1, "max_loss": "large", "max_gain": "limited",
        "legs": [("call", "sell", "+20%", 1)],
        "description": "Own the token, sell a call above current price. Generate income. Cap upside at strike.",
        "best_conditions": "Already long the token. Neutral to mildly bullish. High IV to earn more.",
        "risks": "Token called away if price rises above strike. Loses all upside above strike.",
        "tags": ["income", "hedge", "credit"],
        "breakeven_note": "Purchase price - premium received",
    },
    "Call Ladder (Bull Call Ladder)": {
        "view": "bullish", "vol_bias": "short",
        "complexity": 3, "max_loss": "unlimited above top strike", "max_gain": "limited",
        "legs": [("call", "buy", "ATM", 1), ("call", "sell", "+30%", 1), ("call", "sell", "+50%", 1)],
        "description": "Buy ATM call, sell two higher calls. Net credit or low debit. Profits in range, risks at extreme rally.",
        "best_conditions": "Moderately bullish with price target. High IV. Want to reduce premium cost.",
        "risks": "Exposed to unlimited loss if price rallies past highest short strike.",
        "tags": ["income", "range", "advanced"],
        "breakeven_note": "Complex — two breakevens",
    },
    "LEAP Call": {
        "view": "bullish", "vol_bias": "long",
        "complexity": 1, "max_loss": "limited", "max_gain": "unlimited",
        "legs": [("call", "buy", "ATM", 1)],
        "description": "Long-dated call (6–18 months). Leveraged long exposure with time for thesis to play out.",
        "best_conditions": "High conviction long-term bull. Want leverage without margin.",
        "risks": "Significant premium decay if thesis is delayed. IV collapse risk.",
        "tags": ["directional", "long-dated", "leverage"],
        "breakeven_note": "Strike + premium",
    },

    # ── BEARISH ─────────────────────────────────────────────────────
    "Long Put": {
        "view": "bearish", "vol_bias": "long",
        "complexity": 1, "max_loss": "limited", "max_gain": "large",
        "legs": [("put", "buy", "ATM", 1)],
        "description": "Buy a put option. Profits if asset falls below strike. Direct downside bet or portfolio hedge.",
        "best_conditions": "Bearish conviction. Low IV (cheap puts). Catalyst expected.",
        "risks": "Full premium lost if price stays above strike.",
        "tags": ["directional", "hedge", "debit"],
        "breakeven_note": "Strike - premium paid",
    },
    "Bear Put Spread": {
        "view": "bearish", "vol_bias": "neutral",
        "complexity": 2, "max_loss": "limited", "max_gain": "limited",
        "legs": [("put", "buy", "ATM", 1), ("put", "sell", "-30%", 1)],
        "description": "Buy higher-strike put, sell lower-strike put. Reduced cost, capped profit.",
        "best_conditions": "Moderately bearish with price target. Cost-effective downside.",
        "risks": "Capped downside capture. Net debit at risk.",
        "tags": ["directional", "debit", "defined-risk"],
        "breakeven_note": "Higher strike - net premium",
    },
    "Bear Call Spread": {
        "view": "bearish", "vol_bias": "short",
        "complexity": 2, "max_loss": "limited", "max_gain": "limited",
        "legs": [("call", "sell", "ATM", 1), ("call", "buy", "+30%", 1)],
        "description": "Sell lower-strike call, buy higher-strike call. Net credit. Profit if asset stays below short strike.",
        "best_conditions": "Mildly bearish. High IV to sell premium. Expect sideways-to-down.",
        "risks": "Max loss = spread width minus credit. Loss if price rallies past long strike.",
        "tags": ["income", "credit", "defined-risk"],
        "breakeven_note": "Short strike + net credit",
    },
    "Put Backspread": {
        "view": "bearish", "vol_bias": "long",
        "complexity": 3, "max_loss": "limited", "max_gain": "unlimited",
        "legs": [("put", "sell", "ATM", 1), ("put", "buy", "-20%", 2)],
        "description": "Sell 1 ATM put, buy 2 OTM puts. Profits from sharp drop. Small loss in middle zone.",
        "best_conditions": "Expecting large downside move. Crash hedge. Low IV on OTM puts.",
        "risks": "Maximum loss if price finishes near short put strike.",
        "tags": ["crash-hedge", "advanced", "long-vol"],
        "breakeven_note": "Two breakevens",
    },
    "Put Ladder (Bear Put Ladder)": {
        "view": "bearish", "vol_bias": "short",
        "complexity": 3, "max_loss": "unlimited below bottom strike", "max_gain": "limited",
        "legs": [("put", "buy", "ATM", 1), ("put", "sell", "-20%", 1), ("put", "sell", "-40%", 1)],
        "description": "Buy ATM put, sell two lower puts. Low/no-cost entry. Profits in range, risk at extreme crash.",
        "best_conditions": "Moderate downside expected. High put skew makes sold puts expensive.",
        "risks": "Unlimited loss if price crashes through lowest short strike.",
        "tags": ["income", "range", "advanced"],
        "breakeven_note": "Complex — two breakevens",
    },

    # ── NEUTRAL ─────────────────────────────────────────────────────
    "Short Straddle": {
        "view": "neutral", "vol_bias": "short",
        "complexity": 2, "max_loss": "unlimited", "max_gain": "limited",
        "legs": [("call", "sell", "ATM", 1), ("put", "sell", "ATM", 1)],
        "description": "Sell ATM call + put. Profit if price stays near strike. Earn maximum theta decay.",
        "best_conditions": "Very high IV (overpriced options). Expect price to stay flat. Post-event.",
        "risks": "Unlimited loss in either direction. Best for experienced traders only.",
        "tags": ["income", "short-vol", "advanced"],
        "breakeven_note": "Strike ± total premium",
    },
    "Short Strangle": {
        "view": "neutral", "vol_bias": "short",
        "complexity": 2, "max_loss": "unlimited", "max_gain": "limited",
        "legs": [("call", "sell", "+20%", 1), ("put", "sell", "-20%", 1)],
        "description": "Sell OTM call + OTM put. Wider profit zone than straddle. Lower premium collected.",
        "best_conditions": "High IV. Expect moderate range-bound action. More room for error than straddle.",
        "risks": "Unlimited loss if price moves sharply in either direction.",
        "tags": ["income", "short-vol", "advanced"],
        "breakeven_note": "Short call + premium received / Short put - premium received",
    },
    "Iron Condor": {
        "view": "neutral", "vol_bias": "short",
        "complexity": 4, "max_loss": "limited", "max_gain": "limited",
        "legs": [
            ("put", "buy", "-40%", 1), ("put", "sell", "-20%", 1),
            ("call", "sell", "+20%", 1), ("call", "buy", "+40%", 1)
        ],
        "description": "Sell OTM put spread + sell OTM call spread. Profit in range. Defined risk on both sides.",
        "best_conditions": "High IV. Expect tight range. Classic earnings-style structure.",
        "risks": "Max loss if price moves past either long wing.",
        "tags": ["income", "range", "defined-risk", "classic"],
        "breakeven_note": "Four breakevens — one at each wing",
    },
    "Iron Butterfly": {
        "view": "neutral", "vol_bias": "short",
        "complexity": 4, "max_loss": "limited", "max_gain": "limited",
        "legs": [
            ("put", "buy", "-30%", 1), ("put", "sell", "ATM", 1),
            ("call", "sell", "ATM", 1), ("call", "buy", "+30%", 1)
        ],
        "description": "Short straddle + protective wings. Higher premium than condor, narrower profit zone.",
        "best_conditions": "Very high IV. Very tight price prediction. Short-dated.",
        "risks": "Narrow profit zone. Loss if price moves significantly in either direction.",
        "tags": ["income", "range", "defined-risk"],
        "breakeven_note": "ATM ± net credit",
    },
    "Long Butterfly": {
        "view": "neutral", "vol_bias": "short",
        "complexity": 3, "max_loss": "limited", "max_gain": "limited",
        "legs": [
            ("call", "buy", "-20%", 1), ("call", "sell", "ATM", 2), ("call", "buy", "+20%", 1)
        ],
        "description": "Buy wings, sell 2 ATM calls. Cheap structure. Maximum profit exactly at middle strike.",
        "best_conditions": "Very low debit, high precision on price target. Low IV.",
        "risks": "Very narrow profit zone. Full debit at risk.",
        "tags": ["debit", "range", "low-cost"],
        "breakeven_note": "Lower strike + debit / Upper strike - debit",
    },
    "Calendar Spread": {
        "view": "neutral", "vol_bias": "long near / short far",
        "complexity": 3, "max_loss": "limited", "max_gain": "limited",
        "legs": [("call", "sell", "ATM", 1), ("call", "buy", "ATM farther expiry", 1)],
        "description": "Sell near-dated option, buy far-dated same strike. Profit from faster time decay of near leg.",
        "best_conditions": "Expect muted near-term move but vol to rise longer-term. Vol term structure steep.",
        "risks": "Large move before near expiry hurts. Vol term structure flattening.",
        "tags": ["time-decay", "vol-term-structure", "advanced"],
        "breakeven_note": "Depends on vol at near expiry",
    },
    "Ratio Spread": {
        "view": "neutral-to-bullish", "vol_bias": "short",
        "complexity": 3, "max_loss": "unlimited above top strike", "max_gain": "limited",
        "legs": [("call", "buy", "ATM", 1), ("call", "sell", "+20%", 2)],
        "description": "Buy 1 call, sell 2 higher calls. Net credit or low cost. Risk above top short strike.",
        "best_conditions": "Mildly bullish. High IV (sell expensive). Clear ceiling price target.",
        "risks": "Unlimited upside risk above top short strike if not managed.",
        "tags": ["income", "range", "advanced"],
        "breakeven_note": "Lower strike + premium / Upper strike complex",
    },

    # ── LONG VOLATILITY ─────────────────────────────────────────────
    "Long Straddle": {
        "view": "neutral / high vol", "vol_bias": "long",
        "complexity": 2, "max_loss": "limited", "max_gain": "unlimited",
        "legs": [("call", "buy", "ATM", 1), ("put", "buy", "ATM", 1)],
        "description": "Buy ATM call + put. Profit from large move in either direction. Classic vol play.",
        "best_conditions": "Very low IV (cheap). Pre-catalyst (listing, partnership announcement). Expect big move.",
        "risks": "Lose both premiums if price stays flat (theta decay).",
        "tags": ["long-vol", "event", "debit"],
        "breakeven_note": "Strike ± total premium",
    },
    "Long Strangle": {
        "view": "neutral / high vol", "vol_bias": "long",
        "complexity": 2, "max_loss": "limited", "max_gain": "unlimited",
        "legs": [("call", "buy", "+20%", 1), ("put", "buy", "-20%", 1)],
        "description": "Buy OTM call + OTM put. Cheaper than straddle. Needs bigger move to profit.",
        "best_conditions": "Very low IV. Cheap OTM options. Expect explosive move but direction unknown.",
        "risks": "Both premiums at risk. Needs larger move than straddle to profit.",
        "tags": ["long-vol", "event", "debit"],
        "breakeven_note": "Call strike + total premium / Put strike - total premium",
    },
    "Volatility Collar": {
        "view": "neutral / risk management", "vol_bias": "neutral",
        "complexity": 2, "max_loss": "limited", "max_gain": "limited",
        "legs": [("put", "buy", "-20%", 1), ("call", "sell", "+20%", 1)],
        "description": "Buy protective put, sell covered call. Zero or low cost hedge. Cap gains, floor losses.",
        "best_conditions": "Own the token. Want downside protection. Willing to sacrifice upside above call.",
        "risks": "Misses upside rally above short call. Net debit if collar costs money.",
        "tags": ["hedge", "risk-management", "zero-cost"],
        "breakeven_note": "Entry price +/- net premium",
    },

    # ── STRUCTURED / OTC-SPECIFIC ────────────────────────────────────
    "Snowball (Autocallable)": {
        "view": "mildly bullish / neutral", "vol_bias": "short",
        "complexity": 5, "max_loss": "large (put exposure)", "max_gain": "limited (coupons)",
        "legs": [("custom", "structured", "barrier", 1)],
        "description": "Earn periodic coupons if asset stays above barrier. Auto-calls when price exceeds trigger. Embedded short put at barrier.",
        "best_conditions": "High IV (earn large coupons). Expect mild upward drift or sideways. OTC deal.",
        "risks": "If price breaches barrier, full downside exposure like owning asset at strike.",
        "tags": ["structured", "OTC", "income", "crypto-native"],
        "breakeven_note": "Depends on coupon vs drawdown",
    },
    "Dual Currency Deposit (DCD)": {
        "view": "neutral / mildly bearish on one asset", "vol_bias": "short",
        "complexity": 3, "max_loss": "large", "max_gain": "limited (yield)",
        "legs": [("put", "sell", "ATM", 1)],
        "description": "Deposit currency X, earn enhanced yield. If asset falls below strike, receive asset Y instead of X. Embedded short put.",
        "best_conditions": "High IV (high yield). Comfortable receiving XDC if price falls. Short tenor (7–30d).",
        "risks": "Receive depreciating asset if price falls. Opportunity cost if price rallies.",
        "tags": ["structured", "OTC", "yield", "crypto-native"],
        "breakeven_note": "Deposit × (1 + yield) vs asset price at maturity",
    },
    "Range Accrual": {
        "view": "neutral", "vol_bias": "short",
        "complexity": 5, "max_loss": "premium", "max_gain": "limited",
        "legs": [("custom", "structured", "range-accrual", 1)],
        "description": "Earn daily coupon for each day asset stays within predefined range. Accrues like daily binary.",
        "best_conditions": "Very high realized vol but expect consolidation. OTC deal. Post-rally settling.",
        "risks": "Zero payout if price exits range for most of the period.",
        "tags": ["structured", "OTC", "range", "advanced"],
        "breakeven_note": "N/A — depends on accrual fraction",
    },
    "Accumulator": {
        "view": "bullish", "vol_bias": "short",
        "complexity": 5, "max_loss": "unlimited", "max_gain": "limited",
        "legs": [("custom", "structured", "accumulator", 1)],
        "description": "Contractually buy fixed amount of asset below market daily. Doubles if price drops below knock-in. OTC deal.",
        "best_conditions": "Very bullish. Want to accumulate at discount. High IV environment.",
        "risks": "Forced to buy large amounts if price crashes. Can be margin-intensive.",
        "tags": ["structured", "OTC", "accumulation", "advanced"],
        "breakeven_note": "Average of daily forward price vs spot",
    },
    "Knock-In Put": {
        "view": "bearish / crash hedge", "vol_bias": "long",
        "complexity": 4, "max_loss": "premium", "max_gain": "large",
        "legs": [("put", "buy", "ATM", 1)],
        "description": "Put that only activates if asset first falls to knock-in barrier. Cheaper than vanilla put.",
        "best_conditions": "Cheap crash protection. Expect either stability or large drop — not middle.",
        "risks": "Worthless if price falls moderately but never hits barrier.",
        "tags": ["exotic", "OTC", "hedge", "barrier"],
        "breakeven_note": "Strike - premium (only if activated)",
    },
    "Risk Reversal": {
        "view": "bullish (OTM call) or bearish (OTM put)", "vol_bias": "neutral",
        "complexity": 2, "max_loss": "moderate", "max_gain": "large",
        "legs": [("put", "sell", "-20%", 1), ("call", "buy", "+20%", 1)],
        "description": "Sell OTM put to finance OTM call. Zero-cost structure. Net long upside, net short downside.",
        "best_conditions": "Bullish but want zero-cost. Put skew elevated (sell expensive put).",
        "risks": "Exposed to full downside below short put if price crashes.",
        "tags": ["zero-cost", "directional", "OTC"],
        "breakeven_note": "Call strike (upside) / Put strike (downside)",
    },
}


@st.cache_data(ttl=120, show_spinner=False)
def score_strategies(view, confidence, hv, skew_pts, T_days, spot, sigma, is_otc_ok=True):
    """
    Score all strategies 0–100 based on:
    - View alignment (bullish/bearish/neutral)
    - Confidence level
    - Implied vol regime (HV vs normal)
    - Market skew in vol points (Deribit OTM put IV - OTM call IV)
    - Time to expiry
    - OTC suitability
    Returns sorted list of (strategy_name, score, reasoning).
    """
    results = []
    # confidence is already 0-1 (pre-scaled by caller with conviction × scalar)
    conf = max(0.0, min(1.0, float(confidence)))

    # Vol regime
    vol_high  = hv > 0.70   # high IV → prefer short-vol structures
    vol_low   = hv < 0.40   # low IV  → prefer long-vol / debit
    vol_med   = not vol_high and not vol_low

    # Skew signal
    # Market skew (OTM put IV - OTM call IV, vol points)
    put_skew_high  = skew_pts > 3
    put_skew_low   = skew_pts < -3

    # Tenor
    short_dated = T_days <= 30
    long_dated  = T_days >= 90

    for name, strat in STRATEGY_DEPOSITORY.items():
        score  = 0
        reasons = []

        # 1. VIEW ALIGNMENT (0–40 pts)
        sview = strat["view"].lower()
        if view == "bullish":
            if "bullish" in sview:
                score += 35 * conf
                reasons.append(f"View aligned ({strat['view']})")
            elif "neutral" in sview:
                score += 15 * conf
                reasons.append("Neutral strategy — partial fit for bullish view")
            elif "bearish" in sview:
                score -= 30 * conf
                reasons.append("View misaligned (bearish strategy)")
            if "high vol" in sview:
                score += 10 * conf
        elif view == "bearish":
            if "bearish" in sview:
                score += 35 * conf
                reasons.append(f"View aligned ({strat['view']})")
            elif "neutral" in sview:
                score += 15 * conf
                reasons.append("Neutral strategy — partial fit for bearish view")
            elif "bullish" in sview:
                score -= 30 * conf
                reasons.append("View misaligned (bullish strategy)")
        elif view == "neutral":
            if "neutral" in sview:
                score += 35 * conf
                reasons.append(f"View aligned ({strat['view']})")
            elif "bullish" in sview or "bearish" in sview:
                score -= 10 * conf
                reasons.append("Directional strategy — suboptimal for neutral view")
            if "high vol" in sview:
                score += 10 * conf

        # 2. VOL REGIME (0–25 pts)
        vbias = strat["vol_bias"].lower()
        if vol_high:
            if "short" in vbias:
                score += 25
                reasons.append("✅ High IV — ideal for short-vol strategies")
            elif "long" in vbias:
                score -= 15
                reasons.append("⚠️ High IV makes long-vol expensive")
            else:
                score += 10
        elif vol_low:
            if "long" in vbias:
                score += 25
                reasons.append("✅ Low IV — ideal for long-vol / debit strategies")
            elif "short" in vbias:
                score -= 10
                reasons.append("⚠️ Low IV reduces income from short-vol")
            else:
                score += 10
        else:
            score += 12  # neutral vol — most strategies ok
            reasons.append("Moderate IV — most strategies viable")

        # 3. PUT/CALL RATIO / SKEW (0–15 pts)
        if put_skew_high:
            if "zero-cost" in strat["tags"] or "risk reversal" in name.lower():
                score += 15
                reasons.append("✅ High put skew — sell expensive puts to finance calls")
            elif "income" in strat["tags"] and "put" in str(strat["legs"]):
                score += 10
                reasons.append("High put skew — good time to sell puts")
        if put_skew_low:
            if "long" in vbias and "call" in str(strat["legs"]):
                score += 10
                reasons.append("Low put skew — calls relatively cheap")

        # 4. TENOR FIT (0–10 pts)
        if short_dated:
            if "short-vol" in strat["tags"] or "income" in strat["tags"]:
                score += 10
                reasons.append("✅ Short tenor favours theta-positive strategies")
            elif "long-dated" in strat["tags"]:
                score -= 8
                reasons.append("⚠️ LEAP / long-dated structure not suited to short expiry")
        elif long_dated:
            if "long-dated" in strat["tags"] or "long-vol" in strat["tags"]:
                score += 10
                reasons.append("✅ Long tenor — long-vol and LEAP strategies benefit")
            elif "short-vol" in strat["tags"]:
                score += 5

        # 5. COMPLEXITY PENALTY FOR LOW CONFIDENCE (–5 to 0)
        if conf < 0.5 and strat["complexity"] >= 4:
            score -= 8
            reasons.append("Complexity penalty: low confidence → avoid exotic structures")

        # 6. OTC SUITABILITY
        if not is_otc_ok and "OTC" in strat["tags"]:
            score -= 20
            reasons.append("⚠️ OTC structure requires bilateral agreement")
        elif is_otc_ok and "OTC" in strat["tags"]:
            score += 8
            reasons.append("OTC deal viable — structured product applicable")

        # 7. CRYPTO-SPECIFIC BOOST
        if "crypto-native" in strat["tags"]:
            score += 5
            reasons.append("Crypto-native structure — well-suited to token markets")

        # Clamp 0–100
        score = max(0, min(100, int(score)))
        results.append((name, score, reasons, strat))

    return sorted(results, key=lambda x: -x[1])


@st.cache_data(ttl=CACHE_TTL_COMPUTATION, show_spinner=False)
def build_strategy_payoff(strat_name, strat_def, S, sigma, T, r, n_points=300):
    """
    Build payoff curve for a strategy at expiry.
    Returns (price_range, payoff, net_premium, legs_priced).
    """
    price_range = np.linspace(S * 0.30, S * 2.50, n_points)

    # Map strike labels to actual prices
    strike_map = {
        "ATM":   S,
        "+10%":  S * 1.10, "+20%": S * 1.20, "+30%": S * 1.30,
        "+40%":  S * 1.40, "+50%": S * 1.50,
        "-10%":  S * 0.90, "-20%": S * 0.80, "-30%": S * 0.70,
        "-40%":  S * 0.60, "-50%": S * 0.50,
        "barrier": S * 0.85, "range-accrual": S, "accumulator": S,
        "ATM farther expiry": S,
    }

    legs         = strat_def["legs"]
    payoff       = np.zeros(n_points)
    net_premium  = 0.0
    legs_priced  = []

    for opt_type, direction, strike_label, qty in legs:
        if opt_type == "custom":
            continue  # structured products — skip payoff calc
        K = strike_map.get(strike_label, S)
        prem = black_scholes(S, K, T, r, sigma, opt_type)
        sign = 1 if direction == "buy" else -1
        net_premium += sign * prem * qty

        if opt_type == "call":
            intrinsic = np.maximum(price_range - K, 0)
        else:
            intrinsic = np.maximum(K - price_range, 0)

        payoff += sign * qty * (intrinsic - prem)
        legs_priced.append({
            "type": opt_type, "direction": direction,
            "strike_label": strike_label, "K": K,
            "premium": prem, "qty": qty
        })

    return price_range, payoff, net_premium, legs_priced
