# Model & logic review — OTC options pricer

Review date: 20 Dec 2026. Scope: `appfinal.py`, `models.py`, `refresh_data.py`.
Confidence levels: **high** = verified by test or arithmetic; **moderate** = reasoned, not measured; **low** = judgement.

---

## 1. Fixed in this pass

| # | Problem | Why it mattered | Fix | Confidence |
|---|---|---|---|---|
| 1 | All 10 tabs executed on every interaction (`st.tabs` runs every tab) | 65 s first load; **15 s for every slider move** | Section switcher: only the visible section runs. Now 4 s first load, ~1.8 s per interaction | high (measured in Chrome) |
| 2 | "Skew" signals were computed from the app's **own flat-vol prices** (put/call price ratios) | With one σ for every strike, P/C ratios reflect moneyness, rates and tenor — not market skew. The Structures tab recommended a risk reversal because "put skew is elevated (PCR 2.90)", which was an artefact. Strategy Lab labelled long tenors "bullish skew" for the same reason | Both now use real market skew from Deribit: OTM put IV − OTM call IV (vol points), BTC, nearest expiry | high |
| 3 | Snowball had **no knock-in barrier**: any path ending below spot lost capital | Massively overstated loss probability vs. a real snowball; "ATM put exposure = max downside" label was wrong (max loss is 100 %); payoffs were undiscounted | `simulate_snowball`: daily-monitored knock-in (default 70 %), discounting, note PV and **fair coupon solver**. Explorer uses the same engine | high (unit-tested: fair coupon prices to par) |
| 4 | Binomial tree labelled "handles early exercise (American)" but never checked early exercise | It priced a European option under an American label | Early exercise checked at every node. American put 0.3001 vs European 0.2968 (S=1, K=1.1, T=0.5, σ=90 %) | high |
| 5 | Fan chart mixed Student-t(4) draws without rescaling | t(4) has variance 2 → simulated vol ~12 % too high; unseeded, so numbers changed on every click; 8,000 Plotly traces | Unit-variance t, seeded RNG, 400 sampled paths in 3 WebGL traces | high |
| 6 | GARCH 1-step forecast ignored the last shock | First forecast used ω + (α+β)σ² instead of ω + αε² + βσ² | Corrected recursion | high (small effect) |
| 7 | `historical_volatility(prices, window)` ignored `window` | Callers sliced manually, so low impact, but a trap | Window honoured | high |
| 8 | Jump Monte Carlo summed jumps in a Python loop (50k iterations per price) | Slow grid repricing | Vectorised (sum of n normals = N(nμ, nσ²)); now 4 ms | high |
| 9 | No tests | Any model change was unverifiable | 10 unit tests: BS reference value, put–call parity (BS and Merton), Merton→BS at λ=0, MC→BS and MC-jumps→Merton convergence, delta vs finite difference, snowball fair coupon | high |

---

## 2. Resolved since the first review (20 Dec 2026, second pass)
- **A — default vol:** ATM vol now defaults to 30-day realised + an explicit liquidity premium; a panel shows realised 30d/90d/EWMA vs the vol used and warns at >15 vol pts gap.
- **B — flat vol:** strikes are priced on a smile: ATM × Deribit smile shape at the matched tenor (`pricer/smile.py`, 11 tests).
- **C — XDC proxy:** the 1.5× multiplier and extra wing factor are gone; the Vol Surface curve is the same smile used for pricing.
- **E — quote fair value:** each quote is compared with our vol at its own strike/tenor; fair value is BS at that vol, other models shown as a range; sidebar jump parameters are used.

## 3. Open issues — ranked by pricing impact

### A. Default volatility is far above realised (high impact, high confidence)
Default vol source is **Manual 80 % + 10 % spread = 90 %**. Market Dynamics shows XDC 180-day HV ≈ 50 %, GARCH ≈ 53 %.
ATM 90-day call: **19.2 % of spot at 95 % vol vs 10.5 % at 50 %** — the default nearly doubles premiums.
**Proposal:** default to "Auto from history" (30-day HV) + spread; show realised vs. used vol side by side with a warning when the gap exceeds ~15 vol points.

### B. Flat volatility across 70 %–150 % strikes (high impact, high confidence)
Every strike in the matrix uses the same σ. Crypto smiles are steep; deep OTM wings are mispriced (direction depends on the market's skew at the time).
**Proposal:** strike-dependent vol: σ(K) = σ_ATM(XDC) × [σ_BTC(K′) / σ_BTC,ATM] using the Deribit smile at the matched tenor (sticky-moneyness scaled by the vol ratio). Feed it into the matrix, payoffs, quote check and structures.

### C. XDC implied-vol proxy is arbitrary and unused for pricing (moderate impact, high confidence)
`estimate_xdc_iv` = mean(BTC, ETH IV) × **1.5** × (1 + 0.8·|m−1|). Issues: fixed 1.5× multiplier; the wing factor is symmetric and is applied *on top of* BTC/ETH smiles that already contain wings (double-counting); the result is displayed but never used to price.
**Proposal:** calibrate the multiplier as RV_XDC / RV_BTC (rolling), keep liquidity premium as an explicit input in vol points, drop the extra wing factor, then use it as a vol source option in the sidebar.

### D. No carry / staking yield (moderate impact, moderate confidence)
Forwards use only r. For a stakeable token the hedger earns (or forgoes) staking/borrow yield, which counterparties embed in quotes — material for long tenors.
**Proposal:** add q (staking/borrow yield) and price with S·e^(−qT).

### E. "Fair value" = average of four models (moderate impact, high confidence)
In Quote Check the fair value averages BS, Merton, MC and MC-jumps. BS and MC are the same model (MC is just noisier), so BS gets double weight; averaging alternative assumptions isn't a fair value.
**Proposal:** headline the **vol-point overcharge** (counterparty IV − our IV) and the dollar overcharge per vega; show model prices as a range, not a mean. Also: quotes use hard-coded jump parameters (0.5, −0.1, 0.2) instead of the sidebar's.

### F. Greeks are always Black-Scholes (low–moderate impact, high confidence)
When Merton or MC is selected, Greeks still come from BS.
**Proposal:** finite-difference Greeks on the selected model (bump-and-reprice with common random numbers for MC).

### G. Real-world vs risk-neutral mixing (moderate impact, high confidence)
Market Dynamics probabilities use historical drift and regimes (real-world); pricing and the snowball use risk-neutral drift. "P(positive)" on the snowball is a risk-neutral probability, not an investor's real probability.
**Proposal:** label every probability with its measure; offer a real-world toggle for scenario analysis only.

### H. GARCH on 90–180 daily points (low impact, moderate confidence)
GARCH(1,1) is poorly identified on <250 observations; parameters swing between refreshes.
**Proposal:** fit on 365+ days, show parameter standard errors, or fall back to EWMA when persistence hits the bound.

### I. Recommendation thresholds use HV levels (moderate impact, low confidence)
"Sell vol when HV > 60 %" ignores what implied vol is charging. The signal that matters is the **vol risk premium** (implied − realised).
**Proposal:** score structures on implied − realised and on market skew (now available), not on absolute HV.

### J. Counterparty risk not modelled (situational)
OTC crypto options carry counterparty and collateral risk.
**Proposal:** collateral %/haircut and a simple CVA line in Quote Check.

### K. Copy fix
DCD rationale says "common in Islamic finance structures". Conventional DCDs pay interest; Sharia-compliant versions use wa'd-based structures. Reword (moderate confidence).

---

## 4. Suggested order
1. ~~A, B, C, E~~ — done.
2. D (staking/borrow yield) — material for long tenors.
3. F (model-consistent Greeks), G (label probability measures).
4. ATM term structure: ATM vol is currently flat across tenors; scale by the listed ATM term structure.
