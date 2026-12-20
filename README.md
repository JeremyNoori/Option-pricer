# OTC Structured Options Pricer

Streamlit app for pricing OTC crypto options and structured products (XDC, BTC, ETH, HYPE).

**Live:** https://option-pricer-u5ud9demjt6ntvd4g4rg7q.streamlit.app/

![Price matrix](docs/screenshot.png)

## What it does
- **Vanilla pricing** — Black-Scholes, Merton jump-diffusion, Monte Carlo (with jumps), CRR binomial (American), Bachelier
- **Structures** — snowball/autocallable with knock-in and fair-coupon solver, ladders, strategy lab with 30+ structures
- **Quote check** — back-solves a counterparty's implied vol and compares it to fair value
- **Vol surface** — live Deribit BTC/ETH/SOL surfaces and market skew; XDC proxy
- **Market dynamics** — GARCH(1,1), regime detection, fat-tailed 30-day distributions

## How volatility works
- **ATM vol**: the token's realised volatility (30-day by default; 90-day, EWMA or manual) plus a liquidity premium in vol points.
- **Smile**: each strike gets its own vol: ATM vol × the shape of Deribit's listed smile at the same tenor (BTC's for tokens without listed options), with moneyness scaled by the vol ratio. See `pricer/smile.py`.

## Code layout
```
appfinal.py            Streamlit entrypoint (theme → sidebar → strike grid → selected section)
pricer/models.py       Black-Scholes, Merton, Monte Carlo, Greeks, snowball (pure, unit-tested)
pricer/smile.py        smile maths (pure, unit-tested)
pricer/vol.py          Deribit book parsing, smile curves, market skew
pricer/data.py         CoinGecko / CoinMarketCap / Deribit / Fear & Greed
pricer/cache.py        Supabase shared cache + manual refresh
pricer/analytics.py    return fits, regimes, GARCH, projections
pricer/strategies.py   recommendations and Strategy Lab library
pricer/sidebar.py      inputs → pricing context
pricer/pricing.py      strike grid at per-strike vols
pricer/theme.py, ui.py design system: palette, CSS, chart template, components
pricer/sections/       one module per view, each with render(ctx)
tests/                 model, smile and compile tests (run in CI)
```

## Data
CoinGecko (keyless) → CoinMarketCap fallback, Deribit public API, Fear & Greed index.
Market data refreshes **only when you click Refresh**; a Supabase table (`supabase/schema.sql`) shares the cache across sessions.

## Run locally
```bash
pip install -r requirements.txt
streamlit run appfinal.py
python -m pytest -q tests        # 46 tests: models, smile, every module compiles
```
Secrets (`.streamlit/secrets.toml` or env vars): `SUPABASE_URL`, `SUPABASE_KEY`, `CMC_API_KEY` (optional), `COINGECKO_API_KEY` (optional).

## Model review
See [`docs/MODEL_REVIEW.md`](docs/MODEL_REVIEW.md) for the audit of the pricing logic, what was fixed, and the open issues.
