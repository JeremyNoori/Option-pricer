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

## Data
CoinGecko (keyless) → CoinMarketCap fallback, Deribit public API, Fear & Greed index.
Market data refreshes **only when you click Refresh**; a Supabase table (`supabase/schema.sql`) shares the cache across sessions.

## Run locally
```bash
pip install -r requirements.txt
streamlit run appfinal.py
python -m pytest -q tests        # model unit tests
```
Secrets (`.streamlit/secrets.toml` or env vars): `SUPABASE_URL`, `SUPABASE_KEY`, `CMC_API_KEY` (optional), `COINGECKO_API_KEY` (optional).

## Model review
See [`docs/MODEL_REVIEW.md`](docs/MODEL_REVIEW.md) for the audit of the pricing logic, what was fixed, and the open issues.
