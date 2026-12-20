"""Section: data."""
import warnings

import streamlit as st

warnings.filterwarnings("ignore")


def render(ctx):
    st.markdown('<div class="section-header">LIVE DATA SOURCES FOR OTC PRICING</div>', unsafe_allow_html=True)
    
    sources = [
        ("SPOT PRICE", [
            ("CoinGecko API", "Demo key integrated. /simple/price endpoint. Primary source.", "https://api.coingecko.com/api/v3/"),
            ("CoinMarketCap", "Pro key integrated. Automatic fallback when CoinGecko fails.", "https://pro-api.coinmarketcap.com/v1/"),
            ("GeckoTerminal", "DEX pool prices in real-time. Good for XDC/USDT pairs.", "https://api.geckoterminal.com/api/v2/"),
            ("XDC Network RPC", "Direct on-chain. Query validator node for DEX AMM prices.", "https://rpc.xinfin.network"),
        ]),
        ("VOLATILITY", [
            ("Deribit IV Index", "BTC/ETH implied vol as benchmark. Use as proxy + premium.", "https://deribit.com/api/v2/"),
            ("DVOL Index", "Deribit's 30d forward-looking vol index. API free.", "https://deribit.com/api/v2/public/get_volatility_index_data"),
            ("CoinGecko History", "Pull 90d prices, compute HV yourself. Used in this tool.", "https://api.coingecko.com/api/v3/coins/{id}/market_chart"),
            ("Kaiko", "Professional grade OHLCV + vol data. Paid, institutional.", "https://www.kaiko.com/"),
        ]),
        ("RISK-FREE RATE", [
            ("FRED API", "SOFR, Fed Funds, T-Bill rates. Free, no key for basic.", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SOFR"),
            ("UAE EIBOR", "UAE Interbank rate from CBUAE. Use for AED-denominated deals.", "https://www.centralbank.ae/en/forex-eibor/eibor/"),
            ("AAVE / Compound", "DeFi lending rates if pricing crypto-collateralised. On-chain.", "https://aave.com/"),
        ]),
        ("STRUCTURED PRODUCT BENCHMARKS", [
            ("Bloomberg (OVDV)", "Gold standard for vol surfaces. Requires terminal.", "Bloomberg terminal"),
            ("Markit / ICE", "OTC derivatives pricing benchmarks. Institutional.", "https://ihsmarkit.com/"),
            ("CME FedWatch", "Rate expectations curve. Free.", "https://www.cmegroup.com/markets/interest-rates/"),
        ]),
    ]
    
    for category, items in sources:
        st.markdown(f'<div class="section-header">{category}</div>', unsafe_allow_html=True)
        for name, desc, url in items:
            st.markdown(f'''
            <div style="background:#121821;border:1px solid #1f2834;border-radius:8px;padding:12px 16px;margin:6px 0;">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                    <div>
                        <span style="font-family:IBM Plex Sans,sans-serif;font-weight:600;font-size:13px;color:#00d4ff;">{name}</span>
                        <div style="font-size:11px;color:#8d9fb5;margin-top:4px;">{desc}</div>
                    </div>
                    <div style="font-size:10px;color:#7b8ea6;text-align:right;font-family:IBM Plex Mono;max-width:300px;word-break:break-all;">{url}</div>
                </div>
            </div>
            ''', unsafe_allow_html=True)

    st.markdown('<div class="section-header" style="margin-top:24px;">OTC PRICING METHODOLOGY USED</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="background:#121821;border:1px solid #1f2834;border-radius:8px;padding:16px 20px;font-size:12px;color:#8fb3d0;line-height:1.8;">
    <strong style="color:#00d4ff;">1. Black-Scholes</strong> — base case for liquid conditions. Analytical closed-form.<br>
    <strong style="color:#00d4ff;">2. Merton Jump-Diffusion</strong> — adds Poisson jumps to GBM. Essential for crypto's fat tails.<br>
    <strong style="color:#00d4ff;">3. Monte Carlo</strong> — simulation-based. Flexible for path-dependent payoffs (barriers, Asians).<br>
    <strong style="color:#00d4ff;">4. Monte Carlo + Jumps</strong> — most accurate for illiquid tokens like XDC. Most compute-heavy.<br><br>
    <strong style="color:#f0a500;">OTC Spread:</strong> Added on top of HV to account for: illiquidity premium, model risk, 
    counterparty credit risk, and cost of hedging. Negotiate your mid-market and apply your vol bid/offer.<br><br>
    <strong style="color:#f0a500;">Settlement Reference:</strong> Always agree VWAP window (e.g., 1hr VWAP at expiry from CoinGecko or agreed CEX).
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="margin-top:20px;font-size:10px;color:#2a3d55;text-align:center;letter-spacing:2px;">TRADE FINTECH LTD · XDC NETWORK · OTC DESK · NOT FINANCIAL ADVICE</div>', unsafe_allow_html=True)
