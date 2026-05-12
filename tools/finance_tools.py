"""
tools/finance_tools.py
-----------------------
Fetches real price data and KPIs from Yahoo Finance for NSE/BSE stocks.

NSE ticker format  : "RELIANCE.NS"
BSE ticker format  : "500325.BO"

We use .NS (NSE) by default since Yahoo Finance supports it well.
"""

import yfinance as yf
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # Non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import os
from datetime import datetime


def fetch_stock_kpis(ticker: str) -> dict:
    """
    Pulls key financial metrics for a given NSE ticker.

    Returns a dict with:
        current_price, week_52_high, week_52_low, pe_ratio,
        market_cap_cr (in Indian Crores), dividend_yield,
        volume, avg_volume, beta, sector, industry
    """
    stock = yf.Ticker(ticker)
    info = stock.info

    # Market cap in Indian Crores (1 Crore = 10 million)
    market_cap = info.get("marketCap", 0)
    market_cap_cr = round(market_cap / 1e7, 2) if market_cap else "N/A"

    return {
        "ticker": ticker,
        "current_price": info.get("currentPrice") or info.get("regularMarketPrice", "N/A"),
        "week_52_high": info.get("fiftyTwoWeekHigh", "N/A"),
        "week_52_low": info.get("fiftyTwoWeekLow", "N/A"),
        "pe_ratio": info.get("trailingPE", "N/A"),
        "pb_ratio": info.get("priceToBook", "N/A"),
        "market_cap_cr": market_cap_cr,
        "dividend_yield_pct": round(info.get("dividendYield", 0) * 100, 2) if info.get("dividendYield") else "N/A",
        "beta": info.get("beta", "N/A"),
        "volume": info.get("volume", "N/A"),
        "avg_volume": info.get("averageVolume", "N/A"),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "eps": info.get("trailingEps", "N/A"),
        "roe": round(info.get("returnOnEquity", 0) * 100, 2) if info.get("returnOnEquity") else "N/A",
    }


def fetch_price_history(ticker: str, period: str = "6mo") -> pd.DataFrame:
    """
    Returns a DataFrame of OHLCV data for the given period.
    period options: '1mo', '3mo', '6mo', '1y', '2y'
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    df.index = df.index.tz_localize(None)   # Remove timezone for clean plotting
    return df


def generate_price_chart(ticker: str, company_name: str, output_dir: str = "reports") -> str:
    """
    Generates a price + volume chart for the last 6 months.
    Saves it as a PNG and returns the file path.

    The chart has two subplots:
      - Top   : Closing price line with 20-day & 50-day moving averages
      - Bottom: Volume bar chart
    """
    os.makedirs(output_dir, exist_ok=True)
    df = fetch_price_history(ticker, period="6mo")

    # --- Compute Moving Averages ---
    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["MA50"] = df["Close"].rolling(window=50).mean()

    # --- Plot ---
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True
    )
    fig.patch.set_facecolor("#0f1117")

    # Price subplot
    ax1.set_facecolor("#0f1117")
    ax1.plot(df.index, df["Close"], color="#00d4aa", linewidth=1.8, label="Close Price")
    ax1.plot(df.index, df["MA20"],  color="#f7931a", linewidth=1.2, linestyle="--", label="MA 20")
    ax1.plot(df.index, df["MA50"],  color="#e91e8c", linewidth=1.2, linestyle="--", label="MA 50")
    ax1.set_ylabel("Price (₹)", color="white", fontsize=11)
    ax1.tick_params(colors="white")
    ax1.legend(loc="upper left", facecolor="#1a1a2e", labelcolor="white", fontsize=9)
    ax1.set_title(f"{company_name} ({ticker}) — 6-Month Price Chart", color="white", fontsize=13, pad=12)
    ax1.grid(color="#2a2a3e", linewidth=0.5)
    for spine in ax1.spines.values():
        spine.set_edgecolor("#2a2a3e")

    # Volume subplot
    ax2.set_facecolor("#0f1117")
    ax2.bar(df.index, df["Volume"], color="#00d4aa", alpha=0.5, width=1)
    ax2.set_ylabel("Volume", color="white", fontsize=9)
    ax2.tick_params(colors="white")
    ax2.grid(color="#2a2a3e", linewidth=0.5)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#2a2a3e")

    plt.xticks(color="white", rotation=30, fontsize=8)
    plt.tight_layout()

    chart_path = os.path.join(output_dir, f"{ticker.replace('.', '_')}_chart.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    return os.path.abspath(chart_path)