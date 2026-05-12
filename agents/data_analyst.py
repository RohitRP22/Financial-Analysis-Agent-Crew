"""
agents/data_analyst.py
-----------------------
AGENT 2: Data Analyst

Responsibility:
  - Pull live price data and KPIs from Yahoo Finance (via yfinance)
  - Generate a 6-month price chart with moving averages
  - Use Groq LLM to write a human-readable KPI analysis paragraph

LangGraph contract:
  - INPUT  : state["ticker"], state["company_name"], state["sentiment"]
  - OUTPUT : state["price_data"], state["kpi_summary"], state["chart_path"]
"""

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from tools.finance_tools import fetch_stock_kpis, generate_price_chart
from state.schema import FinancialAnalysisState

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os


# ── Borrowed & improved from main.py ────────────────────────────────────────

def get_weekly_stock_data(ticker: str) -> tuple[str, pd.DataFrame]:
    """
    Downloads 1-year weekly OHLCV data from Yahoo Finance.

    Adapted from main.py's YahooFinanceWebsite.get_stock_data().
    Returns:
        title       : Company short name (e.g. "Reliance Industries Ltd")
        weekly_data : DataFrame with columns Open, High, Low, Close, Volume
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)

    weekly_data = yf.download(
        ticker,
        start=start_date.strftime('%Y-%m-%d'),
        end=end_date.strftime('%Y-%m-%d'),
        interval='1wk',        # Weekly candles — cleaner signal, less noise
        progress=False,        # Suppress download progress bar
    )

    stock = yf.Ticker(ticker)
    title = stock.info.get('shortName', ticker)

    return title, weekly_data


def calculate_total_returns(weekly_data: pd.DataFrame) -> float:
    """
    Calculates 1-year total return %.

    Formula: ((last_close - first_close) / first_close) * 100
    Adapted from the prompt logic in main.py.
    """
    if weekly_data.empty or len(weekly_data) < 2:
        return 0.0

    # Handle MultiIndex columns from yf.download (e.g. ('Close', 'RELIANCE.NS'))
    if isinstance(weekly_data.columns, pd.MultiIndex):
        close_col = [c for c in weekly_data.columns if c[0] == 'Close']
        if close_col:
            close_series = weekly_data[close_col[0]]
        else:
            return 0.0
    else:
        close_series = weekly_data['Close']

    first_close = float(close_series.dropna().iloc[0])
    last_close  = float(close_series.dropna().iloc[-1])

    return round(((last_close - first_close) / first_close) * 100, 2)


def build_stock_analysis_prompt(
    ticker: str,
    company_name: str,
    weekly_data: pd.DataFrame,
    sentiment: str,
    kpis: dict,
    total_returns: float,
) -> list[dict]:
    """
    Builds the LLM prompt by merging:
      - main.py's newbie-friendly trend analysis approach
      - Our KPI interpretation from the original data_analyst.py

    Returns a list of {role, content} dicts (LangChain message format).
    """

    # ── System Prompt (combines both approaches) ────────────────────────────
    system_prompt = """You are a financial analyst who specialises in Indian stock markets (NSE/BSE).
Your audience is a mix of beginners on Zerodha/Groww AND experienced investors.

You will receive:
  1. Weekly OHLCV price table (1 year of data)
  2. Key financial metrics (P/E, P/B, ROE, EPS, Beta, etc.)
  3. Current market sentiment

Your job is to write a clear, professional analysis in TWO parts:

PART 1 — TREND ANALYSIS (newbie-friendly, as in a beginner's guide):
  - Explain the price trend over the past year in simple language
  - Mention key highs, lows, and turning points
  - State the 1-year total return clearly (e.g. "+23.4% return over 1 year")

PART 2 — FUNDAMENTAL ANALYSIS (for experienced investors):
  - Interpret P/E, P/B, ROE, EPS in context of Indian market benchmarks
  - Comment on valuation (cheap/fair/expensive vs Nifty 50 average P/E ~22)
  - Mention risk level using Beta
  - Factor in the provided market sentiment

Respond in clean flowing prose. No bullet points. Total length: ~250 words."""

    # ── Format weekly table for LLM (last 8 weeks for token efficiency) ─────
    recent_data = weekly_data.tail(8).to_string()

    # ── KPI string ───────────────────────────────────────────────────────────
    kpi_lines = "\n".join([f"  {k}: {v}" for k, v in kpis.items()])

    # ── User Prompt ──────────────────────────────────────────────────────────
    user_prompt = f"""Company: {company_name} (Ticker: {ticker})
Market Sentiment: {sentiment}
1-Year Total Return: {total_returns:+.2f}%

--- Recent Weekly Price Data (last 8 weeks) ---
{recent_data}

--- Key Financial Metrics ---
{kpi_lines}

Write the two-part analysis as described. Make Part 1 easy enough for a first-time investor on Groww to understand."""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]


# ── LangGraph Agent Node ─────────────────────────────────────────────────────

def data_analyst_agent(state: FinancialAnalysisState) -> dict:
    """
    LangGraph node function.

    Steps:
      1. Fetch 1-year weekly data (from main.py approach)
      2. Calculate total returns % (from main.py approach)
      3. Fetch KPI metrics (our original approach)
      4. Generate 6-month daily price chart (our original approach)
      5. Call Groq LLM with the merged prompt (both approaches combined)
      6. Return partial state update
    """
    ticker       = state["ticker"]
    company_name = state["company_name"]
    sentiment    = state.get("sentiment", "Neutral")

    print(f"\n📊 [Data Analyst] Starting analysis for {company_name} ({ticker})...")

    # ── Step 1: 1-year weekly OHLCV (from main.py) ──────────────────────────
    try:
        title, weekly_data = get_weekly_stock_data(ticker)
        print(f"   ✅ Weekly data fetched: {len(weekly_data)} weeks | Title: {title}")
    except Exception as e:
        return {
            "price_data":  {},
            "kpi_summary": "Could not fetch weekly price data.",
            "chart_path":  None,
            "messages":    state["messages"] + [f"[Data Analyst] Weekly data fetch failed: {e}"],
            "error":       str(e),
        }

    # ── Step 2: Total returns % (from main.py) ───────────────────────────────
    total_returns = calculate_total_returns(weekly_data)
    print(f"   📈 1-Year Total Return: {total_returns:+.2f}%")

    # ── Step 3: Fetch KPI metrics (our original approach) ───────────────────
    try:
        from tools.finance_tools import fetch_stock_kpis
        kpis = fetch_stock_kpis(ticker)
        # Add total returns to the KPIs dict so it appears in the PDF table
        kpis["total_return_1yr_pct"] = f"{total_returns:+.2f}%"
        print(f"   ✅ KPIs fetched: P/E={kpis.get('pe_ratio')}, Price=₹{kpis.get('current_price')}")
    except Exception as e:
        kpis = {"error": str(e)}
        print(f"   ⚠️  KPI fetch failed: {e}")

    # ── Step 4: Generate price chart (our original approach) ─────────────────
    try:
        from tools.finance_tools import generate_price_chart
        chart_path = generate_price_chart(ticker, company_name, output_dir="reports")
        print(f"   📊 Chart saved: {chart_path}")
    except Exception as e:
        chart_path = None
        print(f"   ⚠️  Chart generation failed: {e}")

    # ── Step 5: Groq LLM analysis (merged prompt) ────────────────────────────
    try:
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.3,
            api_key=os.environ["GROQ_API_KEY"],
        )

        messages = build_stock_analysis_prompt(
            ticker, company_name, weekly_data, sentiment, kpis, total_returns
        )

        # Convert to LangChain message objects
        lc_messages = []
        for m in messages:
            if m["role"] == "system":
                lc_messages.append(SystemMessage(content=m["content"]))
            else:
                lc_messages.append(HumanMessage(content=m["content"]))

        response = llm.invoke(lc_messages)
        kpi_summary = response.content.strip()
        print(f"   ✅ LLM analysis complete.")

    except Exception as e:
        kpi_summary = f"LLM analysis failed: {e}"
        print(f"   ❌ LLM call failed: {e}")

    # ── Step 6: Return partial state update ──────────────────────────────────
    return {
        "price_data":  kpis,
        "kpi_summary": kpi_summary,
        "chart_path":  chart_path,
        "messages":    state["messages"] + [
            f"[Data Analyst] Done. Return: {total_returns:+.2f}% | "
            f"P/E: {kpis.get('pe_ratio', 'N/A')} | "
            f"Price: ₹{kpis.get('current_price', 'N/A')}"
        ],
    }