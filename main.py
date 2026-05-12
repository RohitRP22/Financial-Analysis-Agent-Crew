"""
main.py
--------
Entry point for the Financial Analysis Agent Crew.

Usage:
  python main.py                        # Uses default: RELIANCE.NS
  python main.py TCS.NS "TCS"
  python main.py INFY.NS "Infosys"
  python main.py HDFCBANK.NS "HDFC Bank"
  python main.py WIPRO.NS "Wipro"

NSE Ticker format: SYMBOL.NS
BSE Ticker format: SYMBOL.BO  (less reliable on Yahoo Finance)
"""

import sys
import os
from dotenv import load_dotenv

# Load GROQ_API_KEY from .env file
load_dotenv()

# Validate API key before starting
if not os.environ.get("GROQ_API_KEY"):
    print("❌ ERROR: GROQ_API_KEY not found!")
    print("   1. Copy .env.example to .env")
    print("   2. Add your Groq API key (free at: https://console.groq.com)")
    sys.exit(1)

from graph.workflow import build_workflow
from state.schema import FinancialAnalysisState


# ── Popular NSE tickers for quick testing ────────────────────────────────────
POPULAR_STOCKS = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS":      "Tata Consultancy Services",
    "INFY.NS":     "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "WIPRO.NS":    "Wipro",
    "TATAMOTORS.NS": "Tata Motors",
    "ICICIBANK.NS": "ICICI Bank",
    "BAJFINANCE.NS": "Bajaj Finance",
}


def run_analysis(ticker: str, company_name: str):
    """
    Runs the full 3-agent LangGraph pipeline for a given NSE stock.
    """
    print("\n" + "═" * 60)
    print(f"  🚀 Financial Analysis Agent Crew")
    print(f"  Stock  : {company_name} ({ticker})")
    print(f"  LLM    : Groq — Llama 3.3 70B")
    print(f"  Market : NSE (National Stock Exchange of India)")
    print("═" * 60)

    # Build the compiled LangGraph app
    app = build_workflow()

    # Define the initial state
    initial_state: FinancialAnalysisState = {
        "ticker":             ticker,
        "company_name":       company_name,
        "news_summary":       None,
        "sentiment":          None,
        "price_data":         None,
        "kpi_summary":        None,
        "chart_path":         None,
        "final_report_path":  None,
        "messages":           [],
        "error":              None,
    }

    # ── Run the graph ──────────────────────────────────────────────────────
    # invoke() runs the graph synchronously and returns the final state
    final_state = app.invoke(initial_state)

    # ── Print results ──────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  ✅ ANALYSIS COMPLETE")
    print("═" * 60)

    print("\n📋 Agent Activity Log:")
    for msg in final_state.get("messages", []):
        print(f"   {msg}")

    print(f"\n📄 Sentiment  : {final_state.get('sentiment')}")
    print(f"💰 Price      : ₹{final_state.get('price_data', {}).get('current_price', 'N/A')}")
    print(f"📊 P/E Ratio  : {final_state.get('price_data', {}).get('pe_ratio', 'N/A')}")
    print(f"🏭 Sector     : {final_state.get('price_data', {}).get('sector', 'N/A')}")

    if final_state.get("final_report_path"):
        print(f"\n📁 PDF Report : {final_state['final_report_path']}")
    else:
        print("\n⚠️  PDF was not generated.")

    if final_state.get("error"):
        print(f"\n❌ Error      : {final_state['error']}")

    print("\n" + "═" * 60)
    return final_state


if __name__ == "__main__":
    # Parse command-line arguments
    if len(sys.argv) >= 3:
        ticker_arg = sys.argv[1]
        company_arg = sys.argv[2]
    elif len(sys.argv) == 2:
        ticker_arg = sys.argv[1]
        company_arg = POPULAR_STOCKS.get(ticker_arg, ticker_arg.replace(".NS", ""))
    else:
        # Default to Reliance Industries
        ticker_arg = "RELIANCE.NS"
        company_arg = "Reliance Industries"

    run_analysis(ticker_arg, company_arg)