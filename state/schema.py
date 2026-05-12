"""
state/schema.py
---------------
Shared state object passed between all agents in the LangGraph workflow.

In LangGraph, every node (agent) receives this state, does its work,
and returns a PARTIAL update. LangGraph merges updates automatically.

Think of it like a shared whiteboard all agents read & write to.
"""

from typing import TypedDict, Optional, List


class FinancialAnalysisState(TypedDict):
    """
    The single source of truth passed across all three agents.

    Fields are populated progressively:
      - ticker & company_name : set by user (entry point)
      - news_summary          : filled by MarketResearcherAgent
      - sentiment             : filled by MarketResearcherAgent
      - price_data            : filled by DataAnalystAgent  (dict of metrics)
      - kpi_summary           : filled by DataAnalystAgent  (human-readable string)
      - chart_path            : filled by DataAnalystAgent  (path to saved PNG)
      - final_report_path     : filled by ReportWriterAgent (path to saved PDF)
      - messages              : running log of agent activity (useful for debugging)
      - error                 : any error message — lets us handle failures gracefully
    """

    # --- Input ---
    ticker: str                          # e.g. "RELIANCE.NS"
    company_name: str                    # e.g. "Reliance Industries"

    # --- Agent 1 output: Market Researcher ---
    news_summary: Optional[str]          # Summarised recent news
    sentiment: Optional[str]             # "Bullish" / "Bearish" / "Neutral"

    # --- Agent 2 output: Data Analyst ---
    price_data: Optional[dict]           # Raw KPI dict from yfinance
    kpi_summary: Optional[str]           # Human-readable KPI paragraph
    chart_path: Optional[str]            # Absolute path to the price chart PNG

    # --- Agent 3 output: Report Writer ---
    final_report_path: Optional[str]     # Absolute path to the output PDF

    # --- Internal tracking ---
    messages: List[str]                  # Step-by-step log
    error: Optional[str]                 # Non-None if something went wrong