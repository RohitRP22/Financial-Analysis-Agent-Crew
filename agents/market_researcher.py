"""
agents/market_researcher.py
----------------------------
AGENT 1: Market Researcher

Responsibility:
  - Fetch recent news about the stock from DuckDuckGo
  - Use Groq LLM (Llama 3.3 70B) to summarise the news
  - Determine market sentiment: Bullish / Bearish / Neutral

LangGraph contract:
  - INPUT  : state["ticker"], state["company_name"]
  - OUTPUT : state["news_summary"], state["sentiment"], appends to state["messages"]
"""

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from tools.search_tools import fetch_stock_news, format_news_for_llm
from state.schema import FinancialAnalysisState
import os


def market_researcher_agent(state: FinancialAnalysisState) -> dict:
    """
    LangGraph node function. 
    Must return a dict — LangGraph merges it into the shared state.
    """
    ticker = state["ticker"]
    company_name = state["company_name"]

    print(f"\n🔍 [Market Researcher] Fetching news for {company_name} ({ticker})...")
    
    # --- Step 1: Fetch raw news ---
    try:
        news_items = fetch_stock_news(company_name, ticker, max_results=8)
        raw_news = format_news_for_llm(news_items)
    except Exception as e:
        return {
            "news_summary": "Could not fetch news.",
            "sentiment": "Neutral",
            "messages": state["messages"] + [f"[Market Researcher] News fetch failed: {e}"],
            "error": str(e),
        }

    # --- Step 2: Ask Groq LLM to summarise and assess sentiment ---
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",    # Fast, smart, generous free tier
        temperature=0.3,                     # Lower = more factual, less creative
        api_key=os.environ["GROQ_API_KEY"],
    )

    system_prompt = """You are a senior equity research analyst specialising in Indian stock markets (NSE/BSE).
Your job is to read recent news headlines and snippets about a company and:
1. Write a concise 3–4 sentence summary of the key developments.
2. Give a one-word market sentiment: Bullish, Bearish, or Neutral.

Format your response EXACTLY like this:
SUMMARY: <your 3-4 sentence summary here>
SENTIMENT: <Bullish | Bearish | Neutral>"""

    user_prompt = f"""Company: {company_name} (Ticker: {ticker})

Recent News:
{raw_news}

Analyse the above and respond in the exact format specified."""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    # --- Step 3: Parse the LLM response ---
    content = response.content.strip()
    news_summary = "Summary not available."
    sentiment = "Neutral"

    for line in content.split("\n"):
        if line.startswith("SUMMARY:"):
            news_summary = line.replace("SUMMARY:", "").strip()
        elif line.startswith("SENTIMENT:"):
            sentiment = line.replace("SENTIMENT:", "").strip()

    print(f"✅ [Market Researcher] Sentiment: {sentiment}")

    return {
        "news_summary": news_summary,
        "sentiment": sentiment,
        "messages": state["messages"] + [
            f"[Market Researcher] Done. Sentiment: {sentiment}"
        ],
    }