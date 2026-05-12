"""
tools/search_tools.py
----------------------
Fetches recent news headlines for a stock using DuckDuckGo.

Why DuckDuckGo?
  - No API key needed (free, no rate-limit issues for demos)
  - Works well for Indian stock news (NSE, BSE, Moneycontrol, ET Markets)
  - duckduckgo-search library makes it dead simple

For production, swap with:
  - NewsAPI (newsapi.org) — free tier: 100 req/day
  - Polygon.io news endpoint
  - Moneycontrol RSS feeds
"""

from duckduckgo_search import DDGS


def fetch_stock_news(company_name: str, ticker: str, max_results: int = 8) -> list[dict]:
    """
    Searches DuckDuckGo News for recent articles about the company.

    Returns a list of dicts, each with:
        title, url, published, body (snippet)
    """
    query = f"{company_name} NSE stock news 2024 2025"

    results = []
    with DDGS() as ddgs:
        for r in ddgs.news(query, max_results=max_results):
            results.append({
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "published": r.get("date", ""),
                "body": r.get("body", ""),
            })

    return results


def format_news_for_llm(news_items: list[dict]) -> str:
    """
    Converts the list of news dicts into a clean string
    that can be pasted into an LLM prompt.
    """
    if not news_items:
        return "No recent news found."

    lines = []
    for i, item in enumerate(news_items, 1):
        lines.append(
            f"{i}. [{item['published']}] {item['title']}\n"
            f"   {item['body'][:200]}..."
        )
    return "\n\n".join(lines)