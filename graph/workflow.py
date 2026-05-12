"""
graph/workflow.py
-----------------
This is where LangGraph wires everything together.

LangGraph concepts used here:
  - StateGraph   : The graph that holds our shared state
  - add_node     : Register each agent as a named node
  - add_edge     : Define the flow (sequential here)
  - set_entry_point : Where execution starts
  - set_finish_point: Where execution ends
  - compile()    : Returns a runnable app

Flow:
  START
    │
    ▼
  market_researcher   ← Agent 1: news + sentiment
    │
    ▼
  data_analyst        ← Agent 2: KPIs + chart
    │
    ▼
  report_writer       ← Agent 3: PDF generation
    │
    ▼
  END

Why sequential (not parallel)?
  - Agent 2 uses Agent 1's sentiment in its LLM prompt
  - Agent 3 uses both Agent 1 and Agent 2 outputs
  - A clean pipeline is easier to debug and explain in interviews

For advanced use: You could fan out Agent 1 & 2 in parallel using
  conditional_edges or Send() API in LangGraph if latency matters.
"""

from langgraph.graph import StateGraph, START, END
from state.schema import FinancialAnalysisState
from agents.market_researcher import market_researcher_agent
from agents.data_analyst import data_analyst_agent
from agents.report_writer import report_writer_agent


def build_workflow():
    """
    Builds and compiles the LangGraph StateGraph.
    Returns a compiled runnable app.
    """

    # 1. Initialise the graph with our shared state schema
    graph = StateGraph(FinancialAnalysisState)

    # 2. Register the three agent nodes
    graph.add_node("market_researcher", market_researcher_agent)
    graph.add_node("data_analyst",      data_analyst_agent)
    graph.add_node("report_writer",     report_writer_agent)

    # 3. Wire the edges: START → Agent1 → Agent2 → Agent3 → END
    graph.add_edge(START,               "market_researcher")
    graph.add_edge("market_researcher", "data_analyst")
    graph.add_edge("data_analyst",      "report_writer")
    graph.add_edge("report_writer",     END)

    # 4. Compile into a runnable
    app = graph.compile()
    return app