"""
pipeline.py
-----------
Builds and compiles the LangGraph state machine for the AI Internship Outreach Agent.

Graph topology:
  START
    │
    ▼
  scrape_node
    │
    ▼
  match_node
    │
    ▼──── match_score < 70 ──► drop_node ──► END
    │
    ▼ match_score >= 70
  generate_node
    │
    ▼
  evaluate_node
    │
    ▼──── passed=True OR loop >= max_loops ──► human_loop_node
    │                                               │
    ▼ failed + loop < max_loops                     ▼
  generate_node (retry)            ┌── send/edit ──► persist_node ──► END
                                   └── reject ────► persist_node ──► END
"""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from agents.state import AgentState
from agents.nodes import (
    scrape_node,
    match_node,
    drop_node,
    generate_node,
    evaluate_node,
    human_loop_node,
    persist_node,
)


# ── Conditional edge functions ────────────────────────────────────────────────

def route_after_match(state: AgentState) -> str:
    """After matching: drop low-score companies, proceed to generation otherwise."""
    score = state.get("match_score", 0)
    if score < 70:
        return "drop"
    return "generate"


def route_after_eval(state: AgentState) -> str:
    """
    After evaluation:
    - If passed → human review
    - If failed but still have retries → regenerate
    - If failed and hit max loops → human review with warning flag
    """
    passed    = state.get("eval_passed", False)
    loop      = state.get("loop_count", 0)
    max_loops = state.get("max_loops", 3)

    if passed:
        return "human"
    elif loop >= max_loops:
        return "human"   # pass with warning_flag=True
    else:
        return "regenerate"


def route_after_human(state: AgentState) -> str:
    """After human decision: always persist (send, edit, or reject)."""
    return "persist"


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Construct the LangGraph state machine."""

    builder = StateGraph(AgentState)

    # ── Register nodes ────────────────────────────────────────────────────────
    builder.add_node("scrape",    scrape_node)
    builder.add_node("match",     match_node)
    builder.add_node("drop",      drop_node)
    builder.add_node("generate",  generate_node)
    builder.add_node("evaluate",  evaluate_node)
    builder.add_node("human",     human_loop_node)
    builder.add_node("persist",   persist_node)

    # ── Edges ─────────────────────────────────────────────────────────────────
    builder.add_edge(START,      "scrape")
    builder.add_edge("scrape",   "match")

    # Conditional: match_score threshold gate
    builder.add_conditional_edges(
        "match",
        route_after_match,
        {"drop": "drop", "generate": "generate"}
    )

    builder.add_edge("drop", END)
    builder.add_edge("generate", "evaluate")

    # Conditional: self-correction loop
    builder.add_conditional_edges(
        "evaluate",
        route_after_eval,
        {
            "human":       "human",
            "regenerate":  "generate",
        }
    )

    # Conditional: human decision routing
    builder.add_conditional_edges(
        "human",
        route_after_human,
        {"persist": "persist"}
    )

    builder.add_edge("persist", END)

    return builder


def compile_graph(checkpointer=None):
    """Compile the graph with optional memory checkpointing."""
    builder = build_graph()

    if checkpointer is None:
        checkpointer = MemorySaver()   # in-memory for dev; swap for SqliteSaver in prod

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["human"],    # pause BEFORE human node for cleaner interrupt
    )
