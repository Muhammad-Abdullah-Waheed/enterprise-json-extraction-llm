"""
Phase 5.2 / 6 / 7 -- LangGraph Agent: Router + RAG + Action + HITL
==================================================================
- Router node: POST /route (LLM classifies RAG vs ACTION).
- RAG node:    ChromaDB + POST /extract.
- Action path: action_hitl -> (approve) action_node OR (deny) action_cancelled.
- Action node: POST /action_args -> parse order_id -> check_order_status() (SQLite).

Phase 7: Human-in-the-loop uses `interrupt()` + `MemorySaver` checkpointer. The graph
pauses before side effects; the client resumes with `Command(resume="Y"|"N")`.

Requires:
  1. Local ChromaDB (setup_vectordb.py) and orders.db (tools.init_orders_database).
  2. Colab: /route, /extract, /action_args (notebooks/inference_api_notebook.ipynb).
  3. NGROK_URL in rag_chain.py
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from rag_chain import (
    NGROK_URL,
    build_augmented_prompt,
    call_action_args_api,
    call_llm_api,
    call_route_api,
    connect_to_vectordb,
    retrieve_context,
)
from tools import check_order_status, init_orders_database

# ---------------------------------------------------------------------------
# 1. STATE
# ---------------------------------------------------------------------------


class RouterState(TypedDict, total=False):
    message: str
    route: Literal["RAG", "ACTION", "UNKNOWN"]
    last_node: str
    router_error: str
    retrieved_doc_id: str
    retrieved_context: str
    context_similarity: float
    retrieved_category: str
    augmented_prompt: str
    rag_llm_response: dict
    action_args_response: dict
    order_id: int | None
    order_status_result: str
    # Phase 7 HITL: set by action_hitl after human approves (Y) or denies (N)
    hitl_decision: Literal["Y", "N"] | None


# ---------------------------------------------------------------------------
# 2. ROUTER NODE
# ---------------------------------------------------------------------------


def router_node(state: RouterState) -> RouterState:
    msg = state.get("message") or ""
    result = call_route_api(msg)

    if not result.get("success"):
        err = result.get("message") or result.get("error") or "route API failed"
        return {
            "message": msg,
            "route": "UNKNOWN",
            "router_error": err,
            "last_node": "router",
        }

    data = result.get("data") or {}
    route = str(data.get("route", "")).strip().upper()
    if route not in ("RAG", "ACTION"):
        return {
            "message": msg,
            "route": "UNKNOWN",
            "router_error": f"Invalid route from LLM: {route!r}. raw={result.get('raw', '')[:200]}",
            "last_node": "router",
        }

    return {
        "message": msg,
        "route": route,  # type: ignore[assignment]
        "last_node": "router",
    }


# ---------------------------------------------------------------------------
# 3. RAG NODE
# ---------------------------------------------------------------------------


def make_rag_node(collection):
    def rag_node(state: RouterState) -> RouterState:
        msg = state["message"]
        ctx = retrieve_context(collection, msg)
        aug = build_augmented_prompt(ctx["document"], msg)
        llm_resp = call_llm_api(aug)
        return {
            "retrieved_doc_id": ctx["doc_id"],
            "retrieved_context": ctx["document"],
            "context_similarity": ctx["similarity"],
            "retrieved_category": ctx["category"],
            "augmented_prompt": aug,
            "rag_llm_response": llm_resp,
            "last_node": "rag_node",
        }

    return rag_node


# ---------------------------------------------------------------------------
# 4a. HITL GATE (breakpoint before tool execution)
# ---------------------------------------------------------------------------
# Uses LangGraph `interrupt()`: first run raises and persists checkpoint; resume with
# `Command(resume="Y"|"N")`. Analogous to a syscall gate — the kernel (your process)
# stops until the supervisor (human) supplies the resume value.
# ---------------------------------------------------------------------------


def action_hitl_node(state: RouterState) -> RouterState:
    msg = state.get("message") or ""
    pending: dict[str, Any] = {
        "kind": "order_status_lookup",
        "summary": "The agent will call Colab /action_args and query SQLite orders.db.",
        "user_message": msg,
    }
    decision_raw = interrupt(pending)
    d = str(decision_raw).strip().upper()
    if d not in ("Y", "N"):
        d = "N"
    decision: Literal["Y", "N"] = d  # type: ignore[assignment]
    return {
        "hitl_decision": decision,
        "last_node": "action_hitl",
    }


def route_after_hitl(state: RouterState) -> Literal["run_action", "cancel_action"]:
    if state.get("hitl_decision") == "Y":
        return "run_action"
    return "cancel_action"


def action_cancelled_node(state: RouterState) -> RouterState:
    return {
        "last_node": "action_cancelled",
        "order_id": None,
        "order_status_result": "Action cancelled — human approval was not granted (N).",
    }


# ---------------------------------------------------------------------------
# 4. ACTION NODE -- simulated tool calling
# ---------------------------------------------------------------------------
# Flow:
#   1. call_action_args_api(state["message"])  -> LLM returns JSON {"order_id": N|null}
#   2. Python reads data["order_id"] and calls check_order_status(order_id)
#   3. Result string saved to state["order_status_result"]
#
# This mirrors "function calling": the model proposes arguments; your code executes
# the real function (SQLite). The LLM never touches the database.
# ---------------------------------------------------------------------------


def action_node(state: RouterState) -> RouterState:
    msg = state["message"]
    parse_resp = call_action_args_api(msg)

    out: RouterState = {
        "action_args_response": parse_resp,
        "last_node": "action_node",
    }

    if not parse_resp.get("success") or not parse_resp.get("data"):
        out["order_id"] = None
        out["order_status_result"] = (
            parse_resp.get("message")
            or parse_resp.get("error")
            or "Could not parse order arguments from LLM."
        )
        return out

    oid = parse_resp["data"].get("order_id")
    if oid is None:
        out["order_id"] = None
        out["order_status_result"] = (
            "LLM could not extract an order_id from your message. "
            f"raw={parse_resp.get('raw', '')[:200]}"
        )
        return out

    try:
        oid_int = int(oid)
    except (TypeError, ValueError):
        out["order_id"] = None
        out["order_status_result"] = f"Invalid order_id from LLM: {oid!r}"
        return out

    out["order_id"] = oid_int
    out["order_status_result"] = check_order_status(oid_int)
    return out


def unknown_node(state: RouterState) -> RouterState:
    print("  [unknown_node] No route or router error -- see router_error in state")
    return {"last_node": "unknown_node"}


# ---------------------------------------------------------------------------


def route_from_state(state: RouterState) -> str:
    r = state.get("route", "UNKNOWN")
    if r == "RAG":
        return "rag"
    if r == "ACTION":
        return "action_hitl"
    return "unknown"


def build_graph(collection=None, checkpointer=None):
    init_orders_database()
    if collection is None:
        collection = connect_to_vectordb()
    if checkpointer is None:
        checkpointer = MemorySaver()

    graph = StateGraph(RouterState)
    graph.add_node("router", router_node)
    graph.add_node("rag_node", make_rag_node(collection))
    graph.add_node("action_hitl", action_hitl_node)
    graph.add_node("action_node", action_node)
    graph.add_node("action_cancelled", action_cancelled_node)
    graph.add_node("unknown_node", unknown_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_from_state,
        {
            "rag": "rag_node",
            "action_hitl": "action_hitl",
            "unknown": "unknown_node",
        },
    )
    graph.add_edge("rag_node", END)
    graph.add_conditional_edges(
        "action_hitl",
        route_after_hitl,
        {
            "run_action": "action_node",
            "cancel_action": "action_cancelled",
        },
    )
    graph.add_edge("action_node", END)
    graph.add_edge("action_cancelled", END)
    graph.add_edge("unknown_node", END)

    return graph.compile(checkpointer=checkpointer)


def _print_pending_interrupt(state_out: dict) -> None:
    intr = state_out.get("__interrupt__")
    if not intr:
        return
    first = intr[0] if isinstance(intr, (list, tuple)) else intr
    val = getattr(first, "value", first)
    print("\n--- Pending Action (awaiting approval) ---")
    print(json.dumps(val, indent=2, default=str))
    print("--- End pending ---\n")


def terminal_approve_or_cancel() -> str:
    """Read Y/N from stdin; the caller resumes the graph with ``Command(resume=...)``."""
    while True:
        line = input("Enter 'Y' to approve, 'N' to cancel: ").strip().upper()
        if line in ("Y", "N"):
            return line
        print("Please enter Y or N.")


def invoke_with_hitl(
    app,
    inputs: RouterState,
    config: dict,
    *,
    interactive: bool = True,
) -> RouterState:
    """
    Run the graph; if it stops on an action HITL interrupt, optionally prompt in the
    terminal and resume with :class:`langgraph.types.Command`.

    When ``interactive`` is False (e.g. tests), approval defaults to ``Y`` so the
    action node runs without stdin.
    """
    out: RouterState = app.invoke(inputs, config)  # type: ignore[assignment]
    while out.get("__interrupt__"):
        _print_pending_interrupt(out)
        choice = terminal_approve_or_cancel() if interactive else "Y"
        out = app.invoke(Command(resume=choice), config)  # type: ignore[assignment]
    return out


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def main():
    if NGROK_URL == "https://your-ngrok-url.ngrok-free.app":
        print("Set NGROK_URL in rag_chain.py to your live Colab ngrok URL.\n")

    print("Building graph (ChromaDB + orders.db + HITL checkpointer)...")
    app = build_graph()

    tests = [
        "What is our policy on replacing laptops?",
        "Where is my order 1002?",
        "Hello",
    ]

    for msg in tests:
        print("\n" + "=" * 60)
        print(f"INPUT: {msg!r}")
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        out = invoke_with_hitl(app, {"message": msg}, config, interactive=True)
        skip = {"rag_llm_response", "action_args_response", "__interrupt__"}
        print("RESULT:")
        print(json.dumps({k: v for k, v in out.items() if k not in skip}, indent=2, default=str))
        if out.get("action_args_response"):
            print("action_args_response.success:", out["action_args_response"].get("success"))
        if out.get("rag_llm_response"):
            r = out["rag_llm_response"]
            print("rag_llm_response.success:", r.get("success"))


if __name__ == "__main__":
    main()
