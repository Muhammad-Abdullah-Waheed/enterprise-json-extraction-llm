"""
Phase 8 -- LLMOps: Automated evaluation with DeepEval (LLM-as-a-judge)
======================================================================
Runs a small golden dataset through the RAG chain and the SQL action tool path,
then scores each answer with DeepEval's Faithfulness and Answer Relevancy metrics.

Requirements:
  - OPENAI_API_KEY: used by DeepEval's default judge (OpenAI-compatible chat model).
  - Optional: DEEPEVAL_JUDGE_MODEL (default: gpt-4o-mini) — the evaluator model.
  - Agent under test: set NGROK_URL in rag_chain.py for live Colab, or set
    EVAL_MOCK_AGENT=1 to simulate LLM outputs (Chroma + SQLite still run locally).

Usage:
  export OPENAI_API_KEY=sk-...
  python evaluation_test.py
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from typing import Any

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

from deepeval import evaluate
from deepeval.evaluate.configs import DisplayConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase


def _require_openai_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        print(
            "ERROR: OPENAI_API_KEY is not set. DeepEval's judge uses an OpenAI API key "
            "by default.\nExample: export OPENAI_API_KEY=sk-...\n",
            file=sys.stderr,
        )
        sys.exit(1)

# ---------------------------------------------------------------------------
# Golden dataset: mix of RAG (policy) and ACTION (order lookup)
# ---------------------------------------------------------------------------

GOLDEN_DATASET: list[dict[str, Any]] = [
    {
        "id": "rag_laptop_policy",
        "kind": "rag",
        "input": "What is our policy on replacing laptops or computing equipment?",
    },
    {
        "id": "rag_pto",
        "kind": "rag",
        "input": "How do I request paid time off and what information do I need?",
    },
    {
        "id": "rag_expense",
        "kind": "rag",
        "input": "What are the rules for submitting expense reports?",
    },
    {
        "id": "action_order_1002",
        "kind": "action",
        "input": "What is the status of my order 1002?",
    },
    {
        "id": "action_order_1001",
        "kind": "action",
        "input": "Please check order ID 1001 for shipping status.",
    },
]


def _order_row_context(order_id: int) -> str:
    """Ground-truth text for faithfulness on SQL path (what the tool may rely on)."""
    from tools import DB_PATH, init_orders_database

    init_orders_database()
    conn = sqlite3.connect(DB_PATH)
    try:
        row = conn.execute(
            "SELECT order_id, customer_name, status, amount FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return f"No order row in database for order_id={order_id}."
    oid, name, status, amount = row
    return (
        f"orders table row: order_id={oid}, customer_name={name!s}, "
        f"status={status!s}, amount={amount:.2f} USD"
    )


def _rag_actual_output(user_input: str, mock: bool) -> tuple[str, list[str]]:
    from rag_chain import (
        build_augmented_prompt,
        call_llm_api,
        connect_to_vectordb,
        retrieve_context,
    )

    collection = connect_to_vectordb()
    ctx = retrieve_context(collection, user_input)
    doc = ctx["document"]
    retrieval_context = [doc]

    if mock:
        snippet = doc[:400].replace("\n", " ")
        actual = (
            "[MOCK LLM] Extracted summary grounded in policy: "
            f"{snippet}{'...' if len(doc) > 400 else ''}"
        )
        return actual, retrieval_context

    aug = build_augmented_prompt(doc, user_input)
    resp = call_llm_api(aug)
    if resp.get("success") and resp.get("data") is not None:
        actual = json.dumps(resp["data"], indent=2, default=str)
    else:
        actual = json.dumps(resp, indent=2, default=str)
    return actual, retrieval_context


def _extract_order_id_fallback(question: str) -> int | None:
    for m in re.finditer(r"\b(\d{4})\b", question):
        n = int(m.group(1))
        if 1000 <= n <= 9999:
            return n
    return None


def _action_actual_output(user_input: str, mock: bool) -> tuple[str, list[str]]:
    from rag_chain import call_action_args_api
    from tools import check_order_status, init_orders_database

    init_orders_database()
    oid: int | None = None
    if not mock:
        parsed = call_action_args_api(user_input)
        if parsed.get("success") and isinstance(parsed.get("data"), dict):
            raw = parsed["data"].get("order_id")
            if raw is not None:
                try:
                    oid = int(raw)
                except (TypeError, ValueError):
                    oid = None
    if oid is None:
        oid = _extract_order_id_fallback(user_input)

    if oid is None:
        return (
            "Could not determine order_id from message or API.",
            ["No matching order row; extraction failed."],
        )

    line = check_order_status(oid)
    grounding = _order_row_context(oid)
    return line, [grounding]


def build_test_cases(mock_agent: bool) -> list[LLMTestCase]:
    cases: list[LLMTestCase] = []
    for row in GOLDEN_DATASET:
        kind = row["kind"]
        q = row["input"]
        eid = row["id"]

        if kind == "rag":
            actual, retrieval_context = _rag_actual_output(q, mock_agent)
        elif kind == "action":
            actual, retrieval_context = _action_actual_output(q, mock_agent)
        else:
            continue

        cases.append(
            LLMTestCase(
                name=eid,
                input=q,
                actual_output=actual,
                retrieval_context=retrieval_context,
                additional_metadata={"kind": kind},
            )
        )
    return cases


def print_report(result) -> None:
    print("\n" + "=" * 72)
    print("PHASE 8 — DEEPEVAL REPORT (Faithfulness + Answer Relevancy)")
    print("=" * 72)

    faith_scores: list[float] = []
    rel_scores: list[float] = []

    for tr in result.test_results:
        print(f"\nCase: {tr.name}")
        print(f"  input: {tr.input[:120]}{'...' if tr.input and len(tr.input) > 120 else ''}")
        out = tr.actual_output or ""
        print(f"  actual_output (preview): {out[:200]}{'...' if len(out) > 200 else ''}")
        for md in tr.metrics_data or []:
            score = md.score if md.score is not None else float("nan")
            label = (md.name or "").lower()
            if "faithfulness" in label:
                faith_scores.append(score)
            if "relevancy" in label or "relevance" in label:
                rel_scores.append(score)
            status = "PASS" if md.success else "FAIL"
            print(f"  [{status}] {md.name}: score={score:.4f} (threshold={md.threshold})")
            if md.reason:
                print(f"       reason: {md.reason[:300]}{'...' if md.reason and len(md.reason) > 300 else ''}")
            if md.error:
                print(f"       error: {md.error}")

    def _avg(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    print("\n" + "-" * 72)
    print(f"Mean Faithfulness:     {_avg(faith_scores):.4f}")
    print(f"Mean Answer Relevancy: {_avg(rel_scores):.4f}")
    print("=" * 72 + "\n")


def main() -> None:
    _require_openai_key()

    from rag_chain import NGROK_URL

    mock_agent = os.getenv("EVAL_MOCK_AGENT", "").lower() in ("1", "true", "yes")
    if NGROK_URL == "https://your-ngrok-url.ngrok-free.app" and not mock_agent:
        print(
            "WARNING: NGROK_URL in rag_chain.py is still the placeholder. "
            "RAG tests will likely fail unless Colab is configured.\n"
            "Set EVAL_MOCK_AGENT=1 to run with mocked LLM outputs (judge still runs).\n",
            file=sys.stderr,
        )

    judge_model = os.getenv("DEEPEVAL_JUDGE_MODEL", "gpt-4o-mini")
    faith = FaithfulnessMetric(threshold=0.5, model=judge_model, include_reason=True)
    relevancy = AnswerRelevancyMetric(threshold=0.5, model=judge_model, include_reason=True)

    test_cases = build_test_cases(mock_agent=mock_agent)
    print(f"Built {len(test_cases)} LLMTestCases (mock_agent={mock_agent}).")
    print(f"Judge model: {judge_model}\n")

    result = evaluate(
        test_cases=test_cases,
        metrics=[faith, relevancy],
        display_config=DisplayConfig(verbose_mode=False, show_indicator=False),
    )
    print_report(result)


if __name__ == "__main__":
    main()
