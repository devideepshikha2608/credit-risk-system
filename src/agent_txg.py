"""
Phase 9 - the Phase 8 agent ported from LangGraph to 10xGraph (formerly Agentflow).

Same six read-only tools, same service layer, same local model on Ollama. What the port adds:
  * thread memory: a checkpointer keeps each conversation by thread_id, so callers no longer
    pass the history back in on every turn
  * a human approval step: refer_to_underwriter() pauses the graph with interrupt() and only
    writes to the review queue after an analyst approves
  * a serving path: `10xgraph dev` turns the module-level `app` into a REST/streaming API

Prereqs (Python 3.12+):  pip install 10xgraph 10xgraph-api openai
                         ollama pull qwen2.5:7b
Run from the project root:
    python -m src.agent_txg                          # interactive chat (approvals asked in the terminal)
    python -m src.agent_txg "Why was loan 189317 declined?"

Design rule (unchanged): the LLM never computes or recalls numbers. It picks a tool, the tool
calls the same service layer as the API, and the LLM only explains what the tool returned.
"""
import asyncio
import json
import os
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from tenxgraph.core.state import Message
from tenxgraph.prebuilt.agent import ReactAgent
from tenxgraph.storage.checkpointer import InMemoryCheckpointer
from tenxgraph.utils.constants import ResponseGranularity
from tenxgraph.utils.interrupt import interrupt, pending_interrupt

from src import service

MODEL = os.getenv("AGENT_MODEL", "qwen2.5:7b")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
os.environ.setdefault("OPENAI_API_KEY", "ollama")     # Ollama ignores the key, the SDK needs one
REVIEW_QUEUE = Path("artifacts/review_queue.jsonl")

SYSTEM = """You are a credit-risk model analyst assistant for a personal-loan scoring model.
Answer questions about individual decisions, the model's behaviour, and drift monitoring.

Rules:
1. ALWAYS call a tool to get facts. Never state a number that did not come from a tool result.
2. Quote numbers exactly as the tool returned them (you may convert 0.312 to 31.2%).
3. If a tool returns an error, tell the user plainly and suggest a valid input.
4. Applicant questions: loan IDs in the 2022 test set. Drift questions: months 2023-01 to 2024-12.
5. PD = probability of default. Reason codes are SHAP-based adverse-action reasons.
6. If the question is outside credit-model topics, say you can only help with this model.
7. Only call refer_to_underwriter when the user asks to refer or escalate an applicant.
   Report its status exactly; if it was not approved, say nothing was queued.
8. Tools return a status (green/amber/red) for drift and calibration. Use that status word
   exactly; never judge on your own whether a PSI or gap is acceptable.
9. For an applicant, start with the decision, PD, score and cut-off (say how close PD is to it).
   Describe an input as high, low or good only if a reason code says so. Thresholds apply to
   PD and score only; never invent a threshold for FICO or any other input.
Keep answers short and concrete."""


def _j(x):
    return json.dumps(x, default=str)


# ---- tools: plain functions; the docstring and type hints are the schema the model sees ----

def explain_applicant(loan_id: int) -> str:
    """Decision, PD, score, SHAP reason codes and application details for one applicant (2022 test set)."""
    a = service.get_applicant(loan_id)
    if "error" in a:
        return _j(a)
    cutoff = service._load()[2]["cutoff_pd"]
    a["cutoff_pd"] = round(cutoff, 4)
    a["pd_minus_cutoff"] = round(a["pd"] - cutoff, 4)
    a["outcome_note"] = (
        "actual_outcome is the synthetic-data label. No loan was issued to a declined applicant: "
        "'repaid' means the decline was a false positive in hindsight, 'default' means it was correct."
        if a["decision"] == "decline" else
        "actual_outcome is what happened to this approved loan.")
    return _j(a)


def what_if_applicant(loan_id: int, feature: str, new_value: float) -> str:
    """Re-score an existing applicant after changing ONE input, e.g. feature='dti', new_value=15.
    Valid features: annual_income, emp_length, fico, credit_history_months, open_accounts,
    total_accounts, delinq_2yrs, inquiries_6m, public_records, revol_util, dti, loan_amount, installment."""
    a = service.get_applicant(loan_id)
    if "error" in a:
        return _j(a)
    if feature not in a["application"]:
        return _j({"error": f"unknown feature '{feature}'"})
    return _j(service.what_if(a["application"], {feature: new_value}))


def drift_report(month: str) -> str:
    """Monitoring report for one production month 'YYYY-MM': score PSI, approval rate,
    AUC, predicted vs actual default rate, and any amber/red feature alerts."""
    return _j(service.drift_report(month))


def drift_trend(feature: str = "score") -> str:
    """Monthly PSI history (2023-01..2024-12) for one feature, or 'score' for the model score."""
    return _j(service.drift_trend(feature))


def model_performance() -> str:
    """Development metrics (AUC, Gini, KS, Brier on 2022 test), calibration study,
    approval cut-off policy, and calibration in the latest production months."""
    return _j(service.model_performance())


def global_importance(top_n: int = 10) -> str:
    """Which factors drive the model overall (mean |SHAP|), largest first."""
    return _j(service.global_importance(top_n))


def refer_to_underwriter(loan_id: int, note: str) -> str:
    """Send one 2022 test applicant to the manual underwriting review queue with a short note
    explaining why. A human analyst must approve before anything is queued."""
    a = service.get_applicant(loan_id)
    if "error" in a:
        return _j(a)

    # First run: pauses the graph here. On resume this returns the analyst's answer.
    # Everything above runs twice (once per run), so it must stay read-only.
    answer = interrupt(
        {"loan_id": loan_id, "decision": a["decision"], "pd": a["pd"], "note": note},
        message=f"Refer loan {loan_id} ({a['decision']}, PD {a['pd']}) to manual review?",
        reason="tool_approval",
        response_schema={"type": "object",
                         "properties": {"approved": {"type": "boolean"}, "analyst": {"type": "string"}},
                         "required": ["approved"]},
    )
    if not answer or not answer.get("approved"):
        return _j({"status": "not_referred", "loan_id": loan_id})

    # Side effect only after approval. Tools run at least once, so make the write idempotent.
    queued = []
    if REVIEW_QUEUE.exists():
        queued = [json.loads(line) for line in REVIEW_QUEUE.read_text().splitlines() if line]
    existing = next((q for q in queued if q["loan_id"] == loan_id and q["status"] == "open"), None)
    if existing:
        return _j({"status": "already_queued", "ticket": existing["ticket"], "loan_id": loan_id})
    ticket = {"ticket": f"UW-{uuid.uuid4().hex[:8]}", "loan_id": loan_id, "status": "open",
              "model_decision": a["decision"], "pd": a["pd"], "note": note,
              "approved_by": answer.get("analyst", "unknown"),
              "created_at": datetime.now(timezone.utc).isoformat()}
    REVIEW_QUEUE.parent.mkdir(exist_ok=True)
    with REVIEW_QUEUE.open("a") as f:
        f.write(json.dumps(ticket) + "\n")
    return _j({"status": "referred", "ticket": ticket["ticket"], "loan_id": loan_id})


TOOLS = [explain_applicant, what_if_applicant, drift_report, drift_trend,
         model_performance, global_importance, refer_to_underwriter]


def build_agent(model: str = MODEL, base_url: str = OLLAMA_URL, checkpointer=None):
    """Compile the ReAct graph: MAIN (LLM) -> TOOL when it asks for tools -> back to MAIN -> END."""
    agent = ReactAgent(
        model=model,
        provider="openai",            # Ollama speaks the OpenAI Chat Completions API
        base_url=base_url,
        system_prompt=[{"role": "system", "content": SYSTEM}],
        tools=TOOLS,
        reasoning_config=None,        # no reasoning params: a local qwen model does not take them
        temperature=0,
    )
    return agent.compile(checkpointer=checkpointer or InMemoryCheckpointer())


# Module-level graph for the API server: 10xgraph.json points at "src.agent_txg:app".
# Building it only creates the SDK client; nothing is called until the first request.
app = build_agent()


# ---- helpers for the CLI, the Streamlit UI and the evaluation ----
# Sync app.invoke() wraps each call in asyncio.run(), i.e. a new event loop per call, but the
# OpenAI client built into the agent stays bound to the first loop, so turn 2 fails with
# "Event loop is closed". Instead, every call runs ainvoke() on one long-lived loop in a
# background thread, which also works from Streamlit's script threads.
_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True).start()


def _sync(coro):
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()


def _run(agent, payload: dict, thread_id: str) -> dict:
    out = _sync(agent.ainvoke(payload, config={"thread_id": thread_id, "recursion_limit": 10},
                              response_granularity=ResponseGranularity.FULL))
    state = out["state"]
    new = out["messages"]
    tool_calls = [tc["function"]["name"] for m in new if m.role == "assistant"
                  for tc in (m.tools_calls or [])]
    tool_texts = [m.text() for m in new if m.role == "tool"]
    answers = [m.text() for m in new if m.role == "assistant" and not m.tools_calls and m.text()]
    pause = pending_interrupt(state)
    return {"answer": answers[-1] if answers else "", "tool_calls": tool_calls,
            "tool_texts": tool_texts, "interrupt": pause, "thread_id": thread_id}


def ask(agent, question: str, thread_id: str | None = None) -> dict:
    """One user turn. Pass the same thread_id to continue a conversation.
    If the result has an 'interrupt', call resume() with the analyst's answer."""
    return _run(agent, {"messages": [Message.text_message(question)]}, thread_id or uuid.uuid4().hex)


def resume(agent, thread_id: str, approved: bool, analyst: str = "analyst") -> dict:
    """Answer a pending approval and let the paused run finish."""
    return _run(agent, {"resume": {"approved": approved, "analyst": analyst}}, thread_id)


if __name__ == "__main__":
    thread = uuid.uuid4().hex
    if len(sys.argv) > 1:
        print(ask(app, " ".join(sys.argv[1:]), thread)["answer"])
        sys.exit()
    print(f"Credit model analyst ({MODEL}, 10xGraph). Type 'exit' to quit.\n")
    while (q := input("you> ").strip()).lower() not in {"exit", "quit"}:
        if not q:
            continue
        r = ask(app, q, thread)
        while r["interrupt"]:
            ok = input(f"  [approval] {r['interrupt'].message} [y/N] ").strip().lower() == "y"
            r = resume(app, thread, ok)
        for name in r["tool_calls"]:
            print(f"  [tool] {name}")
        print(f"agent> {r['answer']}\n")
