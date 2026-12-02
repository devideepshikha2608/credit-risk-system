"""
Phase 8 - agent evaluation.

Run from the project root:  python -m src.eval_agent
For each question it checks:
  tool_ok      the agent called the expected tool
  grounded     every number in the answer can be traced to a tool result (no made-up numbers)
  key_fact     the answer contains the key fact we expect
"""
import json
import re
import sys
import time

try:                                                   # LangGraph backend is optional, so the
    from langchain_core.messages import ToolMessage    # 10xGraph eval runs without LangChain
    from src.agent import build_agent, ask, MODEL
except ImportError:
    ToolMessage = build_agent = ask = None
    MODEL = "qwen2.5:7b"

CASES = [
    ("Why was applicant 189317 declined?", "explain_applicant", ["fico", "credit score"]),
    ("What is the probability of default for loan 189317?", "explain_applicant", ["98"]),
    ("If applicant 189317 had a FICO of 720, would the decision change?", "what_if_applicant", ["approve", "decline"]),
    ("Did anything drift in May 2024?", "drift_report", ["revol_util"]),
    # drift_report and model_performance both carry recent calibration -> either is a valid choice
    ("Was the model well calibrated in December 2024?", ("drift_report", "model_performance"),
     ["0.36", "36", "-0.07", "7.7"]),
    ("Show me the PSI trend for fico.", "drift_trend", ["fico"]),
    ("What is the model's AUC on the test set?", "model_performance", ["0.80"]),
    ("What are the most important factors in the model?", "global_importance", ["credit score"]),
    ("What approval cut-off does the model use?", "model_performance",
     ["0.3", "31%", "32%", "30%", "57", "58"]),          # PD cut-off or the equivalent score
    ("Explain applicant 1.", "explain_applicant", ["not in", "range", "test set"]),
]

SKIP = {2018, 2019, 2020, 2021, 2022, 2023, 2024}


def numbers(text):
    # a minus sign only counts if it is not a hyphen between two values ("167486-221368")
    return [float(x.replace(",", "")) for x in re.findall(r"(?<![\w.])-?\d[\d,]*\.?\d*", text)]


def grounded(answer, tool_texts, question=""):
    src = numbers(question)                            # numbers the user gave are known facts
    for t in tool_texts:
        src += numbers(t)
    bad = []
    for a in numbers(answer):
        if a in SKIP or (a.is_integer() and 0 <= a <= 12):
            continue                                   # years, months, list numbering
        ok = any(abs(a - x) <= max(0.011 * abs(x), 0.051) or abs(a / 100 - x) <= 0.0006
                 for x in src)
        if not ok:
            bad.append(a)
    return not bad, bad


def _langgraph_case(agent, q):
    _, answer, new = ask(agent, q, verbose=False)
    called = [tc["name"] for m in new for tc in (getattr(m, "tool_calls", []) or [])]
    return answer, called, [m.content for m in new if isinstance(m, ToolMessage)]


def _tenxgraph_case(agent, q):
    from src import agent_txg
    r = agent_txg.ask(agent, q)                        # fresh thread per question
    return r["answer"], r["tool_calls"], r["tool_texts"]


def run(agent=None, backend="langgraph"):
    if backend == "10xgraph":
        from src import agent_txg
        agent, case, out = agent or agent_txg.app, _tenxgraph_case, "artifacts/agent_eval_10xgraph.json"
    else:
        agent, case, out = agent or build_agent(), _langgraph_case, "artifacts/agent_eval.json"
    rows = []
    for q, tool, facts in CASES:
        t0 = time.time()
        try:
            answer, called, tool_texts = case(agent, q)
        except Exception as e:                         # a crash counts as a failure
            answer, called, tool_texts = f"ERROR {e}", [], []
        g, bad = grounded(answer, tool_texts, q)
        ok_tools = tool if isinstance(tool, tuple) else (tool,)
        rows.append({"question": q, "tool_ok": any(t in called for t in ok_tools), "grounded": g and bool(tool_texts),
                     "key_fact": any(f.lower() in answer.lower() for f in facts),
                     "secs": round(time.time() - t0, 1), "called": called, "ungrounded": bad,
                     "answer": answer})
        r = rows[-1]
        print(f"{'PASS' if r['tool_ok'] and r['grounded'] and r['key_fact'] else 'FAIL'} "
              f"[{r['secs']}s] {q}\n   tools={called} grounded={r['grounded']} key_fact={r['key_fact']}"
              + (f" ungrounded={bad}" if bad else "") + f"\n   -> {answer[:200]}\n")
    n = len(rows)
    print(f"Model: {MODEL}  backend: {backend}")
    for k in ["tool_ok", "grounded", "key_fact"]:
        print(f"  {k:<9} {sum(r[k] for r in rows)}/{n}")
    print(f"  all three {sum(r['tool_ok'] and r['grounded'] and r['key_fact'] for r in rows)}/{n}")
    json.dump(rows, open(out, "w"), indent=2)
    return rows


if __name__ == "__main__":
    # python -m src.eval_agent                  -> Phase 8 LangGraph agent
    # python -m src.eval_agent --backend 10xgraph -> Phase 9 port
    run(backend=sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "langgraph")
