"""
Phase 8 - LangGraph agent on a local LLM (Ollama) for natural-language model interrogation.

Prereq:  install Ollama (ollama.com), then   ollama pull qwen2.5:7b
Run from the project root:
    python -m src.agent                       # interactive chat
    python -m src.agent "Why was loan 189317 declined?"

Design rule: the LLM never computes or recalls numbers. It picks a tool, the tool calls
the same service layer as the API, and the LLM only explains what the tool returned.
"""
import json
import sys
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

from src import service

MODEL = "qwen2.5:7b"

SYSTEM = """You are a credit-risk model analyst assistant for a personal-loan scoring model.
Answer questions about individual decisions, the model's behaviour, and drift monitoring.

Rules:
1. ALWAYS call a tool to get facts. Never state a number that did not come from a tool result.
2. Quote numbers exactly as the tool returned them (you may convert 0.312 to 31.2%).
3. If a tool returns an error, tell the user plainly and suggest a valid input.
4. Applicant questions: loan IDs in the 2022 test set. Drift questions: months 2023-01 to 2024-12.
5. PD = probability of default. Reason codes are SHAP-based adverse-action reasons.
6. If the question is outside credit-model topics, say you can only help with this model.
Keep answers short and concrete."""


def _j(x):
    return json.dumps(x, default=str)


@tool
def explain_applicant(loan_id: int) -> str:
    """Decision, PD, score, SHAP reason codes and application details for one applicant (2022 test set)."""
    return _j(service.get_applicant(loan_id))


@tool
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


@tool
def drift_report(month: str) -> str:
    """Monitoring report for one production month 'YYYY-MM': score PSI, approval rate,
    AUC, predicted vs actual default rate, and any amber/red feature alerts."""
    return _j(service.drift_report(month))


@tool
def drift_trend(feature: str = "score") -> str:
    """Monthly PSI history (2023-01..2024-12) for one feature, or 'score' for the model score."""
    return _j(service.drift_trend(feature))


@tool
def model_performance() -> str:
    """Development metrics (AUC, Gini, KS, Brier on 2022 test), calibration study,
    approval cut-off policy, and calibration in the latest production months."""
    return _j(service.model_performance())


@tool
def global_importance(top_n: int = 10) -> str:
    """Which factors drive the model overall (mean |SHAP|), largest first."""
    return _j(service.global_importance(top_n))


TOOLS = [explain_applicant, what_if_applicant, drift_report, drift_trend,
         model_performance, global_importance]


def build_agent(llm=None):
    if llm is None:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=MODEL, temperature=0)
    llm_tools = llm.bind_tools(TOOLS)

    def agent_node(state: MessagesState):
        return {"messages": [llm_tools.invoke([SystemMessage(SYSTEM)] + state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)   # tool call -> tools, else -> END
    g.add_edge("tools", "agent")
    return g.compile()


def ask(agent, question: str, history=None, verbose=True):
    msgs = (history or []) + [HumanMessage(question)]
    out = agent.invoke({"messages": msgs}, {"recursion_limit": 10})
    new = out["messages"][len(msgs):]
    if verbose:
        for m in new:
            for tc in getattr(m, "tool_calls", []) or []:
                print(f"  [tool] {tc['name']}({tc['args']})")
    return out["messages"], new[-1].content, new


if __name__ == "__main__":
    agent = build_agent()
    if len(sys.argv) > 1:
        print(ask(agent, " ".join(sys.argv[1:]))[1])
        sys.exit()
    print(f"Credit model analyst ({MODEL}). Type 'exit' to quit.\n")
    history = []
    while (q := input("you> ").strip()).lower() not in {"exit", "quit"}:
        if q:
            history, answer, _ = ask(agent, q, history)
            print(f"agent> {answer}\n")
