"""
Phase 9 - one UI for the whole system.

Run from the project root:  streamlit run app/streamlit_app.py
(the FastAPI server does not need to be running; the app calls the service layer directly)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `src` importable

import pandas as pd
import streamlit as st

from src import service

st.set_page_config(page_title="Credit Risk System", layout="wide")
st.title("Credit Risk System")
st.caption(f"Model {service.MODEL_VERSION} · synthetic 2018–2024 personal-loan portfolio")

tab_score, tab_lookup, tab_monitor, tab_agent = st.tabs(
    ["Score an applicant", "Look up a decision", "Drift monitoring", "Ask the model"])


def show_result(r):
    c1, c2, c3 = st.columns(3)
    c1.metric("Probability of default", f"{r['pd']:.1%}")
    c2.metric("Score", r["score"])
    c3.metric("Decision", r["decision"].upper(),
              delta=f"cut-off PD {r['cutoff_pd']:.0%}", delta_color="off")
    for w in r.get("warnings", []):
        st.warning(w)
    reasons = r["reason_codes"] or r.get("top_risk_factors", [])
    if reasons:
        st.subheader("Adverse-action reasons" if r["reason_codes"] else "Main risk factors")
        for i, rc in enumerate(reasons, 1):
            st.write(f"{i}. **{rc['reason']}** ({rc['detail']}) · SHAP +{rc['impact']:.2f}")


# ------------------------------------------------------------------ 1. score
with tab_score:
    with st.form("app"):
        a, b, c = st.columns(3)
        app = {
            "fico": a.slider("FICO", 580, 850, 660),
            "annual_income": a.number_input("Annual income ($)", 10_000, 1_000_000, 48_000, 1_000),
            "emp_length": a.slider("Employment length (years, 10 = 10+)", 0, 10, 3),
            "home_ownership": a.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN"]),
            "dti": b.slider("Debt-to-income (%)", 0.0, 60.0, 24.0, 0.5),
            "revol_util": b.slider("Revolving utilisation (%)", 0.0, 130.0, 55.0, 1.0),
            "credit_history_months": b.slider("Credit history (months)", 6, 480, 84),
            "inquiries_6m": b.slider("Inquiries, last 6 months", 0, 10, 1),
            "delinq_2yrs": c.slider("Delinquencies, last 2 years", 0, 10, 0),
            "public_records": c.slider("Public records", 0, 5, 0),
            "open_accounts": c.slider("Open accounts", 1, 40, 8),
            "total_accounts": c.slider("Total accounts", 2, 80, 18),
            "loan_amount": a.number_input("Loan amount ($)", 1_000, 40_000, 12_000, 500),
            "term": b.selectbox("Term (months)", [36, 60]),
            "purpose": c.selectbox("Purpose", ["debt_consolidation", "credit_card", "home_improvement",
                                               "major_purchase", "small_business", "medical", "car", "other"]),
            "verification_status": c.selectbox("Income verification",
                                               ["Verified", "Source Verified", "Not Verified"]),
            "channel": a.selectbox("Channel", ["online", "branch", "broker"]),
        }
        rate = b.slider("Interest rate (%) - only used to compute the instalment", 5.0, 30.0, 13.0, 0.5)
        submitted = st.form_submit_button("Score", type="primary")
    r_ = rate / 1200
    app["installment"] = round(app["loan_amount"] * r_ / (1 - (1 + r_) ** -app["term"]), 2)
    if submitted:
        st.caption(f"Monthly instalment: ${app['installment']:,.2f}")
        show_result(service.score_applicant(app))

# ------------------------------------------------------------------ 2. lookup
with tab_lookup:
    loan_id = st.number_input("Loan ID (2022 test set)", 167486, 221368, 189317)
    r = service.get_applicant(int(loan_id))
    if "error" in r:
        st.error(r["error"])
    else:
        show_result({**r, "cutoff_pd": service._load()[2]["cutoff_pd"], "warnings": []})
        st.caption(f"Actual outcome: **{r['actual_outcome']}**")
        st.subheader("What if…")
        feats = ["fico", "dti", "revol_util", "annual_income", "inquiries_6m",
                 "credit_history_months", "loan_amount"]
        f = st.selectbox("Change", feats)
        cur = float(r["application"][f] or 0)
        new = st.number_input(f"New {f} (current {cur:g})", value=cur)
        if new != cur:
            w = service.what_if(r["application"], {f: new})
            st.write(f"PD {w['before']['pd']:.1%} → **{w['after']['pd']:.1%}** · "
                     f"score {w['before']['score']} → **{w['after']['score']}** · "
                     f"{w['before']['decision']} → **{w['after']['decision']}**")

# ------------------------------------------------------------------ 3. monitoring
with tab_monitor:
    perf = pd.DataFrame(service._query("SELECT * FROM performance ORDER BY month"))
    score = pd.DataFrame(service._query("SELECT * FROM score_drift ORDER BY month"))
    feat = pd.DataFrame(service._query("SELECT * FROM feature_drift ORDER BY month"))

    st.subheader("Predicted vs actual default rate")
    st.line_chart(perf.set_index("month")[["mean_pd", "default_rate"]])
    c1, c2 = st.columns(2)
    c1.subheader("Score PSI (0.10 amber · 0.25 red)")
    c1.line_chart(score.set_index("month")[["score_psi"]])
    c2.subheader("AUC")
    c2.line_chart(perf.set_index("month")[["auc"]])

    month = st.select_slider("Month detail", options=list(score["month"]), value="2024-05")
    rep = service.drift_report(month)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Score PSI", f"{rep['score']['score_psi']:.3f}", rep["score"]["status"], delta_color="off")
    m2.metric("Approval rate", f"{rep['score']['approval_rate']:.1%}")
    m3.metric("Predicted PD", f"{rep['performance']['mean_pd']:.1%}")
    m4.metric("Actual default", f"{rep['performance']['default_rate']:.1%}",
              f"gap {rep['performance']['calibration_gap']:+.3f} ({rep['performance']['status']})",
              delta_color="off")
    st.dataframe(pd.DataFrame(rep["feature_alerts"]), width="stretch", hide_index=True)

    st.subheader("Feature PSI heatmap")
    pivot = feat.pivot(index="feature", columns="month", values="psi")
    pivot = pivot.loc[pivot.max(axis=1).sort_values(ascending=False).index]
    st.dataframe(pivot.style.background_gradient(cmap="Reds", vmin=0, vmax=0.3).format("{:.2f}"),
                 width="stretch")

# ------------------------------------------------------------------ 4. agent
with tab_agent:
    st.caption("Local LLM via Ollama (qwen2.5:7b). Every number comes from a tool call.")

    @st.cache_resource
    def get_agent():
        from src.agent import build_agent
        return build_agent()

    if "history" not in st.session_state:
        st.session_state.history, st.session_state.chat = [], []
    for role, text in st.session_state.chat:
        st.chat_message(role).markdown(text)
    q = st.chat_input("e.g. Why was applicant 189317 declined?")
    if q:
        st.chat_message("user").markdown(q)
        try:
            from src.agent import ask
            hist, answer, new = ask(get_agent(), q, st.session_state.history, verbose=False)
            tools = [f"`{tc['name']}({tc['args']})`" for m in new
                     for tc in (getattr(m, "tool_calls", []) or [])]
            if tools:
                answer = f"{answer}\n\n<sub>tools: {', '.join(tools)}</sub>"
            st.session_state.history = hist
        except Exception as e:
            answer = (f"Could not reach the local model ({type(e).__name__}). "
                      "Is Ollama running? Try `brew services start ollama`.")
        st.chat_message("assistant").markdown(answer, unsafe_allow_html=True)
        st.session_state.chat += [("user", q), ("assistant", answer)]
