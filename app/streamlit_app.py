"""
Credit Risk System - Streamlit UI.

Run from the project root:  python -m streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import service
from src.explain import REASONS, shap_frame
from src.features import build_features

st.set_page_config(page_title="Credit Risk System", page_icon="◐", layout="wide")

# ----------------------------------------------------------------------------- tokens
INK, MUTED, RULE, PAPER, SURFACE = "#16233A", "#5A6A7E", "#D8DEE6", "#F2F4F7", "#FFFFFF"
ACCENT = "#1B64BE"
BLUE, ORANGE, RED = "#257DE0", "#F47230", "#EC4647"        # validated categorical / diverging
GOOD, CRITICAL, WARN = "#0AAC23", "#DC3C3D", "#FBB315"       # status - always paired with a label
SEQ = ["#F2F6FB", "#CCE3FD", "#9DC8F7", "#6AABF1", "#338CED", "#2370CD", "#1757AC", "#0E3D7E"]

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600&family=Schibsted+Grotesk:wght@600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, input, textarea, button, select {{
  font-family: 'Public Sans', system-ui, sans-serif; color: {INK};
  font-variant-numeric: tabular-nums;
}}
.stApp {{ background: {PAPER}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px; }}
h1, h2, h3, h4 {{ font-family: 'Schibsted Grotesk', 'Public Sans', system-ui, sans-serif !important; color: {INK}; letter-spacing: -0.01em; }}
h1 {{ font-weight: 800 !important; font-size: 2.3rem !important; line-height: 1.12 !important; }}
h2 {{ font-weight: 700 !important; font-size: 1.45rem !important; margin-top: .4rem !important; }}
h3 {{ font-weight: 700 !important; font-size: 1.08rem !important; }}
p, li {{ line-height: 1.55; }}
[data-testid="stSidebar"] {{ background: {INK}; }}
[data-testid="stSidebar"] * {{ color: #DCE3EC !important; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {{
  padding: .5rem .75rem; border-radius: 6px; margin-bottom: 2px; width: 100%;
  border-left: 3px solid transparent;
}}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {{ display: none !important; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{ background: rgba(255,255,255,.06); }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{
  background: rgba(255,255,255,.10); border-left-color: #6AABF1;
}}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{ color: #fff !important; font-weight: 600; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.panel {{ background: {SURFACE}; border: 1px solid {RULE}; border-radius: 10px; padding: 1.2rem 1.4rem; }}
.lede {{ color: {MUTED}; font-size: 1.05rem; max-width: 68ch; margin: .2rem 0 1.4rem; }}
.verdict {{ display: flex; align-items: baseline; gap: 1.4rem; flex-wrap: wrap; }}
.verdict .score {{ font-family: 'Schibsted Grotesk', system-ui, sans-serif; font-weight: 800; font-size: 3.6rem; line-height: 1; }}
.verdict .pd {{ font-size: 1.05rem; color: {MUTED}; }}
.badge {{ display: inline-flex; align-items: center; gap: .4rem; font-weight: 600; font-size: .95rem;
  padding: .3rem .75rem; border-radius: 999px; }}
.badge.approve {{ background: #E3F6E6; color: #0B6B1E; }}
.badge.decline {{ background: #FBE5E5; color: #A2282A; }}
.reason {{ display: grid; grid-template-columns: 1fr auto; gap: .2rem 1rem; padding: .65rem 0;
  border-top: 1px solid {RULE}; }}
.reason:first-child {{ border-top: none; }}
.reason .r {{ font-weight: 600; }}
.reason .d {{ color: {MUTED}; font-size: .92rem; }}
.reason .i {{ color: {MUTED}; font-size: .85rem; grid-row: span 2; align-self: center; }}
.facts {{ display: grid; grid-template-columns: max-content 1fr; gap: .55rem 1.4rem; }}
.facts dt {{ color: {MUTED}; }}
.facts dd {{ margin: 0; font-weight: 600; }}
.note {{ color: {MUTED}; font-size: .9rem; }}
.status {{ font-weight: 600; }}
.status.red {{ color: #A2282A; }} .status.amber {{ color: #8A5A00; }} .status.green {{ color: #0B6B1E; }}
div[data-testid="stForm"] {{ background: {SURFACE}; border: 1px solid {RULE}; border-radius: 10px; }}
.stButton button, .stFormSubmitButton button {{ border-radius: 8px; font-weight: 600; }}
.stFormSubmitButton button[kind="primaryFormSubmit"] {{ background: {ACCENT}; border-color: {ACCENT}; }}
*:focus-visible {{ outline: 2px solid {ACCENT} !important; outline-offset: 2px; }}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_static():
    art = ROOT / "artifacts"
    m3 = json.load(open(art / "metrics_phase3.json"))
    m4 = json.load(open(art / "metrics_phase4.json"))
    card = json.load(open(art / "scorecard.json"))
    fair = json.load(open(art / "fairness_report.json")) if (art / "fairness_report.json").exists() else None
    test = pd.read_parquet(art / "reason_codes_test.parquet")
    test["decile"] = pd.qcut(test["score"], 10, labels=False, duplicates="drop")
    deciles = test.groupby("decile").agg(lo=("score", "min"), hi=("score", "max"),
                                         bad=("default", "mean"), n=("score", "size"))
    perf = service._query("SELECT * FROM performance ORDER BY month")
    score = service._query("SELECT * FROM score_drift ORDER BY month")
    feat = service._query("SELECT * FROM feature_drift ORDER BY month")
    return m3, m4, card, fair, deciles, perf, score, feat


M3, M4, CARD, FAIR, DECILES, PERF, SCORE, FEAT = load_static()
CUT_SCORE = int(np.round(CARD["offset"] + CARD["factor"] * np.log((1 - CARD["cutoff_pd"]) / CARD["cutoff_pd"])))
SMIN, SMAX = 420, 710


def grouped_shap(app: dict) -> pd.Series:
    """Full grouped SHAP for one raw application (same preparation as the API)."""
    model, meta, _, levels = service._load()
    X = build_features(pd.DataFrame([app]))
    for c, lv in levels.items():
        v = X[c].astype(str)
        X[c] = pd.Categorical(v.where(v.isin([str(x) for x in lv])), categories=lv)
    g, _, _ = shap_frame(X)
    return g.iloc[0]


def base_layout(fig, height=320, **kw):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=28, b=8),
                      paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(family="Public Sans, sans-serif", color=INK, size=13),
                      hoverlabel=dict(bgcolor=SURFACE, bordercolor=RULE, font=dict(color=INK)),
                      legend=dict(orientation="h", y=1.12, x=0, title=None), **kw)
    fig.update_xaxes(showgrid=False, linecolor=RULE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#E9EDF2", zeroline=False, tickfont=dict(color=MUTED))
    return fig


def chart(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ----------------------------------------------------------------------------- signature: score ruler
def ruler(score=None, compact=False):
    """Score scale: decile bands with observed bad rate, cut-off, and the applicant's position."""
    W = 560 if compact else 1000
    L, R = 8, W - 8
    x = lambda v: L + (np.clip(v, SMIN, SMAX) - SMIN) / (SMAX - SMIN) * (R - L)
    y0, h = 34, 26
    H = y0 + h + 44
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
           f'aria-label="Score scale {SMIN} to {SMAX}, cut-off {CUT_SCORE}" '
           f'style="font-family:Public Sans,system-ui,sans-serif;font-variant-numeric:tabular-nums;display:block">']
    cx = x(CUT_SCORE)
    out.append(f'<rect x="{L}" y="{y0}" width="{cx-L}" height="{h}" fill="#F9DEDE"/>')
    out.append(f'<rect x="{cx}" y="{y0}" width="{R-cx}" height="{h}" fill="#DDF2E1"/>')
    edges = [SMIN] + list(DECILES["hi"].values[:-1] + 0.5) + [SMAX]
    for i, (_, d) in enumerate(DECILES.iterrows()):
        a, b = x(edges[i]), x(edges[i + 1])
        if i:
            out.append(f'<line x1="{a}" x2="{a}" y1="{y0}" y2="{y0+h}" stroke="{SURFACE}" stroke-width="2"/>')
        if b - a > 22:
            out.append(f'<text x="{(a+b)/2}" y="{y0+h/2+4.5}" text-anchor="middle" font-size="12.5" '
                       f'fill="{INK}">{d.bad:.0%}</text>')
    out.append(f'<line x1="{cx}" x2="{cx}" y1="{y0-6}" y2="{y0+h+6}" stroke="{INK}" stroke-width="2"/>')
    ty = y0 + h + 22
    for v in range(450, SMAX, 50):
        if abs(x(v) - cx) > 34:
            out.append(f'<text x="{x(v)}" y="{ty}" text-anchor="middle" font-size="12" fill="{MUTED}">{v}</text>')
    out.append(f'<text x="{cx}" y="{ty}" text-anchor="middle" font-size="12" font-weight="600" '
               f'fill="{INK}">{CUT_SCORE}</text>')
    out.append(f'<text x="{cx-8}" y="{ty+18}" text-anchor="end" font-size="12.5" fill="#A2282A">Decline</text>')
    out.append(f'<text x="{cx+8}" y="{ty+18}" font-size="12.5" fill="#0B6B1E">Approve</text>')
    if score is not None:
        sx = x(score)
        out.append(f'<line x1="{sx}" x2="{sx}" y1="{y0-4}" y2="{y0+h+4}" stroke="{INK}" stroke-width="3.5"/>')
        out.append(f'<path d="M{sx-8},{y0-16} L{sx+8},{y0-16} L{sx},{y0-5} Z" fill="{INK}"/>')
        anchor = "start" if sx < L + 60 else "end" if sx > R - 60 else "middle"
        tx = sx - 8 if anchor == "start" else sx + 8 if anchor == "end" else sx
        out.append(f'<text x="{tx}" y="{y0-21}" text-anchor="{anchor}" font-size="13" font-weight="700" '
                   f'fill="{INK}">This applicant</text>')
    out.append("</svg>")
    st.markdown("".join(out), unsafe_allow_html=True)
    st.markdown('<p class="note">Each band is a tenth of 2022 applicants; its number is the share who '
                'actually defaulted.</p>', unsafe_allow_html=True)


def verdict(r):
    cls = r["decision"]
    label = "Approved" if cls == "approve" else "Declined"
    icon = "✓" if cls == "approve" else "✕"
    st.markdown(f"""<div class="verdict">
<span class="score">{r['score']}</span>
<span class="badge {cls}">{icon} {label}</span>
<span class="pd">{r['pd']:.1%} probability of default · cut-off {CARD['cutoff_pd']:.0%}</span>
</div>""", unsafe_allow_html=True)
    ruler(r["score"], compact=True)


def reasons_block(reasons, title):
    if not reasons:
        return
    st.markdown(f"### {title}")
    rows = "".join(f'<div class="reason"><span class="r">{rc["reason"]}</span>'
                   f'<span class="i">+{rc["impact"]:.2f}</span><span class="d">{rc["detail"]}</span></div>'
                   for rc in reasons)
    st.markdown(f'<div>{rows}</div>', unsafe_allow_html=True)


def shap_chart(g: pd.Series, top=9):
    g = g.reindex(g.abs().sort_values(ascending=False).index).head(top)[::-1]
    labels = [REASONS[k][0].replace(" too low", "").replace(" too high", "").replace(" insufficient", "")
              for k in g.index]
    colors = [RED if v > 0 else BLUE for v in g.values]
    fig = go.Figure(go.Bar(x=g.values, y=labels, orientation="h", marker=dict(color=colors, cornerradius=4),
                           hovertemplate="%{y}<br>%{x:+.3f} log-odds<extra></extra>"))
    base_layout(fig, height=34 * len(g) + 60, showlegend=False)
    fig.update_xaxes(title=dict(text="← lowers risk    contribution (log-odds)    raises risk →",
                                font=dict(color=MUTED, size=12)), zeroline=True, zerolinecolor=MUTED)
    chart(fig)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("<h2 style='color:#fff;margin:0 0 .2rem'>Credit Risk System</h2>"
                "<p style='opacity:.75;margin:0 0 1.2rem'>Personal-loan underwriting model</p>",
                unsafe_allow_html=True)
    page = st.radio("Go to", ["Overview", "Score an applicant", "Look up a decision",
                              "Model health", "Fairness", "Ask the model"], label_visibility="collapsed")
    st.markdown(f"""<div style="margin-top:1.6rem;font-size:.88rem;opacity:.8;line-height:1.7">
Model {service.MODEL_VERSION}<br>Trained on loans issued 2018–2020<br>
Cut-off PD {CARD['cutoff_pd']:.0%} (score {CUT_SCORE})<br>Synthetic data</div>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- pages
if page == "Overview":
    st.markdown("# Every lending decision scored, explained and watched")
    st.markdown('<p class="lede">A gradient-boosted default model for unsecured personal loans, '
                'with reason codes for every decline, monthly drift monitoring and a fair-lending '
                'review. Built on 341,198 synthetic loans issued 2018–2024.</p>', unsafe_allow_html=True)
    with st.container():
        st.markdown("### Where the cut-off sits")
        ruler()
    lg, lr = M3["lgbm"], M3["logreg"]
    pol = M4["policy"]
    last = PERF.iloc[-1]
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### Model")
        st.markdown(f"""<dl class="facts">
<dt>Out-of-time AUC (2022)</dt><dd>{lg['auc']:.3f} vs {lr['auc']:.3f} logistic baseline</dd>
<dt>Gini / KS</dt><dd>{lg['gini']:.3f} / {lg['ks']:.3f}</dd>
<dt>Calibration error</dt><dd>{M4['calibration']['uncalibrated']['ece']:.3f} ECE, uncalibrated model kept</dd>
<dt>Approval rate</dt><dd>{pol['approval_rate']:.0%} at PD cut-off {pol['cutoff_pd']:.2f}</dd>
<dt>Bad rate</dt><dd>{pol['bad_rate_approved']:.1%} approved vs {pol['bad_rate_declined']:.1%} declined</dd>
<dt>Simulated profit</dt><dd>${pol['profit_approve_all_$M']}M → ${pol['profit_with_model_$M']}M</dd>
</dl>""", unsafe_allow_html=True)
    with c2:
        st.markdown("### Health and fairness")
        fair_line = ""
        if FAIR:
            air = FAIR["age_band"]["21-29"]["AIR"]
            fair_line = f"<dt>Approval ratio, ages 21–29</dt><dd>{air:.2f} vs ages 40–49 (below 0.80, under review)</dd>"
        st.markdown(f"""<dl class="facts">
<dt>Latest month</dt><dd>{last['month']}</dd>
<dt>Predicted vs actual default</dt><dd>{last['mean_pd']:.1%} vs {last['default_rate']:.1%}</dd>
<dt>Calibration status</dt><dd><span class="status {last['status']}">{last['status'].capitalize()}</span></dd>
<dt>Ranking (AUC)</dt><dd>{last['auc']:.3f}, still strong</dd>
<dt>Planted drift events caught</dt><dd>6 of 6</dd>
{fair_line}
</dl>""", unsafe_allow_html=True)
    st.markdown('<p class="note" style="margin-top:1.4rem">The model ranks borrowers as well as ever, '
                'but it now under-predicts defaults. The fix is recalibration on recent data, '
                'see Model health.</p>', unsafe_allow_html=True)


elif page == "Score an applicant":
    st.markdown("# Score an applicant")
    st.markdown('<p class="lede">Enter an application. The decision, score and the reasons behind '
                'them update when you press Score application.</p>', unsafe_allow_html=True)
    left, right = st.columns([5, 6], gap="large")
    with left:
        with st.form("app"):
            st.markdown("### Borrower")
            a, b = st.columns(2)
            income = a.number_input("Annual income ($)", 10_000, 1_000_000, 48_000, 1_000)
            emp = b.number_input("Years employed (10 = 10+)", 0, 10, 3)
            home = a.selectbox("Housing", ["RENT", "MORTGAGE", "OWN"])
            verif = b.selectbox("Income verification", ["Verified", "Source Verified", "Not Verified"])
            st.markdown("### Credit file")
            a, b = st.columns(2)
            fico = a.number_input("FICO", 580, 850, 660)
            hist = b.number_input("Credit history (months)", 6, 480, 84)
            dti = a.number_input("Debt-to-income (%)", 0.0, 60.0, 24.0, 0.5)
            util = b.number_input("Revolving utilisation (%)", 0.0, 130.0, 55.0, 1.0)
            inq = a.number_input("Inquiries, last 6 months", 0, 15, 1)
            delq = b.number_input("Delinquencies, last 2 years", 0, 10, 0)
            pubr = a.number_input("Public records", 0, 5, 0)
            open_acc = b.number_input("Open accounts", 1, 40, 8)
            tot_acc = a.number_input("Total accounts", 2, 80, 18)
            st.markdown("### Loan")
            a, b = st.columns(2)
            amount = a.number_input("Amount ($)", 1_000, 40_000, 12_000, 500)
            term = b.selectbox("Term (months)", [36, 60])
            purpose = a.selectbox("Purpose", ["debt_consolidation", "credit_card", "home_improvement",
                                              "major_purchase", "small_business", "medical", "car", "other"])
            rate = b.number_input("Interest rate (%)", 5.0, 30.0, 13.0, 0.5)
            channel = a.selectbox("Channel", ["online", "branch", "broker"])
            go_ = st.form_submit_button("Score application", type="primary", width="stretch")
    r_ = rate / 1200
    app = {"annual_income": income, "emp_length": emp, "home_ownership": home,
           "verification_status": verif, "fico": fico, "credit_history_months": hist, "dti": dti,
           "revol_util": util, "inquiries_6m": inq, "delinq_2yrs": delq, "public_records": pubr,
           "open_accounts": open_acc, "total_accounts": max(tot_acc, open_acc), "loan_amount": amount,
           "term": term, "purpose": purpose, "channel": channel,
           "installment": round(amount * r_ / (1 - (1 + r_) ** -term), 2)}
    if go_ or "last_app" not in st.session_state:
        st.session_state.last_app = app
    with right:
        cur = st.session_state.last_app
        r = service.score_applicant(cur)
        verdict(r)
        for w in r["warnings"]:
            st.warning(w.replace("treated as missing", "the model treats it as unknown"))
        st.markdown(f'<p class="note">Monthly instalment ${cur["installment"]:,.2f}</p>', unsafe_allow_html=True)
        if r["reason_codes"]:
            reasons_block(r["reason_codes"], "Why it was declined")
        else:
            reasons_block(r["top_risk_factors"][:3], "What holds the score back")
        st.markdown("### Every factor")
        shap_chart(grouped_shap(cur))


elif page == "Look up a decision":
    st.markdown("# Look up a decision")
    st.markdown('<p class="lede">Any applicant from the 2022 test year, with what actually happened '
                'to their loan. Change one input to see how the decision would move.</p>',
                unsafe_allow_html=True)
    loan_id = st.columns([2, 5])[0].number_input("Loan ID (167486 to 221368)", 167486, 221368, 189317)
    r = service.get_applicant(int(loan_id))
    if "error" in r:
        st.error(r["error"])
        st.stop()
    left, right = st.columns([6, 5], gap="large")
    with left:
        verdict(r)
        outcome = "repaid" if r["actual_outcome"] == "repaid" else "defaulted"
        st.markdown(f'<p class="note">This borrower {outcome}.</p>', unsafe_allow_html=True)
        reasons_block(r["reason_codes"], "Why it was declined")
        st.markdown("### Every factor")
        shap_chart(grouped_shap(r["application"]))
    with right:
        st.markdown("### What if")
        feats = {"fico": "FICO", "dti": "Debt-to-income (%)", "revol_util": "Revolving utilisation (%)",
                 "annual_income": "Annual income ($)", "inquiries_6m": "Inquiries, last 6 months",
                 "credit_history_months": "Credit history (months)", "loan_amount": "Loan amount ($)"}
        f = st.selectbox("Change", list(feats), format_func=feats.get)
        raw_v = r["application"][f] or 0
        is_int = float(raw_v).is_integer() and f not in ("dti", "revol_util")
        cur = int(raw_v) if is_int else float(raw_v)
        new = st.number_input(f"New value (now {cur:g})", value=cur, key=f"wi_{f}_{loan_id}",
                              step=1 if is_int else 0.5)
        if new != cur:
            w = service.what_if(r["application"], {f: new})
            b, a = w["before"], w["after"]
            st.markdown(f"""<div class="panel">
<dl class="facts">
<dt>Score</dt><dd>{b['score']} → {a['score']}</dd>
<dt>Probability of default</dt><dd>{b['pd']:.1%} → {a['pd']:.1%}</dd>
<dt>Decision</dt><dd>{b['decision'].capitalize()} → {a['decision'].capitalize()}</dd>
</dl></div>""", unsafe_allow_html=True)
        st.markdown("### Application")
        a = r["application"]
        rows = [("Annual income", f"${a['annual_income']:,.0f}"),
                ("Years employed", "not reported" if a["emp_length"] is None else f"{a['emp_length']:.0f}"),
                ("Housing", a["home_ownership"].title()), ("Income verification", a["verification_status"]),
                ("FICO", f"{a['fico']:.0f}"), ("Credit history", f"{a['credit_history_months']/12:.1f} years"),
                ("Debt-to-income", f"{a['dti']:.1f}%"),
                ("Revolving utilisation", "not reported" if a["revol_util"] is None else f"{a['revol_util']:.0f}%"),
                ("Inquiries, 6 months", f"{a['inquiries_6m']:.0f}"),
                ("Delinquencies, 2 years", f"{a['delinq_2yrs']:.0f}"),
                ("Public records", f"{a['public_records']:.0f}"),
                ("Accounts open / total", f"{a['open_accounts']:.0f} / {a['total_accounts']:.0f}"),
                ("Loan", f"${a['loan_amount']:,.0f} over {a['term']} months"),
                ("Monthly instalment", f"${a['installment']:,.2f}"),
                ("Purpose", a["purpose"].replace("_", " ").capitalize()), ("Channel", a["channel"].capitalize())]
        st.markdown('<div class="panel"><dl class="facts">' +
                    "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows) + "</dl></div>",
                    unsafe_allow_html=True)


elif page == "Model health":
    st.markdown("# Model health")
    lo, hi = PERF["auc"].min(), PERF["auc"].max()
    st.markdown(f'<p class="lede">Each production month compared with the 2018–2020 training population. '
                f'Ranking held up (AUC between {lo:.2f} and {hi:.2f}) while the level of risk drifted '
                f'away from the model.</p>', unsafe_allow_html=True)

    st.markdown("### Predicted vs actual default rate")
    fig = go.Figure()
    for col, name, c in [("mean_pd", "Predicted", BLUE), ("default_rate", "Actual", ORANGE)]:
        fig.add_scatter(x=PERF["month"], y=PERF[col], name=name, mode="lines+markers",
                        line=dict(color=c, width=2), marker=dict(size=7),
                        hovertemplate=f"{name} %{{y:.1%}}<extra>%{{x}}</extra>")
        fig.add_annotation(x=PERF["month"].iloc[-1], y=PERF[col].iloc[-1], text=name, showarrow=False,
                           xanchor="left", xshift=8, font=dict(color=INK, size=12))
    base_layout(fig, height=330, hovermode="x unified")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(margin=dict(r=70))
    chart(fig)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### Score stability (PSI)")
        fig = go.Figure(go.Scatter(x=SCORE["month"], y=SCORE["score_psi"], mode="lines+markers",
                                   line=dict(color=BLUE, width=2), marker=dict(size=7),
                                   hovertemplate="PSI %{y:.3f}<extra>%{x}</extra>"))
        for v, lab in [(0.10, "Watch 0.10"), (0.25, "Act 0.25")]:
            fig.add_hline(y=v, line=dict(color=MUTED, dash="dot", width=1),
                          annotation_text=lab, annotation_position="top left",
                          annotation_font=dict(color=MUTED, size=11))
        base_layout(fig, height=280, showlegend=False)
        fig.update_yaxes(range=[0, 0.3])
        chart(fig)
    with c2:
        st.markdown("### Month in detail")
        month = st.select_slider("Month", options=list(SCORE["month"]), value="2024-05",
                                 label_visibility="collapsed")
        rep = service.drift_report(month)
        s, p = rep["score"], rep["performance"]
        st.markdown(f"""<dl class="facts">
<dt>Score PSI</dt><dd>{s['score_psi']:.3f} <span class="status {s['status']}">{s['status']}</span></dd>
<dt>Approval rate</dt><dd>{s['approval_rate']:.1%}</dd>
<dt>Predicted vs actual</dt><dd>{p['mean_pd']:.1%} vs {p['default_rate']:.1%}
 <span class="status {p['status']}">{p['status']}</span></dd>
</dl>""", unsafe_allow_html=True)
        if rep["feature_alerts"]:
            al = pd.DataFrame(rep["feature_alerts"])
            al["missing_delta"] = al["missing_delta"].map(lambda v: f"{v:+.1%}" if v else "")
            al = al.rename(columns={
                "feature": "Input", "psi": "PSI", "missing_delta": "Missing vs train", "status": "Status"})
            st.dataframe(al, hide_index=True, width="stretch",
                         column_config={"PSI": st.column_config.NumberColumn(format="%.3f")})
        else:
            st.markdown('<p class="note">No input alerts this month.</p>', unsafe_allow_html=True)

    st.markdown("### Input drift by month")
    pv = FEAT.pivot(index="feature", columns="month", values="psi")
    pv = pv.loc[pv.max(axis=1).sort_values(ascending=True).index]
    fig = go.Figure(go.Heatmap(z=pv.clip(upper=0.5).values, x=pv.columns, y=pv.index,
                               customdata=pv.values, zmin=0, zmax=0.5, xgap=2, ygap=2,
                               colorscale=[[i / (len(SEQ) - 1), c] for i, c in enumerate(SEQ)],
                               colorbar=dict(title=dict(text="PSI", side="top"), thickness=10,
                                             tickvals=[0, .1, .25, .5], ticktext=["0", "0.10", "0.25", "≥0.5"]),
                               hovertemplate="%{y}, %{x}<br>PSI %{customdata:.3f}<extra></extra>"))
    base_layout(fig, height=24 * len(pv) + 80, showlegend=False)
    fig.update_xaxes(tickangle=-60)
    chart(fig)
    st.markdown('<p class="note">The channel input jumps because a new broker channel appeared in 2023 that '
                'the model never saw. The revolving-utilisation spike in Apr–Jun 2024 is a data pipeline bug.</p>',
                unsafe_allow_html=True)


elif page == "Fairness":
    st.markdown("# Fairness")
    if not FAIR:
        st.info("Run python src/fairness.py to generate the fair-lending report.")
        st.stop()
    st.markdown('<p class="lede">Age and region were never model inputs. They are used here only to check '
                'whether decisions differ across groups, and why. This is a statistical screen, not a '
                'legal conclusion.</p>', unsafe_allow_html=True)
    ages = pd.DataFrame(FAIR["age_band"]).T
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### Approval ratio by age")
        cols = [CRITICAL if v < 0.8 else BLUE for v in ages["AIR"]]
        fig = go.Figure(go.Bar(x=ages.index, y=ages["AIR"], marker=dict(color=cols, cornerradius=4),
                               text=[f"{v:.2f}" + (" review" if v < 0.8 else "") for v in ages["AIR"]],
                               textposition="outside", cliponaxis=False,
                               hovertemplate="Ages %{x}<br>ratio %{y:.2f}<extra></extra>"))
        fig.add_hline(y=0.8, line=dict(color=MUTED, dash="dot", width=1))
        base_layout(fig, height=300, showlegend=False)
        fig.update_yaxes(range=[0, 1.2])
        chart(fig)
        st.markdown('<p class="note">Approval rate of each age band divided by ages 40–49. Dotted line: the 0.80 four-fifths threshold.</p>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown("### Is the model accurate for each age?")
        fig = go.Figure()
        for col, name, c in [("mean_pd", "Predicted", BLUE), ("actual_default", "Actual", ORANGE)]:
            fig.add_scatter(x=ages.index, y=ages[col], name=name, mode="lines+markers",
                            line=dict(color=c, width=2), marker=dict(size=8),
                            hovertemplate=f"{name} %{{y:.1%}}<extra>ages %{{x}}</extra>")
        base_layout(fig, height=300, hovermode="x unified")
        fig.update_yaxes(tickformat=".0%")
        chart(fig)
        st.markdown('<p class="note">Close lines mean the gap in approvals mostly reflects a real difference '
                    'in risk. Ages 62+ are slightly under-predicted.</p>', unsafe_allow_html=True)

    st.markdown("### The trade-off: fewer age proxies, a fairer model, a little less accuracy")
    lda = pd.DataFrame(FAIR["lda"]).T
    nice = {"current model": "Current model", "- credit_history": "Without credit history",
            "- credit_history, emp_length": "Without history and employment",
            "- history, emp, accounts": "Without history, employment and accounts"}
    lda.index = [nice.get(i, i) for i in lda.index]
    pos = ["bottom right", "top left", "top left", "top left"][:len(lda)]
    fig = go.Figure(go.Scatter(x=lda["AUC"], y=lda["AIR 21-29"], mode="lines+markers+text",
                               text=lda.index, textposition=pos, cliponaxis=False, line=dict(color=BLUE, width=2),
                               marker=dict(size=10, color=BLUE, line=dict(color=SURFACE, width=2)),
                               customdata=lda["bad_rate_approved"],
                               hovertemplate="%{text}<br>AUC %{x:.3f}<br>ratio %{y:.2f}"
                                             "<br>bad rate %{customdata:.1%}<extra></extra>"))
    fig.add_hline(y=0.8, line=dict(color=MUTED, dash="dot", width=1), annotation_text="0.80 threshold",
                  annotation_position="bottom left", annotation_font=dict(color=MUTED, size=11))
    base_layout(fig, height=360, showlegend=False)
    fig.update_layout(margin=dict(l=8, r=40, t=28, b=8))
    fig.update_xaxes(title=dict(text="AUC (accuracy)", font=dict(color=MUTED)), autorange="reversed")
    fig.update_yaxes(title=dict(text="Approval ratio, ages 21–29", font=dict(color=MUTED)), range=[0.5, 0.95])
    chart(fig)
    st.markdown(f'<p class="note">The other inputs predict whether an applicant is 21–29 with AUC '
                f'{FAIR["proxy_auc_age_21_29"]:.3f}, so leaving age out does not make the model age-neutral. '
                f'Which point to choose is a business and compliance decision.</p>', unsafe_allow_html=True)


elif page == "Ask the model":
    st.markdown("# Ask the model")
    st.markdown('<p class="lede">A LangGraph assistant on a local language model. It answers only from '
                'tool results, so every number traces back to the model or the monitoring tables.</p>',
                unsafe_allow_html=True)

    @st.cache_data(ttl=30)
    def ollama_up():
        try:
            import urllib.request
            urllib.request.urlopen("http://localhost:11434/api/tags", timeout=0.5)
            return True
        except Exception:
            return False

    if not ollama_up():
        st.info("The assistant needs Ollama running on this machine, so it works when you run the app "
                "locally (brew services start ollama, then ollama pull qwen2.5:7b). "
                "Every other page works here.")
        st.stop()

    @st.cache_resource
    def get_agent():
        from src.agent import build_agent
        return build_agent()

    if "history" not in st.session_state:
        st.session_state.history, st.session_state.chat = [], []
    examples = ["Why was applicant 189317 declined?",
                "If applicant 189317 had a FICO of 720, would the decision change?",
                "Did anything drift in May 2024?"]
    cols = st.columns(len(examples))
    picked = next((q for c, q in zip(cols, examples) if c.button(q, width="stretch")), None)
    for role, text in st.session_state.chat:
        st.chat_message(role).markdown(text, unsafe_allow_html=True)
    q = st.chat_input("Ask about a decision, the model or drift") or picked
    if q:
        st.chat_message("user").markdown(q)
        with st.spinner("Checking the model"):
            try:
                from src.agent import ask
                hist, answer, new = ask(get_agent(), q, st.session_state.history, verbose=False)
                tools = [tc["name"] for m in new for tc in (getattr(m, "tool_calls", []) or [])]
                if tools:
                    answer += f'\n\n<span class="note">Sources: {", ".join(dict.fromkeys(tools))}</span>'
                st.session_state.history = hist
            except Exception as e:
                answer = f"The local model did not respond ({type(e).__name__}). Check that Ollama is running."
        st.chat_message("assistant").markdown(answer, unsafe_allow_html=True)
        st.session_state.chat += [("user", q), ("assistant", answer)]
