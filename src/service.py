"""
Phase 7 - service layer: all business logic in one place.
The FastAPI app (api.py) and the LangGraph agent (Phase 8) both call these functions,
so the API and the agent can never disagree.
"""
import json
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import lightgbm as lgb

from src.features import build_features
from src.explain import reason_codes, score_from_pd, shap_frame, REASONS, GROUPS

ART = Path("artifacts")
MODEL_VERSION = "lgbm-v1-train2018_2020"


@lru_cache
def _load():
    model = lgb.Booster(model_file=str(ART / "lgbm.txt"))
    meta = json.load(open(ART / "lgbm_params.json"))
    card = json.load(open(ART / "scorecard.json"))
    # category levels the model was trained on (stored inside the LightGBM model file)
    levels = dict(zip(meta["categorical"], model.pandas_categorical))
    return model, meta, card, levels


def score_applicant(app: dict) -> dict:
    """Score one raw application -> PD, score, decision, reason codes, warnings."""
    model, meta, card, levels = _load()
    raw = pd.DataFrame([app])
    X = build_features(raw)

    warnings = []
    for c, lv in levels.items():
        val = str(raw[c].iloc[0])
        if val not in [str(x) for x in lv]:
            warnings.append(f"{c}='{val}' was never seen in training; treated as missing")
        X[c] = pd.Categorical(X[c].astype(str).where(X[c].astype(str).isin([str(x) for x in lv])),
                              categories=lv)

    pd_ = float(model.predict(X[meta["features"]])[0])
    decision = "approve" if pd_ < card["cutoff_pd"] else "decline"
    reasons = reason_codes(X, k=4).iloc[0]
    return {
        "pd": round(pd_, 4),
        "score": int(score_from_pd(np.array([pd_]))[0]),
        "decision": decision,
        "cutoff_pd": round(card["cutoff_pd"], 2),
        "reason_codes": reasons if decision == "decline" else [],
        "top_risk_factors": reasons,           # also useful for approved applicants
        "warnings": warnings,
        "model_version": MODEL_VERSION,
    }


def what_if(app: dict, changes: dict) -> dict:
    """Re-score after changing some inputs (e.g. {'dti': 15})."""
    before = score_applicant(app)
    after = score_applicant({**app, **changes})
    return {"changes": changes,
            "before": {k: before[k] for k in ["pd", "score", "decision"]},
            "after": {k: after[k] for k in ["pd", "score", "decision"]},
            "after_reason_codes": after["reason_codes"]}


@lru_cache
def _test_scored():
    return pd.read_parquet(ART / "reason_codes_test.parquet").set_index("loan_id")


@lru_cache
def _raw_loans():
    return pd.read_parquet("data/processed/loans.parquet").set_index("loan_id")


def get_applicant(loan_id: int) -> dict:
    """Stored decision + reasons for a 2022 test applicant, plus their raw application."""
    t = _test_scored()
    if loan_id not in t.index:
        return {"error": f"loan_id {loan_id} not in the 2022 test set "
                         f"(valid range {t.index.min()}-{t.index.max()})"}
    r = t.loc[loan_id]
    app = _raw_loans().loc[loan_id]
    keep = ["annual_income", "emp_length", "home_ownership", "verification_status", "fico",
            "credit_history_months", "open_accounts", "total_accounts", "delinq_2yrs",
            "inquiries_6m", "public_records", "revol_util", "dti", "purpose", "loan_amount",
            "term", "installment", "channel"]
    application = {k: (None if pd.isna(app[k]) else (app[k].item() if hasattr(app[k], "item") else app[k]))
                   for k in keep}
    return {"loan_id": int(loan_id), "pd": round(float(r["pd"]), 4), "score": int(r["score"]),
            "decision": r["decision"], "actual_outcome": "default" if r["default"] else "repaid",
            "reason_codes": json.loads(r["reasons"]) if isinstance(r["reasons"], str) else [],
            "application": application}


def _query(sql: str, params=None) -> pd.DataFrame:
    with duckdb.connect(str(ART / "monitoring.duckdb"), read_only=True) as con:
        return con.execute(sql, params or []).df()


def drift_report(month: str) -> dict:
    """Score PSI, calibration and non-green feature alerts for one month (YYYY-MM)."""
    s = _query("SELECT * FROM score_drift WHERE month = ?", [month])
    if s.empty:
        months = _query("SELECT min(month) a, max(month) b FROM score_drift").iloc[0]
        return {"error": f"no data for {month}; available {months.a} to {months.b}"}
    p = _query("SELECT * FROM performance WHERE month = ?", [month])
    f = _query("SELECT feature, psi, missing_delta, status FROM feature_drift "
               "WHERE month = ? AND status <> 'green' ORDER BY psi DESC", [month])
    return {"month": month,
            "score": s.drop(columns="month").iloc[0].to_dict(),
            "performance": p.drop(columns="month").iloc[0].to_dict(),
            "feature_alerts": f.to_dict("records")}


def drift_trend(feature: str = "score") -> list:
    """Monthly PSI series for a feature ('score' for the model score)."""
    if feature == "score":
        return _query("SELECT month, score_psi AS psi, status FROM score_drift ORDER BY month").to_dict("records")
    return _query("SELECT month, psi, missing_rate, status FROM feature_drift "
                  "WHERE feature = ? ORDER BY month", [feature]).to_dict("records")


def model_performance() -> dict:
    """Development metrics from Phases 3-4 + latest production calibration."""
    m3 = json.load(open(ART / "metrics_phase3.json"))
    m4 = json.load(open(ART / "metrics_phase4.json"))
    latest = _query("SELECT * FROM performance ORDER BY month DESC LIMIT 3").to_dict("records")
    return {"test_2022": m3, "calibration_2022": m4["calibration"],
            "approval_policy": m4["policy"], "latest_production_months": latest}


def global_importance(top_n: int = 10) -> list:
    """Mean |SHAP| by reason group on the 2022 test set."""
    model, meta, _, _ = _load()
    te = pd.read_parquet("data/processed/features.parquet").query("split == 'test'")
    grouped, _, _ = shap_frame(te.sample(5000, random_state=0))
    imp = grouped.abs().mean().sort_values(ascending=False).head(top_n)
    return [{"factor": REASONS[g][0], "mean_abs_shap": round(float(v), 4)} for g, v in imp.items()]
