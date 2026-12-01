"""
Phase 5 - SHAP-based reason codes (adverse-action style).

Run from the project root:  python src/explain.py
Needs: artifacts/lgbm.txt, lgbm_params.json, scorecard.json
Outputs: artifacts/reason_codes_test.parquet, artifacts/global_importance.png,
         artifacts/reason_frequency.csv

SHAP values come from LightGBM's built-in TreeSHAP (predict(..., pred_contrib=True)):
exact Shapley values in log-odds space, natively handles categorical features.
For each applicant: base_value + sum(shap) = model log-odds  (checked below).
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

DATA, ART = Path("data/processed"), Path("artifacts")

# Several model features describe the same thing -> merge them into one reason.
GROUPS = {
    "fico": "credit_score",
    "credit_history_months": "credit_history",
    "revol_util": "revolving_util", "revol_util_missing": "revolving_util",
    "dti": "dti",
    "payment_to_income": "affordability", "loan_to_income": "affordability",
    "loan_amount": "affordability",
    "annual_income": "income", "log_income": "income",
    "emp_length": "employment", "emp_length_missing": "employment",
    "delinq_2yrs": "delinquency",
    "inquiries_6m": "inquiries",
    "public_records": "public_records",
    "open_accounts": "accounts", "total_accounts": "accounts", "open_to_total_acc": "accounts",
    "verification_status": "verification",
    "purpose": "purpose", "term": "term",
    "home_ownership": "housing", "channel": "channel",
}

# Plain-language reason text (style of Reg B adverse action notices) + the value to show
REASONS = {
    "credit_score":    ("Credit score too low",                         lambda r: f"FICO {r.fico:.0f}"),
    "credit_history":  ("Length of credit history insufficient",        lambda r: f"{r.credit_history_months/12:.1f} years"),
    "revolving_util":  ("Proportion of revolving balances to limits too high",
                        lambda r: "not reported" if pd.isna(r.revol_util) else f"{r.revol_util:.0f}% utilized"),
    "dti":             ("Debt-to-income ratio too high",                lambda r: f"DTI {r.dti:.1f}%"),
    "affordability":   ("Requested loan too large relative to income",  lambda r: f"payments {r.payment_to_income:.0%} of income"),
    "income":          ("Income insufficient for amount requested",     lambda r: f"${r.annual_income:,.0f}/yr"),
    "employment":      ("Length of employment",                         lambda r: "not reported" if pd.isna(r.emp_length) else f"{r.emp_length:.0f} year{'s' if r.emp_length != 1 else ''}"),
    "delinquency":     ("Delinquency on accounts in past 2 years",      lambda r: f"{r.delinq_2yrs:.0f} delinquencies"),
    "inquiries":       ("Too many recent credit inquiries",             lambda r: f"{r.inquiries_6m:.0f} in 6 months"),
    "public_records":  ("Derogatory public record",                     lambda r: f"{r.public_records:.0f} records"),
    "accounts":        ("Number or mix of credit accounts",             lambda r: f"{r.open_accounts:.0f} open of {r.total_accounts:.0f}"),
    "verification":    ("Unable to verify income",                      lambda r: str(r.verification_status)),
    "purpose":         ("Loan purpose",                                 lambda r: str(r.purpose)),
    "term":            ("Loan term requested",                          lambda r: f"{r.term} months"),
    "housing":         ("Housing status",                               lambda r: str(r.home_ownership)),
    "channel":         ("Application channel",                          lambda r: "unrecognised channel" if pd.isna(r.channel) else str(r.channel)),
}

meta = json.load(open(ART / "lgbm_params.json"))
FEATURES = meta["features"]
card = json.load(open(ART / "scorecard.json"))
model = lgb.Booster(model_file=str(ART / "lgbm.txt"))


def shap_frame(X: pd.DataFrame):
    """Returns (grouped SHAP per reason group, base value, raw per-feature SHAP)."""
    contrib = model.predict(X[FEATURES], pred_contrib=True)
    raw = pd.DataFrame(contrib[:, :-1], columns=FEATURES, index=X.index)
    base = contrib[0, -1]
    grouped = raw.T.groupby(pd.Series(GROUPS)).sum().T
    return grouped, base, raw


def reason_codes(X: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """Top-k reasons that pushed each applicant TOWARD default (positive SHAP only)."""
    grouped, _, _ = shap_frame(X)
    out = []
    for idx, row in grouped.iterrows():
        top = row[row > 0].sort_values(ascending=False).head(k)
        r = X.loc[idx]
        out.append([{"code": g, "reason": REASONS[g][0], "detail": REASONS[g][1](r),
                     "impact": round(float(v), 3)} for g, v in top.items()])
    return pd.Series(out, index=X.index, name="reasons")


def score_from_pd(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.round(card["offset"] + card["factor"] * np.log((1 - p) / p)).astype(int)


if __name__ == "__main__":
    df = pd.read_parquet(DATA / "features.parquet")
    te = df[df["split"] == "test"].copy()
    te["pd"] = model.predict(te[FEATURES])
    te["score"] = score_from_pd(te["pd"])
    te["decision"] = np.where(te["pd"] < card["cutoff_pd"], "approve", "decline")

    # ---- 1. additivity check: base + sum(SHAP) must equal the model's log-odds
    grouped, base, raw = shap_frame(te)
    logodds = np.log(te["pd"] / (1 - te["pd"]))
    err = np.abs(base + raw.sum(axis=1) - logodds).max()
    print(f"Base value (avg log-odds): {base:.3f}  -> PD {1/(1+np.exp(-base)):.3f}")
    print(f"Additivity check, max error: {err:.2e}  {'OK' if err < 1e-6 else 'FAIL'}")

    # ---- 2. direction sanity check (should agree with the monotone constraints)
    print("\nSHAP direction check (corr of feature value vs its SHAP):")
    for f, sign in meta["monotone"].items():
        c = np.corrcoef(te[f].fillna(te[f].median()), raw[f])[0, 1]
        ok = np.sign(c) == sign
        print(f"  {f:<22} expected {'+' if sign > 0 else '-'}  got {c:+.2f}  {'OK' if ok else 'CHECK'}")

    # ---- 3. reason codes for declined applicants
    declined = te[te["decision"] == "decline"]
    te.loc[declined.index, "reasons"] = reason_codes(declined)
    print(f"\nDeclined {len(declined):,} of {len(te):,} test applicants")

    examples = [declined["pd"].idxmax(),                                   # clearest decline
                (declined["pd"] - card["cutoff_pd"]).abs().idxmin(),       # borderline decline
                declined.index[len(declined) // 2]]                        # a typical one
    for i in examples:
        r = te.loc[i]
        print(f"\nApplicant {r.loan_id}: PD {r.pd:.1%}, score {r.score}, {r.decision.upper()}"
              f" (actual outcome: {'default' if r.default else 'repaid'})")
        for n, rc in enumerate(r.reasons, 1):
            print(f"  {n}. {rc['reason']} ({rc['detail']})  [+{rc['impact']}]")

    # ---- 4. which reasons are most common among declines
    first = pd.Series([r[0]["reason"] for r in te.loc[declined.index, "reasons"]])
    any4 = pd.Series([x["reason"] for r in te.loc[declined.index, "reasons"] for x in r])
    freq = pd.DataFrame({"primary_reason_%": first.value_counts(normalize=True),
                         "in_top4_%": any4.value_counts() / len(declined)}).fillna(0)
    freq = (freq * 100).round(1).sort_values("primary_reason_%", ascending=False)
    print("\nReason frequency among declines:")
    print(freq.to_string())
    freq.to_csv(ART / "reason_frequency.csv")

    # ---- 5. global importance (mean |SHAP|, grouped)
    imp = grouped.abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([REASONS[g][0][:45] for g in imp.index], imp.values, color="#3b6ea5")
    ax.set(xlabel="mean |SHAP| (log-odds)", title="Global importance - test 2022")
    fig.tight_layout(); fig.savefig(ART / "global_importance.png", dpi=150)

    # ---- 6. save for the API / agent
    save = te[["loan_id", "issue_d", "default", "pd", "score", "decision"]].copy()
    save["reasons"] = te["reasons"].apply(lambda r: json.dumps(r) if isinstance(r, list) else None)
    save.to_parquet(ART / "reason_codes_test.parquet", index=False)
    print("\nSaved artifacts/reason_codes_test.parquet, global_importance.png, reason_frequency.csv")
