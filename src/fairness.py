"""
Phase 10 - fair-lending review.

Run from the project root:  python src/fairness.py
Needs: artifacts/lgbm.txt, lgbm_params.json, scorecard.json
Outputs: artifacts/fairness_report.json, artifacts/fairness.png

`age` and `region` were never model inputs (Phase 2). Here we use them only to test
whether the model's decisions differ across groups, and why.

Checks
  1. Adverse impact ratio (AIR): group approval rate / reference-group approval rate.
     Below 0.80 (the "four-fifths rule") is a common flag for further review.
  2. Error-rate balance: approval rate among borrowers who actually REPAID
     (qualified applicants turned away) and among those who DEFAULTED.
  3. Calibration by group: is a 20% PD equally accurate for every group?
  4. Proxy analysis: can the model inputs predict age? Which ones carry it?
  5. Less discriminatory alternatives (LDA): retrain without age-proxy features and
     compare accuracy lost vs disparity removed, at the same overall approval rate.

This is a statistical screen, not a legal conclusion.
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score

DATA, ART = Path("data/processed"), Path("artifacts")
meta = json.load(open(ART / "lgbm_params.json"))
FEATURES, MONO = meta["features"], meta["monotone"]
card = json.load(open(ART / "scorecard.json"))
CUT = card["cutoff_pd"]
model = lgb.Booster(model_file=str(ART / "lgbm.txt"))

df = pd.read_parquet(DATA / "features.parquet")
df["pd"] = model.predict(df[FEATURES])
df["approve"] = (df["pd"] < CUT).astype(int)
df["age_band"] = pd.cut(df["age"], [0, 29, 39, 49, 61, 200],
                        labels=["21-29", "30-39", "40-49", "50-61", "62+"]).astype(str)
te = df[df["split"] == "test"].copy()


def group_table(d, col, ref):
    g = d.groupby(col).apply(lambda x: pd.Series({
        "n": len(x),
        "approval_rate": x["approve"].mean(),
        "mean_pd": x["pd"].mean(),
        "actual_default": x["default"].mean(),
        "approve_if_repaid": x.loc[x["default"] == 0, "approve"].mean(),
        "approve_if_defaulted": x.loc[x["default"] == 1, "approve"].mean(),
    }), include_groups=False)
    g["calib_gap"] = g["mean_pd"] - g["actual_default"]
    g["AIR"] = g["approval_rate"] / g.loc[ref, "approval_rate"]
    g["flag"] = np.where(g["AIR"] < 0.8, "REVIEW", "")
    return g


pd.set_option("display.width", 150)
report = {}
print(f"Test set 2022, cut-off PD {CUT:.2f}. Reference groups: age 40-49, region Midwest\n")
for col, ref in [("age_band", "40-49"), ("region", "Midwest")]:
    t = group_table(te, col, ref)
    report[col] = t.round(4).to_dict("index")
    print(f"--- {col} ---")
    print(t.round(3).to_string(), "\n")

# ---------------------------------------------------------------- 4. proxy analysis
print("--- Proxy analysis: how strongly does each input track age? ---")
num = [f for f in FEATURES if f not in meta["categorical"]]
corr = te[num].corrwith(te["age"]).abs().sort_values(ascending=False).head(6)
print("abs correlation with age:\n" + corr.round(3).to_string())

young = (te["age"] <= 29).astype(int)
proxy = lgb.train({"objective": "binary", "verbose": -1, "seed": 0, "num_leaves": 15},
                  lgb.Dataset(te[FEATURES].iloc[:30000], young.iloc[:30000]), 200)
proxy_auc = roc_auc_score(young.iloc[30000:], proxy.predict(te[FEATURES].iloc[30000:]))
print(f"\nInputs predict 'age 21-29' with AUC {proxy_auc:.3f}  (0.5 = no information)")

contrib = model.predict(te[FEATURES], pred_contrib=True)[:, :-1]
shap_ch = pd.Series(contrib[:, FEATURES.index("credit_history_months")], index=te.index)
print("\nMean SHAP of credit_history_months by age band (+ = pushes toward decline):")
print(shap_ch.groupby(te["age_band"]).mean().round(3).to_string())

# ---------------------------------------------------------------- 5. LDA search
# Retrain with the same hyper-parameters minus candidate age proxies, then hold the overall
# approval rate fixed so each candidate is compared on equal terms.
print("\n--- Less discriminatory alternatives (same approval rate for all) ---")
tr = df[df["split"] == "train"]
CANDIDATES = {
    "current model": [],
    "- credit_history": ["credit_history_months"],
    "- credit_history, emp_length": ["credit_history_months", "emp_length", "emp_length_missing"],
    "- history, emp, accounts": ["credit_history_months", "emp_length", "emp_length_missing",
                                 "total_accounts", "open_accounts", "open_to_total_acc"],
}
target_rate = te["approve"].mean()
rows = []
for name, drop in CANDIDATES.items():
    if drop:
        feats = [f for f in FEATURES if f not in drop]
        params = {**meta["params"], "objective": "binary", "bagging_freq": 1, "seed": 42,
                  "verbose": -1, "monotone_constraints": [MONO.get(f, 0) for f in feats],
                  "monotone_constraints_method": "advanced"}
        m = lgb.train(params, lgb.Dataset(tr[feats], tr["default"]), meta["n_trees"])
        p = m.predict(te[feats])
    else:
        p = te["pd"].values
    appr = (p < np.quantile(p, target_rate)).astype(int)
    ar = pd.Series(appr, index=te.index).groupby(te["age_band"]).mean()
    rows.append({"model": name, "AUC": roc_auc_score(te["default"], p),
                 "bad_rate_approved": te["default"][appr == 1].mean(),
                 **{f"AIR {b}": ar[b] / ar["40-49"] for b in ["21-29", "30-39", "50-61", "62+"]}})
lda = pd.DataFrame(rows).set_index("model")
print(lda.round(3).to_string())
report["lda"] = lda.round(4).to_dict("index")
report["proxy_auc_age_21_29"] = round(proxy_auc, 4)

# ---------------------------------------------------------------- chart
a = pd.DataFrame(report["age_band"]).T
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(a.index, a["AIR"], color=["#c0504d" if v < 0.8 else "#3b6ea5" for v in a["AIR"]])
ax[0].axhline(0.8, ls="--", c="grey"); ax[0].set(title="Adverse impact ratio by age (ref 40-49)", ylim=(0, 1.15))
ax[1].plot(a.index, a["mean_pd"], "o-", label="mean predicted PD")
ax[1].plot(a.index, a["actual_default"], "s-", label="actual default rate")
ax[1].set(title="Calibration by age band"); ax[1].legend()
fig.tight_layout(); fig.savefig(ART / "fairness.png", dpi=140)
json.dump(report, open(ART / "fairness_report.json", "w"), indent=2, default=float)
print("\nSaved artifacts/fairness_report.json and fairness.png")
