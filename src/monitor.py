"""
Phase 6 - drift monitoring over the 2023-2024 "production" months.

Run from the project root:  python src/monitor.py
Needs: artifacts/lgbm.txt, lgbm_params.json, scorecard.json
Outputs: artifacts/monitoring.duckdb   (tables: feature_drift, score_drift, performance)
         artifacts/drift_dashboard.png

Reference = training data (2018-2020), the population the model was built on.
Each production month is compared against it.

Thresholds (industry convention):
  PSI  < 0.10 green | 0.10-0.25 amber | > 0.25 red
  missing-rate change vs reference  > 5 points -> red
  calibration gap |mean PD - actual default rate| > 3 points -> red
"""
import json
import duckdb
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
FEATURES, CATEGORICAL = meta["features"], meta["categorical"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
model = lgb.Booster(model_file=str(ART / "lgbm.txt"))
EPS = 1e-4


def status(psi):
    return "red" if psi > 0.25 else "amber" if psi > 0.10 else "green"


def psi_from_shares(ref, cur):
    ref, cur = np.maximum(ref, EPS), np.maximum(cur, EPS)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def numeric_bins(ref: pd.Series, n=10):
    """Decile edges from the reference; missing values get their own bin."""
    edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, n + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def shares_numeric(x: pd.Series, edges):
    counts = np.histogram(x.dropna(), edges)[0]
    return np.append(counts, x.isna().sum()) / len(x)


def shares_categorical(x: pd.Series, levels):
    v = x.astype(object).where(x.notna(), "__missing__")
    return np.array([(v == lvl).mean() for lvl in list(levels) + ["__missing__"]])


df = pd.read_parquet(DATA / "features.parquet")
df["pd"] = model.predict(df[FEATURES])
ref = df[df["split"] == "train"]
prod = df[df["split"] == "production"].copy()
prod["month"] = prod["issue_d"].dt.strftime("%Y-%m")
card = json.load(open(ART / "scorecard.json"))

# ------------------------------------------------- reference profiles (computed once)
ref_profile = {}
for f in NUMERIC:
    e = numeric_bins(ref[f])
    ref_profile[f] = ("num", e, shares_numeric(ref[f], e))
for f in CATEGORICAL:
    lv = ref[f].cat.categories
    ref_profile[f] = ("cat", lv, shares_categorical(ref[f], lv))
score_edges = numeric_bins(ref["pd"])
score_ref = shares_numeric(ref["pd"], score_edges)
ref_missing = ref[FEATURES].isna().mean()

# ------------------------------------------------- monthly checks
feat_rows, score_rows, perf_rows = [], [], []
for month, g in prod.groupby("month"):
    for f, (kind, bins, r) in ref_profile.items():
        c = shares_numeric(g[f], bins) if kind == "num" else shares_categorical(g[f], bins)
        psi = psi_from_shares(r, c)
        miss_delta = float(g[f].isna().mean() - ref_missing[f])
        st = "red" if abs(miss_delta) > 0.05 else status(psi)
        feat_rows.append({"month": month, "feature": f, "psi": round(psi, 4),
                          "missing_rate": round(float(g[f].isna().mean()), 4),
                          "missing_delta": round(miss_delta, 4), "status": st})

    psi_s = psi_from_shares(score_ref, shares_numeric(g["pd"], score_edges))
    score_rows.append({"month": month, "n": len(g), "score_psi": round(psi_s, 4),
                       "mean_pd": round(g["pd"].mean(), 4),
                       "approval_rate": round(float((g["pd"] < card["cutoff_pd"]).mean()), 4),
                       "status": status(psi_s)})

    # Outcomes: in real life these arrive 12-24 months later. Here we have them, so we
    # report them, but in practice this table fills in with a lag.
    gap = g["pd"].mean() - g["default"].mean()
    perf_rows.append({"month": month, "auc": round(roc_auc_score(g["default"], g["pd"]), 4),
                      "mean_pd": round(g["pd"].mean(), 4),
                      "default_rate": round(g["default"].mean(), 4),
                      "calibration_gap": round(gap, 4),
                      "status": "red" if abs(gap) > 0.03 else "amber" if abs(gap) > 0.015 else "green"})

feat, score, perf = map(pd.DataFrame, [feat_rows, score_rows, perf_rows])

# ------------------------------------------------- store for the API / agent
con = duckdb.connect(str(ART / "monitoring.duckdb"))
for name, t in {"feature_drift": feat, "score_drift": score, "performance": perf}.items():
    con.register("tmp", t)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp")
    con.unregister("tmp")
con.close()

# ------------------------------------------------- report
pd.set_option("display.width", 140)
print("SCORE DRIFT + PERFORMANCE by month (reference = train 2018-2020)")
report = score[["month", "n", "score_psi", "status", "approval_rate"]].merge(
    perf[["month", "auc", "mean_pd", "default_rate", "calibration_gap", "status"]],
    on="month", suffixes=("_psi", "_calib"))
print(report.to_string(index=False))

print("\nFEATURE ALERTS (amber/red), months affected:")
alerts = feat[feat["status"] != "green"]
summary = (alerts.groupby(["feature", "status"])
           .agg(months=("month", "count"), first=("month", "min"), last=("month", "max"),
                max_psi=("psi", "max"), max_missing_delta=("missing_delta", "max"))
           .reset_index().sort_values(["status", "months"], ascending=[False, False]))
print(summary.to_string(index=False) if len(summary) else "  none")

print("\nPLANTED EVENTS - were they detected?")
def flagged(f, months):
    s = feat[(feat.feature == f) & (feat.month.isin(months))]
    return f"{(s.status != 'green').sum()}/{len(s)} months flagged, max PSI {s.psi.max():.3f}, max missing delta {s.missing_delta.max():+.3f}"
y23 = [f"2023-{m:02d}" for m in range(1, 13)]; y24 = [f"2024-{m:02d}" for m in range(1, 13)]
bug = ["2024-04", "2024-05", "2024-06"]
print(f"  Broker channel (unseen category -> missing): channel  {flagged('channel', y23 + y24)}")
print(f"  Broker applicants -> lower FICO:            fico     {flagged('fico', y23 + y24)}")
print(f"  Broker applicants -> more inquiries:        inquiries_6m {flagged('inquiries_6m', y23 + y24)}")
print(f"  Wage inflation +25%:                        log_income {flagged('log_income', y23 + y24)}")
print(f"  revol_util pipeline bug (Apr-Jun 2024):     revol_util {flagged('revol_util', bug)}")
print(f"  Concept drift (rates/broker risk):          calibration gap red in "
      f"{(perf.status == 'red').sum()}/{len(perf)} months, worst {perf.calibration_gap.min():+.3f}")

# ------------------------------------------------- dashboard
fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
m = score["month"]
ax[0].plot(m, score["score_psi"], "o-", label="score PSI")
for f in ["fico", "inquiries_6m", "log_income", "revol_util", "channel"]:
    s = feat[feat.feature == f]
    ax[0].plot(s["month"], s["psi"], ".-", alpha=0.8, label=f)
ax[0].axhline(0.10, ls="--", c="orange"); ax[0].axhline(0.25, ls="--", c="red")
ax[0].set_yscale("log"); ax[0].set_ylim(1e-3, 10)
ax[0].set(ylabel="PSI vs train (log scale)", title="Population stability (dashed: 0.10 amber, 0.25 red)"); ax[0].legend(ncol=3, fontsize=8)
for f in ["revol_util", "channel"]:
    s = feat[feat.feature == f]
    ax[1].plot(s["month"], s["missing_rate"], "o-", label=f)
ax[1].set(ylabel="missing rate", title="Data quality"); ax[1].legend()
ax[2].plot(m, perf["mean_pd"], "o-", label="mean predicted PD")
ax[2].plot(m, perf["default_rate"], "s-", label="actual default rate")
ax2 = ax[2].twinx(); ax2.plot(m, perf["auc"], "^:", c="grey", label="AUC"); ax2.set_ylabel("AUC")
ax[2].set(ylabel="rate", title="Performance (needs outcome data - lags in practice)")
ax[2].legend(loc="upper left"); ax2.legend(loc="lower right")
plt.setp(ax[2].get_xticklabels(), rotation=90, fontsize=8)
fig.tight_layout(); fig.savefig(ART / "drift_dashboard.png", dpi=130)
print("\nSaved artifacts/monitoring.duckdb and drift_dashboard.png")
