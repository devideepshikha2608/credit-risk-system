"""
Phase 4 - probability calibration, scorecard scaling, approval cut-off.

Run from the project root:  python src/calibrate.py
Needs: artifacts/lgbm.txt from Phase 3.
Outputs: artifacts/calibrator.joblib, artifacts/scorecard.json,
         artifacts/reliability.png, artifacts/metrics_phase4.json
"""
import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

DATA, ART = Path("data/processed"), Path("artifacts")
meta = json.load(open(ART / "lgbm_params.json"))
FEATURES = meta["features"]
model = lgb.Booster(model_file=str(ART / "lgbm.txt"))

df = pd.read_parquet(DATA / "features.parquet")
loans = pd.read_parquet(DATA / "loans.parquet", columns=["loan_id", "int_rate"])
truth = pd.read_parquet(DATA / "_truth.parquet")
df = df.merge(loans, on="loan_id").merge(truth, on="loan_id")
va, te = df[df["split"] == "valid"].copy(), df[df["split"] == "test"].copy()
va["raw"], te["raw"] = model.predict(va[FEATURES]), model.predict(te[FEATURES])


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def ece(y, p, bins=10):
    """Expected calibration error: weighted gap between predicted and actual per decile."""
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q")
    return float((g.size() / len(p) * (g["p"].mean() - g["y"].mean()).abs()).sum())


# ---------------------------------------------------------- 1. fit calibrators on VALID (2021)
platt = LogisticRegression(C=1e6).fit(logit(va["raw"]), va["default"])
iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(va["raw"], va["default"])

cands = {"uncalibrated": te["raw"].values,
         "platt": platt.predict_proba(logit(te["raw"]))[:, 1],
         "isotonic": iso.predict(te["raw"])}

# ---------------------------------------------------------- 2. compare on TEST (2022)
rows = {}
for name, p in cands.items():
    rows[name] = {"auc": roc_auc_score(te["default"], p),
                  "brier": brier_score_loss(te["default"], p),
                  "log_loss": log_loss(te["default"], p),
                  "ece": ece(te["default"].values, p),
                  "mae_vs_true_pd": float(np.mean(np.abs(p - te["true_pd"]))),
                  "mean_pred": float(p.mean())}
res = pd.DataFrame(rows).T
res["default_rate"] = te["default"].mean()
print("TEST set (2022) - calibrators fitted on 2021:")
print(res.round(4).to_string())

# keep a calibrator only if it actually improves Brier on the out-of-time test
best = res["brier"].idxmin()
calibrator = {"platt": platt, "isotonic": iso}.get(best)
print(f"\nChosen: {best}")
joblib.dump({"method": best, "model": calibrator}, ART / "calibrator.joblib")
te["pd"] = cands[best]

# ---------------------------------------------------------- 3. reliability diagram
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 0.8], [0, 0.8], "--", color="grey", lw=1, label="perfect")
for name, p in cands.items():
    q = pd.qcut(p, 15, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": te["default"], "p": p, "q": q}).groupby("q").mean()
    ax.plot(g["p"], g["y"], "o-", ms=4, label=f"{name} (ECE {rows[name]['ece']:.3f})")
ax.set(xlabel="Predicted PD", ylabel="Observed default rate",
       title="Reliability diagram - test 2022")
ax.legend(); fig.tight_layout(); fig.savefig(ART / "reliability.png", dpi=150)

# ---------------------------------------------------------- 4. scorecard scaling
# Points-to-double-odds scaling. Anchor: 600 points = 5:1 good:bad odds (PD ~17%, close to
# this portfolio's average); every 20 points doubles the odds. Prime lenders often anchor at 50:1.
BASE_SCORE, BASE_ODDS, PDO = 600, 5, 20
factor = PDO / np.log(2)
offset = BASE_SCORE - factor * np.log(BASE_ODDS)


def to_score(pd_):
    pd_ = np.clip(pd_, 1e-4, 1 - 1e-4)
    return np.round(offset + factor * np.log((1 - pd_) / pd_)).astype(int)


te["score"] = to_score(te["pd"])

# ---------------------------------------------------------- 5. profit-based cut-off
# Simple unit economics (state these assumptions in your README):
#   good loan earns ~ int_rate x average balance (~55% of amount) x term years - 2% cost of funds/yr
#   bad loan loses  LGD 60% of the amount
LGD = 0.60


def profit(d):
    yrs = d["term"].astype(int) / 12
    gain = d["loan_amount"] * 0.55 * yrs * (d["int_rate"] / 100 - 0.02)
    loss = d["loan_amount"] * LGD
    return np.where(d["default"] == 1, -loss, gain)


va["pd"] = {"uncalibrated": va["raw"],
                       "platt": platt.predict_proba(logit(va["raw"]))[:, 1],
                       "isotonic": iso.predict(va["raw"])}[best]
va["profit"], te["profit"] = profit(va), profit(te)

grid = np.arange(0.05, 0.60, 0.01)
curve = [(c, va.loc[va["pd"] < c, "profit"].sum()) for c in grid]
cutoff = float(max(curve, key=lambda x: x[1])[0])

approved = te["pd"] < cutoff
summary = {
    "cutoff_pd": round(cutoff, 2),
    "cutoff_score": int(to_score(np.array([cutoff]))[0]),
    "approval_rate": round(float(approved.mean()), 3),
    "bad_rate_approved": round(float(te.loc[approved, "default"].mean()), 3),
    "bad_rate_declined": round(float(te.loc[~approved, "default"].mean()), 3),
    "profit_approve_all_$M": round(te["profit"].sum() / 1e6, 1),
    "profit_with_model_$M": round(te.loc[approved, "profit"].sum() / 1e6, 1),
}
print("\nApproval policy (cut-off chosen on 2021, applied to 2022):")
for k, v in summary.items():
    print(f"  {k:<24} {v}")

print("\nScore deciles on test (rank-ordering + calibration check):")
bands = pd.qcut(te["score"], 10, duplicates="drop")
print(te.groupby(bands, observed=True).agg(n=("default", "size"),
      mean_pd=("pd", "mean"), actual_bad_rate=("default", "mean")).round(3).to_string())

json.dump({"base_score": BASE_SCORE, "base_odds": BASE_ODDS, "pdo": PDO,
           "factor": factor, "offset": offset, "cutoff_pd": cutoff,
           "calibration": best}, open(ART / "scorecard.json", "w"), indent=2)
json.dump({"calibration": res.round(4).to_dict("index"), "policy": summary},
          open(ART / "metrics_phase4.json", "w"), indent=2)
print("\nSaved artifacts/calibrator.joblib, scorecard.json, reliability.png")
