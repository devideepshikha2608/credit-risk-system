"""
Phase 3 - baseline logistic regression vs tuned LightGBM.

Run from the project root:  python src/train.py
Outputs: artifacts/logreg.joblib, artifacts/lgbm.txt, artifacts/lgbm_params.json,
         artifacts/metrics_phase3.json
"""
import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA, ART = Path("data/processed"), Path("artifacts")
ART.mkdir(exist_ok=True)
N_TRIALS = 30          # lower to 10 if your laptop is slow
SEED = 42

CATEGORICAL = ["channel", "home_ownership", "verification_status", "purpose", "term"]
NON_FEATURES = ["loan_id", "issue_d", "default", "age", "region", "split"]

# Business logic the model must respect: +1 = risk can only go up, -1 = only down
MONOTONE = {"fico": -1, "dti": 1, "inquiries_6m": 1, "delinq_2yrs": 1,
            "public_records": 1, "payment_to_income": 1, "loan_to_income": 1,
            "revol_util": 1, "credit_history_months": -1}


def metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    return {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4),
            "ks": round(float(np.max(tpr - fpr)), 4),
            "brier": round(brier_score_loss(y, p), 4),
            "log_loss": round(log_loss(y, p), 4),
            "mean_pred": round(float(np.mean(p)), 4), "default_rate": round(float(np.mean(y)), 4)}


df = pd.read_parquet(DATA / "features.parquet")
FEATURES = [c for c in df.columns if c not in NON_FEATURES]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
tr, va, te = (df[df["split"] == s] for s in ["train", "valid", "test"])
print(f"train {len(tr):,} | valid {len(va):,} | test {len(te):,} | {len(FEATURES)} features")

# ------------------------------------------------------------- 1. baseline
logreg = Pipeline([
    ("prep", ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])),
    ("clf", LogisticRegression(max_iter=2000, C=1.0)),
])
X_tr_lr = tr[FEATURES].astype({c: object for c in CATEGORICAL})
logreg.fit(X_tr_lr, tr["default"])
p_lr = logreg.predict_proba(te[FEATURES].astype({c: object for c in CATEGORICAL}))[:, 1]
joblib.dump(logreg, ART / "logreg.joblib")

# ------------------------------------------------------------- 2. LightGBM + Optuna
mono = [MONOTONE.get(f, 0) for f in FEATURES]
dtrain = lgb.Dataset(tr[FEATURES], tr["default"], free_raw_data=False,
                     params={"feature_pre_filter": False})  # lets Optuna vary min_child_samples
dvalid = lgb.Dataset(va[FEATURES], va["default"], reference=dtrain, free_raw_data=False)


def base_params(trial=None, p=None):
    p = p or {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 50, 1000, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10, log=True),
    }
    return {**p, "objective": "binary", "metric": "auc", "bagging_freq": 1,
            "monotone_constraints": mono, "monotone_constraints_method": "advanced",
            "seed": SEED, "verbose": -1}


def objective(trial):
    m = lgb.train(base_params(trial), dtrain, num_boost_round=3000, valid_sets=[dvalid],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    trial.set_user_attr("best_iter", m.best_iteration)
    return m.best_score["valid_0"]["auc"]


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

best = study.best_trial
print(f"\nBest valid AUC {best.value:.4f} after {best.user_attrs['best_iter']} trees")
print("Best params:", {k: round(v, 4) for k, v in best.params.items()})

final = lgb.train(base_params(p=best.params), dtrain,
                  num_boost_round=best.user_attrs["best_iter"])
final.save_model(str(ART / "lgbm.txt"))
json.dump({"params": best.params, "n_trees": best.user_attrs["best_iter"],
           "features": FEATURES, "categorical": CATEGORICAL, "monotone": MONOTONE},
          open(ART / "lgbm_params.json", "w"), indent=2)
p_gb = final.predict(te[FEATURES])

# ------------------------------------------------------------- 3. compare on TEST (2022)
truth = pd.read_parquet(DATA / "_truth.parquet").set_index("loan_id")["true_pd"]
p_oracle = truth.loc[te["loan_id"]].values

res = {"logreg": metrics(te["default"], p_lr),
       "lgbm": metrics(te["default"], p_gb),
       "oracle (ceiling)": metrics(te["default"], p_oracle)}
print("\nTEST set (2022, out-of-time):")
print(pd.DataFrame(res).T.to_string())
json.dump(res, open(ART / "metrics_phase3.json", "w"), indent=2)

imp = pd.Series(final.feature_importance("gain"), index=FEATURES)
print("\nTop 10 features by gain:")
print((imp / imp.sum()).sort_values(ascending=False).head(10).round(3).to_string())
