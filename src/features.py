"""
Phase 2 - feature engineering + out-of-time split.

Run from the project root:  python src/features.py

Split plan (by issue date, never random):
  train       2018-01 .. 2020-12   fit the model
  valid       2021-01 .. 2021-12   early stopping + calibration
  test        2022-01 .. 2022-12   final, untouched evaluation
  production  2023-01 .. 2024-12   scored month by month for drift monitoring
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data/processed")

# ---- columns deliberately NOT used as model inputs ----------------------------
EXCLUDE = {
    "loan_id": "identifier",
    "issue_d": "date - used only for splitting",
    "default": "target",
    "grade": "output of the lender's existing risk model -> circular",
    "int_rate": "priced from grade + macro base rate -> circular and time-dependent",
    "age": "protected under ECOA; kept aside for fairness checks only",
    "region": "geographic proxy risk (redlining); kept aside for fairness checks only",
}

CATEGORICAL = ["channel", "home_ownership", "verification_status", "purpose", "term"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same function is used in training AND in the API, so features never diverge."""
    X = pd.DataFrame(index=df.index)

    # raw numeric inputs
    for c in ["annual_income", "emp_length", "fico", "credit_history_months",
              "open_accounts", "total_accounts", "delinq_2yrs", "inquiries_6m",
              "public_records", "revol_util", "dti", "loan_amount"]:
        X[c] = df[c].astype(float)

    # engineered features
    X["log_income"] = np.log(df["annual_income"])
    X["loan_to_income"] = df["loan_amount"] / df["annual_income"]
    X["payment_to_income"] = df["installment"] * 12 / df["annual_income"]
    X["open_to_total_acc"] = df["open_accounts"] / df["total_accounts"]
    X["emp_length_missing"] = df["emp_length"].isna().astype(int)
    X["revol_util_missing"] = df["revol_util"].isna().astype(int)

    # categoricals (LightGBM handles pandas 'category' natively)
    for c in CATEGORICAL:
        X[c] = df[c].astype(str).astype("category")
    return X


def assign_split(issue_d: pd.Series) -> pd.Series:
    y = issue_d.dt.year
    return pd.Series(np.select([y <= 2020, y == 2021, y == 2022],
                               ["train", "valid", "test"], "production"),
                     index=issue_d.index)


if __name__ == "__main__":
    df = pd.read_parquet(DATA / "loans.parquet")
    X = build_features(df)
    out = pd.concat([df[["loan_id", "issue_d", "default", "age", "region"]], X], axis=1)
    out["split"] = assign_split(df["issue_d"])

    # lock category levels to what training saw, so test/prod encode identically.
    # Levels never seen in training (e.g. 'broker' from 2023) become NaN -> the
    # model treats them as missing. Drift monitoring must flag this.
    unseen = {}
    for c in CATEGORICAL:
        vals = out[c].astype(str)
        levels = sorted(vals[out["split"] == "train"].unique())
        unseen[c] = sorted(set(vals) - set(levels))
        out[c] = pd.Categorical(vals.where(vals.isin(levels)), categories=levels)

    out.to_parquet(DATA / "features.parquet", index=False)

    feats = list(X.columns)
    print(f"{len(feats)} model features:")
    print("  numeric:    ", [f for f in feats if f not in CATEGORICAL])
    print("  categorical:", CATEGORICAL)
    print("\nExcluded on purpose:")
    for k, v in EXCLUDE.items():
        print(f"  {k:<10} {v}")

    print("\nSplit summary:")
    s = out.groupby("split", sort=False).agg(
        start=("issue_d", "min"), end=("issue_d", "max"),
        n=("default", "size"), default_rate=("default", "mean"))
    s["start"] = s["start"].dt.strftime("%Y-%m"); s["end"] = s["end"].dt.strftime("%Y-%m")
    print(s.round(3).to_string())

    print("\nMissing values (share) in model features:")
    print(X.isna().mean()[lambda x: x > 0].round(3).to_string())

    print("\nCategory levels unseen in training:", {k: v for k, v in unseen.items() if v} or "none")
    print("\nSaved data/processed/features.parquet")
