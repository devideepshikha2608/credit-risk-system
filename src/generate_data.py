"""
Synthetic consumer-loan dataset for the credit risk system project.

Creates ~360k personal loans issued Jan 2018 - Dec 2024 with application-time
features, a binary default target, and DELIBERATELY INJECTED drift so the
monitoring layer has real events to detect:

  1. 2020-04 .. 2020-12  Macro shock (pandemic-style): unemployment spikes,
                         defaults rise for the same applicant profile (concept drift).
  2. 2022-07 onward      Rate hikes: base interest rate climbs ~4 points;
                         high-DTI borrowers default more (concept drift).
  3. 2023-01 onward      New "broker" channel ramps from 0% to ~55% of volume,
                         bringing lower-FICO, higher-inquiry applicants (covariate drift)
                         plus risk the features do not capture (concept drift).
  4. 2023-01 onward      Wage inflation: reported income shifts up ~25% (covariate drift).
  5. 2024-01 onward      Labour-market slowdown: unemployment 4.5% -> 7.5%,
                         defaults rise for the same applicant profile (concept drift).
  6. 2024-04 .. 2024-06  Data-quality bug: revol_util missing for ~40% of rows
                         (pipeline drift, should trigger a missing-rate alert).

Outputs
  data/processed/loans.parquet      - modelling data (features + target)
  data/processed/_truth.parquet     - true default probability per loan
                                      (NEVER use as a feature; only for checking calibration)
  data/processed/macro.parquet      - monthly unemployment + base rate series

Usage:  python src/generate_data.py            (from the project root)
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 1. timeline
months = pd.date_range("2018-01-01", "2024-12-01", freq="MS")
t = np.arange(len(months))

# monthly volume grows over time, dips during the 2020 shock
volume = (3200 + 25 * t).astype(float)
shock = (months >= "2020-04-01") & (months <= "2020-12-01")
volume[shock] *= 0.6
volume = rng.poisson(volume)

# macro series
unemp = 4.0 + 0.1 * np.sin(t / 6)
unemp[shock] = np.linspace(12.0, 7.0, shock.sum())
recovery = (months > "2020-12-01") & (months <= "2021-12-01")
unemp[recovery] = np.linspace(6.5, 4.2, recovery.sum())
slowdown = months >= "2024-01-01"                                  # 2024 labour-market slowdown
unemp[slowdown] = np.linspace(4.5, 7.5, slowdown.sum())

base_rate = np.full(len(months), 2.0)
base_rate[months >= "2020-03-01"] = 0.25
hike = months >= "2022-03-01"
base_rate[hike] = np.minimum(0.25 + 0.45 * np.arange(hike.sum()), 5.25)

macro = pd.DataFrame({"month": months, "unemployment_rate": unemp.round(2),
                      "base_rate": base_rate.round(2), "n_loans": volume})

issue_idx = np.repeat(t, volume)
n = len(issue_idx)
issue_d = months[issue_idx]
m_unemp = unemp[issue_idx]
m_rate = base_rate[issue_idx]
print(f"Generating {n:,} loans")


# ---------------------------------------------------------------- 2. channel
# broker share ramps 0% -> 35% across 2023, stays there in 2024
broker_share = np.clip((months - pd.Timestamp("2023-01-01")).days / 365, 0, 1) * 0.35
p_broker = broker_share[issue_idx]
u = rng.random(n)
channel = np.where(u < p_broker, "broker",
                   np.where(u < p_broker + (1 - p_broker) * 0.65, "online", "branch"))
is_broker = channel == "broker"


# ---------------------------------------------------------------- 3. borrower
# latent credit quality drives several correlated features
quality = rng.normal(0, 1, n) - 0.6 * is_broker

age = np.clip(rng.normal(41, 11, n) + 2 * quality, 21, 80).round().astype(int)

wage_inflation = np.where(issue_d >= "2023-01-01", 1.10, 1.0)
annual_income = np.exp(rng.normal(11.05, 0.5, n) + 0.18 * quality) * wage_inflation
annual_income = (np.clip(annual_income, 12_000, 600_000) / 100).round() * 100

emp_length = np.clip(rng.poisson(np.clip((age - 22) / 4, 0.5, 10)), 0, 10).astype(float)
emp_length[rng.random(n) < 0.05] = np.nan  # not reported

home_ownership = np.select(
    [rng.random(n) < 0.10 + 0.05 * (quality > 0), age > 33],
    ["OWN", "MORTGAGE"], default="RENT")
home_ownership = np.where((home_ownership == "MORTGAGE") & (rng.random(n) < 0.35),
                          "RENT", home_ownership)

fico = np.clip(np.round(700 + 38 * quality + rng.normal(0, 18, n)), 580, 850).astype(int)

credit_history_months = np.clip(
    (age - 18) * 12 * rng.uniform(0.3, 0.95, n) + 10 * quality, 6, 700).round().astype(int)

total_accounts = np.clip(rng.poisson(5 + credit_history_months / 18), 2, 90)
open_accounts = np.clip(np.round(total_accounts * rng.uniform(0.25, 0.7, n)), 1, 60).astype(int)

delinq_2yrs = rng.poisson(np.exp(-1.6 - 0.9 * quality))
inquiries_6m = rng.poisson(np.exp(-0.1 - 0.35 * quality + 0.55 * is_broker))
public_records = rng.poisson(np.exp(-3.0 - 0.7 * quality))

revol_util = np.clip(rng.beta(2.2, 2.6, n) * 100 - 14 * quality, 0, 130).round(1)

dti = np.clip(rng.gamma(4.5, 4.0, n) - 2.5 * quality, 0, 60).round(2)

verification_status = rng.choice(["Verified", "Source Verified", "Not Verified"],
                                  n, p=[0.35, 0.35, 0.30])
verification_status = np.where(is_broker & (rng.random(n) < 0.4),
                               "Not Verified", verification_status)

purpose = rng.choice(
    ["debt_consolidation", "credit_card", "home_improvement", "major_purchase",
     "small_business", "medical", "car", "other"],
    n, p=[0.48, 0.20, 0.08, 0.05, 0.04, 0.04, 0.04, 0.07])

region = rng.choice(["Northeast", "Midwest", "South", "West"], n,
                    p=[0.18, 0.21, 0.38, 0.23])


# ---------------------------------------------------------------- 3b. extra 2023-24 drift
# Uses its OWN random generator and only touches 2023+ rows, so the 2018-2022 data
# (and every model trained on it) is byte-for-byte unchanged.
rng2 = np.random.default_rng(SEED + 1)
prod = issue_d >= "2023-01-01"
# broker share: ramp faster - ~45% by end of 2023, ~55% by end of 2024
days = (issue_d - pd.Timestamp("2023-01-01")).days
target = np.clip(days / 365, 0, 1) * 0.45 + np.clip((days - 365) / 365, 0, 1) * 0.10
extra = prod & ~is_broker & (rng2.random(n) < np.clip((target - p_broker) / (1 - p_broker), 0, 1))
channel = np.where(extra, "broker", channel)
is_broker = channel == "broker"
# broker applicants are weaker on paper
fico = np.where(is_broker, np.clip(fico - rng2.integers(15, 45, n), 580, 850), fico)
inquiries_6m = np.where(is_broker, inquiries_6m + rng2.poisson(1.0, n), inquiries_6m)
revol_util = np.where(is_broker, np.clip(revol_util + 8, 0, 130), revol_util).round(1)
verification_status = np.where(extra & (rng2.random(n) < 0.4), "Not Verified", verification_status)
# stronger wage inflation (total ~ +25% vs pre-2023)
annual_income = np.where(prod, (annual_income * 1.14 / 100).round() * 100, annual_income)


# ---------------------------------------------------------------- 4. loan terms
loan_amount = np.clip(annual_income * rng.uniform(0.05, 0.35, n), 1000, 40000)
loan_amount = (loan_amount / 25).round() * 25
term = np.where(rng.random(n) < 0.28 + 0.15 * (loan_amount > 20000), 60, 36)

# lender's pricing: grade from FICO + DTI, rate = base + grade spread
score = (fico - 700) / 40 - (dti - 18) / 15
# cut-offs fixed from the 2018 applicant pool (A ~18%, B ~28%, C ~25%, D ~15%, E ~8%, F ~4%, G ~2%)
cuts = np.quantile(score[issue_d < "2019-01-01"], [0.02, 0.06, 0.14, 0.29, 0.54, 0.82])
grade = pd.cut(score, [-np.inf, *cuts, np.inf], labels=list("GFEDCBA")).astype(str)
grade_spread = {"A": 4.5, "B": 7.5, "C": 11.0, "D": 15.0, "E": 19.0, "F": 23.0, "G": 26.0}
int_rate = (np.vectorize(grade_spread.get)(grade) + m_rate + 1.2 * (term == 60)
            + rng.normal(0, 0.6, n)).round(2)
int_rate = np.clip(int_rate, 5.0, 31.0)

r = int_rate / 1200
installment = (loan_amount * r / (1 - (1 + r) ** -term)).round(2)


# ---------------------------------------------------------------- 5. true PD
# Non-linear, with interactions, so gradient boosting has something to beat LR on.
loan_to_income = loan_amount / annual_income
payment_to_income = installment * 12 / annual_income

ru = np.nan_to_num(revol_util, nan=50)
logit = (
    -3.25
    - 0.012 * (fico - 700) + 0.00012 * (fico - 700) ** 2 * (fico < 700)  # convex below 700
    + 0.70 * (fico < 640)                                          # cliff below 640
    + 0.015 * (dti - 18)
    + 0.003 * (ru - 50) + 0.75 * (ru > 85)                         # jump at high utilisation
    + 0.35 * np.sqrt(np.minimum(inquiries_6m, 8))                  # saturating
    + 0.25 * np.minimum(delinq_2yrs, 3)
    + 0.30 * np.minimum(public_records, 2)
    + 4.0 * np.maximum(payment_to_income - 0.12, 0)
    + 0.30 * (term == 60)
    + 0.55 * ((age - 47) / 14) ** 2                                # U-shape: young & old riskier
    - 0.45 * np.log(annual_income / 60000)                         # log effect, not linear
    + 0.50 * (loan_to_income > 0.30)                               # over-borrowing
    - 0.035 * np.nan_to_num(emp_length, nan=2)
    + 0.25 * np.isnan(emp_length)
    - 0.15 * (home_ownership == "MORTGAGE")
    + 0.20 * (verification_status == "Not Verified")
    - 0.0012 * np.minimum(credit_history_months, 300)
    + np.select([purpose == "small_business", purpose == "medical",
                 purpose == "credit_card", purpose == "car"],
                [0.55, 0.25, -0.10, -0.15], 0)
    + 1.0 * (dti > 30) * (annual_income < 45000)                   # interaction
    + 0.12 * (m_unemp - 4.0)                                       # macro: concept drift 1
    + 0.035 * np.maximum(m_rate - 2.0, 0) * np.maximum(dti - 20, 0) / 5  # concept drift 2
    + 0.45 * is_broker                                             # unobserved broker risk
    + 1.3 * (dti > 25) * (fico < 670) * (term == 60)               # 3-way interaction
)
NOISE_SD = 1.3                                                     # life events the lender never sees
# true PD given only what the lender observes (logistic-normal approximation)
true_pd = 1 / (1 + np.exp(-logit / np.sqrt(1 + np.pi * NOISE_SD**2 / 8)))
logit = logit + rng.normal(0, NOISE_SD, n)
default = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)


# ---------------------------------------------------------------- 6. missing data
revol_util = revol_util.astype(float)
revol_util[rng.random(n) < 0.01] = np.nan
bug = (issue_d >= "2024-04-01") & (issue_d <= "2024-06-01")      # data-quality drift
revol_util[bug & (rng.random(n) < 0.40)] = np.nan


# ---------------------------------------------------------------- 7. assemble
df = pd.DataFrame({
    "loan_id": np.arange(1, n + 1),
    "issue_d": issue_d,
    "channel": channel,
    "age": age,
    "annual_income": annual_income,
    "emp_length": emp_length,
    "home_ownership": home_ownership,
    "region": region,
    "verification_status": verification_status,
    "fico": fico,
    "credit_history_months": credit_history_months,
    "open_accounts": open_accounts,
    "total_accounts": total_accounts,
    "delinq_2yrs": delinq_2yrs,
    "inquiries_6m": inquiries_6m,
    "public_records": public_records,
    "revol_util": revol_util,
    "dti": dti,
    "purpose": purpose,
    "loan_amount": loan_amount,
    "term": term,
    "grade": grade,
    "int_rate": int_rate,
    "installment": installment,
    "default": default,
})
df = df.sample(frac=1, random_state=SEED).sort_values("issue_d", kind="stable")
df["loan_id"] = np.arange(1, n + 1)

truth = pd.DataFrame({"loan_id": df["loan_id"].values,
                      "true_pd": true_pd[df.index.values].round(5)})
df = df.reset_index(drop=True)

df.to_parquet(OUT / "loans.parquet", index=False)
truth.to_parquet(OUT / "_truth.parquet", index=False)
macro.to_parquet(OUT / "macro.parquet", index=False)


# ---------------------------------------------------------------- 8. summary
print(f"\nSaved {len(df):,} rows x {df.shape[1]} cols -> {OUT/'loans.parquet'}")
print(f"Overall default rate: {df['default'].mean():.3f}\n")
yr = df.groupby(df["issue_d"].dt.year).agg(
    n=("default", "size"), default_rate=("default", "mean"),
    broker_share=("channel", lambda s: (s == "broker").mean()),
    median_income=("annual_income", "median"), mean_fico=("fico", "mean"),
    mean_int_rate=("int_rate", "mean"))
print(yr.round(3).to_string())
print("\nrevol_util missing rate, 2024 by month:")
m24 = df[df["issue_d"].dt.year == 2024]
print(m24.groupby(m24["issue_d"].dt.month)["revol_util"]
      .apply(lambda s: s.isna().mean()).round(3).to_string())
