# -*- coding: utf-8 -*-
"""
Step 5 — State-level Analysis / Regression for 2017
Tests H1–H4 on the master dataset:
- H1: Knowledge (DSME) -> Behaviors
- H2: Barriers -> Behaviors
- H3: Knowledge x Barriers moderation on Behaviors
- H4: Outcomes ~ Behaviors + Barriers

NOTE:
- State-level N is ~34 (DSME available in 34 states in 2017).
  Interpret results cautiously; this is a demonstration pass.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.api as sm

# ----------------------------
# Paths (ABSOLUTE)
# ----------------------------
BASE = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects")
INP  = BASE / r"data\processed\state\brfss_state_master_2017_clean.csv"
OUTD = BASE / r"outputs\analysis"
OUTD.mkdir(parents=True, exist_ok=True)

print("Loading:", INP)
df = pd.read_csv(INP)

# ----------------------------
# Columns
# ----------------------------
# Knowledge
KNOW = "dsme_pct_weighted"

# Barriers (for composite)
BARRIERS = [
    "fmd_pct",              # % frequent mental distress (14+ bad mental days/mo)
    "no_coverage_pct",      # % no health coverage
    "no_personal_doc_pct",  # % no personal doctor
    "cost_barrier_pct",     # % couldn't see doctor due to cost
    "menthlth_days_avg",    # avg mentally-unhealthy days (higher = worse)
]

# Behaviors (execution)
BEHAVIORS = [
    "no_activity_pct",
    "obesity_pct",
    "current_smoke_pct",
]

# Outcomes
OUTCOMES = [
    "diabetes_pct",
    "hypertension_pct",
]

# ----------------------------
# Basic checks
# ----------------------------
needed = [KNOW] + BARRIERS + BEHAVIORS + OUTCOMES
missing = [c for c in needed if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in the dataset: {missing}")

print(f"Rows: {len(df)}  |  Columns present for analysis: {len(needed)}")

# ----------------------------
# Barrier Index (z-score each, then average)
# ----------------------------
def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)

for c in BARRIERS:
    df[f"z_{c}"] = zscore(df[c])

df["barrier_index"] = df[[f"z_{c}" for c in BARRIERS]].mean(axis=1)

# ----------------------------
# Standardize predictors/targets (for comparability)
# ----------------------------
SCALE_COLS = [KNOW, "barrier_index"] + BEHAVIORS + OUTCOMES
for c in SCALE_COLS:
    df[f"z_{c}"] = zscore(df[c])

# ----------------------------
# OLS helpers
# ----------------------------
def ols_small(y, X_list, data, add_const=True):
    X = data[X_list].copy()
    if add_const:
        X = sm.add_constant(X)
    yv = data[y]
    model = sm.OLS(yv, X).fit()
    coefs = model.params
    ses   = model.bse
    pvals = model.pvalues
    out = pd.DataFrame({"coef": coefs, "std_err": ses, "p_value": pvals})
    return model, out

def print_section(title):
    print("\n" + "="*len(title))
    print(title)
    print("="*len(title))

# ----------------------------
# H1: Knowledge -> Behaviors
# ----------------------------
print_section("H1: Knowledge (DSME) -> Behaviors")
for beh in BEHAVIORS:
    y = f"z_{beh}"
    X = [f"z_{KNOW}"]
    model, table = ols_small(y, X, df)
    print(f"\nOutcome: {beh}  ~  Predictor: DSME")
    print(table.round(4))
    print("R-squared:", round(model.rsquared, 4))

# ----------------------------
# H2: Barriers -> Behaviors
# ----------------------------
print_section("H2: Barriers -> Behaviors")
for beh in BEHAVIORS:
    y = f"z_{beh}"
    X = ["z_barrier_index"]
    model, table = ols_small(y, X, df)
    print(f"\nOutcome: {beh}  ~  Predictor: Barrier Index")
    print(table.round(4))
    print("R-squared:", round(model.rsquared, 4))

# ----------------------------
# H3: Moderation — Knowledge × Barrier on Behaviors
# ----------------------------
print_section("H3: Moderation — Knowledge × Barrier on Behaviors")
df["z_dsme"] = df[f"z_{KNOW}"]
df["z_bar"]  = df["z_barrier_index"]
df["z_interaction"] = df["z_dsme"] * df["z_bar"]

for beh in BEHAVIORS:
    y = f"z_{beh}"
    X = ["z_dsme", "z_bar", "z_interaction"]
    model, table = ols_small(y, X, df)
    print(f"\nOutcome: {beh}  ~  z_dsme + z_bar + z_dsme*z_bar")
    print(table.round(4))
    print("R-squared:", round(model.rsquared, 4))

    b_dsme = model.params.get("z_dsme", np.nan)
    b_int  = model.params.get("z_interaction", np.nan)
    me_low_bar  = b_dsme + b_int*(-1)  # barriers at -1 SD
    me_high_bar = b_dsme + b_int*(+1)  # barriers at +1 SD
    print(f"Marginal effect of DSME at Low barriers (-1 SD):  {round(me_low_bar, 4)}")
    print(f"Marginal effect of DSME at High barriers (+1 SD): {round(me_high_bar, 4)}")

# ----------------------------
# H4: Outcomes ~ Behaviors + Barriers
# ----------------------------
print_section("H4: Outcomes ~ Behaviors + Barriers")
X_H4 = ["z_no_activity_pct", "z_obesity_pct", "z_current_smoke_pct", "z_barrier_index"]

for outc in OUTCOMES:
    y = f"z_{outc}"
    model, table = ols_small(y, X_H4, df)
    print(f"\nOutcome: {outc}  ~  Behaviors + Barrier Index")
    print(table.round(4))
    print("R-squared:", round(model.rsquared, 4))

# ----------------------------
# Save compact copy of analysis input (FIXED: no state_abbr)
# ----------------------------
cols_to_save = [
    "state_code", "state_name",
    "dsme_pct_weighted", "fmd_pct", "no_coverage_pct", "no_personal_doc_pct",
    "cost_barrier_pct", "menthlth_days_avg",
    "no_activity_pct", "obesity_pct", "current_smoke_pct",
    "diabetes_pct", "hypertension_pct",
    "barrier_index"
]
cols_to_save = [c for c in cols_to_save if c in df.columns]

df_out = df[cols_to_save].copy()
out_csv = OUTD / "analysis_input_2017.csv"
df_out.to_csv(out_csv, index=False)
print("\nSaved analysis input to:", out_csv)

print("\nDone.")
