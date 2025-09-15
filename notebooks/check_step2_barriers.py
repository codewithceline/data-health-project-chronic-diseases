import pandas as pd

p = "../data/raw/state/brfss_state_barriers_2017.csv"
df = pd.read_csv(p)

print("Rows/Cols:", df.shape)
print("\nColumns:", df.columns.tolist())

print("\nHead:")
print(df.head(10))

# Basic validation
expected_cols = {
    "state_code","state_abbr","state_name",
    "fmd_pct","menthlth_days_avg",
    "no_coverage_pct","no_personal_doc_pct","cost_barrier_pct"
}
missing = expected_cols - set(df.columns)
print("\nMissing expected columns:", missing)

# Check ranges
for col in ["fmd_pct","no_coverage_pct","no_personal_doc_pct","cost_barrier_pct"]:
    print(f"{col}: min={df[col].min():.2f}, max={df[col].max():.2f}")

print("menthlth_days_avg: min=", df["menthlth_days_avg"].min(), 
      "max=", df["menthlth_days_avg"].max())

# Any nulls?
print("\nNull counts:")
print(df.isna().sum())

# How many states?
print("\nUnique states:", df["state_code"].nunique())
