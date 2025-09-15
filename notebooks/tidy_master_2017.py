#clean the complete merged file

import pandas as pd
from pathlib import Path

in_path  = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects\data\processed\state\brfss_state_master_2017.csv")
out_path = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects\data\processed\state\brfss_state_master_2017_clean.csv")

df = pd.read_csv(in_path)

# Coalesce state_name_x / state_name_y into state_name
if "state_name" not in df.columns:
    if "state_name_x" in df.columns or "state_name_y" in df.columns:
        df["state_name"] = df.get("state_name_x", pd.Series(index=df.index))
        df["state_name"] = df["state_name"].fillna(df.get("state_name_y"))

# Drop any _x / _y duplicates if present
for col in ["state_name_x", "state_name_y"]:
    if col in df.columns:
        df = df.drop(columns=[col])

# Ensure keys are present and ordered
key_cols = ["state_code","state_abbr","state_name"]
metric_cols = [
    "dsme_pct_weighted","dsme_pct_unweighted",
    "fmd_pct","menthlth_days_avg","no_coverage_pct","no_personal_doc_pct","cost_barrier_pct",
    "no_activity_pct","obesity_pct","current_smoke_pct",
    "diabetes_pct","hypertension_pct"
]
cols = [c for c in key_cols + metric_cols if c in df.columns]
df = df[cols]

print("Preview:")
print(df.head(10))
print("Rows:", len(df), "Cols:", df.shape[1])

out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path, index=False)
print("\nSaved clean master →", out_path)
