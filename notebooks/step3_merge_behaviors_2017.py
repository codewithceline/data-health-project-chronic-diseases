# notebooks/step5_merge_behaviors_2017.py

import pandas as pd
from pathlib import Path

# Absolute paths
raw = Path("C:/Users/djomo/OneDrive/Documents/data-health-projects/data/raw/state")
processed = Path("C:/Users/djomo/OneDrive/Documents/data-health-projects/data/processed/state")

dsme_barriers_path = processed / "brfss_state_merged_2017.csv"
behaviors_path = raw / "brfss_state_behaviors_2017.csv"
out_path = processed / "brfss_state_merged_full_2017.csv"

print("Loading DSME + Barriers:", dsme_barriers_path)
df_main = pd.read_csv(dsme_barriers_path)

print("Loading Behaviors:", behaviors_path)
df_beh = pd.read_csv(behaviors_path)

# Merge
df = pd.merge(df_main, df_beh,
              on=["state_code", "state_abbr", "state_name"],
              how="inner")

print("\nPreview of merged dataset:")
print(df.head(10))
print(f"\nRows: {df.shape[0]} Cols: {df.shape[1]}")

# Save
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path, index=False)

print(f"\nSaved merged file to: {out_path}")
