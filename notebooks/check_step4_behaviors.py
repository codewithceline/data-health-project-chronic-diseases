import pandas as pd
from pathlib import Path

# Path to your merged file
p = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects\data\processed\state\brfss_state_merged_full_2017.csv")


print("Checking file:", p.resolve())
df = pd.read_csv(p)

print(f"Rows: {df.shape[0]} | Cols: {df.shape[1]}")
print("\nColumns detected:")
print(df.columns.tolist())

# Show first 5 rows
print("\nPreview:")
print(df.head())

# Quick ranges for the behavior variables
for col in ["no_activity_pct", "obesity_pct", "current_smoke_pct"]:
    if col in df.columns:
        print(f"\n{col} — min: {df[col].min()} | max: {df[col].max()}")
    else:
        print(f"\n{col} NOT FOUND in dataframe!")
