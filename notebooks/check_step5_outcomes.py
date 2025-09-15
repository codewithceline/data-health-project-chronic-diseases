import pandas as pd
from pathlib import Path

# absolute path to outcomes file
p = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects\data\raw\state\brfss_state_outcomes_2017.csv")

print("Looking for file at:", p)
if not p.exists():
    raise FileNotFoundError(f"File not found: {p}")

# Load outcomes
df = pd.read_csv(p)
print("\nPreview of outcomes dataset:")
print(df.head(10))
print("\nRows:", df.shape[0], "Cols:", df.shape[1])

# Show ranges for sanity check
for col in ["diabetes_pct", "hypertension_pct"]:
    if col in df.columns:
        print(f"{col} — min: {df[col].min()} | max: {df[col].max()}")
