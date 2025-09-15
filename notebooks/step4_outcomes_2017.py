import pandas as pd
import pyreadstat
from pathlib import Path

# Absolute path to raw BRFSS file
raw_path = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects\data\raw\individual\LLCP2017.XPT")
out_path = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects\data\raw\state\brfss_state_outcomes_2017.csv")

print("Loading 2017 BRFSS XPT ...")
df, meta = pyreadstat.read_xport(raw_path)
print(f"Loaded rows: {df.shape[0]} | cols: {df.shape[1]}")

# Keep needed columns
state_col = "_STATE"
weight_col = "_LLCPWT"
diab_col = "DIABETE3"   # diabetes ever told
bp_col = "BPHIGH4"      # high blood pressure ever told

keep = [state_col, weight_col, diab_col, bp_col]
df = df[keep]

# Weighted mean function
def wmean(series, weights):
    return (series * weights).sum() / weights[series.notna()].sum()

# Recode diabetes: 1 = Yes, else 0
df["diabetes_flag"] = df[diab_col].apply(lambda x: 1 if x == 1 else (0 if x in [2, 3, 4] else None))

# Recode blood pressure: 1 = Yes, else 0
df["hypertension_flag"] = df[bp_col].apply(lambda x: 1 if x == 1 else (0 if x in [2, 3] else None))

# Group by state with weights
out = df.groupby(state_col).apply(
    lambda g: pd.Series({
        "diabetes_pct": wmean(g["diabetes_flag"], g[weight_col]) * 100,
        "hypertension_pct": wmean(g["hypertension_flag"], g[weight_col]) * 100
    })
).reset_index()

# Add state abbreviations
state_map = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT",
    10: "DE", 11: "DC", 12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL",
    18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD",
    25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE",
    32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND",
    39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD",
    47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV",
    55: "WI", 56: "WY"
}
out["state_abbr"] = out[state_col].map(state_map)

print("\nPreview:")
print(out.head(10))

# Save output
out_path.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")
