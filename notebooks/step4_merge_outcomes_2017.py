import pandas as pd
from pathlib import Path

# ----- Absolute paths -----
processed_dir = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects\data\processed\state")
raw_state_dir = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects\data\raw\state")

base_path     = processed_dir / "brfss_state_merged_full_2017.csv"   # DSME+Barriers+Behaviors
outcomes_path = raw_state_dir  / "brfss_state_outcomes_2017.csv"     # Diabetes+Hypertension
out_path      = processed_dir  / "brfss_state_master_2017.csv"

print("Reading:\n -", base_path, "\n -", outcomes_path)
base = pd.read_csv(base_path)
outc = pd.read_csv(outcomes_path)

print("\nColumns in BASE:", list(base.columns))
print("Columns in OUTC:", list(outc.columns))

# ---------- Standardize keys on BOTH dataframes ----------
# We want: state_code (int), state_abbr (str upper), state_name (str)

def normalize_keys(df, side_label):
    df = df.copy()

    # 1) state_code
    if "state_code" not in df.columns:
        if "_STATE" in df.columns:
            df = df.rename(columns={"_STATE":"state_code"})
        elif "X_STATE" in df.columns:
            df = df.rename(columns={"X_STATE":"state_code"})
    if "state_code" in df.columns:
        # coerce to Int64 if numeric-like
        try:
            df["state_code"] = pd.to_numeric(df["state_code"], errors="coerce").astype("Int64")
        except Exception:
            pass

    # 2) state_abbr / state_name
    # If missing, try to add from a map
    state_map = {
        1: ("AL","Alabama"), 2: ("AK","Alaska"), 4: ("AZ","Arizona"), 5: ("AR","Arkansas"),
        6: ("CA","California"), 8: ("CO","Colorado"), 9: ("CT","Connecticut"), 10: ("DE","Delaware"),
        11: ("DC","District of Columbia"), 12: ("FL","Florida"), 13: ("GA","Georgia"), 15: ("HI","Hawaii"),
        16: ("ID","Idaho"), 17: ("IL","Illinois"), 18: ("IN","Indiana"), 19: ("IA","Iowa"),
        20: ("KS","Kansas"), 21: ("KY","Kentucky"), 22: ("LA","Louisiana"), 23: ("ME","Maine"),
        24: ("MD","Maryland"), 25: ("MA","Massachusetts"), 26: ("MI","Michigan"), 27: ("MN","Minnesota"),
        28: ("MS","Mississippi"), 29: ("MO","Missouri"), 30: ("MT","Montana"), 31: ("NE","Nebraska"),
        32: ("NV","Nevada"), 33: ("NH","New Hampshire"), 34: ("NJ","New Jersey"), 35: ("NM","New Mexico"),
        36: ("NY","New York"), 37: ("NC","North Carolina"), 38: ("ND","North Dakota"), 39: ("OH","Ohio"),
        40: ("OK","Oklahoma"), 41: ("OR","Oregon"), 42: ("PA","Pennsylvania"), 44: ("RI","Rhode Island"),
        45: ("SC","South Carolina"), 46: ("SD","South Dakota"), 47: ("TN","Tennessee"), 48: ("TX","Texas"),
        49: ("UT","Utah"), 50: ("VT","Vermont"), 51: ("VA","Virginia"), 53: ("WA","Washington"),
        54: ("WV","West Virginia"), 55: ("WI","Wisconsin"), 56: ("WY","Wyoming"),
        66: ("GU","Guam"), 72: ("PR","Puerto Rico"), 78: ("VI","U.S. Virgin Islands")
    }

    if "state_abbr" not in df.columns and "state_code" in df.columns:
        df["state_abbr"] = df["state_code"].map(lambda x: state_map.get(int(x), (None,None))[0] if pd.notna(x) else None)
    if "state_name" not in df.columns and "state_code" in df.columns:
        df["state_name"] = df["state_code"].map(lambda x: state_map.get(int(x), (None,None))[1] if pd.notna(x) else None)

    # Clean up abbr formatting if present
    if "state_abbr" in df.columns:
        df["state_abbr"] = df["state_abbr"].astype(str).str.strip().str.upper()

    # Trim state_name whitespace if present
    if "state_name" in df.columns:
        df["state_name"] = df["state_name"].astype(str).str.strip()

    print(f"\n[{side_label}] keys after normalize:")
    for k in ["state_code","state_abbr","state_name"]:
        print(f" - has {k}? {k in df.columns} | sample:", df[k].head(3).tolist() if k in df.columns else None)
    return df

base = normalize_keys(base, "BASE")
outc = normalize_keys(outc, "OUTC")

# ---------- Choose best merge key we can ----------
merge_on = None
if "state_code" in base.columns and "state_code" in outc.columns and base["state_code"].notna().any() and outc["state_code"].notna().any():
    merge_on = ["state_code"]
elif "state_abbr" in base.columns and "state_abbr" in outc.columns:
    merge_on = ["state_abbr"]
elif "state_name" in base.columns and "state_name" in outc.columns:
    merge_on = ["state_name"]
else:
    raise KeyError("No common merge key found. Need at least one of: state_code / state_abbr / state_name in BOTH dataframes.")

print("\nMerging on keys:", merge_on)

# Keep only necessary outcome cols
outcome_cols = [c for c in outc.columns if c in ["state_code","state_abbr","state_name","diabetes_pct","hypertension_pct"]]
outc_small = outc[outcome_cols].copy()

merged = pd.merge(base, outc_small, on=merge_on, how="inner")
print("\nPreview:")
print(merged.head(10))
print(f"\nRows: {merged.shape[0]} Cols: {merged.shape[1]}")

# Save
out_path.parent.mkdir(parents=True, exist_ok=True)
merged.to_csv(out_path, index=False)
print("\nSaved master file:", out_path)

# Quick ranges
for c in ["dsme_pct_weighted","fmd_pct","no_activity_pct","obesity_pct","current_smoke_pct","diabetes_pct","hypertension_pct"]:
    if c in merged.columns:
        print(f"{c} — min: {merged[c].min()} | max: {merged[c].max()}")

# Show included states (based on whatever key we used)
key = merge_on[0]
if key in ["state_code","state_abbr","state_name"]:
    show_cols = []
    if "state_abbr" in merged.columns: show_cols.append("state_abbr")
    if "state_name" in merged.columns: show_cols.append("state_name")
    if not show_cols: show_cols = [key]
    print("\nStates included:")
    print(merged[show_cols].drop_duplicates().sort_values(show_cols).to_string(index=False))
