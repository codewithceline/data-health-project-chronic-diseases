# notebooks/step2_barriers_2017.py
# Build state-level 2017 "barriers" from BRFSS (emotional distress, access-to-care, cost)

from pathlib import Path
import pandas as pd
import pyreadstat

print("RUNNING:", __file__, flush=True)

# -------- Paths
root = Path(__file__).resolve().parents[1]  # project root
xpt_path = root / "data" / "raw" / "individual" / "LLCP2017.XPT"
out_path = root / "data" / "raw" / "state" / "brfss_state_barriers_2017.csv"

# -------- Load BRFSS 2017
print("Loading 2017 BRFSS XPT ... this can take a minute.")
df, meta = pyreadstat.read_xport(str(xpt_path))
print(f"Loaded rows: {len(df):,} | columns: {len(df.columns):,}")

# -------- Helper to pick correct column names (BRFSS names vary by year)
def pick(colnames):
    for c in colnames:
        if c in df.columns:
            return c
    return None

state_col   = pick(["_STATE", "X_STATE"])
weight_col  = pick(["_LLCPWT", "_XLLCPWT"])  # 2017 typically _LLCPWT

# Barrier variables we’ll build:
#  - Emotional distress: MENTHLTH (# days mental health not good in past 30)
#  - Frequent mental distress (FMD): MENTHLTH >= 14 days (derived)
#  - Access to care: HLTHPLN1 (has any health coverage; 1=yes,2=no)
#  - Personal doctor: PERSDOC2 (1=one, 2=more than one, 3=none)
#  - Cost barrier: MEDCOST (1=yes could not see doctor due to cost, 2=no)
menthlth_col = pick(["MENTHLTH"])
hlthpln_col  = pick(["HLTHPLN1"])
persdoc_col  = pick(["PERSDOC2"])
medcost_col  = pick(["MEDCOST"])

print("Detected columns:")
print("  state_col  :", state_col)
print("  weight_col :", weight_col)
print("  MENTHLTH   :", menthlth_col)
print("  HLTHPLN1   :", hlthpln_col)
print("  PERSDOC2   :", persdoc_col)
print("  MEDCOST    :", medcost_col)

need = [state_col, weight_col, menthlth_col, hlthpln_col, persdoc_col, medcost_col]
missing = [c for c in need if c is None]
if missing:
    raise RuntimeError(f"Missing required columns: {missing}")

df = df[need].copy()

# -------- Recode / clean
# MENTHLTH: 0..30 days, 88 means 0 (none), 77/99 = don't know/refused -> NaN
def clean_menthlth(x):
    if pd.isna(x):
        return pd.NA
    try:
        v = int(x)
    except:
        return pd.NA
    if v == 77 or v == 99:
        return pd.NA
    if v == 88:  # BRFSS coding for "none" -> 0 days
        return 0
    if 0 <= v <= 30:
        return v
    return pd.NA

df["MENTHLTH_CLEAN"] = df[menthlth_col].apply(clean_menthlth)
df["FMD_14PLUS"] = df["MENTHLTH_CLEAN"].apply(lambda v: 1 if pd.notna(v) and v >= 14 else (0 if pd.notna(v) else pd.NA))

# HLTHPLN1: 1=yes, 2=no, 7/9 missing -> derive no_coverage = (2)
def flag_no_coverage(x):
    return 1 if x == 2 else (0 if x == 1 else pd.NA)
df["NO_COVERAGE"] = df[hlthpln_col].apply(flag_no_coverage)

# PERSDOC2: 1=one, 2=more than one, 3=none -> derive no_personal_doctor = (3)
def flag_no_personal_doc(x):
    return 1 if x == 3 else (0 if x in (1, 2) else pd.NA)
df["NO_PERSONAL_DOC"] = df[persdoc_col].apply(flag_no_personal_doc)

# MEDCOST: 1=yes could not see doc due to cost, 2=no -> derive cost_barrier = (1)
def flag_cost_barrier(x):
    return 1 if x == 1 else (0 if x == 2 else pd.NA)
df["COST_BARRIER"] = df[medcost_col].apply(flag_cost_barrier)

# -------- Weighted aggregations by state
if weight_col is None:
    raise RuntimeError("Weight column not found; cannot compute weighted estimates.")

def wmean(sub, col, wt):
    s = sub[[col, wt]].dropna()
    if s.empty or s[wt].sum() <= 0:
        return pd.NA
    return float((s[col] * s[wt]).sum() / s[wt].sum())

group = df.groupby(state_col, dropna=True)

agg = pd.DataFrame({
    "fmd_pct": group.apply(lambda g: wmean(g, "FMD_14PLUS", weight_col) * 100),
    "no_coverage_pct": group.apply(lambda g: wmean(g, "NO_COVERAGE", weight_col) * 100),
    "no_personal_doc_pct": group.apply(lambda g: wmean(g, "NO_PERSONAL_DOC", weight_col) * 100),
    "cost_barrier_pct": group.apply(lambda g: wmean(g, "COST_BARRIER", weight_col) * 100),
    "menthlth_days_avg": group.apply(lambda g: wmean(g, "MENTHLTH_CLEAN", weight_col)),
}).reset_index().rename(columns={state_col: "state_code"})

# -------- Map state codes to names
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

agg["state_abbr"] = agg["state_code"].map(lambda x: state_map.get(int(x), (None,None))[0] if pd.notna(x) else None)
agg["state_name"] = agg["state_code"].map(lambda x: state_map.get(int(x), (None,None))[1] if pd.notna(x) else None)

# Order columns nicely
agg = agg[[
    "state_code", "state_abbr", "state_name",
    "fmd_pct", "menthlth_days_avg",
    "no_coverage_pct", "no_personal_doc_pct", "cost_barrier_pct"
]]

print("\nPreview:")
print(agg.head(10))

# -------- Save
out_path.parent.mkdir(parents=True, exist_ok=True)
print("Saving to:", out_path, flush=True)
agg.to_csv(out_path, index=False)
print("Saved:", out_path.exists(), "| bytes:", out_path.stat().st_size)

# -------- Quick checks
print("\nQuick ranges:")
for col in ["fmd_pct","no_coverage_pct","no_personal_doc_pct","cost_barrier_pct"]:
    print(col, "min/max:", agg[col].min(), "/", agg[col].max())
print("Average mentally-unhealthy days (state mean) — min/max:", agg["menthlth_days_avg"].min(), "/", agg["menthlth_days_avg"].max())
