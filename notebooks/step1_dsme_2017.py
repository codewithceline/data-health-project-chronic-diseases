import pyreadstat
import pandas as pd
from pathlib import Path

print("RUNNING:", __file__, flush=True)

# ---- Paths
root = Path(__file__).resolve().parents[1]  # project root
xpt_path = root / "data" / "raw" / "individual" / "LLCP2017.XPT"
out_path = root / "data" / "raw" / "state" / "brfss_state_dsme_2017.csv"

print("Loading 2017 BRFSS XPT ... this can take a minute.")
df, meta = pyreadstat.read_xport(str(xpt_path))
print(f"Loaded rows: {len(df):,} | columns: {len(df.columns):,}")

# ---- Helper: find the first matching column from a list of candidates
def pick(colnames):
    for c in colnames:
        if c in df.columns:
            return c
    return None

# Try alternate names used by BRFSS across years
state_col   = pick(["X_STATE", "_STATE"])
weight_col  = pick(["_XLLCPWT", "_LLCPWT"])   # 2017 typically _LLCPWT
diab_col    = pick(["DIABETE4", "DIABETE3", "DIABETE2"])  # varies across years
dsme_col    = pick(["DIABEDU"])  # DSME question

print("Detected columns:")
print("  state_col  :", state_col)
print("  weight_col :", weight_col)
print("  diab_col   :", diab_col)
print("  dsme_col   :", dsme_col)

# Check DSME exists
if dsme_col is None:
    raise RuntimeError("Could not find DIABEDU (DSME) in this file. Check codebook or year.")

# Keep only needed columns that exist
keep = [c for c in [state_col, weight_col, diab_col, dsme_col] if c is not None]
df = df[keep].copy()

# Keep valid DSME responses (per codebook: 1=Yes, 2=No; 7/9 = DK/Refused)
df = df[df[dsme_col].isin([1, 2])]

# Optional: restrict denominator to people with diabetes if the diagnosis col is present.
# (BRFSS usually asks DSME only among diabetics; this makes it explicit)
if diab_col is not None:
    # Common codes: 1=Yes, 2=Yes, pregnancy-related, 3=No, 4=No, pre-diabetes
    df = df[df[diab_col].isin([1, 2])]

# ---- Unweighted % DSME by state
if state_col is None:
    raise RuntimeError("No state column found (X_STATE or _STATE).")

unwt = (
    df.groupby(state_col)[dsme_col]
      .apply(lambda x: (x == 1).mean() * 100)
      .reset_index()
      .rename(columns={dsme_col: "dsme_pct_unweighted"})
)

# ---- Weighted % DSME by state
if weight_col is not None:
    def weighted_pct(sub):
        yes_wt = sub.loc[sub[dsme_col] == 1, weight_col].sum()
        tot_wt = sub[weight_col].sum()
        return (yes_wt / tot_wt) * 100 if tot_wt > 0 else pd.NA

    wt = (
        df.groupby(state_col)
          .apply(weighted_pct)
          .reset_index()
          .rename(columns={0: "dsme_pct_weighted"})
    )
else:
    wt = unwt.copy()
    wt = wt.rename(columns={"dsme_pct_unweighted": "dsme_pct_weighted"})

# ---- Map BRFSS state codes to names/abbreviations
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
    72: ("PR","Puerto Rico"), 66: ("GU","Guam"), 60: ("AS","American Samoa"),
    69: ("MP","N. Mariana Islands"), 78: ("VI","U.S. Virgin Islands"),
}

out = pd.merge(unwt, wt, on=state_col, how="outer")
# state_col may be numeric -> cast to int for mapping when not missing
def to_int_or_none(x):
    try:
        return int(x)
    except:
        return None

out["state_code"] = out[state_col].apply(to_int_or_none)
out["state_abbr"] = out["state_code"].map(lambda x: state_map.get(x, (None, None))[0] if x is not None else None)
out["state_name"] = out["state_code"].map(lambda x: state_map.get(x, (None, None))[1] if x is not None else None)
out = out[["state_code", "state_abbr", "state_name", "dsme_pct_weighted", "dsme_pct_unweighted"]]

print("\nPreview:")
print(out.head(10))

# Save
out_path.parent.mkdir(parents=True, exist_ok=True)
print("Saving to:", out_path, flush=True)
out.to_csv(out_path, index=False)
print("Saved:", out_path.exists(), "| bytes:", out_path.stat().st_size)

# --- existing code up top ---
import pandas as pd
from pathlib import Path
import pyreadstat

# Path to raw file
raw_path = Path("data/raw/individual/LLCP2017.XPT")

print("Loading 2017 BRFSS XPT ...")
df, meta = pyreadstat.read_xport(raw_path)

# --- Quick Data Check ---
print("\nData Check:")
print(out.describe())   # summary stats for percentages
print("\nAny missing values?")
print(out.isna().sum())
print("\nUnique states captured:", out['state_abbr'].nunique())
