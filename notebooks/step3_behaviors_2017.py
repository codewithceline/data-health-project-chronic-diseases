# notebooks/step4_behaviors_2017.py
# Build state-level BEHAVIOR metrics from BRFSS 2017 (fixed smoking measure)

from pathlib import Path
import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[1]
def P(*parts): return ROOT.joinpath(*parts)

XPT_2017 = P("data", "raw", "individual", "LLCP2017.XPT")
OUT = P("data", "raw", "state", "brfss_state_behaviors_2017.csv")

print("ROOT:", ROOT)
print("Input file :", XPT_2017)
print("Output file:", OUT)

print("\nLoading BRFSS 2017 XPT ...")
df, meta = pyreadstat.read_xport(str(XPT_2017))
print(f"Loaded rows: {len(df):,} | columns: {len(df.columns):,}")

def pick(names):
    for n in names:
        if n in df.columns:
            return n
    return None

state_col  = pick(["_STATE","X_STATE"])
weight_col = pick(["_LLCPWT","_XLLCPWT"])   # 2017 = _LLCPWT
exer_col   = pick(["EXERANY2"])             # 1=yes, 2=no
bmi_cat    = pick(["_BMI5CAT"])             # 4=obese
smoker3    = pick(["_SMOKER3","SMOKER3"])   # 1=current every day, 2=current some days, 3=former, 4=never
smokday2   = pick(["SMOKDAY2"])             # only asked of ever-smokers

need = [state_col, weight_col, exer_col, bmi_cat]
miss = [c for c in need if c is None]
if miss:
    raise RuntimeError(f"Missing required columns: {miss}")

print("Detected:")
print(" state_col :", state_col)
print(" weight_col:", weight_col)
print(" EXERANY2  :", exer_col)
print(" _BMI5CAT  :", bmi_cat)
print(" _SMOKER3  :", smoker3, "(preferred)")
print(" SMOKDAY2  :", smokday2,  "(fallback)")

# Start with required cols
use_cols = [state_col, weight_col, exer_col, bmi_cat]
if smoker3 is not None:
    use_cols.append(smoker3)
elif smokday2 is not None:
    use_cols.append(smokday2)
else:
    raise RuntimeError("No smoking variable found (_SMOKER3/SMOKER3 nor SMOKDAY2).")

dfb = df[use_cols].copy()

# ---- Flags
def flag_no_activity(x):  # EXERANY2: 1=yes, 2=no
    return 1 if x == 2 else (0 if x == 1 else pd.NA)

def flag_obese(x):        # _BMI5CAT: 4=obese
    return 1 if x == 4 else (0 if x in (1,2,3) else pd.NA)

dfb["NO_ACTIVITY"] = dfb[exer_col].apply(flag_no_activity)
dfb["OBESE"]       = dfb[bmi_cat].apply(flag_obese)

# Smoking (preferred _SMOKER3)
if smoker3 is not None:
    def flag_curr_smoker_from_smoker3(x):
        return 1 if x in (1,2) else (0 if x in (3,4) else pd.NA)
    dfb["CURR_SMOKER"] = dfb[smoker3].apply(flag_curr_smoker_from_smoker3)
else:
    # Fallback using SMOKDAY2: 1/2=current, 3=not at all; but only among ever-smokers.
    # People without SMOKDAY2 likely never smoked -> treat as 0 (not current smoker) only if we can be confident.
    # Safer: restrict to respondents with SMOKDAY2 answered and compute prevalence with weights,
    # then merge with respondents without SMOKDAY2 as 0? That would bias low.
    # Better fallback: compute weighted proportion current among those with SMOKDAY2,
    # but note it will overstate vs population. We'll warn in print.
    print("\nWARNING: Using SMOKDAY2 fallback; estimates will be too high vs population.")
    def flag_curr_smoker_from_smokday2(x):
        return 1 if x in (1,2) else (0 if x == 3 else pd.NA)
    dfb["CURR_SMOKER"] = dfb[smokday2].apply(flag_curr_smoker_from_smokday2)

# ---- Weighted means by state
def wmean(sub, col, wt):
    s = sub[[col, wt]].dropna()
    if s.empty or s[wt].sum() <= 0:
        return pd.NA
    return float((s[col] * s[wt]).sum() / s[wt].sum())

g = dfb.groupby(state_col, dropna=True)

beh = pd.DataFrame({
    "no_activity_pct":   g.apply(lambda x: wmean(x, "NO_ACTIVITY",   weight_col) * 100),
    "obesity_pct":       g.apply(lambda x: wmean(x, "OBESE",         weight_col) * 100),
    "current_smoke_pct": g.apply(lambda x: wmean(x, "CURR_SMOKER",   weight_col) * 100),
}).reset_index().rename(columns={state_col: "state_code"})

# ---- Map codes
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
beh["state_abbr"] = beh["state_code"].map(lambda x: state_map.get(int(x), (None,None))[0] if pd.notna(x) else None)
beh["state_name"] = beh["state_code"].map(lambda x: state_map.get(int(x), (None,None))[1] if pd.notna(x) else None)

beh = beh[["state_code","state_abbr","state_name","no_activity_pct","obesity_pct","current_smoke_pct"]]

print("\nBehavior preview:")
print(beh.head(10))

OUT.parent.mkdir(parents=True, exist_ok=True)
beh.to_csv(OUT, index=False)
print("Saved behaviors →", OUT, "| exists?", OUT.exists())

print("\nRanges:")
for c in ["no_activity_pct","obesity_pct","current_smoke_pct"]:
    print(c, "min/max:", beh[c].min(), "/", beh[c].max())
