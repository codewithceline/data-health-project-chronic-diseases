from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
def P(*parts): return ROOT.joinpath(*parts)

p = P("data", "processed", "state", "brfss_state_merged_2017.csv")
print("ROOT:", ROOT)
print("Reading:", p, "| exists?", p.exists())

if not p.exists():
    # Show what IS in the folder to debug
    parent = p.parent
    print("\nListing of:", parent)
    if parent.exists():
        for f in sorted(parent.glob("*")):
            print(" -", f.name)
    raise SystemExit("\nMerged file not found. Fix path or re-run step3_merge_2017.py.")

df = pd.read_csv(p)
print("\nLoaded merged dataset")
print("Rows:", df.shape[0], "| Cols:", df.shape[1])
print("\nColumns:", list(df.columns))

print("\nPreview:")
print(df.head(10))

print("\nCheck ranges:")
for col in ["dsme_pct_weighted", "dsme_pct_unweighted",
            "fmd_pct", "no_coverage_pct", 
            "no_personal_doc_pct", "cost_barrier_pct", 
            "menthlth_days_avg"]:
    if col in df.columns:
        print(f"{col}: min={df[col].min():.2f}, max={df[col].max():.2f}")
    else:
        print(f"{col} MISSING")
