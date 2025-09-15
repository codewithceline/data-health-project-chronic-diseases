from pathlib import Path
import pandas as pd

print("RUNNING:", __file__, flush=True)
root = Path(__file__).resolve().parents[1]

dsme_path = root / "data" / "raw" / "state" / "brfss_state_dsme_2017.csv"
bar_path  = root / "data" / "raw" / "state" / "brfss_state_barriers_2017.csv"
out_path  = root / "data" / "processed" / "state" / "brfss_state_merged_2017.csv"

print("Loading:")
print("  DSME:", dsme_path)
print("  BAR :", bar_path)

dsme = pd.read_csv(dsme_path)
bar  = pd.read_csv(bar_path)

# sanity columns
print("\nDSME columns:", dsme.columns.tolist())
print("BAR  columns:", bar.columns.tolist())

# we keep only states where DSME exists (left join from DSME)
merged = pd.merge(
    dsme,
    bar,
    on=["state_code","state_abbr","state_name"],
    how="left",
    validate="one_to_one"  # will raise if duplicates happen
)

# reorder columns nicely
cols = [
    "state_code","state_abbr","state_name",
    "dsme_pct_weighted","dsme_pct_unweighted",
    "fmd_pct","menthlth_days_avg","no_coverage_pct",
    "no_personal_doc_pct","cost_barrier_pct"
]
merged = merged[[c for c in cols if c in merged.columns]]

print("\nPreview:")
print(merged.head(10))
print("\nCounts: rows =", len(merged), "| columns =", len(merged.columns))

# basic checks
for c in ["dsme_pct_weighted","dsme_pct_unweighted",
          "fmd_pct","no_coverage_pct","no_personal_doc_pct","cost_barrier_pct"]:
    if c in merged.columns:
        print(f"{c}: min={merged[c].min()}, max={merged[c].max()}")

# save
out_path.parent.mkdir(parents=True, exist_ok=True)
merged.to_csv(out_path, index=False)
print("\nSaved:", out_path)
