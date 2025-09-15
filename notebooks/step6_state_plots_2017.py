
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm


BASE = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects")
INP  = BASE / r"data\processed\state\brfss_state_master_2017_clean.csv"
FIGD = Path(r"C:\Users\djomo\OneDrive\Documents\data-health-projects\outputs\figures\final_plots")
FIGD.mkdir(parents=True, exist_ok=True)

print("Loading:", INP)
df = pd.read_csv(INP)


KNOW = "dsme_pct_weighted"
BEHAVIORS = ["no_activity_pct", "obesity_pct", "current_smoke_pct"]
OUTCOMES  = ["diabetes_pct", "hypertension_pct"]
BARRIERS_RAW = [
    "fmd_pct", "no_coverage_pct", "no_personal_doc_pct",
    "cost_barrier_pct", "menthlth_days_avg"
]

# Make barrier index if missing
if "barrier_index" not in df.columns:
    def z(s): return (s - s.mean()) / s.std(ddof=0)
    for c in BARRIERS_RAW:
        df[f"z_{c}"] = z(df[c])
    df["barrier_index"] = df[[f"z_{c}" for c in BARRIERS_RAW]].mean(axis=1)


STATE_MAP = {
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
    def _abbr(sc):
        try:
            return STATE_MAP.get(int(sc), (None, None))[0]
        except Exception:
            return None
    df["state_abbr"] = df["state_code"].map(_abbr)


def add_caption(text: str):
    """Add wrapped caption under figure."""
    plt.subplots_adjust(bottom=0.25)
    plt.figtext(0.5, 0.05, text, ha="center", va="center", wrap=True, fontsize=10)


# Scatter with trend + caption 

def scatter_with_trend(data, xcol, ycol, title, xlabel, ylabel, outfile, caption, annotate_extremes=False):
    x = data[xcol].values
    y = data[ycol].values

    plt.figure(figsize=(7, 6))
    plt.scatter(x, y)

  
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() >= 2:
        m, b = np.polyfit(x[good], y[good], 1)
        xs = np.linspace(np.min(x[good]), np.max(x[good]), 100)
        ys = m * xs + b
        plt.plot(xs, ys)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    # annotating a few extremes to reduce clutter
    if annotate_extremes and "state_abbr" in data.columns:
        order = np.argsort(y)
        idxs = list(order[:2]) + list(order[-2:])
        for i in idxs:
            try:
                plt.annotate(str(data.iloc[i]["state_abbr"]), (x[i], y[i]))
            except Exception:
                pass

    add_caption(caption)

    path = FIGD / outfile
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved:", path)


# Two-line interaction (low vs high barrier) + caption

def two_line_interaction_plot(data, xcol, ycol, moderator_col, title, xlabel, ylabel, outfile, caption):
    med = data[moderator_col].median()
    low = data[data[moderator_col] <= med]
    high = data[data[moderator_col] > med]

    plt.figure(figsize=(7, 6))

    # Low barriers
    x_low = low[xcol].values
    y_low = low[ycol].values
    plt.scatter(x_low, y_low)
    good_l = np.isfinite(x_low) & np.isfinite(y_low)
    if good_l.sum() >= 2:
        m1, b1 = np.polyfit(x_low[good_l], y_low[good_l], 1)
        xs1 = np.linspace(np.min(x_low[good_l]), np.max(x_low[good_l]), 100)
        ys1 = m1 * xs1 + b1
        plt.plot(xs1, ys1)

    # High barriers
    x_hi = high[xcol].values
    y_hi = high[ycol].values
    plt.scatter(x_hi, y_hi)
    good_h = np.isfinite(x_hi) & np.isfinite(y_hi)
    if good_h.sum() >= 2:
        m2, b2 = np.polyfit(x_hi[good_h], y_hi[good_h], 1)
        xs2 = np.linspace(np.min(x_hi[good_h]), np.max(x_hi[good_h]), 100)
        ys2 = m2 * xs2 + b2
        plt.plot(xs2, ys2)

    plt.title(title + " (Low vs High Barriers)")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    add_caption(caption)

    path = FIGD / outfile
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved:", path)


# Predicted vs Actual (multivariable) + caption

def predicted_vs_actual(data, ycol, Xcols, title, outfile, caption):
    X = sm.add_constant(data[Xcols])
    y = data[ycol]
    model = sm.OLS(y, X, missing='drop').fit()
    yhat = model.predict(X)

    plt.figure(figsize=(6, 6))
    plt.scatter(y, yhat)

    lo = np.nanmin([np.nanmin(y), np.nanmin(yhat)])
    hi = np.nanmax([np.nanmax(y), np.nanmax(yhat)])
    plt.plot([lo, hi], [lo, hi])

    plt.title(title + f"  (R²={model.rsquared:.3f})")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")

    add_caption(caption)

    path = FIGD / outfile
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved:", path)


# H1 — DSME vs Behaviors (3 plots)

scatter_with_trend(
    df, KNOW, "no_activity_pct",
    "H1: DSME vs Physical Inactivity",
    "DSME (% of adults with diabetes who took DSME)",
    "No Physical Activity (%)",
    "h1_dsme_vs_no_activity.png",
    caption=(
        "Interpretation: States with higher DSME participation tend to have slightly lower physical inactivity. "
        "This supports that knowledge helps behavior change, but the effect is modest—knowledge alone is not enough."
    ),
    annotate_extremes=True
)
scatter_with_trend(
    df, KNOW, "obesity_pct",
    "H1: DSME vs Obesity",
    "DSME (% of adults with diabetes who took DSME)",
    "Obesity (%)",
    "h1_dsme_vs_obesity.png",
    caption=(
        "Interpretation: The trend is nearly flat—DSME participation shows little association with obesity at the state level. "
        "This suggests that even with knowledge, other forces (barriers) limit improvements in weight outcomes."
    ),
    annotate_extremes=True
)
scatter_with_trend(
    df, KNOW, "current_smoke_pct",
    "H1: DSME vs Current Smoking",
    "DSME (% of adults with diabetes who took DSME)",
    "Current Smoking (%)",
    "h1_dsme_vs_smoking.png",
    caption=(
        "Interpretation: The relationship is weak and slightly negative—higher DSME is associated with somewhat lower smoking rates. "
        "Education may help, but effects are small without addressing barriers."
    ),
    annotate_extremes=True
)


# H2 — Barriers vs Behaviors (3 plots)

scatter_with_trend(
    df, "barrier_index", "no_activity_pct",
    "H2: Barriers vs Physical Inactivity",
    "Barrier Index (higher = worse barriers)",
    "No Physical Activity (%)",
    "h2_barrier_vs_no_activity.png",
    caption=(
        "Interpretation: Higher barrier levels are strongly associated with more inactivity. "
        "Barriers (cost, access, mental distress) are powerful drivers of unhealthy behavior."
    ),
    annotate_extremes=True
)
scatter_with_trend(
    df, "barrier_index", "obesity_pct",
    "H2: Barriers vs Obesity",
    "Barrier Index (higher = worse barriers)",
    "Obesity (%)",
    "h2_barrier_vs_obesity.png",
    caption=(
        "Interpretation: States with worse barriers have higher obesity prevalence. "
        "This indicates that structural and emotional barriers materially hinder healthy weight management."
    ),
    annotate_extremes=True
)
scatter_with_trend(
    df, "barrier_index", "current_smoke_pct",
    "H2: Barriers vs Current Smoking",
    "Barrier Index (higher = worse barriers)",
    "Current Smoking (%)",
    "h2_barrier_vs_smoking.png",
    caption=(
        "Interpretation: Smoking is higher where barriers are higher, consistent with coping behaviors under stress and poor access. "
        "This reinforces that barriers, not just knowledge, shape behavior."
    ),
    annotate_extremes=True
)


# H3 — Moderation: DSME × Barriers on Behaviors (3 plots)

two_line_interaction_plot(
    df, KNOW, "no_activity_pct", "barrier_index",
    "H3: DSME effect on Physical Inactivity",
    "DSME (%)",
    "No Physical Activity (%)",
    "h3_interaction_dsme_barrier_no_activity.png",
    caption=(
        "Interpretation: DSME has a stronger association with lower inactivity in LOW-barrier states than in HIGH-barrier states. "
        "Where barriers are high, the DSME slope flattens—knowledge loses power. This visualizes the 'execution gap'."
    )
)
two_line_interaction_plot(
    df, KNOW, "obesity_pct", "barrier_index",
    "H3: DSME effect on Obesity",
    "DSME (%)",
    "Obesity (%)",
    "h3_interaction_dsme_barrier_obesity.png",
    caption=(
        "Interpretation: In LOW-barrier states, higher DSME is modestly linked to lower obesity; "
        "in HIGH-barrier states, that improvement is weaker. Barriers blunt knowledge-driven change."
    )
)
two_line_interaction_plot(
    df, KNOW, "current_smoke_pct", "barrier_index",
    "H3: DSME effect on Current Smoking",
    "DSME (%)",
    "Current Smoking (%)",
    "h3_interaction_dsme_barrier_smoking.png",
    caption=(
        "Interpretation: The protective effect of DSME against smoking is stronger when barriers are lower. "
        "With higher barriers, DSME influence on smoking drops, again highlighting the execution gap."
    )
)

# H4 — Outcomes: simple pairwise + predicted vs actual (10 plots)

PREDICTORS = ["no_activity_pct", "obesity_pct", "current_smoke_pct", "barrier_index"]

# Pairwise: 4 predictors × 2 outcomes = 8 plots
for outc in OUTCOMES:
    for xcol in PREDICTORS:
        scatter_with_trend(
            df, xcol, outc,
            f"H4: {xcol.replace('_',' ').title()} vs {outc.replace('_',' ').title()}",
            xcol.replace('_',' ').title(),
            outc.replace('_',' ').title(),
            f"h4_{xcol}_vs_{outc}.png",
            caption=(
                "Interpretation: A positive slope means the predictor is associated with higher disease burden at the state level. "
                "This illustrates how behaviors and barriers contribute to chronic disease prevalence."
            ),
            annotate_extremes=False
        )

# Predicted vs Actual: 2 plots (one per outcome)
for outc in OUTCOMES:
    predicted_vs_actual(
        df, outc, PREDICTORS,
        f"H4: Predicted vs Actual — {outc.replace('_',' ').title()}",
        f"h4_pred_vs_actual_{outc}.png",
        caption=(
            "Interpretation: Points close to the 45° line indicate good model fit. "
            "Using behaviors plus barriers to predict outcomes shows that these factors together explain a large share of state-level variation."
        )
    )

print("\nAll 19 captioned figures saved to:", FIGD)
