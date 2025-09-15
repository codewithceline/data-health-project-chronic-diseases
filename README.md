# Knowledge vs. Execution: Chronic Disease and the Gap Between Health Education & Behavior

## Overview
Despite $4.9 trillion spent annually on U.S. healthcare, **6 in 10 Americans live with at least one chronic disease**.  
Most of these conditions (like diabetes, hypertension, and obesity) are preventable through lifestyle changes, and health education programs (e.g., DSME – Diabetes Self-Management Education) exist nationwide.  

But does knowledge actually translate into healthier behaviors—or do **barriers** like cost, access, and mental health prevent people from acting on what they know?  

This project uses **2017 CDC BRFSS data** to analyze the role of health knowledge, barriers, and behaviors in shaping chronic disease outcomes.

---

## Project Structure
data-health-projects/
│
├── data/
│   ├── raw/                # Original BRFSS data (state & individual level)
│   ├── processed/          # Cleaned & merged state-level datasets
│
├── notebooks/              # Step-by-step analysis scripts
│   ├── step1_dsme_2017.py             # Extract DSME participation
│   ├── step2_barriers_2017.py         # Calculate barriers (insurance, cost, MH access)
│   ├── step2_merge_barriers_2017.py   # Merge barriers with DSME data
│   ├── step3_behaviors_2017.py        # Extract behaviors (activity, obesity, smoking)
│   ├── step3_merge_behaviors_2017.py  # Merge behaviors with DSME + barriers
│   ├── step4_outcomes_2017.py         # Extract outcomes (diabetes, hypertension)
│   ├── step4_merge_outcomes_2017.py   # Merge outcomes with main dataset
│   ├── step5_state_analysis_2017.py   # Regression & hypothesis testing
│   └── step6_state_plots_2017.py      # Scatterplots & visualizations
│
├── outputs/
│   ├── analysis/           # Regression outputs & summary tables
│   └── figures/            # Final plots & visuals
│
├── README.md               # Project documentation
└── requirements.txt        # Python dependencies


---

## Key Findings
- **Knowledge helps, but modestly** – DSME participation slightly improved activity levels.  
- **Barriers matter more** – lack of coverage, cost issues, and mental health struggles strongly predicted worse behaviors.  
- **Knowledge × Barriers → Execution Gap** – education was more effective when barriers were low, but weaker when barriers were high.  
- **Behaviors + Barriers explain outcomes** – together, they explained much of the variation in state-level diabetes and hypertension prevalence.

---

## Example Visuals
- Scatterplot: DSME vs. Physical Inactivity (weak negative relationship)  
- Scatterplot: Barriers vs. Smoking Prevalence (strong positive relationship)  
- Interaction Plot: Knowledge × Barriers → execution gap revealed  
- Predicted vs. Actual: Diabetes and Hypertension prevalence explained  



## Tech Stack
- **Python 3.11**
- pandas, numpy, matplotlib, seaborn, statsmodels  
- pyreadstat (for CDC SAS transport files)  
- VS Code + PowerShell  



##  Next Steps
- Extend to **individual-level analysis** for more granular insights.  
- Add **social determinants of health (SDOH)** like income and food environment.  
- Use results to inform **policy recommendations** that go beyond education toward reducing barriers.  

