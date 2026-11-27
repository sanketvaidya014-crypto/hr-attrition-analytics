# HR Analytics: Employee Attrition & Salary Insights

**Business question:** *Which departments, roles and experience levels have the highest attrition, and how do pay and satisfaction affect it?*

An end-to-end project: **SQL** for department, role, tenure, promotion and pay analysis; **Python** for EDA, **statistical testing**, correlation analysis, workforce **segmentation** and a **logistic regression** attrition model; outputs an **attrition dashboard** and a **high-risk employee profile report** with a prioritised retention strategy.

## Dataset
[IBM HR Analytics Employee Attrition & Performance (Kaggle)](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset): 1,470 employees, 35 columns. It is a **fictional dataset created by IBM data scientists**, so it demonstrates the method rather than describing a real company.
Save it as `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv`.

## Project structure
```
data/raw/             source CSV (git-ignored)
sql/                  8 queries (SQLite)
src/common.py         paths, feature engineering (compa-ratio etc.)
src/load_db.py        validation + cleaning, loads SQLite
src/eda_stats.py      runs the SQL, dashboard, hypothesis tests, correlation heatmap
src/segmentation.py   k-means workforce segments
src/model.py          logistic regression, odds ratios, risk list, high-risk report
src/make_sample_data.py   synthetic data for testing ONLY
outputs/              figures/, tables/, attrition_insights.md, high_risk_profile_report.md
```

## How to run
```bash
pip install -r requirements.txt
python src/load_db.py
python src/eda_stats.py
python src/segmentation.py
python src/model.py
```
No dataset yet? `python src/make_sample_data.py` makes a synthetic file to test the pipeline. **Never report numbers from it as findings.**

## SQL analysis
| File | Question | Techniques |
|---|---|---|
| 01_overall_attrition | Headline KPIs, leavers vs stayers | conditional aggregation |
| 02_attrition_by_department | Attrition, pay, tenure, promotion gap, overtime per department | `CROSS JOIN` benchmark, gap vs company |
| 03_attrition_by_job_role | Role ranking and share of all leavers | `RANK`, `SUM() OVER ()` |
| 04_attrition_by_experience | Tenure, total experience, job level | `UNION ALL` long format, `CASE` bands |
| 05_promotion_gap | Years since promotion, "never promoted" employees | derived flags |
| 06_salary_vs_peers | Pay vs same-level peers (compa-ratio) | CTE, join to level average |
| 07_satisfaction_and_workload | Satisfaction, overtime, travel, stock options | long-format pivot |
| 08_risk_segments | Rule-based risk segments with lift | prioritised `CASE`, window share |

## Python and statistics
- **Data validation:** duplicate IDs, constant columns, rating ranges, tenure logic.
- **Hypothesis tests:** chi-square + Cramer's V (categorical), Mann-Whitney + rank-biserial r (numeric), **Benjamini-Hochberg correction** for multiple testing; effect sizes reported next to p-values.
- **Correlation heatmap:** Spearman, because many features are ordinal.
- **Segmentation:** k-means on standardised features; k chosen by silhouette score; segments profiled by attrition.
- **Model:** logistic regression (C tuned by cross-validation), with **VIF-based pruning** of collinear features, compared with a random forest and a baseline; threshold tuned on out-of-fold predictions; metrics include ROC-AUC, PR-AUC, calibration, Brier score and **top-10% lift** (how many leavers HR captures by contacting the riskiest 10%).
- **Interpretation:** odds ratios with **bootstrap 95% confidence intervals**; per-employee top risk drivers.

## Responsible-use choices
- **Age, gender and marital status are not model inputs.** A **fairness audit** compares high-risk flag rates across these groups anyway.
- The dataset has **no salary-satisfaction column**, so pay fairness is measured with **compa-ratio** (income / median income at the same job level) and satisfaction with `JobSatisfaction`. This is stated explicitly rather than hidden.
- Risk scores are for targeting support and retention conversations, **not** for punitive decisions.

## Outputs
| Deliverable | File |
|---|---|
| Attrition dashboard | `outputs/figures/attrition_dashboard.png` |
| High-risk employee profile report | `outputs/high_risk_profile_report.md`, `outputs/figures/high_risk_profile.png` |
| High-risk employee list (restricted use) | `outputs/tables/high_risk_employees.csv` |
| Insights, statistical tests, odds ratios | `attrition_insights.md`, `statistical_tests.csv`, `odds_ratios.csv` |

## Results
Run the pipeline, then paste the key numbers from `outputs/attrition_insights.md` and `outputs/high_risk_profile_report.md` here and add:
```markdown
![Attrition dashboard](outputs/figures/attrition_dashboard.png)
![High-risk profile](outputs/figures/high_risk_profile.png)
```

## Limitations
- Fictional, single-snapshot data with no leave dates: the model estimates propensity, not timing.
- Associations are not causes; retention actions should be piloted with a control group.
- Small dataset (1,470 rows, about 230 leavers), so model estimates carry uncertainty (see the bootstrap intervals).

## Interview talking points
- "I corrected for multiple testing and reported effect sizes, not just p-values."
- "There was no salary-satisfaction field, so I built a compa-ratio against same-level peers and said so."
- "I excluded protected attributes from the model and audited outcomes across groups anyway."
- "I evaluated the model by how many leavers HR captures in the top 10% of risk, because that matches HR's real capacity."
