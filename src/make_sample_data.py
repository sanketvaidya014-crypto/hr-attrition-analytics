"""Generate a SYNTHETIC file with the IBM HR Attrition schema to test the pipeline end to end.
Numbers produced from it are NOT real findings. Use the real Kaggle dataset for the analysis."""
import numpy as np
import pandas as pd

from common import RAW

rng = np.random.default_rng(5)
n = 1470
ROLES = {"Sales": [("Sales Executive", .70, (2, 3)), ("Sales Representative", .20, (1, 1)), ("Manager", .10, (4, 5))],
         "Research & Development": [("Research Scientist", .40, (1, 2)), ("Laboratory Technician", .35, (1, 2)),
                                    ("Manufacturing Director", .12, (3, 4)), ("Healthcare Representative", .08, (2, 3)),
                                    ("Research Director", .05, (4, 5))],
         "Human Resources": [("Human Resources", .75, (1, 3)), ("Manager", .25, (4, 5))]}
dept = rng.choice(list(ROLES), n, p=[.30, .655, .045])
role, level = [], []
for d in dept:
    opts = ROLES[d]; i = rng.choice(len(opts), p=[o[1] for o in opts])
    role.append(opts[i][0]); level.append(int(rng.integers(opts[i][2][0], opts[i][2][1] + 1)))
level = np.array(level)
age = np.clip(rng.normal(37, 9, n), 18, 60).astype(int)
twy = np.clip(((age - 18) * rng.uniform(.25, .85, n) + (level - 1) * 1.5).astype(int), 0, 40)
yac = np.minimum((twy * rng.uniform(0, .8, n)).astype(int), twy)
yrole = np.minimum((yac * rng.uniform(0, 1, n)).astype(int), yac)
ypromo = np.minimum((yac * rng.uniform(0, 1, n)).astype(int), yac)
ymgr = np.minimum((yac * rng.uniform(0, 1, n)).astype(int), yac)
base = {1: 2800, 2: 5500, 3: 9500, 4: 13500, 5: 18000}
income = np.array([base[l] for l in level]) * rng.lognormal(0, .15, n)
income = (income + 60 * twy).round().astype(int)
ot = rng.random(n) < .28
travel = rng.choice(["Non-Travel", "Travel_Rarely", "Travel_Frequently"], n, p=[.10, .71, .19])
stock = rng.choice([0, 1, 2, 3], n, p=[.43, .40, .11, .06])
jsat, esat, rsat, wlb = (rng.integers(1, 5, n) for _ in range(4))
ncomp = rng.integers(0, 10, n)
dist = rng.integers(1, 30, n)
peer = pd.Series(income).groupby(level).transform("mean").values
compa = income / peer
logit = (1.3 * ot - .4 * (jsat - 2.5) - .3 * (esat - 2.5) + .9 * (stock == 0) - .06 * yac + .09 * ypromo + .035 * dist
         + .5 * (travel == "Travel_Frequently") + .09 * ncomp - .5 * (level >= 3) - 1.2 * (compa - 1) + rng.normal(0, .5, n))
lo, hi = -10., 5.
for _ in range(60):
    mid = (lo + hi) / 2
    if (1 / (1 + np.exp(-(logit + mid)))).mean() > .161: hi = mid
    else: lo = mid
shift = (lo + hi) / 2
attr = rng.random(n) < 1 / (1 + np.exp(-(logit + shift)))
df = pd.DataFrame({
    "Age": age, "Attrition": np.where(attr, "Yes", "No"), "BusinessTravel": travel,
    "DailyRate": rng.integers(100, 1500, n), "Department": dept, "DistanceFromHome": dist,
    "Education": rng.integers(1, 6, n), "EducationField": rng.choice(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"], n, p=[.41, .32, .11, .09, .05, .02]),
    "EmployeeCount": 1, "EmployeeNumber": np.arange(1, n + 1), "EnvironmentSatisfaction": esat,
    "Gender": rng.choice(["Male", "Female"], n, p=[.6, .4]), "HourlyRate": rng.integers(30, 100, n),
    "JobInvolvement": rng.integers(1, 5, n), "JobLevel": level, "JobRole": role, "JobSatisfaction": jsat,
    "MaritalStatus": rng.choice(["Married", "Single", "Divorced"], n, p=[.46, .32, .22]),
    "MonthlyIncome": income, "MonthlyRate": rng.integers(2000, 27000, n), "NumCompaniesWorked": ncomp,
    "Over18": "Y", "OverTime": np.where(ot, "Yes", "No"), "PercentSalaryHike": rng.integers(11, 26, n),
    "PerformanceRating": rng.choice([3, 4], n, p=[.85, .15]), "RelationshipSatisfaction": rsat,
    "StandardHours": 80, "StockOptionLevel": stock, "TotalWorkingYears": twy,
    "TrainingTimesLastYear": rng.integers(0, 7, n), "WorkLifeBalance": wlb, "YearsAtCompany": yac,
    "YearsInCurrentRole": yrole, "YearsSinceLastPromotion": ypromo, "YearsWithCurrManager": ymgr})
df.to_csv(RAW / "WA_Fn-UseC_-HR-Employee-Attrition.csv", index=False)
print(f"Synthetic sample written ({n:,} rows, attrition {attr.mean():.1%}). NOT real data.")
