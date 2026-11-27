"""Clean the IBM HR Attrition CSV and load it into SQLite (data/hr.db, table `employees`)."""
import sqlite3

import pandas as pd

from common import DB, RAW

CANDIDATES = ["WA_Fn-UseC_-HR-Employee-Attrition.csv", "HR-Employee-Attrition.csv", "HR_Employee_Attrition.csv"]
REQUIRED = ["Age", "Attrition", "BusinessTravel", "Department", "Education", "EducationField", "EmployeeNumber",
            "EnvironmentSatisfaction", "Gender", "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction", "MaritalStatus",
            "MonthlyIncome", "NumCompaniesWorked", "OverTime", "PercentSalaryHike", "PerformanceRating",
            "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance",
            "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager", "DistanceFromHome"]


def main() -> None:
    src = next((RAW / f for f in CANDIDATES if (RAW / f).exists()), None)
    if src is None:
        raise SystemExit(f"No dataset found in {RAW}.\nDownload 'IBM HR Analytics Employee Attrition & Performance' from Kaggle "
                         f"(pavansubhasht/ibm-hr-analytics-attrition-dataset) and save it as {CANDIDATES[0]}, "
                         "or run `python src/make_sample_data.py` for a synthetic demo file.")
    df = pd.read_csv(src)
    df.columns = df.columns.str.strip().str.replace("\ufeff", "")   # a BOM sometimes prefixes the first column ("ï»¿Age")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns {missing}. Found: {list(df.columns)}")
    n0 = len(df)
    df = df.drop_duplicates("EmployeeNumber")
    const = [c for c in df.columns if df[c].nunique() <= 1]            # EmployeeCount, Over18, StandardHours in the IBM file
    df = df.drop(columns=const)
    nulls = int(df.isna().sum().sum())
    ranges_ok = all(df[c].between(1, 4).all() for c in ["JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance"])
    tenure_ok = bool((df.YearsAtCompany <= df.TotalWorkingYears).all() and (df.YearsSinceLastPromotion <= df.YearsAtCompany).all())
    df["attrition_flag"] = (df.Attrition.str.strip() == "Yes").astype(int)
    if DB.exists():
        DB.unlink()
    with sqlite3.connect(DB) as con:
        df.to_sql("employees", con, index=False)
        con.execute("CREATE INDEX ix_emp_dept ON employees(Department)")
    print(f"Source: {src.name}\nEmployees: {len(df):,} ({n0 - len(df)} duplicates dropped) | constant columns dropped: {const}\n"
          f"Missing values: {nulls} | satisfaction scores within 1-4: {ranges_ok} | tenure logic consistent: {tenure_ok}\n"
          f"Attrition rate: {df.attrition_flag.mean():.2%}\nDatabase ready: {DB}")


if __name__ == "__main__":
    main()
