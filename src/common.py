"""Shared paths, data access and feature engineering."""
import pathlib
import sqlite3

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DB = ROOT / "data" / "hr.db"
SQL_DIR, OUT = ROOT / "sql", ROOT / "outputs"
FIG, TAB, MOD = OUT / "figures", OUT / "tables", OUT / "models"
for _d in (RAW, FIG, TAB, MOD):
    _d.mkdir(parents=True, exist_ok=True)

TARGET = "attrition_flag"
PROTECTED = ["Age", "Gender", "MaritalStatus"]          # kept for EDA / fairness audit, NOT used by the model
NON_FEATURES = ["EmployeeNumber", "Attrition", TARGET, "MonthlyRate", "DailyRate", "HourlyRate"]  # IDs, target, noisy rate columns


def run_all_sql() -> dict:
    out = {}
    with sqlite3.connect(DB) as con:
        for f in sorted(SQL_DIR.glob("*.sql")):
            out[f.stem] = pd.read_sql_query(f.read_text(), con)
            out[f.stem].to_csv(TAB / f"{f.stem}.csv", index=False)
    return out


def load_employees() -> pd.DataFrame:
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query("SELECT * FROM employees", con)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features; none uses the target."""
    df = df.copy()
    df["compa_ratio"] = df.MonthlyIncome / df.groupby("JobLevel").MonthlyIncome.transform("median")   # pay vs peers at same level
    df["promo_gap_ratio"] = df.YearsSinceLastPromotion / (df.YearsAtCompany + 1)
    df["tenure_per_employer"] = df.TotalWorkingYears / (df.NumCompaniesWorked + 1)                    # job-hopping proxy
    return df
