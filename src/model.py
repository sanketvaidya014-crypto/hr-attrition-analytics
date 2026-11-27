"""Logistic regression for attrition probability + high-risk employee profile report.
Usage: python src/model.py (after load_db.py)"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, average_precision_score,
                             brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import FIG, MOD, OUT, PROTECTED, TAB, TARGET, engineer, load_employees

SEED = 42
sns.set_theme(style="whitegrid", context="notebook")
BLUE, RED, GREY = "#2F5D8A", "#C0504D", "#8A8A8A"
NUM = ["DistanceFromHome", "Education", "JobInvolvement", "JobLevel", "JobSatisfaction", "EnvironmentSatisfaction",
       "RelationshipSatisfaction", "WorkLifeBalance", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
       "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear", "YearsAtCompany", "YearsInCurrentRole",
       "YearsSinceLastPromotion", "YearsWithCurrManager", "compa_ratio", "promo_gap_ratio", "tenure_per_employer"]
CAT = ["BusinessTravel", "Department", "EducationField", "JobRole", "OverTime"]


def prune_vif(df, cols, limit=10.0):
    """Drop the most collinear numeric feature until all VIFs are below `limit` (VIF = 1 / (1 - R^2))."""
    cols, dropped = list(cols), []
    while len(cols) > 2:
        v = {c: 1 / max(1 - LinearRegression().fit(df[[o for o in cols if o != c]], df[c]).score(df[[o for o in cols if o != c]], df[c]), 1e-9) for c in cols}
        worst = max(v, key=v.get)
        if v[worst] <= limit: break
        cols.remove(worst); dropped.append((worst, round(v[worst], 1)))
    final = {c: 1 / max(1 - LinearRegression().fit(df[[o for o in cols if o != c]], df[c]).score(df[[o for o in cols if o != c]], df[c]), 1e-9) for c in cols}
    return cols, dropped, pd.Series(final).round(2).sort_values(ascending=False)


def make_pre(num, cat):
    return ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat)],
                             sparse_threshold=0)


def best_threshold(y, p):
    grid = np.arange(.05, .8, .01)
    return float(grid[np.argmax([f1_score(y, p >= t) for t in grid])])


def top_decile(y, p, frac=.10):
    k = max(1, int(round(len(y) * frac))); idx = np.argsort(-p)[:k]
    return y.values[idx].mean() / y.mean(), y.values[idx].sum() / y.sum()   # lift, recall captured


def main():
    df = engineer(load_employees())
    num, dropped, vif = prune_vif(df, NUM)
    vif.to_csv(TAB / "vif_numeric_features.csv", header=["VIF"])
    X, y = df[num + CAT], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    print(f"Numeric features kept: {len(num)} (dropped for VIF>10: {dropped or 'none'})")

    lr_pipe = Pipeline([("pre", make_pre(num, CAT)), ("model", LogisticRegression(max_iter=3000))])
    gs = GridSearchCV(lr_pipe, {"model__C": [.03, .1, .3, 1, 3]}, cv=cv, scoring="roc_auc").fit(Xtr, ytr)
    C = gs.best_params_["model__C"]
    models = {"Baseline (prior)": Pipeline([("pre", make_pre(num, CAT)), ("model", DummyClassifier(strategy="prior"))]),
              f"Logistic Regression (C={C})": gs.best_estimator_,
              "Random Forest (comparison)": Pipeline([("pre", make_pre(num, CAT)), ("model", RandomForestClassifier(
                  n_estimators=400, min_samples_leaf=5, random_state=SEED, n_jobs=-1))])}
    rows, fitted = [], {}
    for name, pipe in models.items():
        oof = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        thr = best_threshold(ytr, oof) if not name.startswith("Baseline") else .5
        pipe.fit(Xtr, ytr); p = pipe.predict_proba(Xte)[:, 1]; yhat = p >= thr
        lift, cap = top_decile(yte, p)
        fitted[name] = (pipe, thr, p)
        rows.append({"model": name, "cv_roc_auc": round(roc_auc_score(ytr, oof), 4), "test_roc_auc": roc_auc_score(yte, p),
                     "test_pr_auc": average_precision_score(yte, p), "threshold": thr, "precision": precision_score(yte, yhat, zero_division=0),
                     "recall": recall_score(yte, yhat), "f1": f1_score(yte, yhat), "brier": brier_score_loss(yte, p),
                     "top10pct_lift": lift, "top10pct_leaver_capture": cap})
    metrics = pd.DataFrame(rows).round(4); metrics.to_csv(TAB / "model_metrics.csv", index=False)
    print(metrics.to_string(index=False))
    lname = [n for n in fitted if n.startswith("Logistic")][0]
    lr, thr, plr = fitted[lname]

    # ---- evaluation figure
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.8))
    for n, (_, _, p) in fitted.items():
        if n.startswith("Baseline"): continue
        RocCurveDisplay.from_predictions(yte, p, name=n.split(" (")[0], ax=axes[0]); PrecisionRecallDisplay.from_predictions(yte, p, name=n.split(" (")[0], ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k--", lw=.8); axes[0].set_title("ROC curve (test set)")
    axes[1].axhline(yte.mean(), color="k", ls="--", lw=.8); axes[1].set_title("Precision-recall curve (test set)")
    fr, mp = calibration_curve(yte, plr, n_bins=5, strategy="quantile")
    axes[2].plot(mp, fr, "o-", color=BLUE, label="Logistic Regression"); axes[2].plot([0, max(mp.max(), fr.max())], [0, max(mp.max(), fr.max())], "k--", lw=.8)
    axes[2].set(title="Calibration (do predicted risks match reality?)", xlabel="Mean predicted probability", ylabel="Observed attrition rate"); axes[2].legend()
    ConfusionMatrixDisplay.from_predictions(yte, plr >= thr, display_labels=["Stay", "Leave"], cmap="Blues", ax=axes[3], colorbar=False)
    axes[3].set_title(f"Confusion matrix (threshold {thr:.2f})"); axes[3].grid(False)
    fig.tight_layout(); fig.savefig(FIG / "model_evaluation.png", dpi=150); plt.close(fig)

    # ---- odds ratios with bootstrap 95% CI (preprocessing fixed once, so columns stay aligned)
    pre = make_pre(num, CAT).fit(Xtr); Xt = pre.transform(Xtr)
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    point = LogisticRegression(max_iter=3000, C=C).fit(Xt, ytr).coef_[0]
    rng = np.random.default_rng(SEED); boots = []
    for _ in range(200):
        i = rng.integers(0, len(ytr), len(ytr))
        boots.append(LogisticRegression(max_iter=3000, C=C).fit(Xt[i], ytr.values[i]).coef_[0])
    lo, hi = np.exp(np.percentile(boots, 2.5, axis=0)), np.exp(np.percentile(boots, 97.5, axis=0))
    orr = pd.DataFrame({"feature": names, "odds_ratio": np.exp(point), "ci_low": lo, "ci_high": hi})
    orr["ci_excludes_1"] = (orr.ci_low > 1) | (orr.ci_high < 1)
    orr = orr.sort_values("odds_ratio", ascending=False); orr.round(3).to_csv(TAB / "odds_ratios.csv", index=False)
    sel = orr.reindex(orr.assign(m=np.abs(np.log(orr.odds_ratio))).sort_values("m", ascending=False).head(14).index).sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.errorbar(sel.odds_ratio, range(len(sel)), xerr=[sel.odds_ratio - sel.ci_low, sel.ci_high - sel.odds_ratio], fmt="none",
                ecolor=[RED if s else GREY for s in sel.ci_excludes_1], lw=2)
    ax.scatter(sel.odds_ratio, range(len(sel)), c=[RED if s else GREY for s in sel.ci_excludes_1], zorder=3)
    ax.axvline(1, color="k", lw=.8); ax.set_xscale("log"); ax.set_yticks(range(len(sel))); ax.set_yticklabels(sel.feature)
    ax.set(title="Odds ratios with bootstrap 95% CI (red = CI excludes 1)", xlabel="Odds ratio per 1 SD (numeric) / vs baseline category (log scale)")
    fig.tight_layout(); fig.savefig(FIG / "odds_ratios.png", dpi=150); plt.close(fig)

    # ---- score every employee out-of-fold; explain with per-employee top drivers from the full-data model
    oof_all = cross_val_predict(Pipeline([("pre", make_pre(num, CAT)), ("model", LogisticRegression(max_iter=3000, C=C))]), X, y, cv=cv, method="predict_proba")[:, 1]
    final = Pipeline([("pre", make_pre(num, CAT)), ("model", LogisticRegression(max_iter=3000, C=C))]).fit(X, y)
    joblib.dump({"pipeline": final, "threshold": thr, "features": num + CAT}, MOD / "attrition_model.joblib")
    Xf = final.named_steps["pre"].transform(X); fn = [n.split("__", 1)[1] for n in final.named_steps["pre"].get_feature_names_out()]
    contrib = Xf * final.named_steps["model"].coef_[0]
    drivers = [", ".join(fn[j] for j in np.argsort(-row)[:3] if row[j] > 0) for row in contrib]
    sc = df.assign(attrition_probability=oof_all, top_risk_drivers=drivers)
    act = sc[sc.Attrition == "No"].copy()
    act["risk_rank_pct"] = act.attrition_probability.rank(pct=True, ascending=False)
    act["risk_tier"] = np.select([act.risk_rank_pct <= .10, act.risk_rank_pct <= .30], ["High", "Medium"], "Low")
    cols = ["EmployeeNumber", "attrition_probability", "risk_tier", "Department", "JobRole", "JobLevel", "OverTime", "MonthlyIncome",
            "compa_ratio", "YearsAtCompany", "YearsSinceLastPromotion", "JobSatisfaction", "top_risk_drivers"]
    risk = act.sort_values("attrition_probability", ascending=False)[cols].round({"attrition_probability": 4, "compa_ratio": 2})
    risk.to_csv(TAB / "high_risk_employees.csv", index=False)

    # ---- profile of the High tier vs everyone else (current employees)
    hi_m = act.risk_tier == "High"
    levers = [("Works overtime", act.OverTime == "Yes", "Review workload and overtime: cap sustained overtime, add headcount or rebalance projects."),
              ("No stock options", act.StockOptionLevel == 0, "Extend equity or long-term incentives to roles that currently have none."),
              ("Paid below peers (<95% of level median)", act.compa_ratio < .95, "Run a pay-equity review and adjust below-market salaries."),
              ("4+ years since last promotion", act.YearsSinceLastPromotion >= 4, "Hold career-path conversations and set promotion criteria and timelines."),
              ("Low job satisfaction (1-2)", act.JobSatisfaction <= 2, "Start manager 1:1s and job-redesign for low-satisfaction roles."),
              ("Frequent business travel", act.BusinessTravel == "Travel_Frequently", "Reduce or rotate travel; offer travel-recovery time."),
              ("Commute of 15+ km", act.DistanceFromHome >= 15, "Offer hybrid, remote or commute support."),
              ("Entry level (JobLevel 1)", act.JobLevel == 1, "Strengthen onboarding, mentoring and early-career growth paths."),
              ("Low work-life balance (1-2)", act.WorkLifeBalance <= 2, "Introduce flexible hours and workload check-ins.")]
    lv = pd.DataFrame([{"factor": n, "high_risk_pct": 100 * m[hi_m].mean(), "other_employees_pct": 100 * m[~hi_m].mean(), "action": a} for n, m, a in levers])
    lv["gap_pp"] = lv.high_risk_pct - lv.other_employees_pct; lv = lv.sort_values("gap_pp", ascending=False)
    lv.round(1).to_csv(TAB / "high_risk_factors.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5.2)); t = lv.iloc[::-1]; y_ = np.arange(len(t))
    ax.barh(y_ + .2, t.high_risk_pct, .4, color=RED, label="High-risk tier"); ax.barh(y_ - .2, t.other_employees_pct, .4, color=GREY, label="Other employees")
    ax.set_yticks(y_); ax.set_yticklabels(t.factor); ax.set(title="Who is in the high-risk tier? Share of employees with each factor", xlabel="% of group"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "high_risk_profile.png", dpi=150); plt.close(fig)

    num_prof = act.groupby(hi_m.map({True: "High-risk", False: "Others"})).agg(
        employees=("EmployeeNumber", "size"), avg_monthly_income=("MonthlyIncome", "mean"), avg_compa_ratio=("compa_ratio", "mean"),
        avg_tenure_years=("YearsAtCompany", "mean"), avg_years_since_promotion=("YearsSinceLastPromotion", "mean"),
        avg_job_satisfaction=("JobSatisfaction", "mean"), avg_distance_km=("DistanceFromHome", "mean")).T.round(2)
    dept_mix = pd.DataFrame({"high_risk_n": act[hi_m].Department.value_counts(), "workforce_n": act.Department.value_counts()}).fillna(0)
    dept_mix["share_of_dept_flagged_pct"] = 100 * dept_mix.high_risk_n / dept_mix.workforce_n
    role_mix = pd.DataFrame({"high_risk_n": act[hi_m].JobRole.value_counts(), "workforce_n": act.JobRole.value_counts()}).fillna(0)
    role_mix["share_of_role_flagged_pct"] = 100 * role_mix.high_risk_n / role_mix.workforce_n
    role_mix = role_mix.sort_values("high_risk_n", ascending=False).head(5)
    common = pd.Series([d for ds in act[hi_m].top_risk_drivers for d in ds.split(", ") if d]).value_counts().head(5)

    # ---- fairness audit: protected attributes were NOT model inputs, but outcomes should still be compared across groups
    act["age_band"] = pd.cut(act.Age, [0, 29, 39, 49, 100], labels=["<30", "30-39", "40-49", "50+"])
    fa = pd.concat([act.groupby(g, observed=True).agg(employees=("EmployeeNumber", "size"), avg_risk=("attrition_probability", "mean"),
                    flagged_high_pct=("risk_tier", lambda s: 100 * (s == "High").mean())).assign(attribute=a)
                    for g, a in [("Gender", "Gender"), ("MaritalStatus", "MaritalStatus"), ("age_band", "Age band")]])
    fa.index.name = "group"; fa.round(3).to_csv(TAB / "fairness_audit.csv")
    ratio = fa.groupby("attribute").flagged_high_pct.apply(lambda s: s.max() / max(s.min(), .01))

    n_act, n_hi = len(act), int(hi_m.sum()); exp_leave = act.loc[hi_m, "attrition_probability"].sum()
    mr = metrics.set_index("model").loc[lname]
    top = lv.head(4)
    L = ["# High-risk employee profile report (auto-generated from the data currently loaded)\n",
         "## Summary\n",
         f"- Current employees scored: **{n_act:,}**. High-risk tier (top 10% by predicted attrition probability): **{n_hi}** employees; "
         f"their predicted probabilities sum to about **{exp_leave:.0f} expected leavers** if no action is taken.",
         f"- Model: {lname}; test ROC-AUC **{mr.test_roc_auc:.3f}**, PR-AUC {mr.test_pr_auc:.3f}. The top 10% of test employees by score contain "
         f"**{100 * mr.top10pct_leaver_capture:.0f}% of actual leavers** ({mr.top10pct_lift:.1f}x lift over random targeting).",
         "- Scores are out-of-fold (each employee is scored by a model that did not train on them).\n",
         "## What the high-risk profile looks like\n", num_prof.to_markdown(), "",
         "Share of each group with a risk factor:\n",
         lv[["factor", "high_risk_pct", "other_employees_pct", "gap_pp"]].round(1).to_markdown(index=False), "",
         "Most concentrated roles in the high-risk tier:\n", role_mix.round(1).to_markdown(), "",
         "Departments:\n", dept_mix.round(1).to_markdown(), "",
         "Most common top drivers behind individual high-risk scores: " + ", ".join(f"{k} ({v})" for k, v in common.items()) + ".\n",
         "## Retention strategy (prioritised by how over-represented each factor is in the high-risk tier)\n"]
    L += [f"{i}. **{r.factor}** ({r.high_risk_pct:.0f}% of high-risk vs {r.other_employees_pct:.0f}% of others): {r.action}" for i, r in enumerate(top.itertuples(), 1)]
    L += ["", "Pilot each action on a subset, compare with a control group, and measure retention before rolling out.\n",
          "## Fairness check\n",
          "Age, gender and marital status were **excluded** from the model. High-tier flag rates still differ across groups as follows "
          "(max/min ratio of the flag rate): " + ", ".join(f"{k} {v:.1f}x" for k, v in ratio.items()) + ". Review `outputs/tables/fairness_audit.csv`; "
          "large gaps can arise through correlated features (for example tenure or level) and should be examined before acting.\n",
          "## Caveats\n",
          "- The IBM HR dataset is a fictional, synthetic dataset; it demonstrates the method and does not describe a real company.",
          "- Data is a single snapshot with no leave dates, so the model estimates attrition propensity rather than timing.",
          "- Associations are not causes. Use the list to target support and conversations, **not** for individual punitive decisions; keep access to the employee-level file restricted."]
    (OUT / "high_risk_profile_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
