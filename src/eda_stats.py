"""SQL analysis + EDA + statistical tests + attrition dashboard.  Usage: python src/eda_stats.py (after load_db.py)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr

from common import FIG, NON_FEATURES, OUT, TAB, TARGET, engineer, load_employees, run_all_sql

sns.set_theme(style="whitegrid", context="notebook")
BLUE, RED, GREEN = "#2F5D8A", "#C0504D", "#3E8E5A"


def bh_adjust(p):
    """Benjamini-Hochberg false-discovery-rate adjustment."""
    p = np.asarray(p); n = len(p); order = np.argsort(p)
    adj = np.empty(n); prev = 1.0
    for rank, i in zip(range(n, 0, -1), order[::-1]):
        prev = min(prev, p[i] * n / rank); adj[i] = prev
    return adj


def statistical_tests(df):
    """Each feature vs attrition: chi-square + Cramer's V (categorical) / Mann-Whitney + rank-biserial r (numeric)."""
    rows = []
    for c in df.columns.difference(NON_FEATURES):
        if not pd.api.types.is_numeric_dtype(df[c]):
            t = pd.crosstab(df[c], df[TARGET]); chi2, p, _, _ = chi2_contingency(t, correction=False)
            rows.append((c, "chi-square", p, np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))), np.nan))
        else:
            a, b = df.loc[df[TARGET] == 1, c], df.loc[df[TARGET] == 0, c]
            u, p = mannwhitneyu(a, b, alternative="two-sided")
            r = 2 * u / (len(a) * len(b)) - 1                        # rank-biserial: >0 means leavers score higher
            rows.append((c, "Mann-Whitney", p, abs(r), r))
    t = pd.DataFrame(rows, columns=["feature", "test", "p_value", "effect_size", "direction_r"])
    t["p_adj_BH"] = bh_adjust(t.p_value.values)
    t["significant_5pct"] = t.p_adj_BH < .05
    return t.sort_values("effect_size", ascending=False).reset_index(drop=True)


def card(ax, title, value, sub, color="#1F2D3D"):
    ax.set_facecolor("#F3F6FA"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_edgecolor("#D5DCE6")
    ax.text(.06, .72, title, fontsize=11, color="#555", transform=ax.transAxes)
    ax.text(.06, .28, value, fontsize=24, fontweight="bold", color=color, transform=ax.transAxes)
    ax.text(.55, .32, sub, fontsize=10.5, color="#555", transform=ax.transAxes)


def rate_bars(ax, labels, vals, title, overall, horizontal=False):
    labels = [str(l) for l in labels]
    if horizontal:
        bars = ax.barh(labels, vals, color=BLUE); ax.invert_yaxis(); ax.axvline(overall, color=RED, ls="--", lw=1)
        for b, v in zip(bars, vals): ax.text(v + .3, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8)
        ax.set_xlabel("Attrition rate (%)")
    else:
        bars = ax.bar(labels, vals, color=BLUE); ax.axhline(overall, color=RED, ls="--", lw=1, label=f"company {overall:.1f}%")
        for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width() / 2, v + .3, f"{v:.1f}%", ha="center", fontsize=9)
        ax.set_ylabel("Attrition rate (%)"); ax.legend(fontsize=8)
    ax.set_title(title)


def main():
    sq = run_all_sql()
    df = engineer(load_employees())
    ov = sq["01_overall_attrition"].iloc[0]; overall = float(ov.attrition_rate_pct)
    dep, role, exp = sq["02_attrition_by_department"], sq["03_attrition_by_job_role"], sq["04_attrition_by_experience"]
    promo, pay, sat = sq["05_promotion_gap"], sq["06_salary_vs_peers"], sq["07_satisfaction_and_workload"]

    tests = statistical_tests(df); tests.round(4).to_csv(TAB / "statistical_tests.csv", index=False)

    def c_dept(ax): rate_bars(ax, dep.Department.str.replace("Research & Development", "R&D"), dep.attrition_rate_pct, "Attrition by department", overall)
    def c_role(ax):
        r = role.sort_values("attrition_rate_pct", ascending=False)
        short = r.Department.str.replace("Research & Development", "R&D").str.replace("Human Resources", "HR")
        rate_bars(ax, r.JobRole + " (" + short + ")", r.attrition_rate_pct, "Attrition by job role (department)", overall, horizontal=True)
        ax.tick_params(axis="y", labelsize=8)
    def c_tenure(ax):
        e = exp[exp.dimension == "Years at company"]; rate_bars(ax, e.band.str[3:], e.attrition_rate_pct, "Attrition by tenure", overall)
    def c_promo(ax): rate_bars(ax, promo.promo_band.str[3:], promo.attrition_rate_pct, "Attrition by years since last promotion", overall); ax.tick_params(axis="x", labelsize=8)
    def c_pay(ax):
        rate_bars(ax, pay.pay_vs_peers.str[3:].str.replace(" (at market)", "", regex=False), pay.attrition_rate_pct, "Attrition by pay vs peers (same job level)", overall)
        ax.tick_params(axis="x", labelsize=7, rotation=15)
    def c_sat(ax):
        s = sat[sat.dimension == "JobSatisfaction"]; rate_bars(ax, ["1 Low", "2", "3", "4 High"][: len(s)], s.attrition_rate_pct, "Attrition by job satisfaction", overall)
    charts = [("attrition_by_department", c_dept), ("attrition_by_job_role", c_role), ("attrition_by_tenure", c_tenure),
              ("attrition_by_promotion_gap", c_promo), ("attrition_by_pay_vs_peers", c_pay), ("attrition_by_job_satisfaction", c_sat)]
    for name, fn in charts:
        fig, ax = plt.subplots(figsize=(8, 4.6)); fn(ax); fig.tight_layout(); fig.savefig(FIG / f"{name}.png", dpi=150); plt.close(fig)

    fig = plt.figure(figsize=(21, 13)); gs = fig.add_gridspec(3, 12, height_ratios=[.4, 1, 1], hspace=.55, wspace=2)
    cards = [("Headcount", f"{int(ov.headcount):,}", ""), ("Leavers", f"{int(ov.leavers):,}", ""),
             ("Attrition rate", f"{overall:.1f}%", ""),
             ("Avg income: leavers vs stayers", f"${ov.avg_income_leavers:,.0f}", f"vs ${ov.avg_income_stayers:,.0f}")]
    for i, c in enumerate(cards): card(fig.add_subplot(gs[0, i * 3:(i + 1) * 3]), *c, color=RED if i == 2 else "#1F2D3D")
    for i, (_, fn) in enumerate(charts):
        r, c = divmod(i, 3); fn(fig.add_subplot(gs[1 + r, c * 4:(c + 1) * 4]))
    fig.suptitle("HR Attrition Dashboard", fontsize=19, fontweight="bold", y=.97)
    fig.savefig(FIG / "attrition_dashboard.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    cols = ["Age", "MonthlyIncome", "compa_ratio", "JobLevel", "TotalWorkingYears", "YearsAtCompany", "YearsSinceLastPromotion",
            "YearsWithCurrManager", "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "DistanceFromHome",
            "NumCompaniesWorked", "StockOptionLevel", TARGET]
    corr = df[cols].corr(method="spearman")
    corr.round(3).to_csv(TAB / "correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), 1), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Spearman correlation heatmap (attrition_flag = 1 means left)"); fig.tight_layout()
    fig.savefig(FIG / "correlation_heatmap.png", dpi=150); plt.close(fig)

    top = tests.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top.feature, top.effect_size, color=[BLUE if s else "#B5BFCC" for s in top.significant_5pct])
    ax.set(title="Strength of association with attrition (dark = significant after FDR correction)", xlabel="Effect size (Cramer's V / |rank-biserial r|)")
    ax.title.set_fontsize(10); fig.tight_layout(); fig.savefig(FIG / "effect_sizes.png", dpi=150); plt.close(fig)

    # ---- insights (numbers computed from the data)
    d_top, d_low = dep.iloc[0], dep.iloc[-1]
    r_top, r_low = role.iloc[0], role.iloc[-1]
    e = exp[exp.dimension == "Years at company"].set_index("band")
    jl = exp[exp.dimension == "Job level"].set_index("band")
    pb_hi, pb_lo = promo.loc[promo.attrition_rate_pct.idxmax()], promo.loc[promo.attrition_rate_pct.idxmin()]
    rho, rho_p = spearmanr(df.compa_ratio, df[TARGET])
    s_js = sat[sat.dimension == "JobSatisfaction"].set_index("value").attrition_rate_pct
    s_ot = sat[sat.dimension == "OverTime"].set_index("value").attrition_rate_pct
    sig = tests[tests.significant_5pct].head(6).feature.tolist()
    L = ["# Attrition insights (auto-generated from the data currently loaded)\n",
         f"Overall attrition: **{overall:.1f}%** ({int(ov.leavers):,} of {int(ov.headcount):,} employees).\n",
         f"1. **Department:** *{d_top.Department}* has the highest attrition ({d_top.attrition_rate_pct:.1f}%, {d_top.vs_overall_pp:+.1f} pp vs company); *{d_low.Department}* the lowest ({d_low.attrition_rate_pct:.1f}%).",
         f"2. **Role:** *{r_top.JobRole}* ({r_top.Department}) leads at {r_top.attrition_rate_pct:.1f}%; *{r_low.JobRole}* ({r_low.Department}) is lowest at {r_low.attrition_rate_pct:.1f}%. "
         f"The top-ranked role accounts for {r_top.share_of_all_leavers_pct:.1f}% of all leavers.",
         f"3. **Experience:** employees with 0-1 years at the company leave at {e.loc['1) 0-1 yrs', 'attrition_rate_pct']:.1f}% vs {e.loc['4) 10+ yrs', 'attrition_rate_pct']:.1f}% for 10+ years; "
         f"job level 1 attrition is {jl.loc['Level 1', 'attrition_rate_pct']:.1f}% vs {jl.loc['Level 4', 'attrition_rate_pct'] if 'Level 4' in jl.index else float('nan'):.1f}% at level 4.",
         f"4. **Promotion gap:** attrition is highest for '{pb_hi.promo_band[3:]}' ({pb_hi.attrition_rate_pct:.1f}%) and lowest for '{pb_lo.promo_band[3:]}' ({pb_lo.attrition_rate_pct:.1f}%).",
         f"5. **Pay vs peers (salary-satisfaction proxy):** employees paid below 85% of their level's average leave at {pay.iloc[0].attrition_rate_pct:.1f}% vs {pay.iloc[-1].attrition_rate_pct:.1f}% for those above 115%. "
         f"Spearman correlation of compa-ratio with leaving: {rho:+.3f} (p={rho_p:.3g}).",
         f"6. **Satisfaction and workload:** job satisfaction 1 vs 4 attrition: {s_js.iloc[0]:.1f}% vs {s_js.iloc[-1]:.1f}%; overtime Yes vs No: {s_ot.get('Yes', float('nan')):.1f}% vs {s_ot.get('No', float('nan')):.1f}%.\n",
         "## Statistically significant drivers (Benjamini-Hochberg adjusted p < 0.05, ranked by effect size)\n",
         ", ".join(sig) if sig else "none",
         "\n## Notes\n",
         "- The dataset has **no salary-satisfaction field**; pay fairness is measured with compa-ratio (income / median income of the same job level), and satisfaction with JobSatisfaction.",
         "- Associations are not causes. Significance tests show whether an association is unlikely to be chance, effect sizes show how large it is."]
    (OUT / "attrition_insights.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
