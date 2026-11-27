"""Workforce segmentation with k-means.  Usage: python src/segmentation.py (after load_db.py)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from common import FIG, TAB, TARGET, engineer, load_employees

sns.set_theme(style="whitegrid", context="notebook")
FEATS = ["JobLevel", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany", "YearsSinceLastPromotion", "NumCompaniesWorked",
         "DistanceFromHome", "JobSatisfaction", "WorkLifeBalance", "compa_ratio", "overtime"]


def main():
    df = engineer(load_employees())
    df["overtime"] = (df.OverTime == "Yes").astype(int)
    df["MonthlyIncome"] = np.log1p(df.MonthlyIncome)
    Z = StandardScaler().fit_transform(df[FEATS])
    scores = {k: silhouette_score(Z, KMeans(k, n_init=20, random_state=42).fit_predict(Z)) for k in range(3, 7)}
    k = max(scores, key=scores.get)                      # best silhouette among business-usable sizes (3-6)
    km = KMeans(k, n_init=20, random_state=42).fit(Z)
    df["segment"] = km.labels_
    z = pd.DataFrame(km.cluster_centers_, columns=FEATS)

    def label(i):
        top = z.loc[i].abs().sort_values(ascending=False).head(2).index
        return "; ".join(f"{'high' if z.loc[i, f] > 0 else 'low'} {f}" for f in top)

    prof = df.groupby("segment").agg(employees=(TARGET, "size"), attrition_rate_pct=(TARGET, lambda s: 100 * s.mean()),
                                     avg_income=("MonthlyIncome", lambda s: np.expm1(s).mean()), avg_tenure=("YearsAtCompany", "mean"),
                                     avg_job_satisfaction=("JobSatisfaction", "mean"), overtime_pct=("overtime", lambda s: 100 * s.mean()))
    prof["defining_traits"] = [label(i) for i in prof.index]
    prof["segment_name"] = [f"Segment {i + 1}" for i in prof.index]
    prof = prof.sort_values("attrition_rate_pct", ascending=False).round(2)
    prof.to_csv(TAB / "workforce_segments.csv")
    df[["EmployeeNumber", "segment"]].assign(segment_name=lambda d: d.segment.map(prof.segment_name)).to_csv(TAB / "employee_segments.csv", index=False)
    pd.Series(scores, name="silhouette").round(4).to_csv(TAB / "segmentation_silhouette.csv", index_label="k")

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
    order = prof.index
    axes[0].bar(prof.segment_name, prof.attrition_rate_pct, color="#2F5D8A")
    axes[0].axhline(100 * df[TARGET].mean(), color="#C0504D", ls="--", lw=1)
    for i, v in enumerate(prof.attrition_rate_pct): axes[0].text(i, v + .3, f"{v:.1f}%", ha="center")
    axes[0].set(title=f"Attrition by workforce segment (k={k})", ylabel="Attrition rate (%)")
    zz = z.loc[order].copy(); zz.index = prof.segment_name
    sns.heatmap(zz, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=axes[1], cbar=False, annot_kws={"size": 8})
    axes[1].set_title("Segment profile (standardised means)"); axes[1].tick_params(axis="x", rotation=60)
    xy = PCA(2, random_state=42).fit_transform(Z)
    axes[2].scatter(xy[:, 0], xy[:, 1], c=df.segment, cmap="tab10", s=10, alpha=.6)
    axes[2].set(title="Segments in PCA space", xlabel="PC1", ylabel="PC2")
    fig.tight_layout(); fig.savefig(FIG / "workforce_segments.png", dpi=150); plt.close(fig)
    print(f"Silhouette by k: { {a: round(b, 3) for a, b in scores.items()} } -> k={k}")
    print(prof[["segment_name", "employees", "attrition_rate_pct", "avg_income", "avg_tenure", "defining_traits"]].to_string(index=False))


if __name__ == "__main__":
    main()
