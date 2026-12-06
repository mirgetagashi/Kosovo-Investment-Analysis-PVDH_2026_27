"""C2-02: detect unusual import dependency and unusual sector-year investment structure, and compare the detectors.

Univariate: IQR fences on the import share, once across all units and once within the unit's own 2019-2026 history.
Multivariate: K-Means distance, LOF and Mahalanobis on the sector-year profiles of the selected source amounts.
Injection test: the same profiles receive known shocks, and every detector gets the same alert budget.
"""
from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2

from phase_1.pipeline_c import ORIGIN_OF, short_sector
from phase_2.common.exploration import explore
from phase_2.pipeline_c import (ALERT_SHARE, KMEANS_CLUSTERS, LOF_NEIGHBORS, MAHALANOBIS_P, MAX_CONDITION, SEEDS,
                                SHARE, SHOCK)

univariate = import_module("phase_2.common.03_univariate_detection")
multivariate = import_module("phase_2.common.04_multivariate_detection")
transformation = import_module("phase_1.pipeline_c.03_transformation_pca")
injection_metrics = import_module("phase_2.common.06_consensus_false_detection").injection_metrics

NEUTRAL, BLUE, ORANGE, AQUA = "#B5BCC4", "#257de0", "#f47230", "#00b894"


def share_checks(sector, municipal):
    """Global fences answer 'unusual among all units'; fences within the unit answer 'unusual for this unit'."""
    checks = []
    for table, unit in [(sector, "primary_sector"), (municipal, "municipality")]:
        valid = table.loc[table.share_status.eq("valid")]
        checks.append(univariate.scan(valid, SHARE, method="IQR global"))
        checks.append(univariate.scan(valid, SHARE, [unit], method="IQR within unit"))
    return checks


def mahalanobis_check(profiles, scaled):
    condition = multivariate.covariance_condition(scaled)
    limit = float(np.sqrt(chi2.ppf(MAHALANOBIS_P, scaled.shape[1])))
    usable = np.isfinite(condition) and condition < MAX_CONDITION
    distance = multivariate.mahalanobis_distance(scaled, MAX_CONDITION) if usable else np.full(len(scaled), np.nan)
    frame = profiles[["case_id", "year"]].assign(
        value=distance, lower=np.nan, upper=limit, reference_n=len(scaled), flag=distance > limit if usable else False,
        status="ok" if usable else "ill_conditioned_covariance", method="Mahalanobis", parameter=MAHALANOBIS_P,
        metric="mahalanobis_distance")
    return frame, dict(condition_number=condition, chi_square_limit=limit, usable=bool(usable))


def profile_checks(profiles, scaled):
    checks = []
    for neighbors in LOF_NEIGHBORS:
        scores = profiles[["case_id", "year"]].assign(local_outlier_factor=multivariate.lof_score(scaled, neighbors))
        checks.append(univariate.scan(scores, "local_outlier_factor", method=f"LOF k={neighbors}"))
    for clusters in KMEANS_CLUSTERS:
        scores = profiles[["case_id", "year"]].assign(
            kmeans_distance=multivariate.kmeans_distance(scaled, clusters))
        checks.append(univariate.scan(scores, "kmeans_distance", method=f"K-Means K={clusters}"))
    mahalanobis, diagnostics = mahalanobis_check(profiles, scaled)
    checks.append(mahalanobis)
    return checks, diagnostics


def detectors(diagnostics):
    methods = {"LOF k=5": lambda values: multivariate.lof_score(values, 5),
               "K-Means K=3": lambda values: multivariate.kmeans_distance(values, 3)}
    if diagnostics["usable"]:
        methods["Mahalanobis"] = lambda values: multivariate.mahalanobis_distance(values, MAX_CONDITION)
    return methods


def injection_test(profiles, selected, diagnostics):
    """Two shocks on known sector-years: a volume shock keeps the structure, an import shock changes it.

    volume_shock: every selected amount x10, so the sector looks bigger but invests the same way;
    import_shock: imports x10 and domestic purchases /10, so the size barely moves but the origin flips.
    Shocks act on the log1p profile; the matrix is standardized again afterwards, as in a real run.
    Each shocked sector-year is evaluated alone: shocking several units by the same vector at once would make
    them a small cluster of their own, and density and clustering detectors would then hide them (masking).
    """
    logged = profiles[selected].to_numpy()
    scaled = multivariate.standardize(logged)
    budget = max(1, int(np.ceil(ALERT_SHARE * len(logged))))
    central = np.argsort(np.linalg.norm(scaled, axis=1))[:len(logged) // 2]
    origin = np.array([ORIGIN_OF[column] for column in selected])
    step = np.log(SHOCK)
    shocks = {"volume_shock": np.full(len(selected), step),
              "import_shock": np.where(origin == "import", step, np.where(origin == "domestic", -step, 0.0))}
    rows = []
    for seed in SEEDS:
        chosen = np.random.default_rng(seed).choice(central, budget, replace=False)
        for scenario, change in shocks.items():
            for unit in chosen:
                simulated = logged.copy()
                simulated[unit] += change
                values = multivariate.standardize(simulated)
                for name, function in detectors(diagnostics).items():
                    flagged = np.argsort(function(values), kind="stable")[-budget:]
                    rows.append(dict(seed=seed, scenario=scenario, method=name, injected_case=profiles.case_id.iloc[unit],
                                     alert_budget=budget, **injection_metrics(flagged, [unit])))
    comparison = pd.DataFrame(rows)
    summary = comparison.groupby(["scenario", "method"], as_index=False).agg(
        runs=("seed", "size"), recall_mean=("recall_injected", "mean"),
        recall_min=("recall_injected", "min"), recall_max=("recall_injected", "max"))
    return comparison, summary


def agreement(detections):
    """How many of the three detector families flag each sector-year at their default setting."""
    default = detections.loc[detections.metric.isin(["local_outlier_factor", "kmeans_distance",
                                                     "mahalanobis_distance"]) &
                             detections.method.isin(["LOF k=5", "K-Means K=3", "Mahalanobis"]) &
                             detections.parameter.isin([1.5, MAHALANOBIS_P])]
    return default.pivot_table(index="case_id", columns="method", values="flag", aggfunc="any").fillna(False)


def pca_figure(profiles, scaled, selected, votes, target):
    scores, loadings, _, explained = transformation.pca(pd.DataFrame(scaled, columns=selected))
    plot = profiles[["case_id", "primary_sector", "year"]].assign(PC1=scores.PC1.to_numpy(), PC2=scores.PC2.to_numpy())
    plot["votes"] = plot.case_id.map(votes.sum(axis=1)).fillna(0).astype(int)
    groups = [(0, "Pa sinjal", NEUTRAL, "o", 34), (1, "1 metodë", BLUE, "^", 80),
              (2, "2 metoda", ORANGE, "D", 90), (3, "3 metoda", AQUA, "X", 120)]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for votes_needed, label, color, marker, size in groups:
        points = plot.loc[plot.votes.eq(votes_needed)]
        if len(points):
            ax.scatter(points.PC1, points.PC2, label=f"{label} ({len(points)})", color=color, marker=marker, s=size,
                       edgecolor="white", linewidth=.8, zorder=3 + votes_needed)
    anchors = []
    for sector, points in plot.loc[plot.votes.ge(2)].groupby("primary_sector"):
        anchor = points.loc[points.PC1.idxmax()]
        years = ", ".join(str(year) for year in sorted(points.year))
        anchors.append((anchor.PC1, anchor.PC2, f"{short_sector(sector)} ({years})"))
    for x, y, label in anchors:
        # A label that would run into the marker of a neighbour on its right goes to the left instead.
        crowded = any(0 < other_x - x < 3 and abs(other_y - y) < .6 for other_x, other_y, _ in anchors)
        ax.annotate(label, (x, y), xytext=(-10, 6) if crowded else (10, 6), ha="right" if crowded else "left",
                    textcoords="offset points", fontsize=8.5, color="#333333")
    ratio = explained.explained_variance_ratio
    ax.set_xlabel(f"PC1 ({ratio.iloc[0]:.0%} e variancës): madhësia e investimit, relativisht ndaj vitit")
    ax.set_ylabel(f"PC2 ({ratio.iloc[1]:.0%} e variancës)")
    ax.set_title("Profilet sektor–vit sipas numrit të metodave që i sinjalizojnë | janar–qershor 2019–2026",
                 loc="left", fontsize=11, weight="bold")
    ax.axhline(0, color="#dddddd", linewidth=.8, zorder=1)
    ax.axvline(0, color="#dddddd", linewidth=.8, zorder=1)
    ax.grid(alpha=.18)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower left", frameon=False, title="LOF k=5, K-Means K=3, Mahalanobis", title_fontsize=9)
    fig.tight_layout()
    fig.savefig(target / "sector_profile_detection.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    loadings.rename_axis("measure").reset_index().to_csv(target / "profile_pca_loadings.csv", index=False)
    return plot


def main(sector, municipal, profiles, selected, target):
    scaled = multivariate.standardize(profiles[selected].to_numpy())
    checks = share_checks(sector, municipal)
    profile_results, diagnostics = profile_checks(profiles, scaled)
    detections = pd.concat([*checks, *profile_results], ignore_index=True)
    comparison, injection_summary = injection_test(profiles, selected, diagnostics)
    comparison.to_csv(target / "injection_comparison.csv", index=False)
    injection_summary.to_csv(target / "injection_summary.csv", index=False)
    detection_summary = detections.groupby(["metric", "method", "parameter"], as_index=False, sort=False).agg(
        evaluated=("status", lambda values: int(values.eq("ok").sum())), flagged=("flag", "sum"))
    detection_summary.to_csv(target / "detection_summary.csv", index=False)
    pd.DataFrame([diagnostics]).to_csv(target / "mahalanobis_diagnostics.csv", index=False)
    votes = agreement(detections)
    votes.assign(detectors=votes.sum(axis=1)).reset_index().to_csv(target / "profile_agreement.csv", index=False)
    pca_figure(profiles, scaled, selected, votes, target)
    explore(sector.loc[sector.share_status.eq("valid")],
            ("import_share", "mixed_share", "identified_coverage", "total_investment"), target)
    return detections, votes, diagnostics
