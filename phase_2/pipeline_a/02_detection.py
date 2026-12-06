from importlib import import_module

import numpy as np
import pandas as pd
from scipy.stats import chi2

from phase_2.common.exploration import explore
from src.schema import MONEY

univariate = import_module("phase_2.common.03_univariate_detection")
multivariate = import_module("phase_2.common.04_multivariate_detection")
injection_metrics = import_module("phase_2.common.06_consensus_false_detection").injection_metrics
transformation = import_module("phase_1.pipeline_a.03_transformation")


def grubbs_flags(values):
    """Grubbs' test repeated until no outlier remains (Week VII)."""
    remaining, rows = values.dropna(), []
    while len(remaining) >= 3:
        test = univariate.grubbs(remaining)
        label = remaining.index[test["candidate_position"]] if test["status"] == "ok" else None
        if label is None or not test["flag"]:
            break
        rows.append(dict(index=label, score=test["score"], threshold=test["threshold"]))
        remaining = remaining.drop(label)
    flags = pd.DataFrame(rows, columns=["index", "score", "threshold"]).set_index("index")
    return values.index.isin(flags.index), flags


def grubbs_scan(cases):
    parts = []
    for _, series in cases.dropna(subset=["residual"]).groupby("measure"):
        flag, flags = grubbs_flags(series.residual)
        parts.append(series[["case_id", "year"]].assign(
            value=series.residual, score=flags.score, threshold=flags.threshold, flag=flag, status="ok",
            method="Grubbs residual", parameter=.05, metric="residual"))
    return pd.concat(parts, ignore_index=True)


def profile_scan(profiles):
    """Mahalanobis and K-Means on the monthly profiles (Week VII); Pipeline B uses kNN and LOF instead."""
    scaled = multivariate.standardize(profiles[MONEY])
    keys = profiles[["case_id", "year"]]
    # The squared Mahalanobis distance of standardized Gaussian data follows chi-square with one degree per amount.
    threshold = float(np.sqrt(chi2.ppf(.999, scaled.shape[1])))
    distance = multivariate.mahalanobis_distance(scaled)
    parts = [keys.assign(value=distance, score=distance, threshold=threshold, flag=distance > threshold, status="ok",
                         method="Mahalanobis", parameter=.999, metric="mahalanobis_distance")]
    # Cluster-based detection depends on the number of clusters, so K is varied.
    for clusters in (2, 3, 4, 5):
        scores = keys.assign(centroid_distance=multivariate.kmeans_distance(scaled, clusters))
        parts.append(univariate.scan(scores, "centroid_distance", method=f"K-Means K={clusters}"))
    return parts


def main(cases, profiles, target):
    checks = [univariate.scan(cases, "value_log1p", ["measure"], "IQR global"),
              univariate.scan_zscore(cases, "value_log1p", ["measure"], (2, 3)),
              univariate.scan_zscore(cases, "value_log1p", ["measure", "month"], (2,)),
              grubbs_scan(cases)]
    checks.extend(profile_scan(profiles))

    # Known outliers: four months of the total series multiplied, then searched for with both approaches.
    total = cases.loc[cases.measure.eq("total_investment")].reset_index(drop=True)
    eligible = total.index[total.residual.notna()]
    comparison = []
    for seed in (11, 23, 47, 71, 97):
        injected = np.random.default_rng(seed).choice(eligible, 4, replace=False)
        for scenario, factor in [("doubled", 2), ("tenfold", 10)]:
            values = total.value.copy()
            values[injected] *= factor
            _, _, residual = transformation.decompose(values, total.month)
            found = {"IQR global": univariate.iqr(np.log1p(values)).flag, "Grubbs residual": grubbs_flags(residual)[0]}
            for method, flag in found.items():
                comparison.append(dict(seed=seed, scenario=scenario, method=method,
                                       **injection_metrics(np.flatnonzero(flag), injected)))
    comparison = pd.DataFrame(comparison)
    comparison.groupby(["scenario", "method"], as_index=False).agg(
        runs=("seed", "size"), recall_mean=("recall_injected", "mean"), recall_min=("recall_injected", "min"),
        recall_max=("recall_injected", "max"), false_alerts_mean=("alerts_on_unmodified_rows", "mean")
    ).to_csv(target / "injection_summary.csv", index=False)

    detections = pd.concat(checks, ignore_index=True)
    detections["flag"] = detections.flag.fillna(False).astype(bool)
    detections.groupby(["metric", "method", "parameter"], as_index=False).agg(
        evaluated=("status", lambda values: int(values.eq("ok").sum())), flagged=("flag", "sum")
    ).to_csv(target / "detection_summary.csv", index=False)
    series = cases.pivot_table(index=["year", "month"], columns="measure", values="value")
    explore(series, ("total_investment", *MONEY), target)
    return detections
