from importlib import import_module

import numpy as np
import pandas as pd

from phase_2.common.exploration import explore

univariate = import_module("phase_2.common.03_univariate_detection")
multivariate = import_module("phase_2.common.04_multivariate_detection")
injection_metrics = import_module("phase_2.common.06_consensus_false_detection").injection_metrics


def main(lq, profiles, target):
    checks = [univariate.scan(lq, "location_quotient", ["measure"], "IQR global"),
              univariate.scan(lq, "location_quotient", ["year", "primary_sector", "measure"], "IQR by sector and year")]
    comparison = []
    for year, annual in profiles.dropna(subset=["taxpayer_count"]).groupby("year"):
        features = annual[["total_investment", "taxpayer_count"]]
        transformed = np.sign(features) * np.log1p(np.abs(features))
        scaled = multivariate.standardize(transformed)
        methods = {"kNN": multivariate.knn_distance, "LOF": multivariate.lof_score}
        if len(annual) > 5:
            budget = max(1, int(np.ceil(.05 * len(annual))))
            central = np.argsort(np.linalg.norm(scaled, axis=1))[:len(annual) // 2]
            for seed in (11, 23, 47, 71, 97):
                injected = np.random.default_rng(seed).choice(central, budget, replace=False)
                for scenario, change in [("high_investment_low_count", [3, -2]),
                                         ("high_investment_high_count", [3, 2])]:
                    simulated = scaled.copy()
                    simulated[injected] += change
                    for name, function in methods.items():
                        flagged = np.argsort(function(simulated, 5), kind="stable")[-budget:]
                        comparison.append(dict(year=year, seed=seed, scenario=scenario, method=name,
                                               k=5, alert_budget=budget, **injection_metrics(flagged, injected)))
        for neighbors in (3, 5, 8):
            if len(annual) <= neighbors:
                continue
            for name, metric, function in [("kNN", "neighbor_distance", multivariate.knn_distance),
                                           ("LOF", "local_outlier_factor", multivariate.lof_score)]:
                scores = annual[["case_id", "year"]].assign(**{metric: function(scaled, neighbors)})
                checks.append(univariate.scan(scores, metric, method=f"{name} k={neighbors}"))
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(target / "injection_comparison.csv", index=False)
    comparison.groupby(["scenario", "method"], as_index=False).agg(
        runs=("seed", "size"), recall_mean=("recall_injected", "mean"),
        recall_min=("recall_injected", "min"), recall_max=("recall_injected", "max")
    ).to_csv(target / "injection_summary.csv", index=False)
    detections = pd.concat(checks, ignore_index=True)
    detection_summary = detections.groupby(["metric", "method", "parameter"], as_index=False).agg(
        evaluated=("status", lambda values: int(values.eq("ok").sum())), flagged=("flag", "sum"))
    detection_summary.to_csv(target / "detection_summary.csv", index=False)
    explore(profiles, ("total_investment", "taxpayer_count", "investment_per_taxpayer"), target)
    return detections
