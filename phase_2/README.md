# Phase II — Outlier detection and data exploration

Phase II uses the validated ATK investment data to detect unusual observations, review misleading alerts, and explore the data using summary statistics and multivariate analysis. The shared stage works at source-row level. Pipeline B works at municipality-year or municipality-sector-year level.

## Common preprocessing and validation

| Module | Role |
|---|---|
| [01 — Domain checks](common/01_categorical_domain_outliers.py) | Checks municipality labels against the crosswalk and flags unusual category labels, negative monetary values, and positive amounts reported with zero taxpayers. Sector and registration labels retain the Phase I interpretations pending verification against an official codebook. |
| [02 — Summary statistics](common/02_summary_statistics.py) | Reports counts, missing values, zeros, quantiles, IQR and skewness on the original and log-transformed scales. Negative values remain in the source data and are excluded from the nonnegative log summary. |
| [03 — Univariate detection](common/03_univariate_detection.py) | Runs IQR and classical z-score on row-level total investment, in the original scale and on `log1p`. Provides a Grubbs test for use when its assumptions are supported. |
| [04 — Multivariate detection](common/04_multivariate_detection.py) | Provides standardization and scoring functions for kNN, LOF, K-Means and Mahalanobis. Pipeline B calls kNN and LOF on municipal profiles. |
| [05 — Multivariate exploration](common/05_multivariate_exploration.py) | Produces Pearson correlation, covariance, pairwise sample counts and scatter plots. The sector-by-registration-status chi-square check reports sparse expected counts and withholds the p-value. |
| [06 — Signal review and comparison](common/06_consensus_false_detection.py) | Records agreement between methods and preliminary review flags. Provides metrics for experiments with injected anomalies. |
| [07 — Output validation](common/07_common_validation.py) | Checks the input hash, preserves source rows and provenance, and writes the Phase II dataset and validation report. |

The verified common run preserved **124,262 rows** and flagged **7,296** for review. These are preliminary row-level flags. The technical `PASS` confirms data integrity and provenance checks.

## Pipeline A — Investment trends

*Reserved for Pipeline A methodology, results, and notebook link.*

## Pipeline B — Municipal concentration and sector specialization

Pipeline B compares **January–June across all years** because the 2026 source covers six months. The main units are **municipality–year** for municipal profiles and **municipality–sector–year, by monetary category** for location quotients.

1. [Build the case catalogue](pipeline_b/01_case_catalogue.py). Reconcile municipal shares, the Herfindahl–Hirschman Index (HHI), and location quotients (LQ) against Phase I. An LQ divides a sector’s local investment share by its national share. Compare sector profiles using Manhattan distance (L1) for sector weights and Jaccard similarity for sectors with positive net investment.
2. [Detect and compare anomalies](pipeline_b/02_detection.py). Compare global IQR fences with fences within the same sector, year and monetary category. For municipal profiles, transform and standardize total investment and the reported taxpayer count within each year. Compare the distance to the k-th nearest neighbour (kNN) and the Local Outlier Factor (LOF), using 3, 5 and 8 neighbours.
3. [Review and audit alerts](pipeline_b/03_review.py). Classify global-only LQ alerts as `false_signal` when the contextual IQR check is valid and the value falls within its fences. Trace selected cases to the Excel workbook, sheet, and row. Source agreement verifies the transfer of amounts. Economic interpretation can require further evidence.

### Results

With the same injected profiles and alert budget in each run, the mean percentage of injected cases detected was:

| Simulated scenario | kNN | LOF |
|---|---:|---:|
| High investment and high reported taxpayer count | 76.25% | 78.75% |
| High investment and low reported taxpayer count | 87.50% | 98.75% |

The review catalogue records **801 dismissed global alerts** and **2,032 uncertain signals**. All **30 source-row checks across 6 audited cases** matched the ATK Excel files. The Zubin Potok case, with LQ approximately **157** on **€5,732.10** of investment, exceeded both IQR thresholds and remained uncertain after the source check. No corrections were applied, and the Phase I baseline was retained.

### Run and inspect

Run from the repository root with the Phase I dataset and baseline B tables available:

```powershell
python -m phase_2.common.run_common_phase2
python -m phase_2.pipeline_b.run_pipeline_b
```

The [Pipeline B notebook](../notebooks/phase_2/02_phase2_pipeline_b.ipynb) runs both stages and displays the summaries, correlations, anomaly plot, detector comparison, and audit evidence. The common dataset and validation report are generated under `data/processed/`. Pipeline B tables and plots are generated under `outputs/phase_2/pipeline_b/`, with its validation report at `outputs/phase_2/pipeline_b_validation.json`.

## Pipeline C — Import dependency

*Reserved for Pipeline C methodology, results, and notebook link.*
