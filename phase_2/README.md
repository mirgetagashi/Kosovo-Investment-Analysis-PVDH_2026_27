# Phase II — Outlier detection and data exploration

Phase II uses the validated ATK investment data to detect unusual observations, review misleading alerts, and explore the data using summary statistics and multivariate analysis. The shared stage works at source-row level. Pipeline A works with monthly series, Pipeline B with municipality–year and municipality–sector–year units, and Pipeline C with sector–year and municipality–year units.

## Common preprocessing and validation

| Module | Role |
|---|---|
| [01 — Domain checks](common/01_categorical_domain_outliers.py) | Checks municipality labels against the crosswalk and flags unusual category labels, negative monetary values, and positive amounts reported with zero taxpayers. Sector and registration labels retain the Phase I interpretations pending verification against an official codebook. |
| [02 — Summary statistics](common/02_summary_statistics.py) | Reports counts, missing values, zeros, mean, median, mode, 10% trimmed mean, quantiles, IQR, average absolute deviation (AAD), median absolute deviation (MAD) and skewness on the original and log-transformed scales. Negative values remain in the source data and are excluded from the nonnegative log summary. |
| [03 — Univariate detection](common/03_univariate_detection.py) | Runs IQR and classical z-score on row-level total investment, in the original scale and on `log1p`, for the rows with a non-zero total. Including the 63% zero rows would let the zeros dominate the quantiles and the mean, and then no row would be flagged. Provides a Grubbs test for use when its assumptions are supported. |
| [04 — Multivariate detection](common/04_multivariate_detection.py) | Provides standardization and scoring functions for kNN, LOF, K-Means and Mahalanobis. Pipeline A uses Mahalanobis and K-Means, Pipeline B uses kNN and LOF, and Pipeline C uses LOF, K-Means and Mahalanobis. |
| [05 — Multivariate exploration](common/05_multivariate_exploration.py) | Produces Pearson correlation, covariance, pairwise sample counts and scatter plots. The sector-by-registration-status chi-square check reports sparse expected counts and withholds the p-value. Whether a group invested at all is tested against its sector and against its registration status (the three largest statuses, with the rest grouped). Both tables meet the expected-count rule, and Cramér's V is reported. |
| [06 — Signal review and comparison](common/06_consensus_false_detection.py) | Records agreement between methods and preliminary review flags. Provides metrics for experiments with injected anomalies. |
| [07 — Output validation](common/07_common_validation.py) | Checks the input hash, preserves source rows and provenance, and writes the Phase II dataset and validation report. |

The verified common run preserved **124,262 rows** and flagged **7,806** for review. These are preliminary row-level flags:

- **7,282 rows** have a domain signal only: unclassified or ambiguous sectors, catch-all registration statuses and negative amounts;
- **510 rows** have a statistical signal only; another **14** have both.

Among the 46,306 rows with non-zero investment, IQR on `log1p` flags **524**: 90 rows above about €9.0 million and 434 below about €64. The z-score (|z| > 3) flags **211**, all of which IQR also flags. Most statistical flags are very small totals, so they mark unusual records rather than large investments.

Investment depends on the type of business. Whether a group invested is associated with its registration status (χ² = 9,198, df = 3, Cramér's V = 0.27) and its sector (χ² = 7,567, df = 22, V = 0.25). The technical `PASS` confirms data integrity and provenance checks.

## Pipeline A — Investment trends

Pipeline A works on the **monthly series** of the seven monetary measures, 2019 to June 2026. The cases are **measure–months** and the **monthly profile** of the six source amounts.

1. [Build the case catalogue](pipeline_a/01_case_catalogue.py). Rebuild the monthly series and their seasonal decomposition, and reconcile the values and residuals against Phase I. Express each month's six amounts on the `log1p` scale relative to that year's mean. This prevents growth alone from making a month look unusual.
2. [Detect and compare anomalies](pipeline_a/02_detection.py). Compare global IQR and z-score fences with z-scores within the same calendar month, and with Grubbs tests on the decomposition residual. The Grubbs test is repeated until no further outlier is found. Score the monthly profiles with the Mahalanobis distance, using the χ² threshold at p = 0.999, and with the distance to the nearest K-Means centroid for K = 2–5. Pipeline B uses kNN and LOF instead, so together the two pipelines cover all four multivariate methods. To check the detectors, multiply four months of the total series by 2 or 10.
3. [Review and audit alerts](pipeline_a/03_review.py). Classify a low value in a COVID-19 lockdown month (March–May 2020) as `genuine_event`: a real decline from a different mechanism, not an error. Classify an alert from the global fences only as `false_signal` when the month is normal for its calendar month and within the residual limits. Trace the strongest residual alert to its Excel workbook, sheet and row, and report annual growth with and without that row.

### Results

Across five draws, Grubbs on the residual found **55%** of doubled months and the global IQR found **5%**. Both found tenfold errors: **100%** and **95%**, respectively. Mahalanobis flags three monthly profiles: April 2020, January 2021 and July 2025. The review records **7 COVID-19 events**, **4 dismissed global alerts** and **39 uncertain signals**.

**September 2024** is the only month of total investment above the Grubbs critical value: **4.10 > 3.30**. Its largest row is **€97.5 million**, sector `Mungon aktiviteti`, SH.P.K., Prishtinë, or 44% of the month. Without that row, growth would be **15.0%** in 2024 instead of **22.2%**, and **17.7%** in 2025 instead of **10.8%**. No corrections were applied, and the Phase I baseline was retained.

### Run and inspect

```powershell
python -m phase_2.common.run_common_phase2
python -m phase_2.pipeline_a.run_pipeline_a
```

The [Pipeline A notebook](../notebooks/phase_2/01_phase2_pipeline_a.ipynb) runs both stages and displays the summaries, the detector comparison, the flagged months and the audited case. Tables and plots are generated under `outputs/phase_2/pipeline_a/`, with the validation report at `outputs/phase_2/pipeline_a_validation.json`.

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

Pipeline C compares **January–June across all years**, like Pipeline B. The units are **sector–year** and **municipality–year**. The main measure is the import share, `import / (import + domestic)`. The two mixed purchase/import columns stay outside it, and `identified_coverage` shows how much of the money the share describes.

1. [Build the case catalogue](pipeline_c/01_case_catalogue.py). Rebuild the sector–year and municipality–year tables and reconcile every share and total against Phase I. Check the denominators: units with no identified-origin money have no share, and units below 25% coverage are marked. Build the sector–year profiles of the four amounts selected in Phase I: `log1p`, centred on the mean of the year so that growth alone does not look unusual, then standardized.
2. [Detect and compare anomalies](pipeline_c/02_detection.py). Compare global IQR fences on the import share with fences within the unit's own 2019–2026 history. Score the profiles with LOF (3, 5 and 8 neighbours), the distance to the nearest K-Means centroid (K = 2–5) and the Mahalanobis distance with the χ² threshold at p = 0.999. Mahalanobis runs only when the covariance matrix is well conditioned. To check the detectors, shock one sector–year at a time: either all amounts ×10 (`volume_shock`) or imports ×10 and domestic purchases ÷10 (`import_shock`), with an alert budget of 5%.
3. [Review and audit alerts](pipeline_c/03_review.py). Recompute each flagged share without its largest source row. If the share returns inside the fence, one row decides the alert and it is classified as `false_signal`. An alert with less than 25% coverage stays `uncertain`. A global alert that is normal for the unit's own history is a `false_signal`. A profile alert needs at least two of the three detectors. Trace the most exposed cases to the Excel workbook, sheet and row.

### Results

All **1,575 sector–year** and **2,718 municipality–year** values reconcile with Phase I. Mahalanobis is usable (condition number 13.9).

Across the 152 sector–years with a defined share, the mean import share is **20.8%**. It is almost unrelated to sector size (Pearson r = −0.04), so a larger sector is not more import-dependent. At the 1.5 × IQR setting, the global fence flags **20** import shares and the within-unit fence **17**. On the 151 profiles, LOF (k = 5) flags **14**, K-Means (K = 3) **7** and Mahalanobis **4**.

| Simulated scenario | K-Means K=3 | LOF k=5 | Mahalanobis |
|---|---:|---:|---:|
| Imports ×10, domestic ÷10 | 65.0% | 100.0% | 100.0% |
| All amounts ×10 | 0.0% | 32.5% | 0.0% |

The profile detectors respond to a change in **structure**, not in size.

The review catalogue records **74 alerts**: **48 dismissed** and **26 uncertain**.
- **20 import-share alerts** depend on a single source row.
- **16 of 20** municipalities above the global 62% fence have less than €150,000 of identified-origin investment.
- All six sector–years confirmed by two or three detectors have one amount category below 1% of the profile. `log1p` makes such a category extreme by construction.
- Zveçan (January–June 2020) shows an import share of **98.2%** on three source rows; one row holds 98.2% of the identified amount, and without it the share is 0%.

All **35 source-row checks across 7 audited cases** matched the ATK Excel files. No corrections were applied, and the Phase I baseline was retained.

### Run and inspect

```powershell
python -m phase_2.common.run_common_phase2
python -m phase_2.pipeline_c.run_pipeline_c
```

The [Pipeline C notebook](../notebooks/phase_2/03_phase2_pipeline_c.ipynb) runs both stages and displays the summaries, the detector comparison, the flagged profiles and the audited case. Tables and plots are generated under `outputs/phase_2/pipeline_c/`, with the validation report at `outputs/phase_2/pipeline_c_validation.json`.
