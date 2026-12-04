"""A2-02: detect outlying periods with the methods of Weeks VI-VII, univariate and multivariate.

Detection runs on log1p values, because monthly totals are right-skewed (Phase 1 skewness table), and on the
residual of the additive decomposition, which removes the trend and the regular December peak. Every method writes
one row per case and setting, so the review can see which methods and settings agree.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2

from src.schema import MONEY
from phase_2.pipeline_a import (ALPHA, IQR_MULTIPLIERS, Z_THRESHOLDS, MAHALANOBIS_P, LOF_NEIGHBORS, LOF_THRESHOLD,
                                KNN_NEIGHBORS, SCORE_PERCENTILE, KMEANS_CLUSTERS, FAMILIES, common, max_abs_z,
                                read, write, mark_running)

outliers = common('outliers')
univariate = common('03_univariate_detection')
multivariate = common('04_multivariate_detection')

COLUMNS = ['case_id', 'year', 'metric', 'method', 'family', 'parameter', 'value', 'score', 'threshold',
           'lower', 'upper', 'flag', 'status']


def iterative_grubbs(values, alpha=ALPHA):
    """Grubbs' test repeated until no outlier remains (Week VII). Returns one row per value of the series."""
    remaining = values.replace([np.inf, -np.inf], np.nan).dropna()
    rows = pd.DataFrame({'value': values, 'score': np.nan, 'threshold': np.nan, 'flag': False,
                         'status': 'ok' if len(remaining) >= 3 else 'insufficient_data_or_zero_std'})
    while len(remaining) >= 3:
        test = univariate.grubbs(remaining, alpha)
        if test['status'] != 'ok':
            break
        label = remaining.index[test['candidate_position']]
        rows.loc[label, ['score', 'threshold']] = test['score'], test['threshold']
        if not test['flag']:
            break
        rows.loc[label, 'flag'] = True
        remaining = remaining.drop(label)
    return rows


def grubbs_scan(frame, column, groups, method):
    parts = []
    for _, batch in frame.groupby(list(groups), sort=False):
        result = iterative_grubbs(batch[column])
        parts.append(batch[['case_id', 'year']].join(result).assign(method=method, parameter=ALPHA, metric=column))
    return pd.concat(parts, ignore_index=True)


def zscore_scan(frame, column, groups, thresholds, method):
    result = univariate.scan_zscore(frame, column, groups=groups, thresholds=thresholds)
    return result.assign(method=method)


def iqr_scan(frame, column, groups, method):
    return outliers.scan(frame, column, groups=groups, method=method)


def profile_matrix(cases):
    """Each month as a vector of the six amounts, as deviations from that year's mean log level per amount.

    Removing the year's level keeps the multivariate methods from flagging 2019 and 2025 only because investment
    grew; what remains is an unusual mix of amounts within its own year (standardized, Week V).
    """
    monthly = cases.loc[cases.level.eq('monthly') & cases.measure.isin(MONEY)]
    wide = monthly.pivot_table(index=['year', 'month'], columns='measure', values='value_log1p')[MONEY]
    deviation = wide - wide.groupby(level='year').transform('mean')
    deviation = deviation.dropna()
    return deviation, multivariate.standardize(deviation.to_numpy())


def profile_detection(cases):
    deviation, scaled = profile_matrix(cases)
    keys = deviation.index.to_frame(index=False)
    keys['case_id'] = 'A-profile-' + keys.year.astype(str) + '-' + keys.month.map('{:02d}'.format)
    varying = scaled[:, scaled.std(axis=0) > 0]
    dimensions = varying.shape[1]
    condition = multivariate.covariance_condition(varying) if dimensions > 1 else np.nan
    try:
        distance, status = multivariate.mahalanobis_distance(varying), 'ok'
    except (ValueError, np.linalg.LinAlgError):
        distance, status = np.full(len(scaled), np.nan), 'ill_conditioned_covariance'
    scores = {
        'Mahalanobis profile': (distance, np.sqrt(chi2.ppf(MAHALANOBIS_P, dimensions)),
                                f'chi2 p={MAHALANOBIS_P}, df={dimensions}'),
        'LOF profile': (multivariate.lof_score(scaled, LOF_NEIGHBORS), LOF_THRESHOLD, f'k={LOF_NEIGHBORS}'),
        'kNN distance profile': (multivariate.knn_distance(scaled, KNN_NEIGHBORS), None, f'k={KNN_NEIGHBORS}'),
        'K-Means distance profile': (multivariate.kmeans_distance(scaled, KMEANS_CLUSTERS), None, f'K={KMEANS_CLUSTERS}'),
    }
    parts = []
    for method, (score, threshold, parameter) in scores.items():
        # Distance scores without a natural cut-off use the course's percentile rule, which always flags ~5%:
        # these flags are the ones most likely to be false signals and are weighed as such in the review.
        threshold = np.percentile(score, SCORE_PERCENTILE) if threshold is None else threshold
        parts.append(keys[['case_id', 'year']].assign(metric='monthly_profile', method=method, parameter=parameter,
            value=np.nan, score=score, threshold=threshold, flag=score > threshold,
            status=status if method == 'Mahalanobis profile' else 'ok'))
    return pd.concat(parts, ignore_index=True), keys.assign(condition=condition)


def kmeans_sensitivity(cases):
    """Week VII: cluster-based detection depends on K. Which months stay flagged when K changes?"""
    _, scaled = profile_matrix(cases)
    rows = []
    for clusters in (2, 3, 4, 5):
        score = multivariate.kmeans_distance(scaled, clusters)
        threshold = np.percentile(score, SCORE_PERCENTILE)
        rows.append(dict(clusters=clusters, threshold=threshold, flagged=int((score > threshold).sum())))
    return pd.DataFrame(rows)


def small_sample_limits(cases):
    """Week VII: with n values |z| cannot exceed (n-1)/sqrt(n). Shown for each group size the scans use."""
    sizes = {
        'monthly series per measure': cases.loc[cases.level.eq('monthly')].groupby('measure').size().min(),
        'same calendar month per measure': cases.loc[cases.level.eq('monthly')].groupby(['measure', 'month']).size().min(),
        'annual growth per window and measure': cases.loc[cases.level.eq('annual') & cases.yoy_pct.notna()]
            .groupby(['window', 'measure']).size().min(),
    }
    return pd.DataFrame([dict(group=group, n=int(n), max_abs_z=max_abs_z(n), z3_possible=max_abs_z(n) > 3)
                         for group, n in sizes.items()])


def detect(cases):
    monthly = cases.loc[cases.level.eq('monthly')]
    residual = monthly.dropna(subset=['residual'])
    annual = cases.loc[cases.level.eq('annual')].dropna(subset=['yoy_pct'])
    sector = cases.loc[cases.level.eq('sector_monthly')].dropna(subset=['value_log1p'])
    parts = [
        iqr_scan(monthly, 'value_log1p', ('measure',), 'IQR by measure'),
        zscore_scan(monthly, 'value_log1p', ('measure',), Z_THRESHOLDS, 'z-score by measure'),
        # Contextual (Week VI): the same month in other years. Groups of 7-8 values cannot reach |z| = 3.
        zscore_scan(monthly, 'value_log1p', ('measure', 'month'), (2,), 'z-score by measure, month'),
        zscore_scan(residual, 'residual', ('measure',), (3,), 'z-score residual by measure'),
        grubbs_scan(residual, 'residual', ('measure',), 'Grubbs residual'),
        grubbs_scan(annual, 'yoy_pct', ('window', 'measure'), 'Grubbs annual growth'),
        zscore_scan(annual, 'yoy_pct', ('window', 'measure'), (2,), 'z-score annual growth'),
        iqr_scan(sector, 'value_log1p', ('primary_sector',), 'IQR by sector'),
        zscore_scan(sector, 'value_log1p', ('primary_sector',), (3,), 'z-score by sector'),
    ]
    profiles, profile_cases = profile_detection(cases)
    detections = pd.concat([*parts, profiles], ignore_index=True)
    detections['family'] = detections.method.map(FAMILIES)
    detections['flag'] = detections.flag.fillna(False).astype(bool)
    if detections.family.isna().any():
        raise ValueError('Every method needs a family')
    return detections.reindex(columns=COLUMNS), profile_cases


def summary(detections):
    return (detections.groupby(['family', 'method', 'metric', 'parameter'], sort=False)
            .agg(cases=('case_id', 'nunique'), flagged=('flag', 'sum'),
                 insufficient=('status', lambda s: int(s.ne('ok').sum())))
            .reset_index().assign(flagged_share=lambda t: t.flagged / t.cases))


def main(cases=None, persist=True):
    if persist:
        mark_running('02_detection')
    if cases is None:
        cases = read('cases')
    detections, profile_cases = detect(cases)
    overview = summary(detections)
    limits = small_sample_limits(cases)
    sensitivity = kmeans_sensitivity(cases)
    if persist:
        write(detections, 'detections')
        write(profile_cases, 'profile_cases')
        write(overview, 'detection_summary')
        write(limits, 'small_sample_limits')
        write(sensitivity, 'kmeans_sensitivity')
        print('A2-02: detections per method and setting')
        print(overview[['method', 'parameter', 'cases', 'flagged']].to_string(index=False))
    return detections, profile_cases, overview


if __name__ == '__main__':
    main()
