from importlib import import_module

import numpy as np
import pandas as pd
from scipy.stats import t


def scan_zscore(frame, column, groups=(), thresholds=(3,)):
    results = []
    for threshold in thresholds:
        batches = frame.groupby(list(groups), sort=False) if groups else [(None, frame)]
        for _, batch in batches:
            scores = zscore(batch[column], threshold)
            results.append(batch[["case_id", "year"]].join(scores).assign(
                method="z-score" if not groups else "z-score by " + ", ".join(groups),
                parameter=threshold, metric=column))
    return pd.concat(results, ignore_index=True)

_legacy = import_module("phase_2.common.outliers")
iqr = _legacy.iqr
scan = _legacy.scan


def zscore(values, threshold=3):
    valid = values.replace([np.inf, -np.inf], np.nan)
    mean, deviation = valid.mean(), valid.std()
    usable = valid.count() >= 3 and pd.notna(deviation) and deviation > 0
    score = (valid - mean) / deviation if usable else valid * np.nan
    return pd.DataFrame({"value": values, "score": score, "threshold": threshold,
                         "flag": score.abs().gt(threshold).fillna(False),
                         "status": "ok" if usable else "insufficient_data_or_zero_std"})


def grubbs(values, alpha=.05):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    valid = values.replace([np.inf, -np.inf], np.nan).dropna()
    n = len(valid)
    if n < 3 or valid.std() == 0:
        return {"candidate_position": None, "score": None, "threshold": None, "flag": False,
                "status": "insufficient_data_or_zero_std"}
    scores = ((valid - valid.mean()) / valid.std()).abs().to_numpy()
    peak = int(scores.argmax())
    statistic = t.isf(alpha / (2 * n), n - 2)
    threshold = (n - 1) / np.sqrt(n) * np.sqrt(statistic**2 / (n - 2 + statistic**2))
    position = int(np.flatnonzero(values.replace([np.inf, -np.inf], np.nan).notna())[peak])
    return {"candidate_position": position, "score": float(scores[peak]),
            "threshold": float(threshold), "flag": bool(scores[peak] > threshold), "status": "ok"}
