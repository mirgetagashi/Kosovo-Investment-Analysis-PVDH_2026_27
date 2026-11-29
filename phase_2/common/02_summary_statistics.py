import numpy as np


def summarize(values):
    values = values.replace([np.inf, -np.inf], np.nan)
    summary = values.describe(percentiles=[.01, .05, .25, .50, .75, .95, .99]).T
    summary = summary.assign(missing=values.isna().sum(), zeros=values.eq(0).sum(),
                             skewness=values.skew())
    summary["iqr"] = summary["75%"] - summary["25%"]
    return summary


def log_nonnegative(values):
    return np.log1p(values.where(values.ge(0)))
