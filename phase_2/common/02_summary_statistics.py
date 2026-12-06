import numpy as np
from scipy.stats import trim_mean


def summarize(values):
    values = values.replace([np.inf, -np.inf], np.nan)
    summary = values.describe(percentiles=[.01, .05, .25, .50, .75, .95, .99]).T
    modes = values.mode()
    summary = summary.assign(missing=values.isna().sum(), zeros=values.eq(0).sum(),
                             skewness=values.skew(),
                             mode=modes.iloc[0] if len(modes) else np.nan,
                             trimmed_mean_10=values.apply(lambda column: trim_mean(column.dropna(), .1)),
                             aad=(values - values.mean()).abs().mean(),
                             mad=(values - values.median()).abs().median())
    summary["iqr"] = summary["75%"] - summary["25%"]
    return summary


def log_nonnegative(values):
    return np.log1p(values.where(values.ge(0)))
