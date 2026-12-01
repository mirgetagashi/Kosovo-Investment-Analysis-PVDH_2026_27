import numpy as np
import pandas as pd


def iqr(values, multiplier=1.5):
    valid = values.replace([np.inf, -np.inf], np.nan).dropna()
    q1, q3 = valid.quantile([0.25, 0.75])
    spread = q3 - q1
    lower, upper = q1 - multiplier * spread, q3 + multiplier * spread
    status = "ok" if len(valid) >= 8 and spread > 0 else "insufficient_data_or_zero_iqr"
    return pd.DataFrame({
        "value": values, "lower": lower, "upper": upper, "reference_n": len(valid),
        "flag": ((values < lower) | (values > upper)) & values.isin(valid) & (status == "ok"),
        "status": status,
    })


def scan(frame, column, groups=(), method="IQR"):
    records = []
    for multiplier in (1.5, 2.0, 3.0):
        batches = frame.groupby(list(groups), sort=False) if groups else [("all", frame)]
        for _, batch in batches:
            result = iqr(batch[column], multiplier)
            records.append(batch[["case_id", "year"]].join(result).assign(
                method=method, parameter=multiplier, metric=column))
    return pd.concat(records, ignore_index=True)
