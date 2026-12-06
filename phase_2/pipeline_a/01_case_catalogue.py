from importlib import import_module

import numpy as np
import pandas as pd

from src.io_utils import ROOT
from src.schema import MONEY

aggregation = import_module("phase_1.pipeline_a.01_aggregation")
transformation = import_module("phase_1.pipeline_a.03_transformation")


def verify_baseline(monthly):
    reference = pd.read_csv(ROOT / "outputs" / "tables" / "pipeline_a" / "monthly_transformed.csv")
    joined = monthly.merge(reference, on=["window", "year", "month", "measure"], how="outer", indicator=True,
                           validate="one_to_one")
    if not joined["_merge"].eq("both").all() or not all(
        np.allclose(joined[f"{column}_x"], joined[f"{column}_y"], atol=.01, rtol=1e-9, equal_nan=True)
        for column in ("value", "residual")
    ):
        raise ValueError("Phase 1 baseline differs for the monthly series")
    return len(joined)


def main(data, target):
    monthly, _, _ = transformation.monthly_transformed(aggregation.aggregate(data)["monthly"])
    baseline = verify_baseline(monthly)
    cases = monthly.loc[monthly.window.eq("reported"),
                        ["year", "month", "measure", "value", "value_log1p", "residual"]].reset_index(drop=True)
    cases["case_id"] = "month:" + cases.year.astype(str) + "-" + cases.month.map("{:02d}".format) + ":" + cases.measure
    # Each month's mix of the six amounts, relative to its own year, so growth alone does not look unusual.
    wide = cases.loc[cases.measure.isin(MONEY)].pivot_table(index=["year", "month"], columns="measure",
                                                             values="value_log1p")[MONEY]
    profiles = (wide - wide.groupby(level="year").transform("mean")).reset_index()
    profiles["case_id"] = "profile:" + profiles.year.astype(str) + "-" + profiles.month.map("{:02d}".format)
    cases.to_csv(target / "monthly_cases.csv", index=False)
    profiles.to_csv(target / "monthly_profiles.csv", index=False)
    if pd.concat([cases.case_id, profiles.case_id]).duplicated().any():
        raise ValueError("Duplicate case identifiers")
    return cases, profiles, baseline
