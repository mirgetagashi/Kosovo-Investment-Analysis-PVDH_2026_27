"""C2-01: rebuild the Phase I import-dependency tables from the Phase II dataset and turn them into reviewable cases.

Rebuilding (rather than reading) the tables proves that Phase II starts from exactly the shares Phase I reported.
Every unit keeps its denominator checks, so a share that cannot be trusted is visible before any detector runs.
"""
from importlib import import_module

import numpy as np
import pandas as pd

from phase_1.pipeline_c import IMPORT, DOMESTIC, MIXED, eligible_sector, origin_features, read_table
from phase_2.pipeline_c import LOW_COVERAGE, WINDOW

aggregation = import_module("phase_1.pipeline_c.01_feature_creation_aggregation")

COMPARED = ["import_total", "domestic_total", "mixed_total", "total_investment",
            "import_share", "import_share_lower", "import_share_upper", "mixed_share", "identified_coverage"]
CASE_COLUMNS = ["case_id", "level", "year", "municipality", "primary_sector", "import_total", "domestic_total",
                "mixed_total", "total_investment", "identified_total", "identified_records", "source_records",
                "share_status", "import_share", "import_share_lower", "import_share_upper", "mixed_share",
                "identified_coverage", "low_coverage"]


def verify_baseline(current, name, keys):
    """The rebuilt January-June table must equal the Phase I table, value by value."""
    reference = read_table(name).loc[lambda table: table.window.eq(WINDOW)]
    joined = current.merge(reference, on=keys, how="outer", indicator=True, validate="one_to_one")
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"Phase I baseline differs for {name}: units do not match")
    for column in COMPARED:
        if not np.allclose(joined[f"{column}_x"], joined[f"{column}_y"], atol=1e-6, rtol=1e-10, equal_nan=True):
            raise ValueError(f"Phase I baseline differs for {name}/{column}")
    return len(joined) * len(COMPARED)


def cases(table, level, key):
    table = table.copy()
    table["level"] = level
    table["case_id"] = level + ":" + table.year.astype(str) + ":" + table[key]
    table["low_coverage"] = table.identified_coverage.lt(LOW_COVERAGE)
    for column in ("municipality", "primary_sector"):
        if column not in table:
            table[column] = pd.NA
    return table[CASE_COLUMNS]


def definedness(sector, municipal):
    """Why some units have no import share: the denominator, not the detector, decides that."""
    rows = []
    for level, table in [("sector", sector), ("municipality", municipal)]:
        rows.append(dict(level=level, units=len(table), valid_share=int(table.share_status.eq("valid").sum()),
                         zero_identified=int(table.share_status.eq("zero_identified").sum()),
                         negative_component=int(table.share_status.eq("negative_component").sum()),
                         low_coverage=int(table.low_coverage.sum())))
    return pd.DataFrame(rows)


def profile_matrix(data, selected):
    """Sector-year profile of the selected amounts for the multivariate detectors.

    log1p of each amount, centred on the mean of its year so that growth alone does not make a year unusual,
    then standardized. Units with a negative or empty aggregate cannot be log-transformed and are excluded.
    """
    frame = data.loc[data.month.le(6) & data.primary_sector.map(eligible_sector)]
    values = frame.groupby(["primary_sector", "year"])[selected].sum()
    usable = values.ge(0).all(axis=1) & values.sum(axis=1).gt(0)
    excluded = values.loc[~usable].reset_index()[["primary_sector", "year"]]
    logged = np.log1p(values.loc[usable])
    centred = logged - logged.groupby(level="year").transform("mean")
    profiles = centred.reset_index()
    profiles["case_id"] = "sector:" + profiles.year.astype(str) + ":" + profiles.primary_sector
    # log1p turns an almost empty amount category into an extreme value; the review stage needs to know this.
    kept = values.loc[usable]
    smallest = kept.min(axis=1).div(kept.sum(axis=1))
    profiles["smallest_component_share"] = smallest.to_numpy()
    profiles["smallest_component"] = kept.idxmin(axis=1).to_numpy()
    return profiles, excluded


def main(data, target):
    result, _ = aggregation.aggregate(data)
    sector = result["sector_year"].loc[lambda table: table.window.eq(WINDOW)].reset_index(drop=True)
    municipal = result["municipal_year"].loc[lambda table: table.window.eq(WINDOW)].reset_index(drop=True)
    reconciliation = {
        "sector_year": verify_baseline(sector, "sector_year_classes", ["window", "primary_sector", "year"]),
        "municipal_year": verify_baseline(municipal, "municipal_year_classes", ["window", "municipality", "year"]),
    }
    sector = cases(sector.loc[sector.sector_eligible.astype(bool)], "sector", "primary_sector")
    municipal = cases(municipal, "municipality", "municipality")
    selection = read_table("feature_selection")
    selected = selection.loc[selection.selected.astype(bool), "measure"].tolist()
    profiles, excluded = profile_matrix(data, selected)

    all_ids = pd.concat([sector.case_id, municipal.case_id], ignore_index=True)
    if all_ids.duplicated().any() or profiles.case_id.duplicated().any():
        raise ValueError("Duplicate case identifiers")
    if not set(profiles.case_id) <= set(sector.case_id):
        raise ValueError("Every profile must belong to an eligible sector-year case")

    origin_groups = pd.DataFrame([dict(origin=name, measures=", ".join(columns)) for name, columns in
                                  [("import", IMPORT), ("domestic", DOMESTIC), ("mixed", MIXED)]])
    origin_groups.to_csv(target / "origin_groups.csv", index=False)
    definedness(sector, municipal).to_csv(target / "share_definedness.csv", index=False)
    excluded.to_csv(target / "profile_exclusions.csv", index=False)
    sector.to_csv(target / "sector_cases.csv", index=False)
    municipal.to_csv(target / "municipal_cases.csv", index=False)
    profiles.to_csv(target / "sector_profiles.csv", index=False)
    return sector, municipal, profiles, selected, reconciliation


def with_origin(data):
    """Row-level origin totals used by the review stage to trace a case back to its source rows."""
    return origin_features(data)
