from importlib import import_module

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

aggregation = import_module("phase_1.pipeline_b.01_feature_selection_aggregation")
geography = import_module("phase_1.pipeline_b.02_geographic_share_hhi")
specialization = import_module("phase_1.pipeline_b.03_sector_specialization_lq")


def sector_similarity(comparable):
    rows = []
    for year, group in comparable.groupby("year"):
        eligible = group.primary_sector.map(lambda label: aggregation.norm(label) not in aggregation.EXCLUDED_SECTORS)
        amounts = group.loc[eligible].pivot_table(index="municipality", columns="primary_sector",
            values="total_investment", aggfunc="sum", fill_value=0)
        # Shares describe the distribution of positive net amounts across sectors.
        positive = amounts.clip(lower=0)
        shares = positive.loc[positive.sum(axis=1).gt(0)]
        shares = shares.div(shares.sum(axis=1), axis=0)
        upper = np.triu_indices(len(shares), 1)
        municipalities = shares.index.to_numpy()
        rows.append(pd.DataFrame({
            "year": year, "municipality_a": municipalities[upper[0]], "municipality_b": municipalities[upper[1]],
            "l1_distance": pdist(shares, metric="cityblock"),
            "jaccard_similarity": 1 - pdist(shares.gt(0), metric="jaccard"),
        }))
    return pd.concat(rows, ignore_index=True)


def verify_baseline(current, name, keys, measure_column):
    reference = geography.read_table(name).loc[lambda x: x.window.eq("jan_jun")]
    joined = current.merge(reference, on=keys, how="outer", indicator=True, validate="one_to_one")
    if not joined["_merge"].eq("both").all() or not np.allclose(
        joined[f"{measure_column}_x"], joined[f"{measure_column}_y"], atol=1e-8, rtol=1e-10, equal_nan=True
    ):
        raise ValueError(f"Phase 1 baseline differs for {name}/{measure_column}")
    return len(joined)


def main(data, target):
    comparable = data.loc[data.month.le(6)]
    base = aggregation.aggregate(data)
    municipal, concentration = geography.municipal_metrics(base["municipal_base"])
    lq = specialization.sector_metrics(base["municipal_sector_base"], base["sector_coverage"])
    lq = lq.loc[lq.window.eq("jan_jun")].copy()
    municipal = municipal.loc[municipal.window.eq("jan_jun")].copy()
    concentration = concentration.loc[concentration.window.eq("jan_jun")].copy()
    keys = ["window", "year", "measure"]
    reconciliation = {
        "municipal_share": verify_baseline(municipal, "municipal", [*keys, "municipality"], "municipal_share"),
        "hhi": verify_baseline(concentration, "concentration", keys, "hhi"),
        "location_quotient": verify_baseline(lq, "specialization", [*keys, "municipality", "primary_sector"], "location_quotient"),
    }
    lq.to_csv(target / "specialization_coverage.csv", index=False)
    lq = lq.loc[lq.lq_status.eq("valid") &
                ~lq.aggregate_zero_combination].reset_index(drop=True)
    lq["case_id"] = "lq:" + lq.year.astype(str) + ":" + lq.municipality + ":" + lq.primary_sector + ":" + lq.measure
    lq["sector_appearances"] = lq.groupby(["municipality", "primary_sector", "measure"]).year.transform("nunique")
    lq["lq_above_one_years"] = lq.location_quotient.gt(1).groupby(
        [lq.municipality, lq.primary_sector, lq.measure]).transform("sum")
    profiles = comparable.groupby(["year", "municipality"]).agg(
        total_investment=("total_investment", "sum"),
        taxpayer_count=("taxpayer_count", lambda x: x.sum(min_count=1))).reset_index()
    profiles["case_id"] = "municipality:" + profiles.year.astype(str) + ":" + profiles.municipality
    profiles["investment_per_taxpayer"] = profiles.total_investment.div(profiles.taxpayer_count.where(profiles.taxpayer_count.gt(0)))
    sector_similarity(comparable).to_csv(target / "municipal_sector_similarity.csv", index=False)
    profiles.to_csv(target / "municipal_profiles.csv", index=False)
    municipal.loc[municipal.window.eq("jan_jun")].assign(window="jan_jun").to_csv(target / "municipal_shares.csv", index=False)
    concentration.loc[concentration.window.eq("jan_jun")].assign(window="jan_jun").to_csv(target / "concentration.csv", index=False)
    lq.assign(window="jan_jun").to_csv(target / "specialization.csv", index=False)

    all_ids = pd.concat([lq.case_id, profiles.case_id], ignore_index=True)
    if all_ids.duplicated().any():
        raise ValueError("Duplicate case identifiers")
    return lq, profiles, reconciliation
