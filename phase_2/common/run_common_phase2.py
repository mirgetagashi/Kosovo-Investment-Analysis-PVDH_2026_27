import argparse
from importlib import import_module
from pathlib import Path

import matplotlib
import pandas as pd

from phase_1.pipeline_a import with_total
from src.io_utils import save_frame
from src.schema import MONEY, PROVENANCE_KEY

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "phase_2.common."
domain = import_module(PACKAGE + "01_categorical_domain_outliers")
stats = import_module(PACKAGE + "02_summary_statistics")
univariate = import_module(PACKAGE + "03_univariate_detection")
decisions = import_module(PACKAGE + "06_consensus_false_detection")
validation = import_module(PACKAGE + "07_common_validation")


def run(source, destination, reports, municipality_reference):
    matplotlib.use("Agg")
    exploration = import_module(PACKAGE + "05_multivariate_exploration")
    original = validation.load_validated(source)
    data = with_total(original)
    municipalities = pd.read_csv(municipality_reference).municipality
    domain_flags = domain.check_domain(data, municipalities)
    numeric = data[[*MONEY, "taxpayer_count", "total_investment"]]
    transformed = stats.log_nonnegative(numeric)
    reports.mkdir(parents=True, exist_ok=True)
    stats.summarize(numeric).to_csv(reports / "summary_raw.csv")
    stats.summarize(transformed).to_csv(reports / "summary_log1p.csv")
    exploration.save_relationships(numeric[["total_investment", "taxpayer_count", *MONEY]], reports)
    save_frame(pd.DataFrame([exploration.categorical_association(data.primary_sector, data.registration_status)]),
               reports / "sector_status_association.csv")
    # Sector x status leaves expected counts below 5; whether a group invested at all, against its sector or its
    # registration status (three largest statuses, the rest grouped), gives tables the chi-square test supports.
    invested = data.total_investment.ne(0).map({True: "invested", False: "no investment"})
    largest = data.registration_status.value_counts().index[:3]
    status_group = data.registration_status.where(data.registration_status.isin(largest), "other")
    save_frame(pd.DataFrame([
        {"test": "registration status x invested", **exploration.categorical_association(status_group, invested)},
        {"test": "sector x invested", **exploration.categorical_association(data.primary_sector, invested)},
    ]), reports / "investment_association.csv")

    scores = []
    log_flags = {}
    # 63% of the rows have no investment; zeros would dominate the quantiles and the mean, so the statistical
    # detectors score only the rows with a non-zero total (log scale: positive totals).
    nonzero = numeric.total_investment.ne(0)
    for scale, values in [("raw", numeric.total_investment.where(nonzero)),
                          ("log", transformed.total_investment.where(nonzero))]:
        for name, detect in [("iqr", univariate.iqr), ("z", univariate.zscore)]:
            result = detect(values)
            scores.append(data[PROVENANCE_KEY].join(result).assign(scale=scale, method=name))
            if scale == "log":
                log_flags[f"outlier_{name}_log"] = result.flag.astype(bool)
    flags = pd.DataFrame(log_flags)
    votes, overlap = decisions.combine_signals(flags)
    reviews = decisions.case_review(votes, domain_flags.domain_review_required)
    save_frame(pd.concat(scores, ignore_index=True), reports / "univariate_scores.csv")
    overlap.to_csv(reports / "method_overlap.csv")
    save_frame(data[PROVENANCE_KEY].join(domain_flags).loc[domain_flags.domain_review_required],
               reports / "domain_review.csv")
    validation.publish(original, data.join(domain_flags).join(flags).join(reviews), destination)
    return len(data), int(reviews.outlier_decision.eq("flag").sum())


def main():
    parser = argparse.ArgumentParser(description="Build the shared Phase 2 dataset and audit tables")
    parser.add_argument("--source", type=Path, default=ROOT / "data/processed/common_dataset.csv")
    parser.add_argument("--destination", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--reports", type=Path, default=ROOT / "outputs/phase_2/common")
    args = parser.parse_args()
    rows, flagged = run(args.source, args.destination, args.reports,
                        ROOT / "data/reference/municipality_crosswalk.csv")
    print(f"PASS: {rows:,} source rows preserved; {flagged:,} rows proposed for review.")


if __name__ == "__main__":
    main()
