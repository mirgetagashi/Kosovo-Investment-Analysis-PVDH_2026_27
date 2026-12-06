import pandas as pd

from phase_1.pipeline_a import BASE_YEAR, LOCKDOWN_END, LOCKDOWN_START, in_period
from phase_2.common.review import review

TOTAL = "total_investment"


def largest_residual_case(data, detections, target):
    """The strongest Grubbs alert on total investment, its largest source record and the effect on annual growth."""
    alerts = detections.loc[detections.method.eq("Grubbs residual") & detections.flag &
                            detections.case_id.str.endswith(f":{TOTAL}")]
    case = alerts.nlargest(1, "score")
    traces = pd.read_csv(target / "source_evidence.csv")
    record = traces.loc[traces.case_id.isin(case.case_id)].nlargest(1, "contribution")
    source = data.merge(record[["source_file", "source_sheet", "source_excel_row"]], validate="one_to_one")
    annual = data.groupby("year")[TOTAL].sum()
    without = annual.sub(source.groupby("year")[TOTAL].sum(), fill_value=0)
    year = int(source.year.iloc[0])
    month_total = data.loc[data.year.eq(year) & data.month.eq(source.month.iloc[0]), TOTAL].sum()
    growth = {}
    for label, totals in [("with", annual), ("without", without)]:
        for current in (year, year + 1):
            growth[f"growth_{current}_{label}_pct"] = (totals[current] / totals[current - 1] - 1) * 100
    result = source[["year", "month", "primary_sector", "registration_status", "municipality", "taxpayer_count", TOTAL,
                     "source_file", "source_sheet", "source_excel_row"]].assign(
        case_id=case.case_id.iloc[0], grubbs_score=case.score.iloc[0], grubbs_threshold=case.threshold.iloc[0],
        share_of_month=source[TOTAL] / month_total, **growth)
    result.to_csv(target / "largest_residual_review.csv", index=False)
    return result


def main(data, cases, profiles, detections, target):
    evidence = pd.concat([cases[["case_id", "year", "month", "measure"]],
                          profiles[["case_id", "year", "month"]].assign(measure=TOTAL)], ignore_index=True)
    catalogue = review(data, detections, evidence, "A", target)
    expected = detections.loc[detections.flag, ["case_id", "metric"]].drop_duplicates()
    if catalogue.duplicated(["case_id", "metric"]).any() or len(catalogue) != len(expected):
        raise ValueError("Each flagged case and metric must have exactly one review entry")

    # A global level alert is dismissed when the month is normal for its calendar month and within the residual
    # limits: the trend or the season explains it, not an error.
    flagged = detections.loc[detections.flag].groupby("case_id").method.agg(set)
    evaluated = detections.loc[detections.status.eq("ok")].groupby("case_id").method.agg(set)
    context = {"z-score by measure, month", "Grubbs residual"}
    level_only = flagged.map(lambda methods: methods <= {"IQR global", "z-score by measure"})
    explained = level_only & evaluated.reindex(flagged.index).map(lambda methods: context <= methods)
    # Low values in the lockdown months come from a different mechanism (Week VI): a documented real event, not an
    # error and not a false alarm. Low means below the measure's 2019 monthly mean.
    baseline = cases.loc[cases.year.eq(BASE_YEAR)].groupby("measure").value.mean()
    lockdown = in_period(cases.year, cases.month, LOCKDOWN_START, LOCKDOWN_END)
    low = cases.value.lt(cases.measure.map(baseline))
    events = set(cases.loc[lockdown & low, "case_id"]) | set(
        profiles.loc[in_period(profiles.year, profiles.month, LOCKDOWN_START, LOCKDOWN_END), "case_id"])
    covid = catalogue.case_id.isin(events)
    dismissed = catalogue.case_id.isin(explained[explained].index) & ~covid
    catalogue.loc[covid, "decision"] = "genuine_event"
    catalogue.loc[covid, "evidence_note"] = "COVID-19 lockdown month (March-May 2020): a documented real decline."
    catalogue.loc[dismissed, "decision"] = "false_signal"
    catalogue.loc[dismissed, "evidence_note"] = "Normal for its calendar month and within the residual limits."
    catalogue.to_csv(target / "review.csv", index=False)
    return catalogue, largest_residual_case(data, detections, target)
