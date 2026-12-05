import numpy as np
import pandas as pd

from phase_2.common.review import review
from src.excel_reader import inspect_workbook
from src.io_utils import RAW
from src.schema import MONEY, PROVENANCE_KEY, norm


def audit_source(data, reviewed, zubin, target):
    traces = pd.read_csv(target / "source_evidence.csv")
    exposure = traces.groupby("case_id").contribution.apply(lambda values: values.abs().sum())
    cases = reviewed.assign(exposure=reviewed.case_id.map(exposure)).dropna(subset=["exposure"])
    cases = cases.sort_values(["exposure", "case_id"], ascending=[False, True])
    selected = cases.groupby("decision").head(3).case_id
    sample = traces.loc[traces.case_id.isin(selected)].copy()
    for case in zubin.itertuples():
        mask = (data.year.eq(case.year) & data.month.le(6) & data.municipality.eq(case.municipality) &
                data.primary_sector.eq(case.primary_sector))
        records = data.loc[mask]
        records = records.loc[records[case.measure].abs().nlargest(5).index]
        planned = records[PROVENANCE_KEY].assign(case_id=case.case_id, contribution=records[case.measure],
                                               contribution_measure=case.measure)
        sample = pd.concat([sample, planned], ignore_index=True).drop_duplicates(["case_id", *PROVENANCE_KEY])
    sample = sample.merge(data[[*PROVENANCE_KEY, *MONEY]], on=PROVENANCE_KEY, validate="many_to_one")
    raw = []
    for filename, wanted_file in sample.groupby("source_file"):
        _, sheets, _ = inspect_workbook(RAW / filename)
        for sheet, frame, _ in sheets:
            wanted = wanted_file.loc[wanted_file.source_sheet.eq(sheet), "source_excel_row"]
            if not wanted.empty and set(MONEY).issubset(frame):
                raw.append(frame.loc[frame.index.isin(wanted), MONEY].rename_axis("source_excel_row").reset_index()
                           .assign(source_file=filename, source_sheet=sheet))
    columns = {field: f"{field}_excel" for field in MONEY}
    originals = pd.concat(raw, ignore_index=True) if raw else pd.DataFrame(columns=[*PROVENANCE_KEY, *MONEY])
    audited = sample.merge(originals.rename(columns=columns), on=PROVENANCE_KEY, how="left", validate="many_to_one")
    audited["amounts_match"] = np.logical_and.reduce([
        np.isclose(audited[field], pd.to_numeric(audited[columns[field]], errors="coerce"), rtol=0, atol=.01)
        for field in MONEY
    ])
    audited.to_csv(target / "source_audit.csv", index=False)
    return audited


def main(data, lq, profiles, detections, target):
    catalogue = review(data, detections, pd.concat([lq, profiles], ignore_index=True), "B", target)
    expected = detections.loc[detections.flag, ["case_id", "metric"]].drop_duplicates()
    if catalogue.duplicated(["case_id", "metric"]).any() or len(catalogue) != len(expected):
        raise ValueError("Each flagged case and metric must have exactly one review entry")

    zubin = lq.loc[lq.municipality.map(norm).str.contains("zubin", regex=False)].nlargest(1, "location_quotient")
    zubin.to_csv(target / "zubin_potok_case.csv", index=False)
    audit = audit_source(data, catalogue, zubin, target)
    case_ids = zubin.case_id
    limits = detections.loc[detections.case_id.isin(case_ids) & detections.parameter.eq(1.5),
                             ["case_id", "method", "lower", "upper", "reference_n", "flag", "status"]]
    decisions = catalogue.loc[catalogue.case_id.isin(case_ids), ["case_id", "decision", "evidence_note"]]
    checks = audit.groupby("case_id", as_index=False).amounts_match.agg(
        rows_checked="size", matching_rows="sum")
    evidence = zubin.merge(limits, on="case_id", how="left", validate="one_to_many")
    evidence = evidence.merge(decisions, on="case_id", how="left", validate="many_to_one")
    evidence = evidence.merge(checks, on="case_id", how="left", validate="many_to_one")
    evidence["decision"] = evidence.decision.fillna("not_flagged")
    evidence.to_csv(target / "zubin_potok_review.csv", index=False)
    return catalogue, audit
