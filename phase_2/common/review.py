import pandas as pd

SOURCE = ["source_file", "source_sheet", "source_excel_row"]


def review(data, detections, evidence, pipeline, target):
    detections.to_csv(target / "detections.csv", index=False)
    candidates = detections.loc[detections.flag].groupby(["case_id", "metric"], as_index=False).agg(
        methods=("method", lambda m: ", ".join(sorted(set(m)))),
        flagged_settings=("flag", "size"))
    candidates = candidates.merge(evidence, on="case_id", how="left", validate="many_to_one")
    if pipeline == "B":
        global_only = candidates.methods.eq("IQR global") & candidates.metric.eq("location_quotient")
        contextual = detections.loc[detections.method.eq("IQR by sector and year") &
            detections.parameter.eq(1.5) & detections.status.eq("ok") & ~detections.flag, "case_id"]
        rejected = global_only & candidates.case_id.isin(contextual)
    else:
        rejected = pd.Series(False, index=candidates.index)
    candidates["decision"] = "uncertain"
    candidates["evidence_note"] = "See profile and largest contributing source records."
    candidates.loc[rejected, "decision"] = "false_signal"
    candidates.loc[rejected, "evidence_note"] = "Within the IQR limits for its sector and year."
    candidates.insert(0, "pipeline", pipeline)
    source_keys = [key for key in ("municipality", "primary_sector") if key in evidence]
    comparable = data if pipeline == "A" else data.loc[data.month.le(6)]
    by_year = dict(tuple(comparable.groupby("year")))
    by_month = dict(tuple(data.groupby(["year", "month"]))) if pipeline == "A" else {}
    traces = []
    for row in candidates.drop_duplicates("case_id").to_dict("records"):
        subset = by_year[row["year"]]
        if pipeline == "A" and pd.notna(row.get("month")):
            end = pd.Period(year=int(row["year"]), month=int(row["month"]), freq="M")
            periods = pd.period_range(end=end, periods=int(row.get("months_in_case", 1)), freq="M")
            subset = pd.concat([by_month[(period.year, period.month)] for period in periods])
        for key in source_keys:
            if pd.notna(row[key]):
                subset = subset.loc[subset[key].eq(row[key])]
        measure = row.get("measure")
        contribution = measure if isinstance(measure, str) and measure in data else "total_investment"
        subset = subset.loc[:, [*SOURCE, "year", "month", "municipality", "primary_sector", contribution]]
        largest = subset.loc[subset[contribution].abs().nlargest(5).index]
        traces.append(largest.rename(columns={contribution: "contribution"}).assign(
            contribution_measure=contribution, case_id=row["case_id"]))
    columns = [*SOURCE, "year", "month", "municipality", "primary_sector",
               "contribution", "contribution_measure", "case_id"]
    pd.concat(traces, ignore_index=True).to_csv(target / "source_evidence.csv", index=False) if traces else pd.DataFrame(
        columns=columns).to_csv(target / "source_evidence.csv", index=False)
    candidates.to_csv(target / "review.csv", index=False)
    return candidates
