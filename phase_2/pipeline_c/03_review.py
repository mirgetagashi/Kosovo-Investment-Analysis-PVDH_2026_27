"""C2-03: separate real signals from misleading ones, and trace the reviewed cases back to the ATK workbooks.

Decision rules, applied in this order:
import share   1. false_signal: one source row decides the share; without it the share is back inside the fence.
               2. uncertain:    less than 25% of the money has an identified origin, so the share describes too little.
               3. false_signal: high among all units, but normal for the unit's own 2019-2026 history.
               4. uncertain:    a robust, adequately covered signal; the data alone cannot say whether it is economic.
profile        5. false_signal: raised by at most one of the three detectors at its default setting.
               6. uncertain:    confirmed by two or three detectors; the agreement sets the audit priority. The note
                                says when the profile has a near-empty amount category (< 1%), because log1p makes
                                such a category extreme by construction.
No value is corrected or removed: the Phase I tables stay the baseline.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase_2.common.review import review
from phase_2.pipeline_c import FENCE_MULTIPLIER, NEAR_EMPTY, SHARE
from src.excel_reader import inspect_workbook
from src.io_utils import RAW
from src.schema import MONEY, PROVENANCE_KEY

NEUTRAL, BLUE, ORANGE = "#B5BCC4", "#257de0", "#f47230"


def unit_rows(data, case):
    rows = data.loc[data.month.le(6) & data.year.eq(case.year)]
    key = "municipality" if case.level == "municipality" else "primary_sector"
    return rows.loc[rows[key].eq(getattr(case, key))]


def leave_one_out(data, cases, detections):
    """Recompute each flagged import share without its largest identified-origin source row."""
    flagged = detections.loc[detections.flag & detections.metric.eq(SHARE) &
                             detections.parameter.eq(FENCE_MULTIPLIER)]
    fences = flagged.groupby("case_id").agg(lower=("lower", "max"), upper=("upper", "min"))
    rows = []
    for case in cases.loc[cases.case_id.isin(fences.index)].itertuples():
        records = unit_rows(data, case)
        identified = records.import_total + records.domestic_total
        largest = identified.abs().idxmax()
        rest = records.drop(index=largest)
        denominator = rest.import_total.sum() + rest.domestic_total.sum()
        share = rest.import_total.sum() / denominator if denominator > 0 else np.nan
        fence = fences.loc[case.case_id]
        rows.append(dict(case_id=case.case_id, import_share=case.import_share, identified_total=case.identified_total,
                         identified_records=case.identified_records, largest_row_identified=identified.loc[largest],
                         largest_row_share_of_identified=identified.loc[largest] / case.identified_total,
                         share_without_largest_row=share, fence_lower=fence.lower, fence_upper=fence.upper,
                         fragile=bool(pd.isna(share) or fence.lower <= share <= fence.upper),
                         **{key: records.loc[largest, key] for key in PROVENANCE_KEY}))
    return pd.DataFrame(rows)


def decide(catalogue, cases, profiles, detections, fragility, votes):
    catalogue = catalogue.merge(cases[["case_id", "level", "low_coverage", "identified_coverage"]], on="case_id",
                                how="left", validate="many_to_one")
    catalogue = catalogue.merge(profiles[["case_id", "smallest_component", "smallest_component_share"]],
                                on="case_id", how="left", validate="many_to_one")
    share = catalogue.metric.eq(SHARE)
    fragile = catalogue.case_id.isin(fragility.loc[fragility.fragile, "case_id"])
    low = catalogue.low_coverage.fillna(False).astype(bool)
    within = detections.loc[detections.method.eq("IQR within unit") & detections.parameter.eq(FENCE_MULTIPLIER) &
                            detections.status.eq("ok") & ~detections.flag, "case_id"]
    normal_for_unit = catalogue.methods.eq("IQR global") & catalogue.case_id.isin(within)
    agreement = catalogue.case_id.map(votes.sum(axis=1)).fillna(0).astype(int)
    catalogue["detector_agreement"] = agreement.where(~share)
    catalogue.loc[share, ["smallest_component", "smallest_component_share"]] = np.nan
    near_empty = catalogue.smallest_component_share.lt(NEAR_EMPTY)
    rules = [
        (share & fragile, "false_signal", "One source row decides the share; without it the share is inside the fence."),
        (share & ~fragile & low, "uncertain", "Less than 25% of the money has an identified origin."),
        (share & ~fragile & ~low & normal_for_unit, "false_signal",
         "High among all units, but normal for this unit's own 2019-2026 history."),
        (share & ~fragile & ~low & ~normal_for_unit, "uncertain",
         "Robust to removing the largest source row and adequately covered; needs economic evidence."),
        (~share & agreement.le(1), "false_signal",
         "Raised by at most one of LOF, K-Means and Mahalanobis at the default setting."),
        (~share & agreement.ge(2) & ~near_empty, "uncertain", "Confirmed by two or three detectors; high audit priority."),
        (~share & agreement.ge(2) & near_empty, "uncertain",
         "Confirmed by two or three detectors, but driven by a near-empty amount category (< 1% of the profile)."),
    ]
    for mask, decision, note in rules:
        catalogue.loc[mask, "decision"] = decision
        catalogue.loc[mask, "evidence_note"] = note
    return catalogue


def audit_source(data, catalogue, featured, target):
    """Compare the largest contributing rows of the most exposed cases with the original Excel cells."""
    traces = pd.read_csv(target / "source_evidence.csv")
    exposure = traces.groupby("case_id").contribution.apply(lambda values: values.abs().sum())
    reviewed = catalogue.drop_duplicates("case_id").assign(exposure=lambda table: table.case_id.map(exposure))
    reviewed = reviewed.dropna(subset=["exposure"]).sort_values(["exposure", "case_id"], ascending=[False, True])
    selected = set(reviewed.groupby("decision").head(3).case_id) | set(featured.case_id)
    sample = traces.loc[traces.case_id.isin(selected), [*PROVENANCE_KEY, "case_id"]].drop_duplicates()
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
        for field in MONEY])
    audited.to_csv(target / "source_audit.csv", index=False)
    return audited


def base_figure(municipal, catalogue, fragility, detections, featured_id, target):
    """Municipal import shares against the size of their identified-origin base."""
    plot = municipal.loc[municipal.share_status.eq("valid")].copy()
    flagged = set(catalogue.loc[catalogue.metric.eq(SHARE), "case_id"])
    fragile = set(fragility.loc[fragility.fragile, "case_id"])
    plot["group"] = np.select([plot.case_id.isin(fragile), plot.case_id.isin(flagged)],
                              ["Sinjal i rremë: vendos një rresht", "Sinjal që mbetet"], "Pa sinjal")
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for label, color, marker, size in [("Pa sinjal", NEUTRAL, "o", 30), ("Sinjal që mbetet", BLUE, "^", 80),
                                       ("Sinjal i rremë: vendos një rresht", ORANGE, "D", 80)]:
        points = plot.loc[plot.group.eq(label)]
        ax.scatter(points.identified_total, points.import_share, label=f"{label} ({len(points)})", color=color,
                   marker=marker, s=size, edgecolor="white", linewidth=.7, zorder=3)
    fence = detections.loc[detections.method.eq("IQR global") & detections.parameter.eq(FENCE_MULTIPLIER) &
                           detections.case_id.str.startswith("municipality"), "upper"].iloc[0]
    ax.axhline(fence, color="#666666", linestyle="--", linewidth=1, zorder=2)
    ax.annotate(f"kufiri global IQR ×1.5 = {fence:.0%}", (plot.identified_total.max(), fence), xytext=(0, 5),
                textcoords="offset points", fontsize=8.5, color="#444444", ha="right")
    labelled = [featured_id, *plot.loc[plot.group.eq("Sinjal që mbetet")].nsmallest(1, "identified_total").case_id]
    for row in plot.loc[plot.case_id.isin(labelled)].itertuples():
        ax.annotate(f"{row.municipality.title()} {row.year}", (row.identified_total, row.import_share),
                    xytext=(110, -10) if row.case_id == featured_id else (25, -45), textcoords="offset points",
                    fontsize=8.5, color="#333333",
                    arrowprops=dict(arrowstyle="-", color="#666666", linewidth=.8))
    ax.set_xscale("log")
    ax.set_xlabel("Investimi me origjinë të identifikuar, € (shkallë logaritmike)")
    ax.set_ylabel("Pjesa e importeve")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.set_title("Pjesët ekstreme komunale dalin te bazat e vogla | janar–qershor 2019–2026",
                 loc="left", fontsize=11, weight="bold")
    ax.grid(alpha=.18)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(target / "municipal_share_base.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main(data, sector, municipal, profiles, detections, votes, target):
    cases = pd.concat([sector, municipal], ignore_index=True)
    evidence = cases[["case_id", "year", "municipality", "primary_sector"]].assign(measure="import_total")
    catalogue = review(data, detections, evidence, "C", target)
    expected = detections.loc[detections.flag, ["case_id", "metric"]].drop_duplicates()
    if catalogue.duplicated(["case_id", "metric"]).any() or len(catalogue) != len(expected):
        raise ValueError("Each flagged case and metric must have exactly one review entry")
    fragility = leave_one_out(data, cases, detections)
    fragility.to_csv(target / "leave_one_out.csv", index=False)
    catalogue = decide(catalogue, cases, profiles, detections, fragility, votes)
    catalogue.to_csv(target / "review.csv", index=False)

    # The featured case: the alert that moves most when its single largest source row is left out.
    featured = fragility.assign(shift=(fragility.import_share - fragility.share_without_largest_row).abs())
    featured = featured.loc[featured.fragile].nlargest(1, "shift")
    audit = audit_source(data, catalogue, featured, target)
    checks = audit.groupby("case_id", as_index=False).amounts_match.agg(rows_checked="size", matching_rows="sum")
    featured = (featured.merge(cases[["case_id", "level", "year", "municipality", "primary_sector",
                                      "identified_coverage"]], on="case_id", validate="one_to_one")
                .merge(catalogue.loc[catalogue.metric.eq(SHARE), ["case_id", "methods", "decision", "evidence_note"]],
                       on="case_id", how="left", validate="one_to_one")
                .merge(checks, on="case_id", how="left", validate="one_to_one"))
    featured.to_csv(target / "featured_case_review.csv", index=False)
    base_figure(municipal, catalogue, fragility, detections, featured.case_id.iloc[0], target)
    return catalogue, audit, fragility
