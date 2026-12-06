import hashlib
import json
from importlib import import_module

import matplotlib
from threadpoolctl import threadpool_limits

from phase_1.pipeline_a import with_total
from phase_2.pipeline_c import TARGET, VALIDATION
from src.io_utils import ROOT, load_dataset, save_json
from src.schema import PROVENANCE_KEY

catalogue_stage = import_module("phase_2.pipeline_c.01_case_catalogue")


def main():
    matplotlib.use("Agg")
    detection_stage = import_module("phase_2.pipeline_c.02_detection")
    review_stage = import_module("phase_2.pipeline_c.03_review")
    processed = ROOT / "data" / "processed"
    source = processed / "phase2_dataset.csv"
    status = json.loads((processed / "phase2_validation.json").read_text(encoding="utf-8"))
    content = source.read_bytes()
    hashes = {hashlib.sha256(blob).hexdigest() for blob in (content, content.replace(b"\r\n", b"\n"))}
    if status.get("technical_status") != "PASS" or status.get("dataset_sha256") not in hashes:
        raise ValueError("Run the common Phase II validation before Pipeline C")
    data = with_total(load_dataset(source))
    if len(data) != status["records"] or data.duplicated(PROVENANCE_KEY).any():
        raise ValueError("Unexpected input row count or duplicated provenance")
    TARGET.mkdir(parents=True, exist_ok=True)
    save_json({"status": "RUNNING"}, VALIDATION)
    try:
        with threadpool_limits(limits=1):
            sector, municipal, profiles, selected, baseline = catalogue_stage.main(data, TARGET)
            detections, votes, diagnostics = detection_stage.main(sector, municipal, profiles, selected, TARGET)
            catalogue, audit, fragility = review_stage.main(catalogue_stage.with_origin(data), sector, municipal,
                                                            profiles, detections, votes, TARGET)
    except Exception as error:
        save_json({"status": "FAIL", "reason": str(error)}, VALIDATION)
        raise
    counters = dict(input_records=len(data), baseline_checks=baseline,
                    units=dict(sector_year=len(sector), municipality_year=len(municipal), profiles=len(profiles)),
                    mahalanobis_condition_number=round(diagnostics["condition_number"], 2),
                    cases=len(catalogue), decisions=catalogue.decision.value_counts().to_dict(),
                    fragile_share_alerts=int(fragility.fragile.sum()),
                    near_empty_profile_alerts=int(catalogue.smallest_component_share.lt(.01).sum()),
                    audited_cases=audit.case_id.nunique(),
                    audited_rows=len(audit), source_mismatches=int((~audit.amounts_match).sum()),
                    corrections_applied=0, impact_status="Phase 1 baseline retained")
    save_json(dict(status="PASS", **counters), VALIDATION)
    print(counters)


if __name__ == "__main__":
    main()
