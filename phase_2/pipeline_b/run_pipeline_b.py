import hashlib
import json
from importlib import import_module

import matplotlib
from threadpoolctl import threadpool_limits

from phase_1.pipeline_a import with_total
from src.io_utils import ROOT, load_dataset, save_json
from src.schema import PROVENANCE_KEY

catalogue_stage = import_module("phase_2.pipeline_b.01_case_catalogue")
review_stage = import_module("phase_2.pipeline_b.03_review")


def main():
    matplotlib.use("Agg")
    detection_stage = import_module("phase_2.pipeline_b.02_detection")
    processed = ROOT / "data" / "processed"
    source = processed / "phase2_dataset.csv"
    status = json.loads((processed / "phase2_validation.json").read_text(encoding="utf-8"))
    content = source.read_bytes()
    hashes = {hashlib.sha256(blob).hexdigest() for blob in (content, content.replace(b"\r\n", b"\n"))}
    if status.get("technical_status") != "PASS" or status.get("dataset_sha256") not in hashes:
        raise ValueError("Run the common Phase II validation before Pipeline B")
    data = with_total(load_dataset(source))
    if len(data) != status["records"] or data.duplicated(PROVENANCE_KEY).any():
        raise ValueError("Unexpected input row count or duplicated provenance")
    target = ROOT / "outputs" / "phase_2" / "pipeline_b"
    target.mkdir(parents=True, exist_ok=True)
    validation = target.parent / "pipeline_b_validation.json"
    save_json({"status": "RUNNING"}, validation)
    try:
        with threadpool_limits(limits=1):
            lq, profiles, baseline = catalogue_stage.main(data, target)
            detections = detection_stage.main(lq, profiles, target)
            catalogue, audit = review_stage.main(data, lq, profiles, detections, target)
    except Exception as error:
        save_json({"status": "FAIL", "reason": str(error)}, validation)
        raise
    counters = dict(input_records=len(data), baseline_checks=baseline, cases=len(catalogue),
                    decisions=catalogue.decision.value_counts().to_dict(), audited_cases=audit.case_id.nunique(),
                    audited_rows=len(audit), source_mismatches=int((~audit.amounts_match).sum()),
                    corrections_applied=0, impact_status="Phase 1 baseline retained")
    save_json(dict(status="PASS", **counters), validation)
    print(counters)


if __name__ == "__main__":
    main()
