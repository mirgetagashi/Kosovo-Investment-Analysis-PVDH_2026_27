import hashlib
import json
from importlib import import_module

import matplotlib
from threadpoolctl import threadpool_limits

from phase_1.pipeline_a import with_total
from src.io_utils import ROOT, load_dataset, save_json
from src.schema import PROVENANCE_KEY

catalogue_stage = import_module("phase_2.pipeline_a.01_case_catalogue")
review_stage = import_module("phase_2.pipeline_a.03_review")


def main():
    matplotlib.use("Agg")
    detection_stage = import_module("phase_2.pipeline_a.02_detection")
    processed = ROOT / "data" / "processed"
    source = processed / "phase2_dataset.csv"
    status = json.loads((processed / "phase2_validation.json").read_text(encoding="utf-8"))
    content = source.read_bytes()
    hashes = {hashlib.sha256(blob).hexdigest() for blob in (content, content.replace(b"\r\n", b"\n"))}
    if status.get("technical_status") != "PASS" or status.get("dataset_sha256") not in hashes:
        raise ValueError("Run the common Phase II validation before Pipeline A")
    data = with_total(load_dataset(source))
    if len(data) != status["records"] or data.duplicated(PROVENANCE_KEY).any():
        raise ValueError("Unexpected input row count or duplicated provenance")
    target = ROOT / "outputs" / "phase_2" / "pipeline_a"
    target.mkdir(parents=True, exist_ok=True)
    validation = target.parent / "pipeline_a_validation.json"
    save_json({"status": "RUNNING"}, validation)
    try:
        with threadpool_limits(limits=1):
            cases, profiles, baseline = catalogue_stage.main(data, target)
            detections = detection_stage.main(cases, profiles, target)
            catalogue, largest = review_stage.main(data, cases, profiles, detections, target)
    except Exception as error:
        save_json({"status": "FAIL", "reason": str(error)}, validation)
        raise
    counters = dict(input_records=len(data), baseline_checks={"monthly_series": baseline}, cases=len(catalogue),
                    decisions=catalogue.decision.value_counts().to_dict(),
                    largest_residual=largest.case_id.iloc[0], corrections_applied=0,
                    impact_status="Phase 1 baseline retained")
    save_json(dict(status="PASS", **counters), validation)
    print(counters)


if __name__ == "__main__":
    main()
