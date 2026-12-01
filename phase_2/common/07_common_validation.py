import hashlib
import json

import pandas as pd

from src.io_utils import load_dataset, save_frame, save_json
from src.schema import COMMON_COLUMNS, PROVENANCE_KEY

DECISIONS = {"keep", "flag", "correct", "remove"}


def load_validated(source):
    manifest = json.loads(source.with_name("common_validation.json").read_text(encoding="utf-8"))
    raw = source.read_bytes()
    digests = {hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()}
    if manifest["mandatory_status"] != "PASS" or manifest["dataset_sha256"] not in digests:
        raise ValueError("Input must match the validated Phase 1 dataset")
    data = load_dataset(source)
    if len(data) != manifest["records"] or not set(COMMON_COLUMNS).issubset(data):
        raise ValueError("Input does not match the Phase 1 schema or row count")
    return data


def publish(original, result, destination):
    if not result[original.columns].equals(original):
        raise ValueError("Phase 2 changed, dropped or reordered source observations")
    keys = result[PROVENANCE_KEY]
    if keys.isna().any().any() or keys.duplicated().any() or (
        keys[["source_file", "source_sheet"]].apply(lambda col: col.str.strip().eq("")).any().any()
    ) or keys.source_excel_row.le(0).any():
        raise ValueError("Invalid or duplicate provenance")
    flags = ["domain_review_required", "outlier_iqr_log", "outlier_z_log"]
    if any(not pd.api.types.is_bool_dtype(result[column]) or result[column].isna().any() for column in flags):
        raise ValueError("Expected nonmissing booleans for the common flags")
    if not result.outlier_decision.isin(DECISIONS).all() or result.outlier_reason.fillna("").str.strip().eq("").any():
        raise ValueError("Missing or invalid decision or reason")
    path = destination / "phase2_dataset.csv"
    save_frame(result, path)
    save_json({"technical_status": "PASS", "records": len(result), "source_rows_preserved": True,
               "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "pending_review": int(result.outlier_decision.eq("flag").sum())},
              destination / "phase2_validation.json")
