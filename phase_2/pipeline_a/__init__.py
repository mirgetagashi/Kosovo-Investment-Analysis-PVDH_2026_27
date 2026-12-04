"""Pipeline A, Phase 2: outliers in the investment time series, their review and their effect on the Phase 1 results.

Pipeline A works on aggregated series (months, years, sector-months), so its cases are periods, not source rows.
Every case keeps a link to the source records that make it up, which is how a flagged month is traced back to the
record that causes it.
"""
import hashlib
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from src.io_utils import ROOT, load_dataset, save_frame, save_json
from src.schema import MONEY, PROVENANCE_KEY
from phase_1.pipeline_a import (MEASURES, MEASURE_LABELS, TOTAL, BASE_YEAR, LOCKDOWN_START, LOCKDOWN_END,
                                COVID_START, COVID_END, in_period, with_total)

PHASE2_DATA = ROOT / 'data/processed/phase2_dataset.csv'
PHASE2_STATUS = ROOT / 'data/processed/phase2_validation.json'
PHASE1_TABLES = ROOT / 'outputs/tables/pipeline_a'
OUTPUT = ROOT / 'outputs/phase_2/pipeline_a'
TABLES = OUTPUT / 'tables'
FIGURES = OUTPUT / 'figures'
VALIDATION = ROOT / 'outputs/phase_2/pipeline_a_validation.json'

SEED = 42
ALPHA = .05                       # Grubbs significance level (Week VII)
IQR_MULTIPLIERS = (1.5, 2.0, 3.0)
Z_THRESHOLDS = (2, 3)
MAHALANOBIS_P = .999              # chi-square quantile for the squared Mahalanobis distance
LOF_NEIGHBORS, LOF_THRESHOLD = 10, 1.5
KNN_NEIGHBORS, SCORE_PERCENTILE = 5, 95
KMEANS_CLUSTERS = 3
RECORD_SHARE = .25                # one source record at or above this share of a flagged period drives it
DECISIONS = ('false_signal', 'genuine_event', 'record_driven', 'uncertain')

# Method families: a case confirmed by several families is more credible than one flagged by several
# settings of the same family.
FAMILIES = {
    'IQR by measure': 'level', 'z-score by measure': 'level',
    'z-score by measure, month': 'calendar_context',
    'z-score residual by measure': 'residual', 'Grubbs residual': 'residual',
    'Grubbs annual growth': 'annual', 'z-score annual growth': 'annual',
    'IQR by sector': 'sector', 'z-score by sector': 'sector',
    'Mahalanobis profile': 'multivariate', 'LOF profile': 'multivariate',
    'kNN distance profile': 'multivariate', 'K-Means distance profile': 'multivariate',
}

common = lambda name: import_module(f'phase_2.common.{name}')


def load_input():
    """The shared Phase 2 dataset, accepted only with a PASS status whose hash matches the file."""
    if not PHASE2_DATA.exists() or not PHASE2_STATUS.exists():
        raise FileNotFoundError('First run: python -m phase_2.common.run_common_phase2')
    status = json.loads(PHASE2_STATUS.read_text(encoding='utf-8'))
    raw = PHASE2_DATA.read_bytes()
    digests = {hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()}
    if status.get('technical_status') != 'PASS' or status.get('dataset_sha256') not in digests:
        raise ValueError('Phase 2 dataset must have a matching PASS validation status and hash')
    data = load_dataset(PHASE2_DATA)
    if len(data) != status['records'] or data.duplicated(PROVENANCE_KEY).any():
        raise ValueError('Phase 2 dataset count or provenance mismatch')
    return with_total(data), status


def phase1_table(name):
    return pd.read_csv(PHASE1_TABLES / f'{name}.csv', float_precision='round_trip')


def read(name):
    path = TABLES / f'{name}.csv'
    if not path.exists():
        raise FileNotFoundError(f'Missing stage output {path.name}; run the preceding Phase 2 Pipeline A stages')
    return pd.read_csv(path, float_precision='round_trip', low_memory=False)


def write(frame, name):
    save_frame(frame, TABLES / f'{name}.csv')


def mark_running(stage):
    save_json(dict(status='RUNNING', current_stage=stage), VALIDATION)


def is_lockdown(year, month):
    return in_period(pd.Series(year), pd.Series(month), LOCKDOWN_START, LOCKDOWN_END).iloc[0]


def is_covid(year, month):
    return in_period(pd.Series(year), pd.Series(month), COVID_START, COVID_END).iloc[0]


def max_abs_z(n):
    """Largest |z| a sample of n values can reach (Week VII): a |z| > 3 rule cannot flag anything below n = 11."""
    return (n - 1) / np.sqrt(n)
