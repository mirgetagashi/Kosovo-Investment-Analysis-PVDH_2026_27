"""Phase II, Pipeline C: unusual import dependency and investment structure.

Shared constants for the three stages. The units are the same as in Phase I Pipeline C:
sector-year and municipality-year aggregates of the January-June window, because 2026 reports six months.
"""
from src.io_utils import ROOT

WINDOW = "jan_jun"
SHARE = "import_share"

# Phase I flags an import share computed on less than 25% identified-origin money as low coverage.
LOW_COVERAGE = .25
# Leave-one-out check: an alert is fragile when removing the single largest source row moves the share back
# inside the fence of the method that raised it.
FENCE_MULTIPLIER = 1.5

# A profile amount below 1% of the profile is "near empty"; its log1p value is extreme by construction.
NEAR_EMPTY = .01

LOF_NEIGHBORS = (3, 5, 8)
KMEANS_CLUSTERS = (2, 3, 4, 5)
MAHALANOBIS_P = .999
MAX_CONDITION = 1e6

# Injection test: same seeds and 5% alert budget as Pipeline B, so recall is comparable across pipelines.
SEEDS = (11, 23, 47, 71, 97)
ALERT_SHARE = .05
SHOCK = 10.0          # an injected source amount is multiplied (or divided) by ten

TARGET = ROOT / "outputs" / "phase_2" / "pipeline_c"
VALIDATION = TARGET.parent / "pipeline_c_validation.json"
