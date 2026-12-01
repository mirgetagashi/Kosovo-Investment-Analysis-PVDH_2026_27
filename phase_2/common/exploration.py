from importlib import import_module

_summary = import_module("phase_2.common.02_summary_statistics")
_exploration = import_module("phase_2.common.05_multivariate_exploration")


def explore(frame, columns, target):
    values = frame[list(columns)]
    _summary.summarize(values).to_csv(target / "summary.csv")
    _exploration.save_relationships(values, target)
