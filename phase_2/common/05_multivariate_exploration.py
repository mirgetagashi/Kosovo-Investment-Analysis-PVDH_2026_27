import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def relationships(values):
    values = values.replace([np.inf, -np.inf], np.nan)
    available = values.notna().astype(int)
    return {"pearson": values.corr(), "covariance": values.cov(),
            "pair_counts": available.T.dot(available)}


def categorical_association(left, right):
    counts = pd.crosstab(left, right)
    if min(counts.shape) < 2:
        return {"status": "insufficient_categories", "n": int(counts.to_numpy().sum())}
    statistic, pvalue, degrees, expected = chi2_contingency(counts, correction=False)
    usable = bool((expected >= 5).all())
    n = int(counts.to_numpy().sum())
    return {"status": "ok" if usable else "sparse_expected_counts",
            "n": n, "degrees_of_freedom": degrees,
            "minimum_expected": float(expected.min()), "chi_square": float(statistic),
            "p_value": float(pvalue) if usable else None,
            "cramers_v": float(np.sqrt(statistic / (n * (min(counts.shape) - 1))))}


def save_relationships(values, target):
    for name, table in relationships(values).items():
        table.to_csv(target / f"{name}.csv")
    if values.shape[1] >= 2:
        ax = values.plot.scatter(x=values.columns[0], y=values.columns[1], alpha=.65)
        ax.figure.tight_layout()
        ax.figure.savefig(target / "relationships.png", dpi=150)
        plt.close(ax.figure)
