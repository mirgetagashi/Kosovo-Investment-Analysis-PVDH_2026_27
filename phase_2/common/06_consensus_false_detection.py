import pandas as pd


def combine_signals(flags):
    if flags.columns.has_duplicates or flags.isna().any().any():
        raise ValueError("Signals require unique method columns and evaluated boolean flags")
    if any(not pd.api.types.is_bool_dtype(dtype) for dtype in flags.dtypes):
        raise ValueError("Each method column must contain boolean flags")
    integer_flags = flags.astype("int64")
    return integer_flags.sum(axis=1).rename("outlier_votes"), integer_flags.T.dot(integer_flags)


def case_review(votes, domain_review):
    needs_review = votes.gt(0) | domain_review
    return pd.DataFrame({
        "outlier_votes": votes,
        "outlier_decision": needs_review.map({True: "flag", False: "keep"}),
        "outlier_reason": [
            "Domain and statistical signals require verification" if domain and count else
            "Domain signal requires verification" if domain else
            "Statistical signal requires verification" if count else "No implemented check flagged this row"
            for count, domain in zip(votes, domain_review)
        ],
    })


def injection_metrics(flagged, injected):
    flagged, injected = set(flagged), set(injected)
    hits = len(flagged & injected)
    return {"hits": hits, "recall_injected": hits / len(injected) if injected else None,
            "alerts_on_unmodified_rows": len(flagged - injected)}
