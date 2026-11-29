import pandas as pd

from src.schema import MONEY, category_interpretation, norm


def check_domain(data, municipalities):
    municipal_labels = {norm(label) for label in municipalities}
    known = data.municipality.map(norm).isin(municipal_labels)
    checks = pd.DataFrame(index=data.index)
    checks["municipality_in_reference"] = known
    for column in ("primary_sector", "registration_status"):
        labels = data[column].drop_duplicates()
        interpretations = {label: category_interpretation(column, label)[0] for label in labels.dropna()}
        checks[f"{column}_domain_status"] = data[column].map(interpretations).fillna("literal missing")
    checks["negative_monetary"] = data[MONEY].lt(0).any(axis=1)
    checks["positive_amount_zero_taxpayers"] = data[MONEY].gt(0).any(axis=1) & data.taxpayer_count.eq(0)
    checks["invalid_taxpayer_count"] = data.taxpayer_count.isna() | data.taxpayer_count.lt(0)
    checks["domain_review_required"] = (
        ~known | checks.negative_monetary | checks.positive_amount_zero_taxpayers |
        checks.invalid_taxpayer_count |
        checks.primary_sector_domain_status.ne("observed category") |
        ~checks.registration_status_domain_status.isin(["observed category", "catch-all category"])
    )
    return checks
