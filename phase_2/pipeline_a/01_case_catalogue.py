"""A2-01: rebuild the Phase 1 series from the Phase 2 dataset and turn every period into a reviewable case.

Rebuilding (rather than reading) the series proves that Phase 2 starts from exactly the values Phase 1 reported:
the monthly values must match outputs/tables/pipeline_a/monthly_transformed.csv.
"""
from importlib import import_module

import numpy as np
import pandas as pd

from src.schema import norm
from phase_1.pipeline_a import EXCLUDED_SECTORS
from phase_2.pipeline_a import MEASURES, TOTAL, load_input, phase1_table, write, mark_running

aggregation = import_module('phase_1.pipeline_a.01_aggregation')
transformation = import_module('phase_1.pipeline_a.03_transformation')

CASE_COLUMNS = ['case_id', 'level', 'window', 'measure', 'primary_sector', 'year', 'month', 'months_in_case',
                'value', 'value_log1p', 'trend', 'seasonal', 'residual', 'yoy_pct', 'source_records']


def series(data):
    result = aggregation.aggregate(data)
    monthly, _, _ = transformation.monthly_transformed(result['monthly'])
    return result, monthly


def reconcile(monthly):
    """Phase 2 must start from the Phase 1 numbers; a silent change in the input would invalidate the comparison."""
    reference = phase1_table('monthly_transformed')
    keys = ['window', 'year', 'month', 'measure']
    joined = monthly.merge(reference, on=keys, suffixes=('', '_phase1'), validate='one_to_one')
    if len(joined) != len(reference) or not np.allclose(joined.value, joined.value_phase1, rtol=1e-12, atol=.01):
        raise ValueError('Rebuilt monthly series differ from the Phase 1 Pipeline A tables')
    both = joined.residual.notna() | joined.residual_phase1.notna()
    if not np.allclose(joined.residual[both], joined.residual_phase1[both], rtol=1e-9, atol=.01):
        raise ValueError('Rebuilt seasonal decomposition differs from Phase 1')
    return len(joined)


def monthly_cases(monthly):
    table = monthly.loc[monthly.window.eq('reported')].copy()
    table['case_id'] = 'A-month-' + table.measure + '-' + table.year.astype(str) + '-' + table.month.map('{:02d}'.format)
    return table.assign(level='monthly', primary_sector=pd.NA, months_in_case=1, yoy_pct=np.nan)


def annual_cases(annual):
    """Years per window. A case covers the months it sums, so its source evidence is exactly those months."""
    rows = []
    for (window, measure), group in annual.groupby(['window', 'measure'], sort=False):
        table = group.sort_values('year').reset_index(drop=True)
        comparable = table.months.eq(table.months.shift())
        table['yoy_pct'] = (table.value / table.value.shift() - 1).where(comparable) * 100
        table['month'] = 6 if window == 'jan_jun' else table.months
        table['months_in_case'] = table.months if window == 'reported' else 6
        rows.append(table)
    table = pd.concat(rows, ignore_index=True)
    table['case_id'] = 'A-year-' + table.window + '-' + table.measure + '-' + table.year.astype(str)
    table['value_log1p'] = np.log1p(table.value.where(table.value.ge(0)))
    return table.assign(level='annual', primary_sector=pd.NA)


def sector_cases(sector_monthly):
    """Total investment per eligible sector and month. Zero months are absent from the source, not outliers."""
    table = sector_monthly.loc[sector_monthly.window.eq('reported') & sector_monthly.measure.eq(TOTAL)].copy()
    table = table.loc[~table.primary_sector.map(norm).isin(EXCLUDED_SECTORS)]
    codes = {sector: f'S{index:02d}' for index, sector in enumerate(sorted(table.primary_sector.unique()), 1)}
    table['case_id'] = ('A-sector-' + table.primary_sector.map(codes) + '-' + table.year.astype(str) + '-'
                        + table.month.map('{:02d}'.format))
    table['value_log1p'] = np.log1p(table.value.where(table.value.gt(0)))
    return table.assign(level='sector_monthly', months_in_case=1, yoy_pct=np.nan)


def combine(*parts):
    return pd.concat([part.dropna(axis=1, how='all') for part in parts], ignore_index=True).reindex(columns=CASE_COLUMNS)


def catalogue(data):
    result, monthly = series(data)
    reconciled = reconcile(monthly)
    cases = combine(monthly_cases(monthly), annual_cases(result['annual']), sector_cases(result['sector_monthly']))
    if cases.case_id.duplicated().any():
        raise ValueError('Case identifiers must be unique')
    return cases, reconciled


def main(data=None, persist=True):
    if persist:
        mark_running('01_case_catalogue')
    if data is None:
        data, _ = load_input()
    cases, reconciled = catalogue(data)
    if persist:
        write(cases, 'cases')
        counts = cases.groupby('level').size()
        print(f'A2-01: {reconciled} monthly values reconcile with Phase 1; cases per level: {counts.to_dict()}.')
    return cases


if __name__ == '__main__':
    main()
