import importlib.util
from pathlib import Path

import pandas as pd
import pytest


P = Path(__file__).resolve().with_name('tariff.py')
spec = importlib.util.spec_from_file_location('_wallclock_tariff_under_test', P)
tariff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tariff)


def test_peak_clock_and_source_identity():
    raw = pd.Series(['2024-05-14T18:55:00+00:00'], index=[17]); orig = raw.copy()
    result = tariff.tariff_frame(raw)
    assert result.index.tolist() == [17]
    assert result.tariff_timestamp_kst.iloc[0].isoformat() == '2026-05-12T18:55:00+09:00'
    assert result.tou_period.iloc[0] == 'mid_peak'
    pd.testing.assert_series_equal(raw, orig)


def test_full_clock_and_periods():
    raw = pd.date_range('2024-05-12 00:05', periods=1438, freq='5min', tz='UTC')
    result = tariff.tariff_frame(raw)
    local = pd.DatetimeIndex(result.tariff_timestamp_kst)
    assert local[0].isoformat() == '2026-05-10T00:05:00+09:00'
    assert local[-1].isoformat() == '2026-05-14T23:50:00+09:00'
    assert (local.dayofweek == raw.dayofweek).all() and (local.time == raw.time).all()
    assert result.tou_period.value_counts().to_dict() == {'off_peak':766, 'mid_peak':384, 'peak':288}


def test_evening_boundaries_and_non_utc_input_instant():
    samples = ['2024-05-14T17:55Z', '2024-05-14T18:00Z', '2024-05-14T21:55Z', '2024-05-14T22:00Z']
    assert tariff.tariff_frame(samples).tou_period.tolist() == ['peak','mid_peak','mid_peak','off_peak']
    assert tariff.tariff_frame(['2024-05-15T03:55:00+09:00']).tariff_timestamp_kst.iloc[0].hour == 18


@pytest.mark.parametrize('bad', [['2024-05-12T00:05'], ['2024-05-14T00:04Z'],['2024-07-14T00:05Z']])
def test_reject_bad_clocks(bad):
    with pytest.raises(ValueError):
        tariff.tariff_frame(bad)
