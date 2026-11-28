"""Transplant UTC face-of-clock to KST for a synthetic domestic workload.

The input timestamps are NOT domestic observations. The parent classifier is
unchanged: it supplies original TOU/holiday rules and the 104-week date shift.
"""
import importlib.util
from pathlib import Path

import pandas as pd

_BASE = Path(__file__).resolve().parents[1] / 'cooling_economic_dispatch_v1' / 'tariff.py'
_SPEC = importlib.util.spec_from_file_location('_unchanged_kepco_clock_rules', _BASE)
_RATES = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RATES)


def tariff_frame(timestamp_utc):
    values = pd.Series(timestamp_utc)
    times = pd.DatetimeIndex(pd.to_datetime(values, errors='raise'))
    if len(values) == 0 or times.hasnans or times.tz is None:
        raise ValueError('Expected nonempty timezone-aware source timestamps')
    wall = times.tz_convert('UTC').tz_localize(None)
    virtual_instants = wall.tz_localize('Asia/Seoul').tz_convert('UTC')
    result = _RATES.tariff_frame(pd.Series(virtual_instants, index=values.index))
    expected_local = (wall + _RATES.SHIFT).tz_localize('Asia/Seoul')
    if not pd.DatetimeIndex(result.tariff_timestamp_kst).equals(expected_local):
        raise ValueError('The domestic wall-clock mapping changed original hours or weekdays')
    return result
