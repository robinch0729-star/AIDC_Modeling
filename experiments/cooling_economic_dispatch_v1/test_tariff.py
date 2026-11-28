import pandas as pd
import pytest

from tariff import SHIFT, tariff_frame


def price_at_kst(*times):
    mapped = pd.DatetimeIndex(times, tz="Asia/Seoul")
    source = mapped.tz_convert("UTC") - SHIFT
    return tariff_frame(source)


def test_left_endpoint_half_open_boundaries_on_nonholiday_weekday():
    hours = ["07:55", "08:00", "10:55", "11:00", "11:55", "12:00", "12:55",
             "13:00", "17:55", "18:00", "21:55", "22:00", "23:55"]
    out = price_at_kst(*[f"2026-05-11 {h}" for h in hours])
    assert out.price_krw_per_kwh.tolist() == [86.4, 108.5, 108.5, 132.2, 132.2,
        108.5, 108.5, 132.2, 132.2, 108.5, 108.5, 86.4, 86.4]


def test_weekends_and_applicable_may_2026_holidays():
    out = price_at_kst("2026-05-02 01:00", "2026-05-02 14:00", "2026-05-03 14:00",
                       "2026-05-01 11:30", "2026-05-05 14:30", "2026-05-24 14:30",
                       "2026-05-25 11:30", "2026-05-26 11:30")
    assert out.tou_period.tolist() == ["off_peak", "mid_peak", "off_peak", "off_peak",
                                       "off_peak", "off_peak", "off_peak", "peak"]


def test_source_identity_full_experiment_period_and_join_alignment():
    utc = pd.Series(pd.date_range("2024-05-12 00:05", freq="5min", periods=1438, tz="UTC"),
                    index=range(10, 1448), name="timestamp_utc")
    original = utc.copy()
    out = tariff_frame(utc)
    pd.testing.assert_series_equal(utc, original)
    assert out.columns.tolist() == ["tariff_timestamp_kst", "tou_period", "price_krw_per_kwh"]
    assert out.index.equals(utc.index)
    assert out.tariff_timestamp_kst.iloc[0].isoformat() == "2026-05-10T09:05:00+09:00"
    assert out.tariff_timestamp_kst.iloc[-1].isoformat() == "2026-05-15T08:50:00+09:00"
    assert out.tou_period.value_counts().to_dict() == {"off_peak": 755, "mid_peak": 395, "peak": 288}
    assert (utc.dt.tz_convert("Asia/Seoul").dt.weekday == out.tariff_timestamp_kst.dt.weekday).all()
    assert (utc.dt.tz_convert("Asia/Seoul").dt.time == out.tariff_timestamp_kst.dt.time).all()


@pytest.mark.parametrize("bad, message", [
    (["2024-05-12 00:05"], "timezone-aware"), ([None], "timezone-aware"),
    (["2024-05-12T00:06:00Z"], "5-minute"), (["2024-06-10T00:05:00Z"], "May 2026"),
])
def test_reject_ambiguous_or_out_of_scope_dates(bad, message):
    with pytest.raises(ValueError, match=message):
        tariff_frame(bad)
