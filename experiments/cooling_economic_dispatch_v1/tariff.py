"""Energy-only retail tariff scenario for the mainland Korean AIDC in May 2026.

This is an exogenous price signal, not the data centre's verified contract or
an invoice. Prices exclude demand charges, fuel/climate riders, funds and VAT.
Original workload UTC timestamps are not replaced or relabelled as measurements
in 2026: a separate, weekday- and clock-preserving tariff calendar is returned.

Source register (scope matters, especially at the June 2026 reform):
* General Service (B), High Voltage A, Option III: §8 of the April 2025
  tariff schedule and seasonal clock appendix (May = spring, not summer):
  https://data.cmpi.or.kr/program/board/2025.04.01%20%EC%8B%9C%ED%96%89.pdf
  Values are also reproduced in the Incheon Metropolitan Office of Education
  2026 budget guide, table 일반용전력(을):
  https://www.ice.go.kr/upload/people/na/bbs_1656/2025/11/eb415349116a398231afa18b853d3308.pdf
* KEPCO's printed tariff chart, note '토요일 및 공휴일 계산기준': Saturday
  peak is metered as mid and statutory holidays are off-peak (archived copy).
  https://www.scribd.com/document/925717067
* Ministry + KEPCO implementation notice: General Service (B) adopts the
  revised hours on 1 June 2026; the new weekend discount does NOT apply here:
  https://m.korea.kr/news/policyNewsView.do?newsId=148962675
* Korea AeroSpace Administration 2026 calendar (May 24 Buddha's Birthday,
  May 25 substitute holiday), and Ministry of Employment and Labor's update
  adding May 1, 2026 as a statutory holiday:
  https://www.kasa.go.kr/prog/bbsArticle/BBSMSTR_000000000010/view.do?bbsId=BBSMSTR_000000000010&nttId=B000000001860Pe2zT3
  https://www.korea.kr/news/policyNewsView.do?newsId=148962192
"""

import pandas as pd


SHIFT = pd.Timedelta(weeks=104)
RATES_KRW_PER_KWH = {"off_peak": 86.4, "mid_peak": 108.5, "peak": 132.2}
MAY_HOLIDAY_DAYS = frozenset({1, 5, 24, 25})


def tariff_frame(timestamp_utc):
    """Return a same-row-index price table for 5-minute interval *starts*.

    Input is a sequence of timezone-aware workload instants (normally UTC).
    The output contains tariff_timestamp_kst, tou_period, price_krw_per_kwh;
    retain the original input column when joining the result. Intervals must
    be aligned to a 5-minute boundary, so none straddle a change in price.
    Other months/years fail closed rather than silently misapplying a tariff.
    """
    values = pd.Series(timestamp_utc)
    if values.empty:
        raise ValueError("Expected at least one UTC interval start")
    times = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    if times.hasnans or times.tz is None:
        raise ValueError("All interval starts must be timezone-aware and non-missing")
    utc = times.tz_convert("UTC")
    if not (utc.floor("5min") == utc).all():
        raise ValueError("Expected interval starts on 5-minute boundaries")
    local = (utc + SHIFT).tz_convert("Asia/Seoul")
    if not ((local.year == 2026) & (local.month == 5)).all():
        raise ValueError("Tariff and holiday calendar only validated for May 2026 KST")

    h, wd = local.hour, local.dayofweek
    holiday = (wd == 6) | local.day.isin(MAY_HOLIDAY_DAYS)
    off_peak = holiday | (h < 8) | (h >= 22)
    # 11:00–12:00 and 13:00–18:00 Mon–Fri; Saturday peak is billed as mid.
    peak = ~holiday & (wd < 5) & ((h == 11) | ((h >= 13) & (h < 18)))
    period = pd.Series("mid_peak", index=values.index, dtype="object")
    period.loc[off_peak] = "off_peak"
    period.loc[peak] = "peak"
    return pd.DataFrame({
        "tariff_timestamp_kst": local,
        "tou_period": period,
        "price_krw_per_kwh": period.map(RATES_KRW_PER_KWH),
    }, index=values.index)
