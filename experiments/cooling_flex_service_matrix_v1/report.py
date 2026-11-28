"""Render the fixed-window flexibility-service comparisons; no solver dependencies."""

from datetime import datetime
from html import escape
from math import isclose, isfinite
from pathlib import Path


def _number(value, digits=0):
    if value is None or not isfinite(float(value)):
        return "—"
    scaled = float(value)
    if abs(scaled) < 0.5 * 10 ** (-digits):
        scaled = 0.0
    return f"{scaled:,.{digits}f}"


def _key(value):
    return f"{float(value):g}"


def _mark(value):
    return "통과" if value is not None and bool(value) else ("—" if value is None else "미통과")


def _valid(row):
    return all(bool(row.get(k)) for k in ("feasible", "ac_pass", "terminal_pass"))


def _status(row):
    if _valid(row):
        return "이행 가능"
    if row.get("feasible") is None:
        return "미확정"
    return "이행 불가" if not row["feasible"] else "검증 미통과"


def _clock(value):
    return datetime.fromisoformat(str(value)).strftime("%Y-%m-%d %H:%M")


def _table(headings, rows):
    header = "".join(f'<th scope="col">{escape(v)}</th>' for v in headings)
    body = []
    for row in rows:
        first, *others = row
        body.append(f'<tr><th scope="row">{escape(first)}</th>' +
                    "".join(f"<td>{escape(v)}</td>" for v in others) + "</tr>")
    return '<div class="scroll"><table><thead><tr>' + header + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"


def write_report(out_dir, rows, metadata):
    """Write report_ko.html from flat case rows using the same event for every row."""
    out_dir = Path(out_dir)
    rows = list(rows)
    fixed = sorted((r for r in rows if isclose(r["request_mw"], 0.5)),
                   key=lambda r: -r["supply_mva"])
    varied = sorted((r for r in rows if isclose(r["supply_mva"], 32.0)),
                    key=lambda r: r["request_mw"])
    n = metadata["interval_count"]
    bins = metadata["event_bins"]
    window = f"{_clock(metadata['window_start'])} – {_clock(metadata['window_end'])} KST"

    price = lambda r, name, d=0: _number(r.get(name), d) if _valid(r) else "—"
    cross = _table(
        ("상위 공급한도", "기준계획의 평균 공급여유¹", "요청 이행", "인정 감축량", "추가 운전비", "손익분기 단가"),
        [(_key(r["supply_mva"])+" MVA", _number(r.get("baseline_event_mean_headroom_mva"), 3)+" MVA", _status(r),
          price(r,"credited_kwh",1), price(r,"additional_cost_krw"), price(r,"break_even_krw_per_kwh",2))
         for r in fixed],
    )
    volume_rows = []
    previous = None
    for r in varied:
        step = "—"
        if _valid(r) and previous is not None and _valid(previous):
            dk = r["credited_kwh"] - previous["credited_kwh"]
            if dk > 1.e-7:
                step = _number((r["additional_cost_krw"] - previous["additional_cost_krw"])/dk, 2)
        volume_rows.append((_key(r["request_mw"])+" MW", _status(r), price(r,"credited_kwh",1),
                            price(r,"additional_cost_krw"), price(r,"break_even_krw_per_kwh",2), step))
        previous = r
    volume = _table(("요청 전력", "요청 이행", "인정 감축량", "추가 운전비", "평균 손익분기 단가", "직전 요청 대비 증분단가²"), volume_rows)

    ordered = sorted(rows, key=lambda r: (-r["supply_mva"], r["request_mw"]))
    detail = _table(
        ("한도 / 요청", "무보상 기준운전비", "감축 이행 운전비", "전력구매비 차이", "ESS 열화비 차이",
         "ESS 수전감축 기여", "TES 수전감축 기여"),
        [(_key(r["supply_mva"])+" / "+_key(r["request_mw"]), _number(r.get("baseline_cost_krw")),
          price(r,"event_cost_krw"), price(r,"electricity_delta_krw"), price(r,"wear_delta_krw"),
          price(r,"event_ess_delta_kwh",1), price(r,"event_tes_delta_kwh",1)) for r in ordered],
    )
    checks = _table(("한도 / 요청", "감축 이행 구간", "전 기간 AC 계통제약", "종료 SOC 50% (두 장치)"),
        [(_key(r["supply_mva"])+" / "+_key(r["request_mw"]),
         "—" if r.get("passed_bins") is None else f"{int(r['passed_bins'])} / {int(bins)}",
         _mark(r.get("ac_pass")), _mark(r.get("terminal_pass"))) for r in ordered])
    feasible_count = sum(_valid(r) for r in fixed)
    rates = [r["break_even_krw_per_kwh"] for r in fixed
             if _valid(r) and r.get("break_even_krw_per_kwh") is not None]
    messaging = f"0.5 MW 요청: 공급한도 {len(fixed)}개 중 {feasible_count}개 조건에서 이행 가능."
    if rates:
        low, high = _number(min(rates),2), _number(max(rates),2)
        if low == high:
            messaging += f" 검증된 조건의 평균 손익분기 단가는 {low}원/kWh이다(소수 둘째 자리 반올림)."
        else:
            messaging += f" 검증된 조건의 평균 손익분기 단가는 {low}~{high}원/kWh이다."
    interpretation = ""
    if (len(fixed) == 3 and all(_valid(r) for r in fixed)
            and all(abs(r["event_ess_delta_kwh"]) < .01 for r in fixed[:2])
            and fixed[-1]["event_ess_delta_kwh"] > .01):
        a = fixed[-1]
        interpretation = (
            f"<p>40·32.5 MVA에서는 요청 500 kWh 전부를 TES 운전 변경으로 제공했다. "
            f"32 MVA에서는 ESS가 {_number(a['event_ess_delta_kwh'],1)} kWh, TES가 "
            f"{_number(a['event_tes_delta_kwh'],1)} kWh를 분담했다. 비용은 각 조건의 기존 운전계획을 "
            "얼마나 바꿔야 하는지에 따라 달라진다. 공급여유 자체에 가격을 매긴 결과가 아니다.</p>")
    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>추가 수전감축 비용 비교 | AIDC</title>
<style>
:root{{color-scheme:light}}body{{font:16px/1.65 system-ui,'Malgun Gothic',sans-serif;color:#203c49;max-width:1120px;margin:auto;padding:24px 22px 48px}}
h1,h2{{line-height:1.3}}h1{{margin:.25em 0 .65em;font-size:clamp(1.55rem,4vw,2.15rem)}}h2{{margin:1.6em 0 .3em;font-size:1.25rem}}
p{{margin:.3em 0 .6em}}.overline{{font-weight:650;letter-spacing:.04em;color:#376d73;font-size:.9rem}}
.lead{{border-left:4px solid #107066;padding:.65em .9em;background:#eff7f5}}.note,small{{color:#4a626d}}.note{{font-size:.9em}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;margin:.25em 0 .5em}}
th,td{{text-align:right;padding:.48em .62em;border-bottom:1px solid #dce6e8;font-size:.92em}}
thead th{{background:#f2f6f7;color:#244958}}th:first-child{{text-align:left}}tbody th{{font-weight:600}}td{{color:#314c56}}
@media print{{body{{max-width:none;padding:0;font-size:12px}}.scroll{{overflow:visible}}table{{white-space:normal}}h2{{break-after:avoid}}tr{{break-inside:avoid}}}}
</style></head><body><main>
<p class="overline">AIDC 유연성 서비스 · 고정 시각 비교</p><h1>추가 감축에 드는 비용은 얼마인가?</h1>
<p class="lead"><strong>{escape(messaging)}</strong></p>
<p><strong>공통 요청 시각:</strong> {escape(window)} · 5분 평균 {bins}개 구간.</p>
<p>기존 32 MVA 시험에서 선택한 1시간을 모든 조건에 동일하게 적용했다. 기준은 해당 공급한도에서
이미 전력구매비와 ESS 열화비를 최소화한 무보상 수전계획이다. 감축 요청은 한 시간의 평균 조건이 아니라 매 5분마다 적용한다.</p>
<h2>1. 같은 0.5 MW 요청, 다른 상위계통 공급한도</h2>
<p class="note">감축량 kWh · 비용 원 · 단가 원/kWh</p>{cross}
{interpretation}
<p class="note">¹ 각 기준계획의 이벤트 1시간 평균값: 상위 공급한도 − 상위계통 수전 피상전력(MVA).
이는 AIDC의 추가 감축 가능량(MW)이 아니다. 40 MVA는 실제 혼잡 해소 수요를 전제하지 않는 대조 조건이다.</p>
<h2>2. 같은 32 MVA 조건, 다른 요청량</h2>
<p class="note">감축량 kWh · 비용 원 · 단가 원/kWh</p>{volume}
<p class="note">평균 손익분기 단가 = 기준계획 대비 전체 추가비용 ÷ 인정 감축량.
² 증분단가 = 인접한 두 요청 간 추가비용 차이 ÷ 인정 감축량 차이. 특정 구간의 기울기이며 시장가격이나 연속 미분값이 아니다.</p>
<h2>3. 요청 이행 비용과 저장장치별 기여</h2>
<p class="note">한도(MVA) / 요청(MW) · 비용 항목은 전체 분석기간의 원 · 장치 기여는 요청 1시간의 kWh(전기 기준)</p>{detail}
<p class="note">장치별 기여는 단순 방전량이 아니라 각 장치가 기준계획에 비해 줄인 PCC 수전량이다.
TES 값은 냉열량(kWh<sub>th</sub>)이 아니다. 비용에는 사전 준비와 사후 복구를 포함하며 개별 항목의 원 단위 반올림으로 합계와 차이가 날 수 있다.</p>
<h2>4. 운전 검증</h2>
<p class="note">AC 조류 검증: 총 {int(n):,}개 5분 구간. 조건 미이행·미검증 시 이행 단가를 제시하지 않는다.</p>{checks}
<p>결과는 해당 요청을 사전에 알고 준비·복구할 수 있는 모델 조건에서의 <strong>AIDC 측 손익분기 단가</strong>이다.
전기 판매, 유연성 보상수익, 실제 DSO 지급단가는 가정하지 않았다.
원 요청량을 초과한 감축은 추가 정산하지 않는다. 표시 시각은 부하 실측 연도가 아닌 연구용 2026년 요금 달력 기준이다.</p>
</main></body></html>"""
    target = out_dir / "report_ko.html"
    target.write_text(html, encoding="utf-8")
    return target
