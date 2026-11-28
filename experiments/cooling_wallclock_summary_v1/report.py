"""Compare the two dispatch clocks with a matched-price counterfactual, after stages 3 and 4."""
import csv
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs'
OLD = OUT / 'cooling_economic_dispatch_v1'
NEW = OUT / 'cooling_economic_dispatch_wallclock_v1'
FLEX = OUT / 'cooling_flex_wallclock_v1'
DEST = OUT / 'cooling_wallclock_summary_v1'


def js(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def fixed_schedule_comparison(head):
    folder = f'head_{head:g}'
    olddir, newdir = OLD / folder / 'nominal', NEW / folder / 'nominal'
    a, b = js(olddir / 'summary.json'), js(newdir / 'summary.json')
    ref = js(NEW / folder / 'energy_reference' / 'summary.json')
    ar, br = [rows(p / 'schedule_and_ac_5min.csv') for p in (olddir, newdir)]
    if not (a['optimal'] and b['optimal'] and ref['optimal'] and len(ar) == len(br) == 1438):
        raise ValueError('Missing optimal, full-horizon cases')
    # All three schedules satisfy the same engineering constraints. Reprice the OLD optimal
    # trajectory, never the old aggregate bill, using the NEW prices at each original row.
    counterfactual = a['wear_krw']
    changed = 0
    for r, s in zip(ar, br):
        if r['timestamp_utc'] != s['timestamp_utc'] or abs(float(r['pcc_upper_mw'])-float(s['pcc_upper_mw'])) > 1e-8:
            raise ValueError('Physical timeline / cap changed')
        counterfactual += (1000/12) * float(r['pcc_reconstructed_mw']) * float(s['price_krw_per_kwh'])
        changed += r['tou_period'] != s['tou_period']
    if counterfactual + .1 < b['total_krw'] or ref['total_krw'] + .1 < b['total_krw']:
        raise ValueError('New optimum is more costly than a feasible comparison schedule')
    return dict(head=head, energy_reference=ref['total_krw'], new_optimum=b['total_krw'],
                energy_reference_saving=ref['total_krw']-b['total_krw'],
                old_schedule_repriced=counterfactual, reoptimization_saving=counterfactual-b['total_krw'],
                old_optimum_old_prices=a['total_krw'], changed_tou_bins=changed,
                ess_out_mwh=b['ess_discharge_mwh'], tes_out_mwh_th=b['tes_discharge_mwh_th'])


def table(cols, data):
    return '<table><thead><tr>'+''.join('<th>'+escape(x)+'</th>' for x in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in r)+'</tr>' for r in data)+'</tbody></table>'


def run():
    econ = [fixed_schedule_comparison(h) for h in (40, 32.5, 32)]
    flex = js(FLEX / 'comparison.json')
    cases = flex['rows']; meta = flex['metadata']
    if len(cases) != 5 or len(set(r['changed_tou_bins'] for r in econ)) != 1:
        raise ValueError('Unexpected comparison set')
    old_event = js(OUT/'cooling_flex_service_v1'/'summary.json')['event']
    money = lambda x: f'{x:,.0f}'
    f2 = lambda x: '—' if x is None else f'{x:,.2f}'
    t1 = table(['공급한도 (MVA)','기준운전 (원)','경제운전 (원)','약 5일 절감액 (원)','ESS 누적 방전 (MWh)','TES 누적 방냉 (MWh열)'],
        [[f"{r['head']:g}",money(r['energy_reference']),money(r['new_optimum']),money(r['energy_reference_saving']),f"{r['ess_out_mwh']:.3f}",f2(r['tes_out_mwh_th'])] for r in econ])
    t2 = table(['공급한도 (MVA)','추가 감축 요청 (MW)','이행 가능','인정 감축량 (kWh)','추가비용 (원)','손익분기 (원/kWh)'],
        [[f"{r['supply_mva']:g}",f"{r['request_mw']:g}",'예' if r['feasible'] else '아니오',f2(r['credited_kwh']), '—' if r['additional_cost_krw'] is None else money(r['additional_cost_krw']),f2(r['break_even_krw_per_kwh'])] for r in cases])
    half = {r['supply_mva']:r for r in cases if r['request_mw'] == .5 and r['feasible']}
    notes = ''
    if 32 in half:
        r = half[32]
        notes += f"<p><b>32 MVA, 0.5 MW:</b> 전 기간 구매비 변화 {r['electricity_delta_krw']:+,.0f}원, ESS 열화비 변화 {r['wear_delta_krw']:+,.0f}원, 순추가비용 {r['additional_cost_krw']:+,.0f}원. 요청 시간 기준 ESS의 추가 PCC 감축 기여는 {r['event_ess_delta_kwh']:.1f} kWh, TES는 {r['event_tes_delta_kwh']:.1f} kWh다. TES 값은 열량이 아니라 전기 기준이다.</p>"
    if 40 in half and abs(half[40]['additional_cost_krw']) < .01:
        notes += '<p><b>40 MVA, 0.5 MW:</b> 동일한 최저비용을 내는 운전계획이 여럿이고, 그중에 감축 요청도 이행하는 계획이 있다. 이 시간·요금·모델에서 기회비용이 0원이라는 뜻이지, TES가 에너지를 소비하지 않거나 상시 무상 서비스를 제공할 수 있다는 뜻은 아니다.</p>'
    t3 = table(['공급한도 (MVA)','종전 스케줄 × 새 요금 (원)','새 최적 스케줄 × 새 요금 (원)','스케줄을 다시 짠 효과 (원)'],
        [[f"{r['head']:g}",money(r['old_schedule_repriced']),money(r['new_optimum']),money(r['reoptimization_saving'])] for r in econ])
    html = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>한국 시각 시나리오: 경제운전과 감축 서비스</title>
<style>body{{max-width:1040px;margin:3em auto;padding:0 1.6em;font:16px/1.65 'Malgun Gothic',sans-serif;color:#172d38}}h1,h2{{color:#124156}}h2{{margin-top:1.7em}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:right;padding:.6em;border-bottom:1px solid #d3dfe3}}thead{{background:#eef5f7}}aside{{border-left:4px solid #168579;padding:8px 15px;background:#f4f9f8}}a{{color:#006f90}}</style>
<h1>한국 시각을 적용한 AIDC 경제운전과 감축 서비스</h1>
<p>Azure 시·분을 가상의 국내 시설 시·분으로 사용하고 요일을 유지해 2026년 5월 요금을 적용했다. 원본 UTC 기록은 보존했다. 이 시각은 국내 AIDC 실측값이 아니다. 부하·배경부하·5분별 PCC 상한·설비·요금 단가 자체는 그대로이며, 1,438개 구간 중 {econ[0]['changed_tou_bins']:,}개의 요금 구분이 달라졌다.</p>
<h2>1. 유연성 보상이 없는 경제운전</h2>{t1}<p>양쪽 모두 계통 제약과 종료 충전상태를 지킨다. 기준운전은 전력 구매량을 최소화한 계획을 새 요금으로 정산한 값이다. 경제운전은 전력구매비와 ESS 열화비 합을 직접 최소화한 계획이다. 절감액은 판매·서비스 수익이 아니다.</p>
<h2>2. 같은 1시간에 대한 추가 감축</h2><aside>새 요청: {escape(meta['window_start'])} ~ {escape(meta['window_end'])} (한국 시나리오). 종전 요청: {escape(old_event['start_kst'])} ~ {escape(old_event['end_kst'])}.</aside><p>32 MVA 무보상 경제운전에서 상위 공급여유가 평균적으로 가장 작은 연속 12개 구간을 골라 세 공급한도에 공통으로 적용했다. 각 공급한도의 기준선은 해당 한도의 경제운전이다. 매 5분 약정 감축을 충족해야 하며, 초과 감축은 추가 지급 대상으로 계산하지 않는다.</p>{t2}
{notes}<p>손익분기 단가 = (요청 이행 시 전 기간 비용 − 서비스 없는 경제운전 비용) ÷ 인정 감축량. 판매수익·보상은 최적화하지 않았다. 기본·수요요금·세금 등을 포함한 실제 청구서나 시장 보상단가가 아니다. 한 번의 사전 예고된 이벤트와 완전예측에 대한 결과다.</p>
<h2>참고: 요금 조건을 같게 두었을 때 재최적화의 효과</h2><p>기존 시각 기준의 최적 운전계획을 그대로 사용하되 새 요금으로 정산한 경우와 비교한다. 위의 ‘기준운전 대비 절감액’과는 비교대상이 다르다.</p>{t3}
<p><a href="../{FLEX.name}/comparison.json">감축 요청별 상세 결과</a> · <a href="../{NEW.name}/head_32/nominal/summary.json">32 MVA 경제운전 상세 결과</a></p></html>'''
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST/'report_ko.html').write_text(html, encoding='utf-8')
    (DEST/'repricing_comparison.json').write_text(json.dumps(econ, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(econ, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
