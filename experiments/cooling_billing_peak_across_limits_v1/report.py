"""Write the combined comparison from verified runs; no solver calls."""
import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / 'outputs/cooling_billing_peak_wear21_v1'


def report(out):
    audit = json.loads((out / 'independent_recheck.json').read_text(encoding='utf-8'))
    if not audit['all_passed'] or audit['scenario_count'] != 18:
        raise RuntimeError('Complete independent verification required.')
    frames, snapshots = [], []
    for head in (40., 32.5, 32.):
        study = ARCHIVE if head == 32 else out / f'head_{head:g}'
        cfg = json.loads((study/'setup.json').read_text(encoding='utf-8'))
        df = pd.read_csv(study/'comparison.csv')
        df.insert(0,'upstream_limit_mva',head)
        base = cfg['baseline']
        for k in ('purchase_krw','wear_krw','ess_discharge_mwh','tes_discharge_mwh_th'):
            df['baseline_'+k] = base[k]
        df['baseline_compared_cost_krw'] = df.baseline_basic_krw + df.baseline_purchase_krw + df.baseline_wear_krw
        df['optimized_compared_cost_krw'] = df.optimized_basic_krw + df.optimized_purchase_krw + df.optimized_wear_krw
        frames.append(df)
        block_start = pd.Timestamp(base['peak_first_max_block_start_kst'])
        schedule = 'schedule_and_ac_5min.csv'
        for name, folder in [('기존 경제운전',ROOT/cfg['baseline_archived_dir']),('기본요금 포함',study/'floor_28')]:
            rows = pd.read_csv(folder/schedule)
            ts = pd.to_datetime(rows.tariff_timestamp_kst)
            block = rows[(ts >= block_start)&(ts < block_start + pd.Timedelta(minutes=15))]
            assert len(block) == 3
            snapshots.append(dict(head=head, start=block_start, operation=name,
                 mean_mw=block.pcc_reconstructed_mw.mean(), ess_net_mw=(block.ess_discharge_mw-block.ess_charge_mw).mean(),
                 tes_net_mw_th=(block.tes_discharge_mw_th-block.tes_charge_mw_th).mean()))
    df = pd.concat(frames,ignore_index=True)
    assert len(df) == 18 and ((df.baseline_compared_cost_krw-df.optimized_compared_cost_krw-df.net_saving_krw).abs()<.01).all()
    df.to_csv(out/'comparison_all.csv',index=False,encoding='utf-8-sig')
    lines = [
        '# 40 · 32.5 · 32 MVA: 한전 기본요금을 반영한 ESS–TES 경제운전',
        '',
        '같은 공급한도 안에서 **전력량요금 + ESS 방전 열화비만 최소화한 계획**을 대조군으로 삼았다. 새 계획은 두 항에 월 기본요금을 추가해 최적화했다. 같은 계통·설비 제약을 적용하고 **두 계획 모두 같은 요금표로 정산**했다. 무보상·무역송, 서버 작업 감축 없음.',
        '',
        '- 조건: 2026년 5월 모의 요금시각, 5분 간격 1,438개, ESS 1 MW / 4 MWh, TES 3 MWth / 10 MWhth, ESS 방전 열화비 21원/kWh. 양 장치 초기·종료 SOC 50%.',
        '- 기본요금: 9,810원/kW·월 × max(5일 중 기본요금 대상 15분 수전피크, 기존 청구 하한). 중간·최대부하의 정각 기준 15분 구간 224개를 사용했다.',
        '- 청구 하한은 계통 공급한도가 아니다. 과거 지정 월 피크, 이번 검침월 중 모의하지 않은 날의 피크, 계약전력의 30% 중 최댓값을 대표하는 가정이다.',
        '',
        '## 18개 조합의 비교',
        '',
        '| 계통 한도 (MVA) | 청구 하한 (MW) | 15분 피크 전 → 후 (MW) | 청구피크 감소 (kW) | 월 기본요금 절감 (원) | 5일 전력량요금 증감 (원) | 5일 열화비 증감 (원) | 전기요금 절감 (원) | 순절감 (원) | 순절감률 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    def won(x):
        return f'{round(x):,}'
    for r in df.itertuples():
        lines.append(f'| {r.upstream_limit_mva:g} | {r.floor_mw:g} | {r.baseline_meter_peak_mw:.3f} → {r.optimized_meter_peak_mw:.3f} | {r.billable_reduction_kw:,.2f} | {won(r.basic_saving_krw)} | {won(r.delta_purchase_krw)} | {won(r.delta_wear_krw)} | {won(r.bill_saving_excl_wear_krw)} | {won(r.net_saving_krw)} | {r.net_saving_pct_compared_components:.3f}% |')
    lines.extend(['', '전기요금 절감 = 기본요금 절감 − 전력량요금 증가. 순절감 = 전기요금 절감 − 열화비 증가. 순절감률의 분모는 각각의 기존 운전에서 월 기본요금 1회 + 모의 5일 전력량요금 + 열화비이며 실제 한 달 전체 청구액이 아니다. 분석하지 않은 기간의 운전은 양측 동일하다고 두었고, 세금·기금·부가 항목은 포함하지 않았다. 값은 반올림했다.',
                  '', '## 28 MW 청구 하한: 기존 피크가 발생한 동일 15분의 대응',
                  '', '각 행의 전력은 해당 15분의 5분 데이터 3개 평균. ESS는 전기 출력, TES는 열 출력으로 서로 직접 더하면 안 된다. 양수는 방전/방냉, 음수는 충전/축냉이다.',
                  '', '| 한도 (MVA) | 기존 피크 시각 (모의 KST, 시작) | 계획 | PCC 수전 (MW) | ESS 순방전 (MW) | TES 순방냉 (MWth) |','|---:|---|---|---:|---:|---:|'])
    for s in snapshots:
        lines.append('| {head:g} | {start:%m-%d %H:%M} | {operation} | {mean_mw:.3f} | {ess_net_mw:.3f} | {tes_net_mw_th:.3f} |'.format(**s))
    lines.extend(['', '## 검증·재현',
                  '', '40 및 32.5 MVA는 각 공급한도의 자체 무보상 경제운전을 기준으로 계산했고, 32 MVA는 보존된 결과를 사용했다. 각 공급한도의 29 MW 하한에서는 기준계획이 이미 하한 이하라 재최적화할 필요 없이 경제운전 최적해를 재사용했다. 18개 조합 모두 1,438개 5분 구간의 AC 제약 위반·미수렴 0건, 양 장치 최종 SOC 50%. 비용·피크·저장 상태 및 최적성 근거를 독립적으로 대조했다.',
                  '', '[전체 수치 CSV](comparison_all.csv) · [독립 재검증](independent_recheck.json) · [32 MVA 보존 결과](../cooling_billing_peak_wear21_v1/results_ko.md)'])
    (out/'results_ko.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs'/HERE.name)
    report(parser.parse_args().out.resolve())
