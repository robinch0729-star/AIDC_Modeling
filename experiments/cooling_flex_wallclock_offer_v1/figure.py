"""Draw a slide-ready Korean figure from the frozen 32 MVA source and audited volume screen."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import StrMethodFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs'
ECON = BASE / 'cooling_economic_dispatch_wallclock_v1/head_32/nominal'
SERVICE = BASE / 'cooling_flex_wallclock_v1'
VOL = BASE / 'cooling_flex_wallclock_volume_v1'
DEST = BASE / 'cooling_flex_wallclock_offer_v1'


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sheet(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def build():
    # Distinguish a necessary instantaneous bound from feasibility over a chronological schedule.
    window = read(SERVICE / 'event.json')['event']
    start, end = window['start_index'], window['end_index_exclusive']
    ref = sheet(ECON/'schedule_and_ac_5min.csv')[start:end]
    cap = sheet(BASE/'cooling_storage_boundary_v1/caps/head_32/joint_upper_q/limits_5min.csv')[start:end]
    rating = read(BASE/'cooling_operating_sensitivity_v1/baseline/storage_config_snapshot.json')['ess']['discharge_limit_mw']
    coeff = read(ECON/'solver_result.json')['contract']['pcc_reduction_mwe_per_mwth']
    assert len(ref)==len(cap)==12 and all(a['timestamp_utc']==b['timestamp_utc'] for a,b in zip(ref,cap))
    get = lambda r,k: np.array([float(v[k]) for v in r])
    ub = get(ref,'pcc_reconstructed_mw') - np.maximum(0, get(cap,'no_storage_pcc_mw')-rating-coeff*get(cap,'tes_max_discharge_mw_th'))
    upper = float(ub.min()); j = int(ub.argmin())
    cases = {}
    for base in (SERVICE,VOL):
        for p in (base/'cases').glob('head_32_req_*/summary.json'):
            r = read(p)
            if r['supply_mva'] != 32 or (r['event_start_index'],r['event_end_index_exclusive']) != (start,end):
                raise ValueError(f'Unexpected operating case: {p}')
            if r['feasible'] and not(r['ac_pass'] and r['terminal_pass'] and r['passed_bins']==12):
                raise ValueError(f'Unverified case: {p}')
            cases[r['request_mw']] = r
    if not all(d in cases for d in (.25,.5,.75,1.,1.06,1.07,1.25)):
        raise ValueError('Complete the quarter-MW sweep and the two decimal boundary cases first')
    points = sorted((q,r['additional_cost_krw']) for q,r in cases.items() if r['feasible'])
    assert points[-1][0] <= upper + 1e-7 and not cases[1.07]['feasible'] and not cases[1.25]['feasible']
    cert=read(BASE/'cooling_flex_wallclock_capacity_v1/certificate.json')
    assert cert['physical_witness_passed'] and cert['solver']['status_code']==0 and cert['grid']['violation_intervals']==0
    assert abs(cert['feasible_lower_mw']-upper)<1e-7 and abs(cert['upper_mw']-upper)<1e-7
    points.append((cert['feasible_lower_mw'],cert['added_cost_krw']))
    if not any(f.name=='Malgun Gothic' for f in font_manager.fontManager.ttflist):
        raise RuntimeError('Korean figure requires Malgun Gothic')
    DEST.mkdir(exist_ok=True,parents=True)
    cases[cert['upper_mw']]=dict(feasible=True,credited_kwh=cert['credited_kwh'],additional_cost_krw=cert['added_cost_krw'],
        break_even_krw_per_kwh=cert['break_even_krw_per_kwh'],event_ess_delta_kwh=cert['event_ess_delta_kwh'],
        event_tes_delta_kwh=cert['event_tes_delta_kwh'],ac_pass=True,terminal_pass=True)
    with (DEST/'volume_cost_and_boundary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['requested_mw','feasible','credited_kwh','additional_cost_krw','break_even_krw_per_kwh','incremental_krw_per_kwh','event_ess_delta_kwh','event_tes_delta_kwh','ac_pass','terminal_pass']
        out=csv.DictWriter(f,fieldnames=fields);out.writeheader(); last_cost=last_energy=0.
        for size,item in sorted(cases.items()):
            row={k:item.get(k) for k in fields};row['requested_mw']=size
            if item['feasible']:
                energy,cost=item['credited_kwh'],item['additional_cost_krw'];row['incremental_krw_per_kwh']=(cost-last_cost)/(energy-last_energy)
                last_cost,last_energy=cost,energy
            out.writerow(row)
    plt.rcParams.update({'font.family':'Malgun Gothic','font.size':10,'axes.unicode_minus':False,'svg.fonttype':'path'})
    navy, blue, green, red, gray = '#173749', '#3179ab', '#007e75', '#a54937', '#55646d'
    fig,(a,b) = plt.subplots(1,2,figsize=(12,4.85),gridspec_kw={'width_ratios':[1.13,1]})
    fig.subplots_adjust(left=.078,right=.973,top=.73,bottom=.24,wspace=.24)
    fig.text(.061,.927,'한 시간 내내 추가로 줄일 수 있는 수전전력은?',fontsize=18,weight='bold',color=navy)
    fig.text(.061,.855,'상위 공급한도 32 MVA  ·  2026년 5월 12일 14:05–15:05  ·  무보상 경제운전 대비 추가 감축',color=gray)
    for ax in (a,b):
        ax.spines[['right','top']].set_visible(False); ax.spines[['left','bottom']].set_color('#a7b4bd')
        ax.tick_params(axis='both',labelcolor=gray,color='#a7b4bd'); ax.set_axisbelow(True); ax.grid(axis='y',alpha=.22)
    a.set_title('(a)  각 5분 구간의 추가 감축 상한',loc='left',color=navy,fontweight='bold',fontsize=12,pad=12)
    a.stairs(ub,np.arange(13),color=blue,linewidth=2.5,baseline=None)
    a.axhline(upper,color=red,ls='--',lw=1.3); a.plot(j+.5,upper,'o',color=red)
    a.annotate(f'가장 작은 상한: {upper:.4f} MW',xy=(j+.5,upper),xytext=(5.55,1.19),color=red,fontsize=9,
               arrowprops={'arrowstyle':'->','color':red,'lw':.8},bbox={'fc':'white','ec':'none','pad':1})
    a.set(xlim=(-.12,12.08),ylim=(.97,1.82),ylabel='추가 감축 가능 전력 (MW)',xlabel='요청 구간 (한국 시나리오 시각)')
    a.set_xticks([0,3,6,9,12],['14:05','14:20','14:35','14:50','15:05']); a.set_yticks([1,1.2,1.4,1.6,1.8])
    b.set_title('(b)  요청 이행에 따른 약 5일간 추가비용',loc='left',color=navy,fontweight='bold',fontsize=12,pad=12)
    xp,yp=zip(*([(0.,0.)]+points)); b.plot(xp,yp,color=green,lw=1.6,marker='o',ms=5)
    b.axvspan(upper,1.28,color='#f3e8e4',zorder=0); b.axvline(upper,color=red,ls='--',lw=1.1)
    b.text((upper+1.28)/2,.54,'이행\n불가',transform=b.get_xaxis_transform(),ha='center',va='center',color=red,fontsize=10)
    for x,y in points:
        if x in (.25,.5,.75,1): b.annotate(f'{y:,.0f}',(x,y),xytext=(-6,6),ha='right',textcoords='offset points',fontsize=9,color=green)
    b.annotate(f"{cert['added_cost_krw']:,.0f}원",(upper,cert['added_cost_krw']),xytext=(-5,11),ha='right',textcoords='offset points',fontsize=9,color=green)
    b.set(xlim=(-.03,1.28),ylim=(-45,max(yp)*1.17),ylabel='추가 운전비 (원)',xlabel='1시간 동안 유지할 추가 감축 요청 (MW)')
    b.set_xticks([0,.25,.5,.75,1,1.25],['0','0.25','0.50','0.75','1.00','1.25']); b.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    fig.text(.061,.062,'왼쪽: 저장장치 출력을 기준으로 한 구간별 상한.   오른쪽: 점은 최적화·계통 검증을 통과한 시험값이며 연결선은 읽기 보조용.',fontsize=9,color=gray)
    DEST.mkdir(exist_ok=True,parents=True)
    for ext in ('png','svg'): fig.savefig(DEST/f'firm_volume_and_cost_ko.{ext}',dpi=185,facecolor='white')
    plt.close(fig)
    print('Instantaneous upper',upper,'at',ref[j]['tariff_timestamp_kst'],'; cost points',points)


if __name__=='__main__':
    build()
