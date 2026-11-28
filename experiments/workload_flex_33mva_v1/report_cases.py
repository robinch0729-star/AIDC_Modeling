"""Make Korean figures/tables from the new 33-MVA schedules and compare frozen 32-MVA results."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import fontManager
import numpy as np


ROOT=Path(__file__).resolve().parents[2]
NEW=ROOT/'outputs/workload_flex_33mva_v1'; OLD=ROOT/'outputs/workload_flex_114_v1/report'; OUT=NEW/'report'
CASES={'S0':'기준','S1':'요청량 감소','S2':'요청량 증가','S3':'오후 집중','S4':'오후 분산'}
HS=range(14,20); GOOD={'participation','nonparticipation'}


def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def records(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def export(p, rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader();w.writerows(rows)
def n(x): return None if x in (None,'') else float(x)
def disp(x,fmt=',.0f'): return '—' if x is None else format(x,fmt)
def diff(x,y): return None if x is None or y is None else x-y
def ck(x,y,lim=.01): assert abs(x-y)<=lim,(x,y)


def collect():
    oldb={r['case']:r for r in records(OLD/'baseline_comparison.csv')}
    olde={(r['case'],int(r['start_hour'])):r for r in records(OLD/'comparison.csv')}
    bs=[];es=[]
    for s,label in CASES.items():
        root=NEW/s; b=read(root/'baseline/summary.json'); phy=read(root/'physics/summary.json'); inp=read(root/'solver_inputs.json')
        assert b['head_mva']==phy['upstream_mva']==inp['head_mva']==33 and inp['reward_krw_per_kwh']==114
        assert inp['request_date_kst']=='2026-05-14' and inp['notice_timestamp_kst']=='2026-05-13T13:30:00+09:00'
        old=oldb[s]; stats=b.get('statistics') or {};total=stats.get('total_cost_krw_conditional');pk=stats.get('meter_peak_mw')
        obcost=n(old['baseline_total_cost_krw']); gridmax=None
        if b['status']=='optimal':
            assert b['all_passed'] and b['grid']['violation_intervals']==b['grid']['unresolved_intervals']==0
            base=records(root/'baseline/schedule_and_ac_5min.csv');assert len(base)==1438; gridmax=max(float(r['head_s_mva']) for r in base);assert gridmax<=33.000001
            if obcost is not None: assert total<=obcost+.02
        else: assert b['status']=='infeasible' and total is None
        bs.append(dict(case=s,label=label,baseline_32=old['baseline_status'],baseline_33=b['status'],cost_32_krw=obcost,cost_33_krw=total,
            cost_shift_33_minus_32_krw=diff(total,obcost),peak_32_mw=n(old['baseline_peak_mw']),peak_33_mw=pk,
            baseline_max_head_33_mva=gridmax,no_storage_33_ac_violation_bins=phy['no_storage_ac']['violating_bins'],
            baseline_never_below_cap_bins=phy['physically_unreachable_cap_intervals'],instantaneous_max_discharge_peak_mva=phy['instantaneous_full_discharge_ac']['max_head_mva']))
        for h in HS:
            r=read(root/f'h{h}/summary.json');e=r['comparison'];o=olde[s,h]; state=e['status'];q=n(e['accepted_mw']);profit=n(e['additional_net_profit_krw'])
            if state in GOOD:
                assert r['all_passed'] and b['status']=='optimal' and e['ac_violation_intervals']==e['ac_unresolved_intervals']==0
                assert -.000001<=q<=1.000001 and e['minimum_reduction_mw']>=q-1e-6 and profit>=-.02
                ck(q*114000,e['revenue_krw']);ck(profit,e['revenue_krw']-e['additional_total_krw']);ck(q*1000,e['credited_kwh'])
                ck(e['additional_total_krw'],sum(e[k] for k in ['additional_purchase_krw','additional_basic_krw','additional_wear_krw']))
                ck(e['actual_reduction_kwh'],e['ess_incremental_contribution_kwh']+e['tes_incremental_contribution_kwh_at_pcc'])
                ck(total+e['additional_total_krw'],r['statistics']['total_cost_krw_conditional'])
            else: assert state=='baseline_infeasible' and b['status']=='infeasible' and q is None and profit is None
            oq=n(o['accepted_mw']);op=n(o['additional_net_profit_krw']);
            rec=dict(case=s,label=label,start_hour=h,status_32=o['status'],status_33=state,accepted_32_mw=oq,accepted_33_mw=q,change_mw=diff(q,oq),
                     net_profit_32_krw=op,net_profit_33_krw=profit,change_net_profit_krw=diff(profit,op),baseline_33_krw=total,net_cost_33_after_reward_krw=diff(total,profit))
            rec.update({k:e.get(k) for k in ('credited_kwh','actual_reduction_kwh','revenue_krw','additional_total_krw','additional_purchase_krw','additional_basic_krw','additional_wear_krw',
                      'ess_incremental_contribution_kwh','tes_incremental_contribution_kwh_at_pcc','minimum_reduction_mw','optimistic_firm_output_ceiling_mw',
                      'baseline_ess_soc_start','baseline_tes_soc_start','selected_ess_soc_start','selected_tes_soc_start','ac_violation_intervals','ac_unresolved_intervals')});es.append(rec)
    assert len(es)==len(olde)==30
    return bs,es


def render(es):
    fonts={f.name for f in fontManager.ttflist};font=next((f for f in ['Malgun Gothic','Noto Sans CJK KR','NanumGothic'] if f in fonts),None)
    if not font: raise RuntimeError('Korean font required')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'svg.fonttype':'path'})
    fig,axs=plt.subplots(2,1,figsize=(11.5,7.2));fig.subplots_adjust(left=.16,right=.977,top=.817,bottom=.12,hspace=.46)
    ink='#193a49';fig.text(.045,.957,'33 MVA에서 부하 패턴별 자발적 감축',fontsize=22,color=ink,weight='bold',va='top')
    fig.text(.046,.886,'보상 114원/kWh  ·  5월 14일, 한 시간씩 독립 요청  ·  전날 13:30 통지 (모의 한국시간)',fontsize=11,color='#456070')
    for ax,key,title,palette,vmax,fmt in zip(axs,('accepted_33_mw','net_profit_33_krw'),('선택 감축량 (MW)','요청 한 건의 추가 순이익 (원)'),
            (['#f3f8fc','#bcd9e9','#4285ae','#174d77'],['#f0f8f4','#b5ddcb','#3a9879','#155e48']),(1.,114000),('.3f',',.0f')):
        cmap=LinearSegmentedColormap.from_list('response',palette);cmap.set_bad('#dce3e6');
        a=np.array([(r[key] if r[key] is not None else np.nan) for r in es]).reshape(5,6)
        ax.imshow(a,vmin=0,vmax=vmax,cmap=cmap,aspect='auto',interpolation='nearest');ax.set_title(title,fontsize=13,loc='left',weight='bold',color=ink,pad=6)
        for (i,j),v in np.ndenumerate(a):
            rendered='기준 불가' if np.isnan(v) else format(v,fmt) if abs(v)>1e-6 else '0'
            color='white' if np.isfinite(v) and np.dot(cmap(v/vmax)[:3],[.299,.587,.114])<.55 else ink
            ax.text(j,i,rendered,ha='center',va='center',weight='bold',fontsize=12.2,color=color)
        ax.set_xticks(range(6),[f'{h}–{h+1}시' for h in HS]);ax.set_yticks(range(5),[f'{k}  {v}' for k,v in CASES.items()]);
        ax.set_xticks(np.arange(.5,5.5),minor=True);ax.set_yticks(np.arange(.5,4.5),minor=True);ax.grid(which='minor',color='white',lw=2.3);ax.tick_params(which='both',length=0,pad=6,labelsize=10.5,colors=ink)
        for sp in ax.spines.values():sp.set_visible(False)
    fig.text(.046,.047,'0 = 무보상 기준운전은 가능하나 추가 감축 없음.  기준 불가 = 정산할 기준계획 없음.  각 열의 순이익은 합산하지 않습니다.',fontsize=9.4,color=ink)
    for ext in ('png','svg'):fig.savefig(OUT/f'workload_flex_33mva_heatmaps.{ext}',dpi=180,facecolor='white');
    plt.close(fig)


def report(bs,es):
    idx={(r['case'],r['start_hour']):r for r in es}; c=Counter(r['status_33'] for r in es); old=Counter(r['status_32'] for r in es);good=sum(r['baseline_33']=='optimal' for r in bs)
    text=['# 공급한도 33 MVA: 부하별 자발적 감축 결과','','공급한도만 32 MVA에서 33 MVA로 변경했다. IT 작업은 감축하지 않으며, 약정은 배터리와 냉열저장장치·냉동기의 운전을 조정해 같은 부하의 무보상 기준보다 계통에서 전기를 덜 받는 것이다.',
          '',f'5개 프로파일 중 32 MVA에서 3개, 33 MVA에서 **{good}개**의 무보상 기준계획이 성립했다. 30개 조합의 참여/미참여/기준 불가는 32 MVA에서 {old["participation"]}/{old["nonparticipation"]}/{old["baseline_infeasible"]}건, 33 MVA에서 **{c["participation"]}/{c["nonparticipation"]}/{c["baseline_infeasible"]}건**이다.',
          '', '![33 MVA 감축·순이익 히트맵](workload_flex_33mva_heatmaps.png)','', '## 계통 한도에 따른 무보상 기준운전', '',
          '| 부하 | 32 MVA 기준운전 | 33 MVA 기준운전 | 33 MVA의 기준운전 총비용 | 33 MVA의 15분 청구 피크 | 33 MVA의 무보상 운전 중 최대 상위계통 전력 |',
          '|---|---|---|---:|---:|---:|']
    status={'optimal':'가능','infeasible':'불가'}
    for b in bs:text.append(f"| {b['case']} {b['label']} | {status[b['baseline_32']]} | {status[b['baseline_33']]} | {disp(b['cost_33_krw'])} | {disp(b['peak_33_mw'],'.3f')} | {disp(b['baseline_max_head_33_mva'],'.3f')} |")
    text+=['','비용 단위는 원, 청구 피크는 MW, 상위계통 최대 전력은 MVA다. 기본요금은 외부 기간의 청구피크 하한을 0으로 둔 조건부 월액이다. 나머지는 약 5일(5분×1,438개)의 전력량요금 및 배터리 방전 열화비다. 표의 총비용은 실제 월 청구액이 아니다.']
    for b in bs:
        if b['baseline_33']=='infeasible':
            cert=read(NEW/b['case']/'baseline/summary.json')['certificate']; msg=f"- {b['case']}: 33 MVA에서 무보상 기준해가 없어 6개 유연성 조합의 순이익을 계산하지 않았다."
            if 'maximum_gap_mw' in cert:msg+=f" 두 장치를 최대 방전해도 모델의 PCC 허용상한이 {cert['violation_bins']}개 구간에서 부족하고, 최댓값은 {cert['maximum_gap_mw']:.4f} MW다."
            text+=['',msg+' 한 시점의 실제 P·Q가 33 MVA 이하라는 사실만으로 약 5일 전체의 기준계획이 가능하다고 단정할 수 없다.']
    text+=['','## 33 MVA 시간대별 결과','']
    for field,title,fmt in [('accepted_33_mw','약정 감축량 (MW)','.3f'),('net_profit_33_krw','추가 순이익 (원)',',.0f')]:
        text+=[title,'','| 부하 | '+' | '.join(f'{h}–{h+1}시' for h in HS)+' |','|---|'+'---:|'*6]
        for s,lab in CASES.items():text.append(f'| {s} {lab} | '+' | '.join(disp(idx[s,h][field],fmt) for h in HS)+' |')
        text+=['']
    text+=['## 32 MVA 대비 14–15시: 같은 요청을 했을 때','', '| 부하 | 32 MVA 약정 | 33 MVA 약정 | 32 MVA 추가 순이익 | 33 MVA 추가 순이익 | 33 MVA에서 요청 이행 추가비용 |','|---|---:|---:|---:|---:|---:|']
    for s,l in CASES.items():
        e=idx[s,14];text.append(f"| {s} {l} | {disp(e['accepted_32_mw'],'.3f')} | {disp(e['accepted_33_mw'],'.3f')} | {disp(e['net_profit_32_krw'])} | {disp(e['net_profit_33_krw'])} | {disp(e['additional_total_krw'])} |")
    text+=['','약정은 MW, 금액은 원이다. —는 무보상 기준계획이 없어 비교할 값이 없다는 뜻이며 0 MW와 구분한다.','',
           '## 실험과 해석','',
           '- 다섯 부하는 동일한 원본 약 5일의 변형이다. S1·S2는 요청량을 기준 대비 20% 줄이거나 늘렸고, S3·S4는 총요청 수를 유지하며 오후에 집중 또는 분산했다. 시나리오 발생확률이나 독립 표본으로 해석하지 않는다.',
           '- 같은 IT·냉각·기존 수용가 수요를 사용하되, 각 프로파일의 시간별 PCC 허용상한과 무보상 최적운전은 33 MVA에서 새로 산정했다. ESS 1 MW/4 MWh, TES 3 MWₜₕ/10 MWhₜₕ, ESS 방전 열화비 21원/kWh, 종료 SOC 50%를 유지했다.',
           '- 모의 한국시간 5월 13일 13:30 이전 운전과 통지 시점 저장량을 고정했다. 5월 14일 14–20시의 각 1시간 요청은 독립적으로 평가했다. 매 5분(총 12구간) 동일한 약정량을 보장하며 0–1 MW에서 자유롭게 선택한다.',
           '- 추가 순이익은 약정 보상(114원/kWh)에서 사전 준비·사후 회복까지 포함한 무보상 계획 대비 운전비 증가분을 차감한 금액이다. 각 열을 하루 수익으로 합산할 수 없다.',
           '- 한도를 1 MVA 높였다고 약정할 수 있는 전력이 일괄 1 MW 증가하는 것은 아니다. 상위계통 한도는 기존 수용가·손실·무효전력까지 포함한 피상전력이고, 약정량은 새 기준계획보다 요청 시간 내내 더 줄일 수 있는 AIDC 수전전력이다. 경제적으로 같은 기준운전 계획이 여럿이면 선택된 기준계획의 시각별 인출량에 따라서도 추가 약정량이 달라질 수 있다.',
           '', '## 파일', '', '- [30개 조합의 32·33 MVA 감축량·순이익과 33 MVA ESS/TES 분담](comparison.csv)', '- [5개 기준운전 비교](baseline_comparison.csv)', '- [벡터 히트맵](workload_flex_33mva_heatmaps.svg)']
    notes=[]
    p16=[idx[s,16] for s in CASES]; h19=[idx[s,19] for s in ('S0','S3')]
    if all(t['status_33'] in GOOD and t['accepted_33_mw']>=.99999 for t in p16):
        notes.append('- **16–17시는 다섯 부하 모두 1 MW를 제공했다.** 이때 각 요청 1건의 추가 순이익은 약 114,000원이며, 추가 운전비는 원 단위로 반올림하면 0원이다.')
    if all(t['status_33'] in GOOD for t in h19):
        a,b=h19;notes.append(f"- **총요청 수가 같아도 저녁 결과는 달랐다.** 19–20시 원래 패턴(S0)은 {a['accepted_33_mw']:.3f} MW·{a['net_profit_33_krw']:,.0f}원, 오후 집중(S3)은 {b['accepted_33_mw']:.3f} MW·{b['net_profit_33_krw']:,.0f}원이다. 같은 1시간 약정이 각자의 기준 계획에서 얼마나 더 줄일 수 있느냐를 측정한다.")
    equal_baselines=[b for b in bs if b['cost_shift_33_minus_32_krw'] is not None and abs(b['cost_shift_33_minus_32_krw'])<.02 and abs(idx[b['case'],14]['change_mw'] or 0)>.001]
    if equal_baselines:
        examples=', '.join(f"{b['case']} {idx[b['case'],14]['accepted_32_mw']:.3f}→{idx[b['case'],14]['accepted_33_mw']:.3f} MW" for b in equal_baselines)
        for b in equal_baselines:
            upper=np.array([float(r['pcc_upper_mw']) for r in records(NEW/b['case']/'physics/limits_5min.csv')]);
            for sub in ['baseline','h14']:
                r=records(OLD.parent/b['case']/sub/'schedule_and_ac_5min.csv');p=np.array([float(a['pcc_reconstructed_mw']) for a in r]);s_head=np.array([float(a['head_s_mva']) for a in r]);assert len(p)==len(upper)==1438 and (p-upper).max()<1e-6 and s_head.max()<33.000001
        notes.append(f'- **14–15시 약정 감소가 설비 성능 저하를 의미하지 않는다.** {examples}다. 이 부하들은 32·33 MVA의 무보상 최적비용이 수치 허용오차 안에서 같지만 선택된 시간별 운전계획이 다르다. 기존 32 MVA의 기준계획과 14–15시 이행계획 모두 새로운 33 MVA 수전상한도 준수하는 것을 확인했다. 비용이 같은 여러 계획 중 어느 것을 기준으로 고정하느냐에 따라 특정 시간의 *추가* 감축량이 달라진다.')
    where=text.index('## 파일');text[where:where]=['## 핵심 결과','',*notes,''];return '\n'.join(text)+'\n'


if __name__=='__main__':
    b,e=collect();OUT.mkdir(parents=True,exist_ok=True);export(OUT/'baseline_comparison.csv',b);export(OUT/'comparison.csv',e);render(e);(OUT/'report_ko.md').write_text(report(b,e),encoding='utf-8');print(OUT,Counter(r['status_33'] for r in e))
