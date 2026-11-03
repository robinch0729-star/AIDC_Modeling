"""Build a source-provenance audit. No models/configurations are changed."""
from __future__ import annotations
import hashlib
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'outputs' / HERE.name

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def esc(value):
    return html.escape(str(value))

def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def source_link(ref):
    target = ref.get('url') or 'file:///' + ref['path'].replace('\\','/')
    return '<a href="'+html.escape(target, quote=True)+'">'+esc(ref['id']+' · '+ref['title'])+'</a>'

def main():
    audit = read(HERE/'audit_content.json')
    base = read(ROOT/'configs/pcc_cooling_tes_candidate_v1.json')
    operating = read(ROOT/'configs/pcc_tes_operating_candidate_v1.json')
    runtime = read(ROOT/'configs/ess_tes_pcc_scheduling_v3_eta90.json')
    protected = [ROOT/p for p in audit['protected_files']]
    before = {str(p): digest(p) for p in protected}
    parameter_rows = []
    for group in ('electrical','room','plant','tes','dispatch'):
        for key,value in base[group].items():
            name = group+'.'+key
            info = audit['legacy_parameter_overrides'].get(name, {})
            status = info.get('classification', '가정')
            basis = info.get('basis', '기존 파라미터 등록부: 연구용 가정, 실측/제조사 검증 전. 특정 문헌 수치 직접 차용 근거 없음.')
            role = ('초기 온도형 TES 후보에만 해당; 현재 에너지형 TES 운전 제약 아님' if group=='tes' else
                    '초기 시간표 운전 후보; 현재 최적 스케줄러의 지령 아님' if group=='dispatch' else
                    '10초 무저장 기준부하 생성에 사용; 현재 스케줄러에서 실내 열상태 재계산 안 함' if group=='room' else
                    '기준부하 또는 현재 시설 전력 계산에 사용; 실행 경로 표 참조')
            parameter_rows.append(dict(model='기존 기준부하/온도형 후보', key=name, value=value, classification=status, basis=basis, role=role))
    for key,value in operating['tes'].items():
        info=audit['operating_parameter_provenance'][key]
        parameter_rows.append(dict(model='현재 에너지형 TES',key='tes.'+key,value=value,classification=info['classification'],basis=info['basis'],role=info.get('role','현재 ESS–TES 스케줄러에 상속됨')))
    for key in ('step_s','initial_soc','terminal_soc','cop'):
        info=audit['runtime_parameter_provenance'][key]
        parameter_rows.append(dict(model='현재 스케줄러',key=key,value=runtime[key],classification=info['classification'],basis=info['basis'],role='현재 운전 실험의 실제 입력'))
    audit['complete_parameter_inventory']=parameter_rows
    OUT.mkdir(parents=True, exist_ok=True)
    css='''body{margin:0;background:#eff3f5;color:#1c3744;font:16px/1.75 "Malgun Gothic",Arial,sans-serif}main{max-width:1200px;margin:28px auto;background:white;padding:36px 44px}h1{font-size:30px;line-height:1.4;margin:8px 0}h2{font-size:23px;margin-top:40px;padding-bottom:8px;border-bottom:2px solid #173f50}h3{font-size:18px;margin-top:26px}p{margin:12px 0}.lead{font-size:18px}.muted{color:#627783;font-size:14px}.box{padding:16px 20px;border-left:4px solid #2368a6;background:#eff6fb;margin:22px 0}.warn{border-left-color:#bd7b32;background:#fff7eb}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin:14px 0}th{background:#254d5e;color:white;text-align:left}th,td{padding:10px 12px;border-bottom:1px solid #dce5e9;vertical-align:top}tbody tr:nth-child(even){background:#f7f9fa}td{min-width:90px}a{color:#1467a8}code,pre{font-family:Consolas,monospace}pre{background:#f2f6f8;padding:16px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.7;font-size:14px}li{margin:7px 0}details{margin:20px 0}summary{cursor:pointer;font-weight:bold}.foot{border-top:1px solid #cdd9df;padding-top:16px;font-size:13px;margin-top:30px}@media(max-width:800px){main{padding:22px 16px;margin:0}h1{font-size:25px}}@media print{body{background:white}main{margin:0;padding:0}.scroll{overflow:visible}h2{break-after:avoid}table{font-size:10px}}'''
    parts=['<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>냉각계통 구성·수식·파라미터 출처 감사</title><style>'+css+'</style></head><body><main>',
           '<p class="muted">2026-11-04 · 원문 및 실제 코드 대조 · 기존 모델/설정/결과 변경 없음</p><h1>현재 AIDC 냉각계통의 출처를 다시 확인한 결과</h1>',
           '<p class="lead">'+esc(audit['summary'])+'</p>',
           '<div class="box warn"><b>감사의 범위</b><br>'+esc(audit['scope'])+'</div>',
           '<h2>1. 판정 기준</h2>',table(['분류','의미'],audit['legend']),
           '<h2>2. 현재 실행 경로와 냉각계통 구성</h2><pre>'+esc(audit['execution_flow'])+'</pre>',
           table(['항목','현재 구현','출처/판정','범위와 한계'],audit['topology']),
           '<h2>3. 실제 구현 수식별 출처</h2><p class="muted">별도 표기가 없으면 코드의 전력은 MW, 열출력은 MWth, 에너지는 MWhth, 시간은 h이다. 전기와 열은 물리량을 구분하되 전력→발열은 명시한 경계에서만 연결한다.</p>',
           table(['구성 요소','현재 수식','판정 및 원문 위치','변경·가정·주의'],audit['equations']),
           '<h2>4. 현재 사용 중인 주요 계수·파라미터</h2>',
           table(['항목','현재 값','판정','근거와 의미'],audit['key_parameters']),
           '<h2>5. 과거 온도형 TES와 현재 운전형 TES는 다르다</h2>',
           table(['항목','과거 온도형 후보','현재 에너지형 운전모델'],audit['tes_comparison']),
           '<h2>6. 이번 대조에서 확인한 주의사항</h2><ol>'+''.join('<li><b>'+esc(x['title'])+'</b><br>'+esc(x['body'])+'</li>' for x in audit['findings'])+'</ol>',
           '<h2>7. 다음 보완의 우선순위 — 이번에는 변경하지 않음</h2><ol>'+''.join('<li>'+esc(x)+'</li>' for x in audit['priorities'])+'</ol>',
           '<h2>8. 모든 설정값의 출처 목록</h2><p>원래 구성 파일의 값을 자동으로 읽어 생성했다. 레거시 탱크 숫자를 현재 TES의 하드웨어 사양으로 해석하지 않는다. 아래에는 과거 시간표의 비활성 설정도 재현성을 위해 남긴다.</p>']
    for group in ('기존 기준부하/온도형 후보','현재 에너지형 TES','현재 스케줄러'):
        rows=[r for r in parameter_rows if r['model']==group]
        parts += ['<h3>'+esc(group)+'</h3>',table(['키','값','판정','근거','현재 역할'],[[r['key'],r['value'],r['classification'],r['basis'],r['role']] for r in rows])]
    parts += ['<h2>9. 원문과 확인 위치</h2><ol>'+''.join('<li>'+source_link(r)+'<br><span class="muted">'+esc(r['checked'])+'</span><br>'+esc(r['supports'])+'</li>' for r in audit['references'])+'</ol>',
              '<h2>10. 코드와 출처 기록</h2>'+table(['파일','역할'],[[p,role] for p,role in audit['code_inventory']]),
              '<p><a href="audit.json">전체 감사 기록 JSON</a> · <a href="verification.json">원본 파일 무변경 검증</a></p>',
              '<p class="foot">이 결과는 문헌·구현 출처 감사다. 특정 가상 시설의 실물 타당성, 파라미터 식별, 냉수 온도·유량 설계 적합성 또는 동적 냉각 성능의 검증 완료를 의미하지 않는다.</p></main></body></html>']
    (OUT/'report_ko.html').write_text(''.join(parts),encoding='utf-8')
    after={str(p):digest(p) for p in protected}
    assert before==after, 'Protected model/source file changed'
    verification=dict(protected_files_sha256_before=before,protected_files_sha256_after=after,unchanged=True,parameter_count=len(parameter_rows),source_count=len(audit['references']),model_recalculation=False,simulation_or_optimization_rerun=False)
    (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(report=str(OUT/'report_ko.html'),parameters=len(parameter_rows),protected_files=len(protected),unchanged=True),ensure_ascii=False))

if __name__=='__main__':
    main()
