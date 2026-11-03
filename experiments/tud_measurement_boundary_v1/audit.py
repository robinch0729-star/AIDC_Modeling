"""Step 1 only: reproducible TUD measurement-boundary audit; no model fitting.

Run with a Python environment providing numpy, pandas and openpyxl.
Inputs and current model files are read-only. Outputs are isolated from the
active facility/dispatch pipeline. No numerical integration or resampling is
performed because the workbook's sampling semantics are not fully established.
"""
from __future__ import annotations

import hashlib
import html
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WORKSPACE = PROJECT.parent
OUT = PROJECT / "outputs" / HERE.name


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def table(frame):
    return '<div class="table-wrap">' + frame.to_html(index=False, border=0, escape=True, na_rep="—", float_format=lambda v: f"{v:,.4f}") + '</div>'


def report(audit, groups, channels, cfg):
    evidence_links = [
        ("TUD 원본 Excel — Sheet1!A1:AN745", WORKSPACE / cfg["source_workbook"]),
        ("TUD 설비 도면 — 1쪽", WORKSPACE / cfg["source_diagram"]),
        ("채널 분류·단위·대응 규칙", HERE / "channel_map.json"),
        ("재현용 분석 코드", HERE / "audit.py"),
        ("전체 채널별 대응표 CSV", OUT / "channel_inventory.csv"),
        ("분리된 계측군 시계열 CSV", OUT / "boundary_groups_1h.csv"),
        ("검사결과 및 원본·모델 SHA256", OUT / "audit.json"),
    ]
    references = ''.join(f'<li><a href="{p.as_uri()}">{html.escape(label)}</a></li>' for label, p in evidence_links)
    group_view = groups[["group_ko", "channels", "mean", "unit", "current_component", "boundary_status_ko", "next_step_ko"]].rename(columns={
        "group_ko": "TUD 계측군", "channels": "채널 수", "mean": "표본 평균", "unit": "단위",
        "current_component": "현재 AIDC 대응", "boundary_status_ko": "대응 판정", "next_step_ko": "다음 단계 처리"})
    full_view = channels[["excel_column", "channel", "classification", "group_ko", "raw_unit", "normalized_unit", "description_ko", "negative_count", "zero_count"]].rename(columns={
        "excel_column": "열", "channel": "채널", "classification": "자료 구분", "group_ko": "계측군", "raw_unit": "원단위", "normalized_unit": "정규화 단위", "description_ko": "의미·주의점", "negative_count": "음수 건수", "zero_count": "0 건수"})
    cooling = audit["summary_means"]["selected_cooling_aux_kw"]
    hp = audit["summary_means"]["heat_pumps_kw"]
    reuse = audit["summary_means"]["reuse_heating_pumps_kw"]
    missing = ''.join(f'<li>{html.escape(s)}</li>' for s in cfg["missing_measurements"])
    checked = ''.join(f'<li>{html.escape(k)}: <strong>{html.escape(str(v))}</strong></li>' for k, v in audit["checks"].items())
    return f'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>TUD–AIDC 계측 경계 정리 — Step 1</title>
<style>
body{{font:16px/1.7 "Malgun Gothic",Arial,sans-serif;color:#20343f;background:#f5f7f8;margin:0}}
main{{max-width:1160px;margin:32px auto;padding:38px 46px;background:white}}
h1{{font-size:29px;margin:0 0 8px;color:#123f50}} h2{{font-size:22px;margin-top:42px;border-bottom:1px solid #c4d1d8;padding-bottom:8px}}
h3{{font-size:18px;margin-bottom:8px}} p{{margin:10px 0}} .muted{{color:#62727d}} .note{{border-left:4px solid #19778a;padding:12px 18px;background:#f0f7f8}}
.warning{{border-left:4px solid #d28332;padding:12px 18px;background:#fff8ef}}
.table-wrap{{overflow-x:auto;margin:16px 0}}table{{border-collapse:collapse;width:100%;font-size:13px;line-height:1.55}} th{{background:#eaf0f3;text-align:left}}th,td{{padding:9px 10px;border-bottom:1px solid #dbe2e6;vertical-align:top}}td{{min-width:72px}}code,pre{{font:14px/1.7 Consolas,monospace}}pre{{background:#f3f6f8;padding:16px;overflow:auto}}a{{color:#155e96}}img{{width:100%;height:auto}}.small{{font-size:13px}}@media print{{body{{background:white}}main{{margin:0;padding:12px}}.table-wrap{{overflow:visible}}table{{font-size:10px}}}}
</style></head><body><main>
<h1>TUD–AIDC 계측 경계 정리</h1>
<p class="muted">1단계 · TUD 제공 데이터와 현재 AIDC 모델 비교 · RWTH 제외 · 작성일 2026-11-03</p>
<div class="note"><strong>결론:</strong> TUD 자료는 냉각회로 펌프·열방출 부대전력의 관계를 검토하는 데 활용할 수 있다.
그러나 열회수·난방 전력을 분리해야 하며, 전체 냉각전력·냉동기 COP·TES·PCC를 검증하는 정답 데이터로 바로 사용할 수는 없다.</div>
<p>이번 작업은 계측 항목 분류, 단위 확인, 중복계산 방지, 현재 모델과의 대응 확인까지만 수행했다.
모델 적합, 냉각 파라미터 교체, ESS–TES 스케줄링 및 계통 재검증은 수행하지 않았다.</p>

<h2>1. 데이터 범위와 시간축</h2>
<p><code>zih-example-data.xlsx / Sheet1!A1:AN745</code>에는 2025-03-01 00:00부터 03-31 23:00까지
<strong>1시간 간격 744개 기록</strong>이 있다. 제공된 계측계열은 37개이며, 시간열 1개·빈 열 1개·수식 합계열 1개가 별도로 있다.</p>
<ul><li>전력: IT 4 + 펌프 관련 16 + 열방출설비 2 + 열회수 히트펌프 3 = 25채널.</li>
<li>열출력 6채널, 온도 6채널. 숫자 결측과 중복 시각은 확인되지 않았다.</li>
<li>펌프 16<strong>채널</strong>이지 반드시 독립 펌프 16대는 아니다. E72/E74는 여러 펌프의 공동 급전 계측이다.</li></ul>
<p class="warning">시간대, 각 시각의 값이 시간평균인지 순간 표본인지, 시각이 구간 시작/끝인지, 제공 전 정제 여부는 미확정이다.
이번 표의 평균은 744개 기록의 산술평균이다. 월간 에너지로 적분하거나 5분 실측값으로 변환하지 않았다.</p>

<h2>2. TUD와 현재 AIDC의 경계 차이</h2>
<img src="boundary_map.png" alt="TUD와 현재 AIDC의 기능별 측정 및 계산 경계 비교">
<p>TUD는 IT 냉각회로와 열방출설비 외에도 열회수·건물난방·지역난방망과 연결된다.
현재 AIDC는 NLR·Azure 기반 IT 입력, 공랭 서버실과 냉수식 냉동기, 냉수 TES, ESS 구조이며 열회수·지역난방을 포함하지 않는다.</p>
{table(group_view)}
<p class="small">온도는 서로 합산하지 않아 계측군 평균을 표시하지 않는다. 열사용처 5채널 합계는 관측된 종단 경로의 합계일 뿐, 서버 총발열이나 닫힌 열수지의 검증값이 아니다.</p>

<h2>3. 반드시 분리할 세 가지</h2>
<h3>① 냉각 부대전력과 열회수 전력</h3>
<p>제공된 냉각회로·열방출 부대설비의 선별 합계는 평균 <strong>{cooling:.2f} kW</strong>이다.
이는 IT 냉각회로 펌프, 공통 열방출계통 펌프, 제공된 열방출설비 2채널의 합이다.
열회수·난방 펌프 <strong>{reuse:.2f} kW</strong>와 열회수 히트펌프 <strong>{hp:.2f} kW</strong>는 별도다.</p>
<p><strong>{cooling:.2f} kW를 TUD 전체 냉각전력이라고 부르면 안 된다.</strong> 도면에 있지만 파일에 없는 설비와 별도 계측이 없는 팬 등이 있어 완전한 냉각 전력 경계가 아니다.
약 1.68 MW인 TUD의 계수나 비율을 약 20 MW급 합성 AIDC에 바로 확대하지 않는다.</p>
<h3>② IT 합계와 냉각 계측값</h3>
<pre>AN: Summe Kälte [kW] = (D + W + AC + AF) / 1000
                      = Alpha + Capella + Barnard + DLR의 IT 전력 합계</pre>
<p>744개 수식과 캐시값을 모두 검증했다. 제목과 달리 독립적인 냉각전력 측정값이 아니다.
IT와 이 열을 다시 합산하거나, IT로 이 열을 예측해 냉각모델 검증으로 제시해서는 안 된다.</p>
<h3>③ 내부 전달열, 최종 사용처 열, 전력</h3>
<p><code>LZR.H01.WUE00.B29.LN</code>은 IT 냉각측에서 열회수측으로 넘어가는 내부 열전달이다.
건물·지역난방으로 공급되는 5개 종단 채널과 한꺼번에 더하면 같은 열을 중복 계산할 수 있다.</p>
<pre>Q_HP,out ≈ Q_HP,in + P_HP  (이상화된 정상상태 열수지)
P_PCC ≠ P_electric − Q_reused</pre>
<p>히트펌프 출구열에는 압축기 투입전력도 기여한다. 열회수량은 서버 발열과 같지 않으며, 전력 수전량에서 직접 빼는 값도 아니다.
저장변화·누락경로·시간집계가 미확정이므로 열수지 차이를 곧바로 열손실로 해석하지 않는다.</p>

<h2>4. 실측·파생값·모델 출력 구분</h2>
<ul><li><strong>제공된 계측계열:</strong> B:AL의 37개 숫자 채널. 센서 교정·가공 이력까지 검증한 것은 아니다.</li>
<li><strong>Excel 파생값:</strong> AN IT 합계. 독립 계측 아님.</li>
<li><strong>이번 분석 파생값:</strong> 동종·같은 경계의 전력군 합계, 단위변환, 품질플래그.</li>
<li><strong>공개 코드의 PCC/PUE 대용값:</strong> IT와 제공 설비전력에 IT의 10.416%를 고정 가산한 추정값. 실제 PCC 계측이나 손실 검증값이 아님.</li>
<li><strong>공개 모델의 예측채널:</strong> 여러 펌프·열방출설비·히트펌프의 그룹 출력이 대표 채널 하나에 기록되고 나머지 예측채널이 0인 경우가 있다.
개별 원시채널과 직접 비교하지 말고 같은 그룹합 경계에서 비교해야 한다.</li></ul>
<p>원자료의 RKW 두 채널에는 작은 음수가 각각 {audit['negative_rejection_counts'][0]}, {audit['negative_rejection_counts'][1]}개 있다.
자동 0치환하지 않고 부호와 품질플래그를 보존했다. 외기 음수는 이와 달리 정상적으로 가능한 온도다.
DLR 열공급 채널은 744개 모두 0이지만, 이것만으로 센서 정상이나 실제 공급 부재를 확정하지 않는다.</p>

<h2>5. 현재 AIDC 모델은 무엇을 계산하는가</h2>
<p>계통 연계 운전 실험은 기존 no-TES 냉각 기준자료의 <code>it_mw, fan_mw, water_pump_mw, chiller_mw_th</code>를 5분 평균으로 받아
에너지형 TES·ESS 운전을 계산한다. 이전 완전혼합 탱크의 온도 동특성을 매번 다시 계산하는 구조는 아니다.</p>
<pre>P_cooling = P_fan + P_water-pump + P_TES-pump
            + Q_chiller / COP + P_condenser-pump + P_tower-fan
Q_chiller = Q_chiller,baseline + P_TES-pump + Q_TES,charge − Q_TES,discharge
P_facility = (P_IT / eta_UPS + P_auxiliary + P_cooling) / eta_transformer
P_PCC = P_facility + P_ESS,charge − P_ESS,discharge</pre>
<p>현재 COP=5, UPS 효율=0.97, 변압기 효율=0.99, 기타부하=0.1 MW 및 펌프·팬 가정은 그대로 유지했다.
TUD에는 이를 모두 개별 검증할 계측값이 없다. TES 10 MWhth/3 MWth, ESS 4 MWh/1 MW 및 기존 40·30·29.5 MVA 결과도 변경하지 않았다.</p>
<p class="warning">향후 TUD 기반 부대전력 항을 채택하더라도 기존 펌프·팬 항 <strong>위에 추가</strong>하지 않는다.
같은 기능·경계인 항목을 확인한 후 해당 항을 <strong>교체</strong>해야 한다. 열회수 히트펌프 전력을 냉동기 전력으로 바꾸거나 COP=5를 직접 보정하지 않는다.</p>

<h2>6. 제공 파일에서 빠진 계측과 확인사항</h2><ul>{missing}</ul>
<p>따라서 이번 파일만으로 냉동기 COP 맵, 전체 제거열, TES 충방전 효율·용량, 전체 PCC 또는 UPS·변압기 손실을 식별할 수 없다.
TUD의 약 35℃ 루프 온도를 우리 서버실 24℃나 냉수 TES 운전온도로 교체할 수도 없다.</p>

<h2>7. 다음 단계에 넘길 범위</h2>
<ol><li>우선 TUD 내부에서 KKR 펌프와 K02 펌프를 서로 구분해, 일정값 / IT 부하 기반 / IT·외기 기반 모델을 비교한다.</li>
<li>RKW는 누락된 3번째 설비와 음수값을 고려해 보조 분석으로 다룬다. 실제 운전 상태 계측은 없으므로 전력에서 추정한 상태는 별도 표시한다.</li>
<li>시간순으로 학습·검증일을 분리한다. 1시간 자료에서 얻은 관계를 5분 모델에 적용하는 것은 전이 가정이며 5분 실측 검증이 아니다.</li>
<li>유효한 관계가 확인돼도 적용 설비·스케일·전력 경계가 맞는지 판단한 후 새 AIDC 버전에 반영한다.</li></ol>
<p><strong>2단계 모델 적합 및 3·4단계 모델 변경·계통 재검증은 아직 수행하지 않았다.</strong></p>

<h2>8. 재현 및 검증</h2><ul>{checked}</ul>
<p>단위·분류는 제공 도면 1쪽 및 고정 커밋 <code>{cfg['repository_commit']}</code>의
<code>preprocessing_agent/config.json</code>, <code>infrastructure_agent/config.json</code>,
<code>infrastructure_agent.py</code>, <code>utils_zih.py</code>, <code>ZIHsim.jl</code> 로컬 사본을 근거로 했다.</p>
<ul>{references}</ul>
<h2>부록. 전체 채널 대응표</h2>{table(full_view)}
</main></body></html>'''


def main():
    cfg = read_json(HERE / "channel_map.json")
    definitions = [dict(zip(cfg["channel_fields"], row)) for row in cfg["channels"]]
    sources = [WORKSPACE / cfg[k] for k in ("source_workbook", "source_diagram")]
    dictionary = WORKSPACE / cfg["dictionary_folder"]
    source_code_names = [
        "agents_zih__preprocessing_agent__config.json", "agents_zih__infrastructure_agent__config.json",
        "agents_zih__infrastructure_agent__infrastructure_agent.py", "utils__utils_zih.py",
        "agents_zih__ZIHsim__src__ZIHsim.jl"]
    dictionaries = [dictionary / ("backend__src__it_zauber_digital_twin__" + name) for name in source_code_names]
    current = [PROJECT / p for p in (
        "configs/pcc_cooling_tes_candidate_v1.json", "configs/pcc_tes_operating_candidate_v1.json",
        "configs/ess_tes_pcc_scheduling_v3_eta90.json", "configs/ieee33_storage_coordination_v1.json",
        "src/aidc/facility/pcc_cooling_tes.py", "src/aidc/facility/tes_flexibility.py",
        "src/aidc/facility/tes_operating.py", "src/aidc/coordination/aidc/ess_tes_scheduler.py",
        "src/aidc/coordination/interface/storage_pq.py", "experiments/ieee33_storage_coordination_v1/run.py",
        "outputs/pcc_cooling_tes_candidate_v1/internal_profiles.npz")]
    protected = sources + dictionaries + current
    before = {str(p): sha(p) for p in protected}
    for name, digest in cfg["expected_sha256"].items():
        require(sha(WORKSPACE / name) == digest, f"Unexpected input version: {name}")
    units = {}
    for p in dictionaries[:2]:
        for name, unit in read_json(p)["get_from_fiware"]:
            key = name.split("//")[0]
            require(key not in units or units[key] == unit, "Conflicting dictionary unit")
            units[key] = unit

    raw = pd.read_excel(sources[0], sheet_name="Sheet1")
    raw["time"] = pd.to_datetime(raw["time"])
    wb = load_workbook(sources[0], read_only=False, data_only=False)
    ws = wb["Sheet1"]
    require(raw.shape == (744, 40), "Unexpected workbook dimensions")
    require(len(definitions) == 37 and len({d['channel'] for d in definitions}) == 37, "Mapping is not one-to-one")
    require(set(units) == {d["channel"] for d in definitions}, "Incomplete or extra mapped channel")
    require(list(raw.columns[1:38]) == [d["channel"] for d in definitions], "Unmapped or reordered workbook column")
    require(raw.iloc[:, 38].isna().all() and ws["AM1"].value is None, "Expected blank AM column")
    require(not raw["time"].duplicated().any(), "Duplicate timestamp")
    require((raw["time"].diff().dropna().dt.total_seconds() == 3600).all(), "Irregular timestamp spacing")
    require(raw["time"].iloc[0] == pd.Timestamp("2025-03-01 00:00") and raw["time"].iloc[-1] == pd.Timestamp("2025-03-31 23:00"), "Unexpected observation period")
    require(all(ws[f"AN{r}"].value == f"=(D{r}+W{r}+AC{r}+AF{r})/1000" for r in range(2, 746)), "Unexpected AN formula")
    counts = Counter(d["group"] for d in definitions)
    require(counts == Counter({"it_kw":4,"rack_loop_pumps_kw":8,"rejection_loop_pumps_kw":6,
        "reuse_heating_pumps_kw":2,"rejection_equipment_kw":2,"heat_pumps_kw":3,
        "internal_heat_kw_th":1,"endpoint_heat_kw_th":5,"cooling_loop_temperature_c":4,
        "ambient_temperature_c":1,"district_temperature_c":1}), "Unexpected group counts")

    inventory, norm = [], {}
    for d in definitions:
        name = d["channel"]
        group = cfg["groups"][d["group"]]
        require(ws[d["excel_column"] + "1"].value == name, "Excel coordinate mismatch")
        require(d["raw_unit"] == units[name], f"Unit mismatch: {name}")
        require(all(ws[f"{d['excel_column']}{r}"].data_type != 'f' for r in range(2, 746)), f"Unexpected formula in supplied series: {name}")
        series = pd.to_numeric(raw[name], errors="raise")
        require(np.isfinite(series.to_numpy()).all(), f"Missing/nonfinite data: {name}")
        scale = .001 if units[name] == "watt" else 1.
        norm[name] = series * scale
        inventory.append({**d, "classification":"provided_measurement_series", "group_ko":group["label_ko"],
            "quantity":group["quantity"], "normalized_unit":group["unit"], "scale_to_normalized":scale,
            "current_component":group["current_component"], "boundary_status_ko":group["status_ko"],
            "replace_current_component":False, "n":len(series), "negative_count":int((series<0).sum()),
            "zero_count":int((series==0).sum()), "raw_min":float(series.min()), "raw_max":float(series.max()),
            "normalized_mean":float(norm[name].mean()), "description_ko":d["description_ko"]})

    normalized = pd.DataFrame(norm)
    derived = pd.DataFrame({"time_as_in_excel":raw["time"]})
    groups = []
    for key, g in cfg["groups"].items():
        cols = [d["channel"] for d in definitions if d["group"] == key]
        if g["quantity"] == "temperature":
            # Different physical temperatures are not additively aggregated.
            for d in definitions:
                if d["group"] == key:
                    derived[d["channel"] + "__degC"] = normalized[d["channel"]]
            mean = None
        else:
            derived[key] = normalized[cols].sum(axis=1, min_count=len(cols))
            mean = float(derived[key].mean())
        groups.append({"group":key, "group_ko":g["label_ko"], "channels":len(cols), "mean":mean,
            "unit":g["unit"], "current_component":g["current_component"], "boundary_status_ko":g["status_ko"],
            "next_step_ko":g["use_next_step"], "replace_current_component":False})
    derived["selected_cooling_aux_kw"] = derived["rack_loop_pumps_kw"] + derived["rejection_loop_pumps_kw"] + derived["rejection_equipment_kw"]
    derived["provided_infrastructure_power_kw"] = derived["selected_cooling_aux_kw"] + derived["reuse_heating_pumps_kw"] + derived["heat_pumps_kw"]
    infrastructure_cols = [d["channel"] for d in definitions if cfg["groups"][d["group"]]["quantity"] == "electric_power" and d["group"] != "it_kw"]
    require(len(infrastructure_cols) == len(set(infrastructure_cols)) == 21, "Duplicate electrical aggregation")
    np.testing.assert_allclose(derived["provided_infrastructure_power_kw"], normalized[infrastructure_cols].sum(axis=1), atol=1e-10, rtol=0)
    np.testing.assert_allclose(derived["it_kw"], raw["Summe Kälte [kW]"], atol=1e-9, rtol=0)
    rkw_cols = [d["channel"] for d in definitions if d["group"] == "rejection_equipment_kw"]
    derived["flag_any_rejection_channel_negative"] = (raw[rkw_cols]<0).any(axis=1)
    for col in rkw_cols:
        derived[col + "__signed_kW"] = normalized[col]
    for d in definitions:
        if cfg["groups"][d["group"]]["quantity"] == "thermal_power":
            derived[d["channel"] + "__kW_th"] = normalized[d["channel"]]
    require((raw["DLR.H01.WUE01.B29.MB"] == 0).all(), "DLR zero-channel assumption changed")

    inventory += [
        {"excel_column":"A","channel":"time","classification":"timestamp","group_ko":"시간축", "raw_unit":"naive datetime", "normalized_unit":"unchanged", "description_ko":"시간대·평균/순간값·시작/끝 기준 미확정", "replace_current_component":False},
        {"excel_column":"AM","channel":"(blank)","classification":"blank","group_ko":"공백", "raw_unit":"none", "normalized_unit":"none", "description_ko":"계측 채널 아님", "replace_current_component":False},
        {"excel_column":"AN","channel":"Summe Kälte [kW]","classification":"derived_it_sum","group_ko":"IT 파생합계", "raw_unit":"kW", "normalized_unit":"kW", "description_ko":"=(D+W+AC+AF)/1000; 독립 냉각 계측 아님", "replace_current_component":False}]
    after = {str(p): sha(p) for p in protected}
    require(before == after, "A protected source/model changed during audit")
    summary_columns = ["it_kw","rack_loop_pumps_kw","rejection_loop_pumps_kw","reuse_heating_pumps_kw", "rejection_equipment_kw","heat_pumps_kw","selected_cooling_aux_kw","provided_infrastructure_power_kw"]
    audit = {
        "scope":cfg["scope"], "timestamp_semantics":cfg["time_semantics"], "rows":len(raw),
        "start":str(raw["time"].iloc[0]), "end":str(raw["time"].iloc[-1]), "group_counts":dict(counts),
        "summary_means":{c:float(derived[c].mean()) for c in summary_columns},
        "negative_rejection_counts":[int((raw[c]<0).sum()) for c in rkw_cols],
        "summe_vs_it_max_abs_kw":float(np.max(np.abs(raw["Summe Kälte [kW]"]-derived["it_kw"]))),
        "checks":{"원본 37채널 단위·열 위치 일치":True,"744개 AN 수식과 IT 합계 일치":True,
            "25개 전력채널의 기본분류 중복 없음":True,"계측·계산·모델 출력 구분":True,
            "음수 원부호 보존":True,"1시간 원 시간축 유지":True,"원본·기존 모델 SHA256 유지":True,
            "모델 적합 수행":False,"현재 파라미터 교체":False,"운전·계통 재계산":False},
        "protected_files_sha256_before":before,"protected_files_sha256_after":after,
        "repository_commit":cfg["repository_commit"], "mapping_sha256":sha(HERE/"channel_map.json"),
        "code_sha256":sha(Path(__file__)), "output_semantics":{
            "inventory":"37 supplied series + time + blank + derived IT sum; units from pinned dictionary",
            "hourly_groups":"Original timestamps; signed electrical aggregates; no interpolation or energy integration",
            "thermal_columns":"Internal transfer separate from terminal channels; endpoint sum is not closed energy balance",
            "selected_cooling_aux_kw":"KKR8 + K02six + RKWtwo; incomplete cooling boundary, not total cooling",
            "provided_infrastructure_power_kw":"21 supplied auxiliary electrical channels; not total site electricity or PCC",
            "normalization":"W->kW only; electrical kW and thermal kW_th never combined"}}
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(inventory)
    group_frame = pd.DataFrame(groups)
    frame.to_csv(OUT/"channel_inventory.csv", index=False, encoding="utf-8-sig")
    derived.to_csv(OUT/"boundary_groups_1h.csv", index=False, encoding="utf-8-sig")
    group_frame.to_csv(OUT/"crosswalk.csv", index=False, encoding="utf-8-sig")
    dump(OUT/"audit.json",audit)
    (OUT/"report_ko.html").write_text(report(audit, group_frame, frame, cfg), encoding="utf-8")
    wb.close()
    print(json.dumps({"outputs":str(OUT),"rows":len(raw),"source_and_model_unchanged":True,"means":audit["summary_means"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
