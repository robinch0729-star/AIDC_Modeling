"""Fixed-deployment temporal scenarios with exact service-total conservation.

This experiment changes only exogenous requests. It does not run storage,
facility, grid, forecasting or scheduling models. Existing artifacts are read-only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import importlib.metadata
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

from aidc.common.io import dump, read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.workload.fixed_deployment import load_fixed_deployment
from aidc.workload.it_operating_baseline import DATASETS
from aidc.workload.profile_checks import compare_arrays, compare_profile_shape, rate_diagnostics
from aidc.workload.profile_generator import generate_it_profile
from aidc.workload.request_scenarios import make_time_weighted_scenario
from aidc.workload.time_weighting import build_time_weights


def validate_scenarios(scenarios):
    names = [s["name"] for s in scenarios]
    if not names or len(names) != len(set(names)):
        raise ValueError("Unique scenario names required")
    if any(not isinstance(n, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", n) for n in names):
        raise ValueError("Safe lowercase scenario identifiers required")
    references = [s for s in scenarios if s.get("is_reference") is True]
    if len(references) != 1 or references[0]["weights"] != {"kind": "constant", "value": 1.0}:
        raise ValueError("Exactly one constant unit-weight reference is required")


def compare_reference(frame, native, settings, cfg):
    directory = ROOT / settings["reference_output_directory"]
    old = pd.read_csv(directory / "profiles_5min.csv")
    old = old[old.scenario == "baseline"]
    checks = {}
    with np.load(directory / "baseline_1s.npz", allow_pickle=False) as z:
        for key, values in native.items():
            checks[key] = compare_arrays(values, z[key], atol=0)
    checks["five_minute_power"] = compare_arrays(frame.it_power_mw, old.it_power_mw,
                                                  atol=cfg["baseline_power_tolerance_mw"])
    checks["timestamps"] = {"passed": bool(np.array_equal(
        pd.to_datetime(frame.interval_start_utc, utc=True),
        pd.to_datetime(old.interval_start_utc, utc=True)))}
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


def make_figures(out, frames, minute_frames, summary, settings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False})
    reference = summary["reference_scenario"]
    alternatives = [s for s in settings["scenarios"] if s["name"] != reference]
    colors = ["#007a91", "#b6670d", "#8c4da5", "#427235"]
    base = frames[reference]
    x = np.arange(len(base)) / 12
    base_requests = (base.code_offered_requests + base.conversation_offered_requests) / 300000
    fig, axes = plt.subplots(len(alternatives), 2, figsize=(14, 3 * len(alternatives) + 1.1),
                             sharex=True, squeeze=False)
    for i, scenario in enumerate(alternatives):
        name, color = scenario["name"], colors[i % len(colors)]
        f = frames[name]
        r = (f.code_offered_requests + f.conversation_offered_requests) / 300000
        for ax, original, modified in ((axes[i, 0], base_requests, r),
                                      (axes[i, 1], base.it_power_mw, f.it_power_mw)):
            ax.plot(x, original, color="#afb8c0", lw=1.35, label="Original replay", zorder=1)
            ax.plot(x, modified, color=color, lw=1.05, label=scenario["label"], zorder=2)
            ax.grid(alpha=.17)
            ax.set_xlim(0, len(base) / 12)
            ax.set_xticks(np.arange(0, 121, 24))
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        axes[i, 0].set_title(f"{scenario['label']} — requests", loc="left", fontsize=11, weight="bold")
        axes[i, 1].set_title(f"{scenario['label']} — IT power", loc="left", fontsize=11, weight="bold")
        axes[i, 0].set_ylabel("Requests (thousand/s)")
        axes[i, 0].set_ylim(bottom=0)
        axes[i, 1].set_ylabel("IT power (MW)")
        axes[i, 1].set_ylim(15.5, max(v.it_power_mw.max() for v in frames.values()) + .8)
    for ax in axes[-1]:
        ax.set_xlabel("Elapsed time (h)")
    fig.suptitle("Different demand shapes, identical service request totals", x=.07, ha="left", fontsize=17, weight="bold")
    fig.text(.07, .938, "Fixed deployment: Code 4,028 / Conversation 3,499  |  Frozen M3 + R3  |  5-minute averages", color="#445864")
    fig.text(.07, .023, "Offline synthetic scenarios, not measured new days or controlled task shifting. Same request count does not imply equal electrical energy.", fontsize=9, color="#445864")
    fig.subplots_adjust(left=.07, right=.98, top=.89, bottom=.08, hspace=.38, wspace=.17)
    for ext in ("png", "svg"):
        fig.savefig(out / f"request_and_it_shapes.{ext}", dpi=180, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(len(alternatives), 1, figsize=(12.5, 2.3 * len(alternatives) + 1), sharex=True, squeeze=False)
    for i, scenario in enumerate(alternatives):
        m = minute_frames[scenario["name"]]
        ax = axes[i, 0]
        ax.plot(m.elapsed_h, m.raw_weight, color="#65717b", ls="--", lw=1.3, label="Configured raw weight")
        ax.plot(m.elapsed_h, m.code_effective_multiplier, color="#007a91", lw=1.1, label="Code after normalization")
        ax.plot(m.elapsed_h, m.conversation_effective_multiplier, color="#b6670d", lw=1.1, label="Conversation after normalization")
        ax.axhline(1, color="#999999", lw=.7)
        ax.set_title(scenario["label"], loc="left", fontsize=11, weight="bold")
        ax.set_ylabel("Multiplier")
        ax.grid(alpha=.18)
        ax.set_xlim(0, len(base) / 12)
        ax.set_xticks(np.arange(0, 121, 24))
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    axes[-1, 0].set_xlabel("Elapsed time (h)")
    fig.suptitle("Configured weights vs. actual normalized multipliers", x=.075, ha="left", fontsize=16, weight="bold")
    fig.text(.075, .023, "Per-service normalization preserves five-day totals; instantaneous Code/Conversation shares need not match the original.", fontsize=9)
    fig.subplots_adjust(left=.075, right=.98, top=.9, bottom=.1, hspace=.4)
    for ext in ("png", "svg"):
        fig.savefig(out / f"weights_and_effective_multipliers.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def make_report(out, summary, settings):
    rows, totals, domain = [], [], []
    for name, r in summary["scenarios"].items():
        rows.append(f"<tr><td>{html.escape(r['label'])}</td><td>{r['mean_mw']:.4f}</td>"
                    f"<td>{r['peak_mw']:.4f}</td><td>{r['energy_mwh']:.3f}</td>"
                    f"<td>{r['energy_change_pct']:+.3f}%</td><td>{r['power_shape']['mean_normalized_rmse']:.5f}</td></tr>")
        for service, a in r["request_audit"]["services"].items():
            totals.append(f"<tr><td>{html.escape(name)} / {service}</td><td>{a['generated_total_requests']:,}</td>"
                          f"<td>{a['total_difference_requests']}</td><td>{a['normalization_factor']:.6f}</td></tr>")
            d = r["rates"][service]
            domain.append(f"<tr><td>{name} / {service}</td><td>{d['min_rps']:.3f}–{d['max_rps']:.3f}</td>"
                          f"<td>{100*d['below_1_rps_fraction']:.3f}%</td></tr>")
    body = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>시간가중 요청량 시나리오</title>
<style>body{{font:16px/1.7 'Malgun Gothic',sans-serif;color:#233542;max-width:1150px;margin:35px auto;padding:0 24px}}h1,h2{{color:#12475b}}img{{width:100%}}table{{border-collapse:collapse;width:100%;margin:15px 0}}td,th{{text-align:left;padding:9px;border-bottom:1px solid #dce2e5}}th{{background:#edf4f6}}.note{{background:#f1f5f7;padding:18px;border-left:4px solid #007a91}}code{{font-size:.9em}}a{{color:#006a8c}}</style>
<h1>Azure 시간가중 요청량 → 고정 시설 IT 전력</h1>
<p>관측 구간: {summary['start_utc']} ~ {summary['end_exclusive_utc']} (종료 미포함). {summary['five_minute_bins']:,}개 5분 구간.
Code 4,028개, Conversation 3,499개 등가 instance와 기존 K=1,232, M3/R3, 난수 seed를 고정하였다.</p>
<div class="note">원본 1분 요청 건수 → 시간가중치 → 서비스별 전체 요청 건수 보존 → 정수화 → 기존 분 내 1초 재분배 → 기존 M3/R3 → 5분 IT 전력. 요청 건수는 정확히 유지하지만 에너지는 사후 정규화하지 않는다.</div>
<h2>1. 시나리오 설정</h2><ul>
<li>Original replay: 가중치 1. 기존 고정-instance 기준 결과와 재현 비교.</li>
<li>Peak emphasis: 매일 UTC 14–20시 가중치 1.4, 0–10시 0.8. 사이 구간은 선형 연결.</li>
<li>Peak attenuation: 매일 UTC 14–20시 0.6, 0–10시 1.2. 사이 구간은 선형 연결.</li>
<li>Selected-window emphasis: 경과 76–82시간 1.8, 72–76시간 상승·82–86시간 하강, 나머지 1.0.</li>
<li>위 숫자는 정규화 전 가중치다. 최종 배율은 아래 그림처럼 서비스별 정규화 계수를 곱한 값이다. 시간대는 데이터의 UTC 기준이며 한국/독일 현지시간 패턴을 주장하지 않는다.</li></ul>
<img src="request_and_it_shapes.png" alt="시간가중 요청량과 IT 파형">
<h2>2. 주요 결과</h2><table><tr><th>시나리오</th><th>평균 MW</th><th>최대 MW</th><th>에너지 MWh</th><th>에너지 변화</th><th>평균정규화 파형 RMSE</th></tr>{''.join(rows)}</table>
<p>평균정규화 파형 RMSE는 각 전력 시계열을 자기 평균으로 나눈 뒤 기준과 비교한다. 단순히 크기만 바뀌면 0이며, 양수이면 크기 변화만으로 설명되지 않는 모양 차이가 있다. 전력의 비선형성 때문에 같은 요청 건수여도 에너지가 달라질 수 있다. 이 차이는 합성 입력의 결과이지 ESS/TES 절감량이 아니다.</p>
<h2>3. 보존식과 실제 적용 배율</h2><p><code>n'_(s,t) = N_s × w_t × n_(s,t) / Σ_t(w_t × n_(s,t)), N_s = Σ_t n_(s,t)</code></p>
<p>n은 시설 규모 K를 이미 적용한 원본 1분 요청 건수다. 서비스별 누적 유리수 반올림으로 정수화하여 각 누적 시점 오차 ≤0.5건, 최종 오차 0건을 보장한다. 가중치가 모든 시간에 동일하면 원본으로 돌아온다.</p>
<table><tr><th>시나리오 / 서비스</th><th>생성 총요청 건수</th><th>기준 대비 건수 차이</th><th>정규화 계수</th></tr>{''.join(totals)}</table>
<img src="weights_and_effective_multipliers.png" alt="원가중치와 서비스별 실효 배율">
<p>전체 Code 비율은 {100*summary['scenarios'][summary['reference_scenario']]['request_audit']['code_request_fraction']:.6f}%로 모든 시나리오에서 같다. 그러나 서비스별 정규화 계수가 다르므로 매분 원본 구성비까지 보존하지는 않는다. 원본 요청이 0인 분에는 요청을 새로 만들지 않는다.</p>
<h2>4. 검증</h2><ul><li>기준 1초 배열 재현: {summary['reference_reproduction']['passed']} (요청, M3, R3, 전력 비교).</li>
<li>서비스별 총요청 건수, 1분→1초 재분배, 1초→5분 요청량 집계: 전부 검증.</li>
<li>1초→5분 에너지 보존 검사: 전 시나리오 통과.</li><li>기존 입력/산출물 {summary['protected_file_count']}개 해시 유지: {summary['protected_files_unchanged']}.</li></ul>
<table><tr><th>시나리오 / 서비스</th><th>1초 rps/instance 범위</th><th>1 rps 미만 비율</th></tr>{''.join(domain)}</table>
<p>100 rps 초과는 잘라 맞추지 않고 중단한다. 1 rps 미만은 기존 M3 수학적 확장·R3 경계값 사용 구간으로 기록하며, 처리용량·응답지연·SLO를 검증한 것은 아니다.</p>
<h2>5. 문헌 근거와 연구 가정</h2><ul>
<li><a href="https://doi.org/10.1109/TSUSC.2021.3086087">Hogade et al., IEEE Transactions on Sustainable Computing, 2022, §7.3</a>: 요청 도착 패턴과 변동성을 달리한 반복 실험의 선례. 이 논문의 정규분포 샘플링/20% 설정을 그대로 구현한 것은 아니다.</li>
<li><a href="https://doi.org/10.1016/j.apenergy.2019.05.107">Wang et al., Applied Energy, 2019, §6.2</a>: 실측 요청 기록을 대상 시설에 맞게 확대하는 구조의 참고.</li>
<li>가중치 함수·증감 폭·서비스별 총량 보존은 본 연구의 통제된 비교 조건이다. Azure 실측으로 보정한 새로운 확률분포가 아니다.</li></ul>
<h2>6. 적용 범위</h2><ul><li>외생 수요 시나리오를 오프라인에서 바꾼 것으로, 운영자가 실제 도착 작업을 지연/이동하는 기능은 아니다.</li>
<li>전체 구간 총량을 사용하는 사후 시나리오 설계다. DFL 데이터 구성 시 원본 연속 구간을 먼저 분할하고 각 구간 안에서 정규화해야 하며, 원본과 그 변형을 서로 다른 학습/시험 집합에 섞으면 안 된다.</li>
<li>4개 파형은 같은 원본에서 만든 변형이다. 독립 관측 기간 4개나 실제 요청 처리/토큰 작업량 검증으로 해석하지 않는다.</li>
<li>냉각·ESS·TES·PCC·배전계통 계산은 이번 범위에 포함하지 않았다. 이 결과는 IT 전력 입력이다.</li></ul>
<h2>7. 코드와 산출물</h2><p><code>src/aidc/workload/time_weighting.py</code>: 가중치·정확한 보존 정수화<br>
<code>src/aidc/workload/request_scenarios.py</code>: 두 서비스 적용·1초 재분배<br><code>configs/time_weighted_profiles_v1.json</code>: 제어점·시나리오 정의<br>
<code>experiments/time_weighted_profiles_v1/run.py</code>: 검증·생성·보고서</p>
<p><a href="profiles_5min.csv">5분 프로파일</a> · <a href="weights_and_requests_1min.csv">1분 가중치·요청량·실효배율</a> · <a href="metrics.csv">요약 지표</a> · <a href="summary.json">상세 검증</a> · <a href="request_and_it_shapes.svg">그림 SVG</a></p></html>'''
    (out / "report_ko.html").write_text(body, encoding="utf-8")


def run(config: Path, output_dir: Path | None = None):
    started = time.perf_counter()
    settings = read(config)
    validate_scenarios(settings["scenarios"])
    base_config = ROOT / settings["base_config"]
    if sha(base_config) != settings["base_config_sha256"]:
        raise ValueError("Frozen base config hash changed")
    cfg = read(base_config)
    deployment = load_fixed_deployment(cfg, ROOT)
    for key, expected in cfg["input_sha256"].items():
        if sha(ROOT / cfg["inputs"][key]) != expected:
            raise ValueError(f"Frozen input hash changed: {key}")
    out = (output_dir or ROOT / settings["output_directory"]).resolve()
    if out == (ROOT / "outputs").resolve() or not out.is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("Output must be a new subdirectory under project outputs")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    protected = {ROOT / p for k, p in cfg["inputs"].items() if k != "baseline_directory"}
    protected.add(base_config)
    for directory in (cfg["inputs"]["baseline_directory"], settings["reference_output_directory"]):
        protected.update(p for p in (ROOT / directory).rglob("*") if p.is_file())
    protected_hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(protected)}
    metadata = read(ROOT / cfg["inputs"]["source_metadata"])
    with np.load(ROOT / cfg["inputs"]["source_counts"], allow_pickle=False) as z:
        source = {s: z[s].copy() for s in DATASETS}
    start, end = pd.Timestamp(metadata["start_utc"]), pd.Timestamp(metadata["end_exclusive_utc"])
    if (end - start).total_seconds() != len(source["code"]):
        raise ValueError("Source time span disagrees with source array")
    n_minutes = len(source["code"]) // 60
    prepared, minute_frames = {}, {}
    for scenario in settings["scenarios"]:
        name = scenario["name"]
        weights = build_time_weights(n_minutes, start.isoformat(), scenario["weights"])
        counts, audit, minute_data = make_time_weighted_scenario(source, deployment, weights, cfg["arrival_seed"])
        for service, values in counts.items():
            rate_diagnostics(values / deployment.instance_counts[service])
        prepared[name] = counts, audit
        minute_frames[name] = pd.DataFrame({"scenario": name,
            "interval_start_utc": pd.date_range(start, periods=n_minutes, freq="min").astype(str),
            "elapsed_h": np.arange(n_minutes) / 60, "raw_weight": weights, **minute_data})
    pars = pd.read_csv(ROOT / cfg["inputs"]["m3_parameters"]).set_index("prompt_dataset")
    parameters = {s: pars.loc[d].to_dict() for s, d in DATASETS.items()}
    library = pd.read_csv(ROOT / cfg["inputs"]["residual_parameters"])
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "run_status.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    dump(out / "config_snapshot.json", {"time_weighting": settings, "frozen_base": cfg})
    dump(out / "protected_hashes.json", protected_hashes)
    code_files = {ROOT / f"src/aidc/workload/{n}.py" for n in (
        "time_weighting", "request_scenarios", "fixed_deployment", "profile_generator", "profile_checks",
        "it_operating_baseline", "facility_arrivals")}
    code_files.update([config.resolve(), Path(__file__).resolve(), ROOT / "src/aidc/common/io.py"])
    dump(out / "source_manifest.json", [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p),
                                        "bytes": p.stat().st_size} for p in sorted(protected | code_files)])
    summary = {"version": settings["version"], "created_utc": datetime.now(timezone.utc).isoformat(),
        "start_utc": start.isoformat(), "end_exclusive_utc": end.isoformat(),
        "five_minute_bins": len(source["code"]) // 300, "deployment": deployment.as_dict(),
        "arrival_seed": cfg["arrival_seed"], "residual_seed": cfg["residual_seed"],
        "reference_scenario": next(s["name"] for s in settings["scenarios"] if s.get("is_reference")),
        "source_family_id": cfg["input_sha256"]["source_counts"], "scenarios": {},
        "dfl_split_policy": settings["dfl_split_policy"], "grid_validation_performed": False,
        "environment": {"python": sys.version, "executable": sys.executable,
            **{p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "matplotlib")}}}
    frames = {}
    try:
        for scenario in settings["scenarios"]:
            name = scenario["name"]
            print(f"GENERATING {name}", flush=True)
            counts, request_audit = prepared[name]
            frame, native, metrics = generate_it_profile(counts, deployment, parameters, library,
                start_utc=start.isoformat(), residual_seed=cfg["residual_seed"],
                burn_seconds=cfg["residual_burn_in_s"],
                progress=lambda s: print(f"  R3 {s} done", flush=True))
            for service in DATASETS:
                if int(frame[f"{service}_offered_requests"].sum()) != request_audit["services"][service]["baseline_total_requests"]:
                    raise RuntimeError("Five-minute aggregation changed total requests")
            if scenario.get("is_reference"):
                summary["reference_reproduction"] = compare_reference(frame, native, settings, cfg)
                if not summary["reference_reproduction"]["passed"]:
                    raise RuntimeError("Reference reproduction failed")
            np.savez_compressed(out / f"{name}_1s.npz", **native)
            frame.insert(0, "scenario", name)
            frames[name] = frame
            summary["scenarios"][name] = {**metrics, "label": scenario["label"], "request_audit": request_audit}
        base = frames[summary["reference_scenario"]]
        base_requests = (base.code_offered_requests + base.conversation_offered_requests).to_numpy()
        base_share = base.code_offered_requests / (base.code_offered_requests + base.conversation_offered_requests)
        for name, r in summary["scenarios"].items():
            f = frames[name]
            counts = (f.code_offered_requests + f.conversation_offered_requests).to_numpy()
            r["power_shape"] = compare_profile_shape(f.it_power_mw, base.it_power_mw)
            r["request_shape"] = compare_profile_shape(counts, base_requests)
            r["request_temporal_redistribution_fraction"] = float(np.abs(counts - base_requests).sum() / (2 * base_requests.sum()))
            share = f.code_offered_requests / (f.code_offered_requests + f.conversation_offered_requests)
            r["max_5min_code_share_change_percentage_points"] = float((share - base_share).abs().max() * 100)
            r["energy_change_pct"] = float((r["energy_mwh"] / base.it_energy_mwh.sum() - 1) * 100)
        summary["protected_file_count"] = len(protected_hashes)
        summary["protected_files_unchanged"] = all(sha(ROOT / p) == h for p, h in protected_hashes.items())
        if not summary["protected_files_unchanged"]:
            raise RuntimeError("A protected input/old result changed during generation")
        pd.concat(frames.values(), ignore_index=True).to_csv(out / "profiles_5min.csv", index=False, encoding="utf-8-sig")
        pd.concat(minute_frames.values(), ignore_index=True).to_csv(out / "weights_and_requests_1min.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([{"scenario": n, **{k: r[k] for k in ("mean_mw", "peak_mw", "energy_mwh", "energy_change_pct")},
                       "power_shape_rmse": r["power_shape"]["mean_normalized_rmse"],
                       "request_shape_rmse": r["request_shape"]["mean_normalized_rmse"],
                       "code_total_requests": r["request_audit"]["services"]["code"]["generated_total_requests"],
                       "conversation_total_requests": r["request_audit"]["services"]["conversation"]["generated_total_requests"]}
                      for n, r in summary["scenarios"].items()]).to_csv(out / "metrics.csv", index=False)
        make_figures(out, frames, minute_frames, summary, settings)
        summary["elapsed_seconds"] = time.perf_counter() - started
        dump(out / "summary.json", summary)
        make_report(out, summary, settings)
        dump(out / "run_status.json", {"status": "complete", "elapsed_seconds": summary["elapsed_seconds"]})
        print(f"COMPLETE {out}", flush=True)
    except BaseException as exc:
        dump(out / "run_status.json", {"status": "failed", "error": str(exc)})
        raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/time_weighted_profiles_v1.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
