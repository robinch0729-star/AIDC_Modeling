"""Generate and verify three fixed-deployment traffic-level scenarios.

Run with the existing NLR environment, not a newly upgraded environment:
  python -B -m aidc.common.experiment_runner run run_fixed_instance_profiles_v1
Use --output-dir for a fresh rerun; existing results are never overwritten.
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
from aidc.workload.profile_checks import compare_arrays, rate_diagnostics
from aidc.workload.profile_generator import generate_it_profile
from aidc.workload.request_scenarios import make_request_scenario


def protected_files(cfg):
    files = [ROOT / p for k, p in cfg["inputs"].items() if k != "baseline_directory"]
    files += [p for p in (ROOT / cfg["inputs"]["baseline_directory"]).rglob("*") if p.is_file()]
    files += [ROOT / "configs/it_5min_operating_baseline_v1.json",
              ROOT / "src/aidc/workload/it_operating_baseline.py",
              ROOT / "src/aidc/workload/facility_arrivals.py"]
    return sorted(set(p.resolve() for p in files))


def validate_scenarios(scenarios):
    names = [s["name"] for s in scenarios]
    if not names or len(names) != len(set(names)):
        raise ValueError("Unique scenario names required")
    if any(not re.fullmatch(r"[a-z][a-z0-9_]*", n) for n in names):
        raise ValueError("Scenario names must be safe lowercase identifiers")
    factors = [s["demand_multiplier"] for s in scenarios]
    if any(isinstance(a, bool) or not np.isfinite(a) or a <= 0 for a in factors):
        raise ValueError("Positive finite demand factors required")
    if sum(a == 1 for a in factors) != 1:
        raise ValueError("Exactly one factor-1 reference scenario is required")


def compare_baseline(frame, native, cfg):
    base = ROOT / cfg["inputs"]["baseline_directory"]
    old_summary = read(base / "summary.json")
    settings = old_summary["settings"]
    if (cfg["arrival_seed"] != settings["arrival_seed"]
            or cfg["residual_burn_in_s"] != settings["residual_burn_in_s"]):
        raise ValueError("Baseline reproduction needs the original arrival seed and burn-in")
    seed = cfg["residual_seed"]
    index = settings["residual_seeds"].index(seed)
    checks = {}
    with np.load(base / "baseline_1s.npz", allow_pickle=False) as old:
        for key, values in native.items():
            expected = old[key][index] if key in ("residual_mw", "it_power_mw") else old[key]
            checks[key] = compare_arrays(values, expected,
                atol=0 if key.startswith("offered_") else cfg["baseline_power_tolerance_mw"])
    old_frame = pd.read_csv(base / "it_profiles_5min.csv")
    checks["timestamps"] = {"passed": bool(np.array_equal(
        pd.to_datetime(frame.interval_start_utc, utc=True),
        pd.to_datetime(old_frame.interval_start_utc, utc=True)))}
    checks["five_minute_it_power_mw"] = compare_arrays(frame.it_power_mw,
        old_frame[f"it_power_seed_{seed}_mw"], atol=cfg["baseline_power_tolerance_mw"])
    checks["five_minute_energy_mwh"] = compare_arrays(frame.it_energy_mwh,
        old_frame[f"it_energy_seed_{seed}_mwh"], atol=cfg["baseline_power_tolerance_mw"] / 12)
    return {"passed": all(x["passed"] for x in checks.values()), "checks": checks}


def make_figure(out, frames, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False})
    colors = ["#397cb5", "#163b50", "#d47724", "#168477"]
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 7.3), sharex=True)
    for i, (name, frame) in enumerate(frames.items()):
        alpha = summary["scenarios"][name]["request_audit"]["demand_multiplier"]
        label = f"{name.title()} ({alpha:g}x requests)"
        x = np.arange(len(frame)) / 12
        requests = (frame.code_offered_requests + frame.conversation_offered_requests) / 300
        axes[0].plot(x, requests / 1000, color=colors[i % len(colors)], lw=1.1, label=label)
        axes[1].plot(x, frame.it_power_mw, color=colors[i % len(colors)], lw=1.1, label=label)
    axes[0].set_ylabel("Offered requests (thousand/s)")
    axes[1].set_ylabel("IT power (MW)")
    axes[1].set_xlabel("Elapsed time (h)")
    axes[0].set_title("(a) Same Azure time pattern; different traffic levels", loc="left", fontsize=11)
    axes[1].set_title("(b) Fixed instances; frozen M3 + R3 power model", loc="left", fontsize=11)
    for ax in axes:
        ax.grid(alpha=.18)
        ax.set_xlim(0, len(next(iter(frames.values()))) / 12)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, ncol=3, fontsize=10)
    axes[1].set_xticks(np.arange(0, 121, 24))
    fig.suptitle("IT power scenarios under a fixed equivalent deployment", x=.075, ha="left", fontsize=17, weight="bold")
    counts = summary["deployment"]["instance_counts"]
    fig.text(.075, .925, f"Code: {counts['code']:,} instances  |  Conversation: {counts['conversation']:,} instances  |  5-minute outputs  |  No power rescaling", color="#4b5962")
    fig.text(.075, .025, "Synthetic offered-load scenarios, not independent measured days. Processing latency and queue carryover are not validated.", fontsize=9, color="#52616b")
    fig.subplots_adjust(top=.85, bottom=.12, left=.09, right=.98, hspace=.32)
    fig.savefig(out / "request_and_it_profiles.png", dpi=180, facecolor="white")
    fig.savefig(out / "request_and_it_profiles.svg", facecolor="white")
    plt.close(fig)


def make_report(out, summary):
    esc = html.escape
    rows = []
    domain_rows = []
    for name, result in summary["scenarios"].items():
        alpha = result["request_audit"]["demand_multiplier"]
        rows.append(f"<tr><td>{esc(name)}</td><td>{alpha:g}</td><td>{result['mean_mw']:.6f}</td>"
                    f"<td>{result['peak_mw']:.6f}</td><td>{result['energy_mwh']:.3f}</td>"
                    f"<td>{result['mean_change_vs_baseline_pct']:+.3f}%</td></tr>")
        for service, diagnostics in result["rates"].items():
            domain_rows.append(f"<tr><td>{esc(name)} / {esc(service)}</td>"
                f"<td>{diagnostics['min_rps']:.3f}–{diagnostics['max_rps']:.3f}</td>"
                f"<td>{100*diagnostics['below_1_rps_fraction']:.3f}%</td>"
                f"<td>{diagnostics['above_30_rps_seconds']}</td></tr>")
    repro = summary["baseline_reproduction"]
    counts = summary["deployment"]["instance_counts"]
    factor_text = "·".join(f"{m['request_audit']['demand_multiplier']:g}" for m in summary["scenarios"].values())
    max_error = max(c.get("max_abs_error", 0) or 0 for c in repro["checks"].values())
    body = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>고정 instance 부하생성기 v1</title>
<style>body{{font:16px/1.7 'Malgun Gothic',sans-serif;color:#20313c;max-width:1120px;margin:38px auto;padding:0 22px}}h1,h2{{color:#123f56}}table{{border-collapse:collapse;width:100%;margin:16px 0}}th,td{{border-bottom:1px solid #d9e1e5;text-align:left;padding:9px}}th{{background:#eef4f7}}img{{width:100%}}.note{{background:#f1f6f8;padding:18px;border-left:4px solid #397cb5}}code{{font-size:.9em}}a{{color:#075e91}}</style>
<h1>고정 instance 기반 IT 부하생성기 — 1차 구현 및 검증</h1>
<p>Code {counts['code']:,}개·Conversation {counts['conversation']:,}개 등가 instance를 고정하고, 기존 Azure 요청량에 공통 배율 {factor_text}를 적용하였다. M3/R3 재학습·시설 재산정·전력 사후 정규화는 하지 않았다.</p>
<p>관측 구간: {esc(summary['start_utc'])} ~ {esc(summary['end_exclusive_utc'])} (종료 미포함). 총 {summary['five_minute_bins']}개 5분 구간. 요청량·전력 그림도 5분 평균이다.</p>
<img src="request_and_it_profiles.png" alt="요청량 및 IT 전력 비교">
<h2>1. 주요 결과</h2><table><tr><th>시나리오</th><th>요청량 배율</th><th>평균 IT MW</th><th>최대 IT MW</th><th>총에너지 MWh</th><th>기준 대비 평균</th></tr>{''.join(rows)}</table>
<p>요청량을 20% 변경해도 전력이 반드시 20% 변하지 않는다. 고정된 instance에 적용되는 M3 전력 응답에 저부하 전력 성분과 비선형 포화가 있기 때문이다. 단, M3 저부하 성분을 실측 idle 전력으로 해석하지 않는다.</p>
<h2>2. 구현 및 재현 검사</h2>
<ul><li>기준 요청·전력 재현: {'통과' if repro['passed'] else '실패'}, 비교 배열의 최대 절대오차 {max_error:.3g}.</li>
<li>1초→5분 총에너지 보존: 전 시나리오 통과. 허용 절대오차 1e-8 MWh.</li>
<li>기존 기준 산출물·동결 파라미터·입력 데이터의 해시 유지: {'통과' if summary['protected_files_unchanged'] else '실패'}.</li>
<li>기존 요청 확대계수 K=1,232와 시설 instance 수는 고정. 별도 배율 α만 변경.</li>
<li>서비스별 1분 요청 건수는 누적 반올림으로 정수화한다. 각 누적 시점의 오차는 0.5건 이하이며, 분 내에서는 기존 conditional_60s 방식으로 재분배한다.</li>
<li>R3는 기존 0.1초 상태 갱신, 120초 burn-in, 1초 평균 후 5분 평균을 유지한다. 난수 seed는 요청 {summary['arrival_seed']}, 잔차 {summary['residual_seed']}이다.</li></ul>
<h2>3. 모델 적용 범위</h2><table><tr><th>시나리오 / 서비스</th><th>1초 offered rate 범위 (rps/instance)</th><th>1 rps 미만 비율</th><th>30 rps 초과 초 수</th></tr>{''.join(domain_rows)}</table>
<div class="note">1 rps 미만은 기존 기준 모델의 명시적 수학적 확장이다. M3는 입력을 유지하고 R3 계수만 1 rps 경계값을 사용한다. 100 rps 초과는 오류로 중단하며 입력을 잘라 맞추지 않는다. 30 rps는 기존 설계용 기준일 뿐 검증된 처리용량이 아니다. 이 검사는 처리량·지연시간·SLO 검증이 아니다.</div>
<h2>4. 해석 범위와 다음 단계</h2>
<ul><li>같은 시설에서 요청량 수준을 달리한 합성 시나리오이다. 동일 원본 패턴이므로 독립적인 실측 3개 시설/기간을 확보한 것이 아니다.</li>
<li>Code/Conversation에는 같은 배율을 적용한다. 정수화 오차를 제외하면 원본 서비스 구성이 유지된다.</li>
<li>이번 결과는 IT 전력이다. 냉각·TES·ESS·PCC·계통 사후검증 또는 새 최적화는 실행하지 않았다.</li>
<li>과부하 후 대기 작업 이월은 이 생성기에 연결하지 않았다. 수요 증가에 대한 전력 포화만으로 요청 처리 가능성을 주장하지 않는다.</li>
<li>DFL 사용 전 원본의 연속 시간 구간을 분할하고, 같은 구간에서 만든 배율·seed 변형은 같은 분할에 묶어야 한다. 현재 시설 규모 산정 자체도 전체 관측 구간을 사용한 사후 시나리오 설계이며, 전향적 검증을 의미하지 않는다.</li>
<li>다음은 고정된 냉각·시설 파라미터로 PCC 수요를 다시 계산하여 계통 제약을 평가하는 단계이다. 기존 pf=0.98 상한을 ESS 운전 후 순 PCC 역률로 그대로 적용하지 않는다.</li></ul>
<h2>5. 문헌과 연구 가정 구분</h2>
<ul><li><a href="https://iacoma.cs.uiuc.edu/iacoma-papers/hpca25_2.pdf">DynamoLLM, HPCA 2025</a>: SinglePool/MultiPool의 고정 프로비저닝 비교모델이 운영 가정의 근거. 제안 DynamoLLM 자체는 동적 구성이다.</li>
<li><a href="https://arxiv.org/html/2604.07345v1#S3.SS5">NLR 측정 논문, §3.5</a>: 고정 노드에서 요청률에 따른 전력 응답 측정. 우리 M3/R3 및 집합화 전체를 논문과 동일한 모델로 주장하지 않는다.</li>
<li><a href="https://arxiv.org/html/2603.18383v1#S4.SS4">From Servers to Sites, 2026 프리프린트</a>: 요청 입력→서버 전력→시설 합산 구조의 참고. 알고리즘은 본 구현과 다르다.</li>
<li>0.8/1.0/1.2 배율, 동일 서비스 배율, 균등 offered-intensity 배분, 분 내 재분배, 조건부 독립 R3 합산은 본 연구의 시나리오 가정이다.</li></ul>
<h2>6. 산출물</h2><p><a href="profiles_5min.csv">5분 프로파일 CSV</a> · <a href="metrics.csv">지표 CSV</a> · <a href="summary.json">상세 결과·검사 JSON</a> · <a href="source_manifest.json">입력·코드 해시</a> · <a href="request_and_it_profiles.svg">벡터 그림 SVG</a></p>
<p>재실행: <code>python -B -m aidc.common.experiment_runner run run_fixed_instance_profiles_v1 -- --output-dir outputs/fixed_instance_profiles_v1_rerun</code></p>
</html>"""
    (out / "report_ko.html").write_text(body, encoding="utf-8")


def run(config: Path, output_dir: Path | None = None):
    started = time.perf_counter()
    cfg = read(config)
    validate_scenarios(cfg["scenarios"])
    deployment = load_fixed_deployment(cfg, ROOT)
    for key, expected in cfg["input_sha256"].items():
        if sha(ROOT / cfg["inputs"][key]) != expected:
            raise ValueError(f"Frozen input hash changed: {key}")
    out = (output_dir or ROOT / cfg["output_directory"]).resolve()
    if not out.is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("Output must be a new directory under project outputs")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    protected = {p.relative_to(ROOT).as_posix(): sha(p) for p in protected_files(cfg)}
    metadata = read(ROOT / cfg["inputs"]["source_metadata"])
    with np.load(ROOT / cfg["inputs"]["source_counts"], allow_pickle=False) as z:
        source = {s: z[s].copy() for s in DATASETS}
    start = pd.Timestamp(metadata["start_utc"])
    end = pd.Timestamp(metadata["end_exclusive_utc"])
    if (end - start).total_seconds() != len(source["code"]):
        raise ValueError("Source time span disagrees with source array")
    pars = pd.read_csv(ROOT / cfg["inputs"]["m3_parameters"]).set_index("prompt_dataset")
    parameters = {s: pars.loc[d].to_dict() for s, d in DATASETS.items()}
    library = pd.read_csv(ROOT / cfg["inputs"]["residual_parameters"])
    prepared = {}
    # Preflight every scenario before expensive residual generation or output creation.
    for scenario in cfg["scenarios"]:
        counts, audit = make_request_scenario(source, deployment, scenario["demand_multiplier"], cfg["arrival_seed"])
        for service, values in counts.items():
            rate_diagnostics(values / deployment.instance_counts[service])
        prepared[scenario["name"]] = (counts, audit)
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "run_status.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    dump(out / "config_snapshot.json", cfg)
    dump(out / "protected_hashes.json", protected)
    files = set(protected_files(cfg)) | {config.resolve(), Path(__file__).resolve()}
    files.update(ROOT / f"src/aidc/workload/{name}.py" for name in (
        "fixed_deployment", "request_scenarios", "profile_generator", "profile_checks"))
    files.update([ROOT / "src/aidc/common/io.py", ROOT / "src/aidc/common/paths.py"])
    dump(out / "source_manifest.json", [{"path": p.relative_to(ROOT).as_posix(),
        "sha256": sha(p), "bytes": p.stat().st_size} for p in sorted(files)])
    summary = {
        "version": cfg["version"], "created_utc": datetime.now(timezone.utc).isoformat(),
        "start_utc": start.isoformat(), "end_exclusive_utc": end.isoformat(),
        "five_minute_bins": len(source["code"]) // 300,
        "deployment": deployment.as_dict(), "arrival_seed": cfg["arrival_seed"],
        "residual_seed": cfg["residual_seed"], "source_family_id": cfg["input_sha256"]["source_counts"],
        "dfl_split_policy": cfg["dfl_split_policy"],
        "environment": {"python": sys.version, "executable": sys.executable,
                        **{p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "matplotlib")}},
        "scenarios": {}, "grid_validation_performed": False,
    }
    frames = {}
    try:
        for name, (counts, request_audit) in prepared.items():
            print(f"GENERATING {name} alpha={request_audit['demand_multiplier']}", flush=True)
            frame, native, metrics = generate_it_profile(counts, deployment, parameters, library,
                start_utc=start.isoformat(), residual_seed=cfg["residual_seed"],
                burn_seconds=cfg["residual_burn_in_s"],
                progress=lambda service: print(f"  R3 {service} done", flush=True))
            if request_audit["demand_multiplier"] == 1:
                summary["baseline_reproduction"] = compare_baseline(frame, native, cfg)
                if not summary["baseline_reproduction"]["passed"]:
                    dump(out / "baseline_reproduction_failure.json", summary["baseline_reproduction"])
                    raise RuntimeError("Baseline reproduction failed; inspect diagnostic JSON")
            np.savez_compressed(out / f"{name}_1s.npz", **native)
            frame.insert(0, "scenario", name)
            frame.insert(1, "demand_multiplier", request_audit["demand_multiplier"])
            frames[name] = frame
            summary["scenarios"][name] = {**metrics, "request_audit": request_audit}
        baseline_name = next(n for n, m in summary["scenarios"].items() if m["request_audit"]["demand_multiplier"] == 1)
        base_mean = summary["scenarios"][baseline_name]["mean_mw"]
        for result in summary["scenarios"].values():
            result["mean_change_vs_baseline_pct"] = (result["mean_mw"] / base_mean - 1) * 100
        summary["protected_files_unchanged"] = all(sha(ROOT / p) == h for p, h in protected.items())
        if not summary["protected_files_unchanged"]:
            raise RuntimeError("A protected input or old output changed during execution")
        pd.concat(frames.values(), ignore_index=True).to_csv(out / "profiles_5min.csv", index=False, encoding="utf-8-sig")
        metrics_frame = pd.DataFrame([{ "scenario": name,
            "demand_multiplier": result["request_audit"]["demand_multiplier"],
            **{k: result[k] for k in ("mean_mw", "min_mw", "peak_mw", "energy_mwh", "mean_change_vs_baseline_pct")}}
            for name, result in summary["scenarios"].items()])
        metrics_frame.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
        summary["elapsed_seconds"] = time.perf_counter() - started
        dump(out / "summary.json", summary)
        make_figure(out, frames, summary)
        make_report(out, summary)
        dump(out / "run_status.json", {"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat()})
        print(metrics_frame.to_string(index=False), flush=True)
        print(f"COMPLETE {out}", flush=True)
    except Exception as exc:
        dump(out / "run_status.json", {"status": "failed", "error": str(exc)})
        raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fixed_instance_profiles_v1.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(args.config.resolve(), args.output_dir.resolve() if args.output_dir else None)


if __name__ == "__main__":
    main()
