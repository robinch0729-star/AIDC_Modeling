"""Causal facility/DSO inputs and a fixed-action, ex-post AC replay for the S3 pilot.

Forecast whole observed facility bins (including their inner thermal extrema), not a
post-storage PCC trace. The external, non-AIDC background profile is treated as
known; no future realized AIDC import limit is given to the predictor or planner.
"""
from functools import cached_property, lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

from aidc.common.io import read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.dso.storage_limits import calculate_storage_limits
from aidc.coordination.interface.storage_pq import facility_tangent, pcc_from_ports
from aidc.facility.tes_flexibility import marginal_pcc_coefficients


HEAD = 33.0
PORTS = ("ess_charge_mw", "ess_discharge_mw", "tes_charge_mw_th", "tes_discharge_mw_th")
FIELDS = ("it_mw", "fan_mw", "water_pump_mw", "chiller_mw_th")
TOL = 1e-7


def _module(name, path):
    spec = spec_from_file_location(name, ROOT / path)
    mod = module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Context(SimpleNamespace):
    @cached_property
    def evaluators(self):
        helpers, study = self.capslib.load_helpers()
        trusted = study.make_evaluator(self.net, HEAD)
        fast = helpers.FixedPQNetwork(trusted)
        return helpers, study, lru_cache(maxsize=30000)(trusted), lru_cache(maxsize=100000)(fast)

    @cached_property
    def _actual_table(self):
        # Load realized envelopes ONLY within the ex-post evaluation branch.
        if sha(self.limit_file) != self.manifest["limits_sha256"]:
            raise ValueError("S3 realized 33 MVA envelope checksum mismatch")
        table = pd.read_csv(self.limit_file)
        np.testing.assert_array_equal(table.interval, np.arange(len(self.frame)))
        np.testing.assert_allclose(table.no_storage_pcc_mw, self.frame.pcc_mw, atol=1e-8, rtol=0)
        return table

    def actual_table(self):
        return self._actual_table


def load_context(scenario="S3"):
    if scenario != "S3":
        raise ValueError("Only the preselected S3 forecast pilot is supported")
    dst = ROOT / "outputs/workload_flex_33mva_v1" / scenario / "physics"
    cfg = read(ROOT / "experiments/cooling_pcc_limits_v1/config.json")
    manifest = read(dst / "summary.json")
    if manifest["upstream_mva"] != HEAD or manifest["scenario"] != scenario:
        raise ValueError("Unexpected archived physical scenario")
    path = dst / "baseline_5min.csv"
    if sha(path) != manifest["baseline_sha256"]:
        raise ValueError("S3 facility input checksum mismatch")
    for k in ("network_reference", "background_profiles"):
        if sha(ROOT / cfg[k]) != manifest["input_hashes"][cfg[k]]:
            raise ValueError(f"Archived 33 MVA input changed: {k}")
    model, st, tc = (read(ROOT / cfg["baseline_dir"] / (s+"_config_snapshot.json"))
                     for s in ("model", "storage", "tes"))
    net, bg = read(ROOT / cfg["network_reference"]), pd.read_csv(ROOT / cfg["background_profiles"])
    caps = _module("_pilot_caps", "experiments/cooling_pcc_limits_v1/run.py")
    frame = pd.read_csv(path)
    np.testing.assert_allclose(frame.time_h, bg.time_h, rtol=0, atol=1e-10)
    if len(frame) != cfg["expected_intervals"] or st["step_s"] != cfg["step_s"]:
        raise ValueError("Unexpected chronology or control resolution")
    return Context(frame=frame, model=model, st=st, tc=tc, bg=bg, cfg=cfg, net=net,
                   alpha=bg[cfg["background_scenario"]+"_scale"].to_numpy(float), capslib=caps,
                   limit_file=dst / "limits_5min.csv", manifest=manifest)


def forecast_view(ctx, source_indices, notice_index, source_indices2=None, *, history_mean_all=False):
    """Return full forecast frame, forecast scheduler table and audit metadata.

    source_indices may cover all intervals (history must be unchanged) or only
    the post-notice interval. Source indices denote completed, observed bins.
    With source_indices2, average two historical facility observations at each
    target. With history_mean_all take every completed observation at the same
    time of day. Averaging extrema conservatively bounds the average native
    trajectory. Never average old DSO ceilings.
    Calendar time and known background belong to the TARGET interval.
    """
    n, cut = len(ctx.frame), int(notice_index)
    def checked_indices(seq):
        src = np.asarray(seq)
        if not np.issubdtype(src.dtype, np.integer) or not (0 < cut < n):
            raise ValueError("Expected integer source indices and internal notice boundary")
        if src.shape == (n-cut,):
            src = np.r_[np.arange(cut), src]
        if src.shape != (n,) or not np.array_equal(src[:cut], np.arange(cut)) or np.any(
                (src[cut:] < 0) | (src[cut:] >= cut)):
            raise ValueError("Future source bin or inconsistent prefix: look-ahead is forbidden")
        return src
    src = checked_indices(source_indices)
    src2 = checked_indices(source_indices2) if source_indices2 is not None else src
    if source_indices2 is not None and np.any(src2[cut:] == src[cut:]):
        raise ValueError("Two-observation forecast needs distinct historical bins after notice")
    if history_mean_all and source_indices2 is not None:
        raise ValueError("Choose a two-sample mean or the all-history same-clock mean, not both")
    history = ctx.frame.iloc[:cut]
    frame = history.iloc[src].reset_index(drop=True).copy()
    physical_cols = [k for k in frame if k not in ("time_s", "time_h")]
    donors = [(int(i),) if source_indices2 is None else (int(i), int(j)) for i,j in zip(src[cut:],src2[cut:])]
    if history_mean_all:
        mins = pd.DatetimeIndex(pd.to_datetime(ctx.bg.aidc_timestamp_utc,utc=True))
        phase = np.asarray(mins.hour*60 + mins.minute)
        lookup = {t: tuple(map(int, np.flatnonzero(phase[:cut] == t))) for t in set(phase[cut:])}
        donors = [lookup[t] for t in phase[cut:]]
        if any(not indices or indices[-1] != i for indices,i in zip(donors,src[cut:])):
            raise ValueError("Last observed bin must match the supplied latest source for each target")
    if source_indices2 is not None or history_mean_all:
        values = history[physical_cols].to_numpy()
        means = {key: values[list(key)].mean(axis=0) for key in set(donors)}
        frame.loc[cut:, physical_cols] = np.stack([means[key] for key in donors])
    frame["time_h"] = ctx.bg.time_h.to_numpy()
    frame["time_s"] = np.arange(n) * ctx.st["step_s"]
    if not np.isfinite(frame[list(FIELDS)].to_numpy()).all():
        raise ValueError("Missing inputs to frozen facility model")
    cfg = ctx.cfg
    # No future rows are read from the actual envelope here.
    past = pd.read_csv(ctx.limit_file, nrows=cut)
    np.testing.assert_array_equal(past.interval, np.arange(cut))
    np.testing.assert_allclose(past.no_storage_pcc_mw, history.pcc_mw, rtol=0, atol=1e-8)
    bounds = ctx.capslib.held_port_bounds(frame.iloc[cut:].reset_index(drop=True),
                                         ctx.model, ctx.st, ctx.tc, cfg["facility_lagging_pf"])
    future = pd.DataFrame(bounds)
    future["interval"] = np.arange(cut, n)
    ts = ctx.bg.aidc_timestamp_utc.iloc[cut:].reset_index(drop=True)
    future["timestamp_utc"] = ts
    future["time_h"] = frame.time_h.to_numpy()[cut:]
    future["background_scale"] = ctx.alpha[cut:]
    future["background_p_mw"] = ctx.alpha[cut:] * ctx.net["fixed"]["nominal_background_p_mw"]
    future["baseline_q_mvar"] = future.no_storage_pcc_mw * facility_tangent(cfg["facility_lagging_pf"])
    helpers, _, trusted, fast = ctx.evaluators
    # Duplicate historical-source/target-background pairs are equivalent
    # independent of the target date; reuse only results of this forecast.
    unique = {}
    vals = []
    for j, (donor_ids, a, bound) in enumerate(zip(donors, ctx.alpha[cut:], bounds)):
        key = (donor_ids, float(a))
        if key not in unique:
            row = calculate_storage_limits(fast, [a], [ts.iat[j]], [bound], search=cfg["search"],
                    step_s=cfg["step_s"], numerical_margin_mw=cfg["numerical_margin_mw"],
                    q_fractions=cfg["q_fractions"])["rows"][0]
            if not row["pq_mesh_passed"]:
                raise ValueError("Forecast P/Q envelope mesh failed")
            unique[key] = (float(row["pcc_upper_mw"]), float(row["raw_upper_q_boundary_mw"]),
                           float(row["first_infeasible_mw"]), ";".join(row["limiting_constraints"]))
        vals.append(unique[key])
    for i, k in enumerate(("pcc_upper_mw", "raw_upper_q_boundary_mw", "first_infeasible_mw",
                           "limiting_constraints")):
        future[k] = [t[i] for t in vals]
    future["baseline_headroom_mw"] = future.pcc_upper_mw - future.no_storage_pcc_mw
    qa = sorted({0, len(future)-1, int(future.pcc_upper_mw.argmin()), int(future.pcc_upper_mw.argmax())})
    for i in qa:
        r = future.iloc[i]
        for k, expected in (("pcc_upper_mw", True), ("first_infeasible_mw", False)):
            verify, val = helpers.compare_points(fast, trusted, r.background_scale, r[k], r.q_max_mvar)
            if not verify["passed"] or val["feasible"] != expected:
                raise ValueError("Forecast cap disagrees with independent pandapower boundary")
    table = pd.concat((past, future[past.columns]), ignore_index=True)
    return frame, table, dict(known_prefix_rows=cut, forecast_cap_rows=n-cut, unique_ac_envelopes=len(unique),
               independent_boundary_checks=2*len(qa), largest_post_notice_source_index=int(max(src[cut:].max(), src2[cut:].max())),
               historical_samples_per_phase=("all_completed" if history_mean_all else 1 if source_indices2 is None else 2),
               min_history_samples=min(map(len,donors)),max_history_samples=max(map(len,donors)),
               post_notice_values_read_from_actual_caps=0, head_mva=HEAD)


def replay_actual(ctx, ports):
    """Replay four planned port arrays unmodified on the realised facility input.

    Scores violations rather than changing infeasible actions. Full fixed-point AC
    for all intervals; independent pandapower at boundary/extreme/violation points.
    """
    frame, tab = ctx.frame, ctx.actual_table()
    rows = pd.DataFrame(ports)[list(PORTS)].reset_index(drop=True).copy()
    if len(rows) != len(frame) or not np.isfinite(rows.to_numpy(float)).all():
        raise ValueError("Four complete finite port arrays are required for fixed-action replay")
    pc, pd_, qc, qd = (rows[k].to_numpy(float) for k in PORTS)
    ec, tc, st = ctx.st["ess"], ctx.tc, ctx.st
    if ec["hourly_retention_fraction"] != 1.0 or tc["hourly_retention_fraction"] != 1.0:
        raise ValueError("Retention model changed")
    dt = st["step_s"]/3600
    et, tt = ec["energy_capacity_mwh"], tc["energy_capacity_mwh_th"]
    ee = st["initial_soc"]*et + np.r_[0.0, np.cumsum(dt*(ec["charge_efficiency"]*pc-pd_/ec["discharge_efficiency"]))]
    te = st["initial_soc"]*tt + np.r_[0.0, np.cumsum(dt*(tc["charge_efficiency"]*qc-qd/tc["discharge_efficiency"]
                                                           -tc["capacity_loss_fraction_per_hour"]*tt))]
    for dev, e, capacity, suffix in (("ess", ee, et, "mwh"), ("tes", te, tt, "mwh_th")):
        rows[dev+"_energy_start_"+suffix], rows[dev+"_energy_end_"+suffix] = e[:-1], e[1:]
        rows[dev+"_soc_start"], rows[dev+"_soc_end"] = e[:-1]/capacity, e[1:]/capacity
    coeff = marginal_pcc_coefficients(ctx.model, st["cop"], tc["pump_mw_per_mw_th"])
    facility = frame.pcc_mw.to_numpy()+coeff["increase_mwe_per_mwth"]*qc-coeff["reduction_mwe_per_mwth"]*qd
    p, q = pcc_from_ports(facility, pc, pd_, ctx.cfg["facility_lagging_pf"])
    offset = tc["pump_mw_per_mw_th"]*(qc+qd) + qc-qd
    low, high = frame.chiller_min_mw_th.to_numpy()+offset, frame.chiller_max_mw_th.to_numpy()+offset
    rows["min_chiller_10s_mw_th"], rows["max_chiller_10s_mw_th"] = low, high
    rows["timestamp_utc"], rows["time_h"] = tab.timestamp_utc, tab.time_h
    rows["facility_p_mw"], rows["pcc_q_mvar"], rows["pcc_reconstructed_mw"], rows["pcc_mw"] = facility, q, p, p
    rows["pcc_upper_mw"] = tab.pcc_upper_mw
    rows["cap_excess_mw"] = np.maximum(0, p - tab.pcc_upper_mw.to_numpy())
    rows["thermal_violation"] = ((qc > tab.tes_max_charge_mw_th.to_numpy()+TOL) |
             (qd > tab.tes_max_discharge_mw_th.to_numpy()+TOL) | (low < -TOL) |
             (high > ctx.model["plant"]["chiller_capacity_mw_th"]+TOL))
    rows["storage_violation"] = ((rows[list(PORTS)].min(axis=1).to_numpy() < -TOL) |
             (pc*pd_ > 1e-10) | (qc*qd > 1e-10) | (pc > ec["charge_limit_mw"]+TOL) |
             (pd_ > ec["discharge_limit_mw"]+TOL) | (ee[1:] < ec["min_soc"]*et-TOL) |
             (ee[1:] > ec["max_soc"]*et+TOL) | (te[1:] < tc["min_soc"]*tt-TOL) |
             (te[1:] > tc["max_soc"]*tt+TOL))
    helpers, study, trusted, fast = ctx.evaluators
    results = [fast(float(a), float(x), float(y)) for a,x,y in zip(ctx.alpha, p, q)]
    grid = study.summarize(results, HEAD)
    for k in ("min_voltage_pu", "max_voltage_pu", "max_line_loading_percent", "head_s_mva"):
        rows[k] = [v.get(k, np.nan) for v in results]
    rows["ac_unresolved"] = [not v.get("converged") or bool(v.get("failure")) for v in results]
    rows["ac_violation"] = [bool(v.get("converged") and not v.get("failure") and not v["feasible"]) for v in results]
    if grid["unresolved_intervals"]:
        raise RuntimeError("Nonconverged actual-load AC replay; do not settle unresolved plans")
    sample = sorted(set(range(0, len(rows), 144)) | {len(rows)-1, int(rows.head_s_mva.argmax()),
                    int(rows.min_voltage_pu.argmin()), int(rows.max_line_loading_percent.argmax())} |
                    set(np.flatnonzero(rows.ac_violation)))
    for i in sample:
        check, _ = helpers.compare_points(fast, trusted, ctx.alpha[i], p[i], q[i])
        if not check["passed"]:
            raise ValueError(f"Independent pandapower mismatch (actual interval {i})")
    grid.update(thermal_violation_intervals=int(rows.thermal_violation.sum()),
                storage_violation_intervals=int(rows.storage_violation.sum()),
                scalar_cap_violation_intervals=int((rows.cap_excess_mw>TOL).sum()),
                maximum_scalar_cap_exceedance_mw=float(rows.cap_excess_mw.max()),
                terminal_soc_ok=bool(abs(ee[-1]/et-st["terminal_soc"])<TOL and
                                     abs(te[-1]/tt-st["terminal_soc"])<TOL),
                pandapower_sample_count=len(sample), ac_model="fixed-PQ nodal AC all bins, independent pandapower samples")
    return rows, grid
