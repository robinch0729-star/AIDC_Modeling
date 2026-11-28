"""Supply-head screen with physical lower bounds independent of the DSO scalar cap.

At each bus the modeled powers cannot fall below the joint lower bounds arising
from the available discharging ports. Under any voltage-compliant AC solution,
shunt reactive generation is bounded by the specified upper voltage, while
series losses are nonnegative for R,X >= 0. Accumulate these bounds from the
leaves to the root, using a lower bound on squared series current on each edge.
This does not assume the nonlinear head-flow mapping is globally monotonic.
"""
from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
from aidc.common.io import dump, read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT

CAP_DIR = ROOT / "outputs/cooling_pcc_limits_v1/head_32.5"
OUT = ROOT / "outputs/cooling_storage_boundary_v1/physical_screen"
HEADS = (40., 32.5, 32., 31.5, 31., 30.5, 30.)
STRATEGIES = ("no_storage", "ess_only", "tes_only", "joint")


class RadialHeadLowerBound:
    """Lower bound in MVA for a single-slack all-load radial pi network."""

    def __init__(self, network):
        self.net = network
        n = network.n
        self.shunt_b = np.zeros(n)
        series_z = 1 / network.ys
        if min(series_z.real) < 0 or min(series_z.imag) < 0 or min(network.ysh.real) < 0 or min(network.ysh.imag) < 0:
            raise ValueError("Requires nonnegative R, X, G, and capacitive shunt B")
        adj = [[] for _ in range(n)]
        for i, (f, t) in enumerate(zip(network.f, network.t)):
            self.shunt_b[[f,t]] += network.ysh[i].imag / 2
            adj[f].append((t,i))
            adj[t].append((f,i))
        parent, order = {network.slack: None}, []
        stack = [network.slack]
        while stack:
            u = stack.pop()
            for v, i in adj[u]:
                if v not in parent:
                    parent[v] = u
                    order.append((v,u,series_z[i]))
                    stack.append(v)
        if len(order) != n-1 or len(series_z) != n-1:
            raise ValueError("Expected connected radial network")
        self.edges = order[::-1]
        self.maxv = network.vmax.copy()
        self.maxv[network.slack] = abs(network.vs)

    def __call__(self, alpha, p_lower, q_lower):
        net = self.net
        power = np.asarray(alpha)[:, None] * net.background_s[None, :]
        power[:, net.aidc_bus] += (p_lower + 1j*q_lower) / net.sbase
        # Set every capacitive half-shunt to its most generous Q injection;
        # omit nonnegative conductance consumption. Units throughout: p.u.
        power -= 1j*self.shunt_b*self.maxv**2
        for v, parent, z in self.edges:
            receiving = power[:,v]
            # |I|^2 = |S_series,recv|^2 / |V_recv|^2; use each
            # receiving component's nonnegative lower bound before squaring.
            l = (np.maximum(receiving.real,0)**2 + np.maximum(receiving.imag,0)**2) / self.maxv[v]**2
            power[:,parent] += receiving + z*l
        src = net.sbase*power[:,net.slack]
        return np.hypot(np.maximum(src.real,0),np.maximum(src.imag,0))


def main():
    # Import previous validated AC kernel/constructor without creating a new
    # version of the network or altering the previous experiment.
    spec = importlib.util.spec_from_file_location("_prior_pq_caps_reader",ROOT/"experiments/cooling_pcc_limits_v1/run.py")
    src = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(src)
    ac, study = src.load_helpers()
    refpath = ROOT/"configs/ieee33_operating_reference_v1.json"
    trusted = study.make_evaluator(read(refpath), 40.)
    fast = ac.FixedPQNetwork(trusted)
    lower = RadialHeadLowerBound(fast)
    portspath = CAP_DIR/"joint_upper_q/limits_5min.csv"
    d = pd.read_csv(portspath)
    if len(d) != 1438 or list(d.interval) != list(range(1438)):
        raise ValueError("Require chronological full 1,438 intervals")
    esspath = ROOT/"outputs/cooling_operating_sensitivity_v1/baseline/storage_config_snapshot.json"
    ess = read(esspath)["ess"]["discharge_limit_mw"]
    n = d.no_storage_pcc_mw.to_numpy()
    f = d.facility_p_min_mw.to_numpy()
    q0 = d.baseline_q_mvar.to_numpy()
    qmin = d.q_min_mvar.to_numpy()
    alpha = d.background_scale.to_numpy()
    res = d[["interval","time_h","timestamp_utc","background_scale"]].copy()
    scenarios = {f"{h:g}": {} for h in HEADS}
    strategies = {}
    measured_baseline = np.array([r["head_s_mva"] for r in read(CAP_DIR/"no_storage_ac.json")])
    for s,p,q in zip(STRATEGIES,(n, n-ess, f, f-ess),(q0,q0,qmin,qmin)):
        verified_min = lower(alpha,p,q)
        actual = np.array([fast(a,b,c)["head_s_mva"] for a,b,c in zip(alpha,p,q)])
        if s == "no_storage":
            np.testing.assert_allclose(actual, measured_baseline, rtol=0, atol=1e-6)
        if not np.all(verified_min <= actual+1e-7):
            raise ValueError("Invalid lower bound")
        i, b = int(np.argmax(actual)), int(np.argmax(verified_min))
        check, witness = ac.compare_points(fast,trusted,alpha[i],p[i],q[i])
        if not check["passed"]:
            raise ValueError("Independent peak AC solution disagrees")
        res[s+"_max_discharge_head_mva"] = actual
        res[s+"_certified_lower_bound_mva"] = verified_min
        strategies[s] = dict(max_rated_min_head_mva=float(actual[i]), max_certified_lower_bound_mva=float(verified_min[b]),
            peak_interval=i, peak_time_h=float(d.time_h[i]), lower_bound_peak_interval=b,
            pandapower_witness={k: witness[k] for k in ("head_s_mva","head_p_mw","head_q_mvar","min_voltage_pu","max_line_loading_percent")},
            independent_ac_agrees=True, peak_pcc_p_mw=float(p[i]), peak_pcc_q_mvar=float(q[i]))
        for h in HEADS:
            rated = int(np.sum(actual>h+1e-7))
            proven = int(np.sum(verified_min>h+1e-7))
            scenarios[f"{h:g}"][s] = dict(rated_min_exceedance_intervals=rated, certified_impossible_intervals=proven,
                rated_min_exceedance_hours=rated/12, certified_impossible_hours_at_least=proven/12)
    OUT.mkdir(parents=True,exist_ok=True)
    outcsv = OUT/"intervals.csv"
    res.to_csv(outcsv,index=False)
    inputs=(portspath,esspath,refpath,CAP_DIR/"no_storage_ac.json",Path(__file__),
            ROOT/"experiments/cooling_pcc_limits_v1/run.py",ROOT/"experiments/tud_pump_sensitivity_v1/grid_compare.py",
            ROOT/"experiments/ieee33_representative_conditions_v1/study.py")
    dump(OUT/"summary.json",dict(version="cooling_storage_boundary_physical_screen_v1",
        scope="Full-discharge AC screen ignores energy and recovery; only a strictly positive certified lower-bound exceedance proves impossibility. Neither nonexceedance nor a completed screen is a dispatch.",
        lower_bound="For any network-voltage-compliant AC solution: bound bus demand from below by available storage ports, subtract capacitive shunt Q at Vmax; travel leaves to slack adding nonnegative R,X losses bounded via |Iseries|^2 >= (max(Precv_lower,0)^2+max(Qrecv_lower,0)^2)/Vmax^2. Absolute apparent power is at least the norm of the positive real/reactive lower bounds. No reliance on power-flow monotonicity.",
        interval_count=len(d), step_minutes=5, strategies=strategies, scenarios=scenarios,
        hashes={str(x.relative_to(ROOT)):sha(x) for x in inputs},intervals_sha256=sha(outcsv)))
    for s, v in strategies.items():
        print(s,v["max_certified_lower_bound_mva"],v["max_rated_min_head_mva"],flush=True)


if __name__ == "__main__":
    main()
