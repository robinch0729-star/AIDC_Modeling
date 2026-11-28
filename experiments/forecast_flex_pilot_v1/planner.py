"""Day-ahead pilot planner. This module accepts no post-notice observations.

The published no-service import schedule is re-nominated using the forecast,
then frozen for both independent offers. The chosen cost-optimal no-service
schedule is one representative; alternate optima may yield different offers.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.paths import PROJECT_ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import marginal_pcc_coefficients


_ROOT = Path(PROJECT_ROOT) / "experiments"
_PORTS = ("ess_charge_mw", "ess_discharge_mw", "tes_charge_mw_th", "tes_discharge_mw_th")
_STATE_PAIRS = (("ess_energy_start_mwh", "ess_energy_end_mwh"),
                ("tes_energy_start_mwh_th", "tes_energy_end_mwh_th"))
_FIELDS = ("it_mw", "fan_mw", "water_pump_mw", "chiller_mw_th")
_WEAR, _RATE, _PRICE, _DT = 21., 9810., 114., 1/12


def _module(rel):
    path = _ROOT / rel
    spec = importlib.util.spec_from_file_location("_pilot_" + path.parent.name + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prefix_only(history, ni, n):
    """The historical wrapper asks for n finite rows; unused tail is artificial."""
    if not 0 < ni < n or len(history) != ni:
        raise ValueError("Pass exactly the executed ni intervals, ending before notice.")
    columns = list(_PORTS) + [x for pair in _STATE_PAIRS for x in pair]
    padded = pd.DataFrame(0., index=range(n), columns=columns)
    padded.iloc[:ni] = history.loc[:, columns].to_numpy()
    for start, end in _STATE_PAIRS:
        padded.loc[ni:, [start, end]] = float(history[end].iloc[-1])
    return padded


def plan(forecast_frame, forecast_caps, tc, model, st, observed_prefix_frame, ni, tariff, event_pairs):
    """Plan no-service/voluntary service with a single frozen forecast and prefix.

    forecast_frame contains actual history then forecast facility components;
    forecast_caps contains pcc_upper_mw plus both held 5-min TES limits.
    event_pairs is {key: (start_bin, stop_bin)}, 12 bins per independent event.
    Returns baseline and events dicts containing rows, q, stats and solver data.
    """
    n = len(forecast_frame)
    if not n == len(forecast_caps) == len(tariff) or st["step_s"] != 300:
        raise ValueError("Mismatched 5-minute forecast/tariff/DOE tables.")
    ph = _prefix_only(observed_prefix_frame, ni, n)
    prices = tariff.price_krw_per_kwh.to_numpy(float)
    cap = forecast_caps.pcc_upper_mw.to_numpy(float)
    charge = forecast_caps.tes_max_charge_mw_th.to_numpy(float)
    discharge = forecast_caps.tes_max_discharge_mw_th.to_numpy(float)
    if any(not np.isfinite(x).all() for x in (prices, cap, charge, discharge)):
        raise ValueError("Non-finite forecast input.")
    inputs = forecast_frame.loc[:, list(_FIELDS)].to_dict("records")
    coeff = marginal_pcc_coefficients(model, st["cop"], tc["pump_mw_per_mw_th"])
    bill = _module("cooling_billing_peak_wear21_v1/run.py")
    peak = _module("cooling_billing_peak_wear21_v1/peak_solver.py")
    firm = _module("cooling_flex_voluntary_heatmap_114_v1/firm_solver.py")
    frozen = _module("cooling_flex_heatmap_14_20_v1/notice.py")
    eligible, all_quarters, _ = bill.billing_intervals(tariff)

    def check(x, y, tol=1e-7):
        np.testing.assert_allclose(x, y, atol=tol, rtol=0)

    def solve_and_validate(envelope):
        with envelope as cert:
            with frozen.frozen_prefix(ph, ni) as notices:
                sol = solve_economic_schedule(
                    inputs, cap, tc, model, st["ess"], dt_h=_DT, cop=st["cop"],
                    initial_ess_soc=st["initial_soc"], terminal_ess_soc=st["terminal_soc"],
                    initial_tes_soc=st["initial_soc"], terminal_tes_soc=st["terminal_soc"],
                    use_ess=True, use_tes=True, prices_krw_per_kwh=prices,
                    degradation_krw_per_kwh=_WEAR, tes_charge_upper_mw_th=charge,
                    tes_discharge_upper_mw_th=discharge, time_limit_s=240)
        if not sol["optimal"] or not all(sol["checks"].values()) or cert["absolute_gap_krw"] > .020001:
            raise RuntimeError(f"Uncertified forecast plan: {sol['status']}, {sol['checks']}, {cert}")
        rows = pd.DataFrame(sol["rows"])
        for c in tariff.columns:
            if c not in rows:
                rows[c] = tariff[c].to_numpy()
        for c in ph.columns:
            check(rows[c].iloc[:ni], ph[c].iloc[:ni])
        for start, end in _STATE_PAIRS:
            check(rows[start].iat[ni], observed_prefix_frame[end].iloc[-1])
        qc, qd = rows.tes_charge_mw_th, rows.tes_discharge_mw_th
        ec, ed = rows.ess_charge_mw, rows.ess_discharge_mw
        check(rows.no_storage_pcc_mw, forecast_frame.pcc_mw.to_numpy())
        rows["pcc_reconstructed_mw"] = (forecast_frame.pcc_mw.to_numpy() + ec - ed
                                        + coeff["increase_mwe_per_mwth"]*qc
                                        - coeff["reduction_mwe_per_mwth"]*qd)
        check(rows.pcc_mw, rows.pcc_reconstructed_mw)
        if "pcc_reconstructed_mw" in observed_prefix_frame:
            check(rows.pcc_mw.iloc[:ni], observed_prefix_frame.pcc_reconstructed_mw)
        p = rows.pcc_reconstructed_mw.to_numpy()
        if np.max(p-cap) > 1e-7 or p.min() < -1e-7:
            raise RuntimeError("Forecast PCC cap verification failed")
        chiller_offset = (qc-qd + tc["pump_mw_per_mw_th"]*(qc+qd)).to_numpy()
        low = forecast_frame.chiller_min_mw_th.to_numpy() + chiller_offset
        high = forecast_frame.chiller_max_mw_th.to_numpy() + chiller_offset
        if low.min() < -1e-7 or high.max() > model["plant"]["chiller_capacity_mw_th"] + 1e-7:
            raise RuntimeError("Forecast held-port thermal limits failed")
        for dev in ("ess", "tes"):
            check(rows[f"{dev}_soc_end"].iloc[-1], st["terminal_soc"])
        stats = bill.statistics(rows, eligible, all_quarters)
        check(stats["meter_peak_mw"], cert["meter_peak_mw"])
        check(stats["variable_krw"], sol["metrics"]["total_cost_krw"], .005)
        stats["basic_charge_krw_conditional"] = _RATE * 1000 * stats["meter_peak_mw"]
        stats["total_cost_krw_conditional"] = stats["variable_krw"] + stats["basic_charge_krw_conditional"]
        return dict(rows=rows, q=0., stats=stats, certificate=cert, prefix=notices,
                    forecast_kernel_checks=sol["checks"],
                    max_forecast_cap_excess_mw=float(np.maximum(p-cap, 0.).max()))

    baseline = solve_and_validate(peak.billing_peak(eligible, 0., _RATE))
    p0 = baseline["rows"].pcc_reconstructed_mw.to_numpy().copy()
    c0 = baseline["stats"]["total_cost_krw_conditional"]
    events = {}
    for key, (j, k) in event_pairs.items():
        if not ni <= j < k <= n or k-j != 12:
            raise ValueError("Pilot events must be independent one-hour future windows.")
        candidate = solve_and_validate(firm.billing_firm_service(
            eligible, 0., _RATE, p0, cap, j, k, 0., 1., _PRICE, _DT))
        q = float(candidate["certificate"]["accepted_mw"])
        delta = candidate["stats"]["total_cost_krw_conditional"] - c0
        revenue = 1000*_DT*(k-j)*q*_PRICE
        check(revenue, candidate["certificate"]["revenue_krw"], .002)
        if q < -1e-7 or q > 1+1e-7 or delta < -.02 or (
                p0[j:k]-candidate["rows"].pcc_reconstructed_mw.to_numpy()[j:k]).min() < q-1e-7:
            raise RuntimeError("Forecast offer validation failed")
        if revenue-delta <= .02:
            # The candidate certificate may describe a numerically tied solution;
            # retain it for audit while the published schedule is nonparticipation.
            candidate = {**baseline, "candidate_certificate": candidate["certificate"]}
            q = delta = revenue = 0.
        candidate.update(q=q, forecast_cost_increment_krw=float(delta),
                         forecast_profit_krw=float(revenue-delta), forecast_revenue_krw=float(revenue))
        events[key] = candidate
    return {"baseline": baseline, "events": events}
