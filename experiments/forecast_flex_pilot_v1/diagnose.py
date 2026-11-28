"""Feasibility witnesses for a forecast-based no-service plan; no cap relaxation."""
import numpy as np


def bounds_diagnostic(frame, table, ctx, ni, times):
    from aidc.facility.tes_flexibility import marginal_pcc_coefficients
    from aidc.coordination.interface.storage_pq import facility_tangent
    tc, st = ctx.tc, ctx.st
    coeff = marginal_pcc_coefficients(ctx.model, st["cop"], tc["pump_mw_per_mw_th"])
    ep = st["ess"]["discharge_limit_mw"]
    thermal = table.tes_max_discharge_mw_th.to_numpy()
    fac = frame.pcc_mw.to_numpy()-coeff["reduction_mwe_per_mwth"]*thermal
    minimum = fac - ep
    caps = table.pcc_upper_mw.to_numpy()
    excess = minimum - caps
    mask = np.flatnonzero(excess > 1e-7)
    _, _, trusted, _ = ctx.evaluators
    def at(i):
        q = float(fac[i]*facility_tangent(ctx.cfg["facility_lagging_pf"]))
        ac = trusted(float(ctx.alpha[i]), float(minimum[i]), q)
        return dict(index=int(i),timestamp=str(times[i]),pre_notice=bool(i<ni),
                    hypothetical_min_pcc_mw=float(minimum[i]), max_ess_discharge_mw=float(ep),
                    max_tes_discharge_mw_th=float(thermal[i]),published_scalar_pcc_cap_mw=float(caps[i]),
                    scalar_shortfall_mw=float(excess[i]), exact_ac_head_at_full_discharge_mva=float(ac["head_s_mva"]),
                    full_discharge_ac_feasible=bool(ac["feasible"]))
    pre = mask[mask < ni]; post = mask[mask >= ni]
    return dict(pointwise_infeasible_prefix_bins=len(pre),pointwise_infeasible_suffix_bins=len(post),
                first_pointwise_conflict=at(mask[0]) if len(mask) else None,
                worst_pointwise_conflict=at(int(np.argmax(excess))) if len(mask) else None,
                all_conflicts=[at(i) for i in mask],
                note="Even ignoring SOC, simultaneous rated ESS and held-thermal TES discharge cannot meet the scalar forecast cap at any listed interval. Realized system violations are a separate question.")

