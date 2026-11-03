# Existing offline scheduling contract

This documents the current calculation boundary; it does not add network-based
DSO envelope allocation, communication, rolling control, or HIL capability.

- `base_rows`: one baseline facility row per scheduling interval. IT and fan/water
  pump powers use MW; `chiller_mw_th` is the frozen thermal service in MWth.
- `pcc_upper_mw`: exogenous upper import power in MW, one value per interval.
  Current experiments provide synthetic caps. Grid assessment replays results;
  it does not yet feed a network-derived cap back into this scheduler.
- `dt_h`: interval length in hours (current baseline: 5/60 h). Arrays have N
  interval power values; storage energy state arrays have N+1 boundary values.
- PCC power is positive for import. The cap applies to interval-average power,
  not instantaneous electrical transients or grid-code compliance.
- ESS charge and discharge are separate nonnegative AC power magnitudes in MW,
  referred to the PCC. Charge increases import; discharge reduces import.
  ESS state is MWh. Efficiencies already cover the modeled effective pathway;
  no second UPS/transformer loss is applied to these ports.
- TES charge and discharge are separate nonnegative thermal powers in MWth.
  TES state is MWhth of stored cooling energy, not electrical energy or waste
  heat generation. The frozen cooling/PCC coefficients convert these powers
  into the change in electricity demand, including modeled pump/loss effects.
- SOC is dimensionless energy/capacity, not percent. Initial and terminal SOC
  are explicit constraints; disabled devices are absent rather than idle.
- The planning objective remains total imported MWh with perfect foresight.
  The detailed mixed-tank model is not a new dynamic verification plant.

The callable API and returned dictionary fields remain in `tes_scheduler.py`
and `ess_tes_scheduler.py`; this refactor does not change their equations,
constraints, parameter values, or solver settings.

## Conditional grid-boundary extension — 2026-10-27

`coordination.dso.pcc_limits.calculate_pcc_limits` now returns deterministic
single-PCC AC boundaries. It does not yet feed them to a new storage schedule.

- Time stamps are timezone-aware interval starts, strictly separated by `step_s`.
- `pcc_upper_mw` is the feasible side of a numerical boundary bracket, in MW.
- Every series carries its `reactive_policy`. The first study uses
  `Q = P * tan(acos(0.98))` for growth of a facility without ESS adjustments.
  This is a slice through the P-Q feasible set, not a complete P-Q envelope.
- In the existing facility model ESS Q is zero. Actual scheduled net import
  must instead use `Q = (P_net - P_ESS_charge + P_ESS_discharge) * tan(acos(pf))`.
  A fixed-facility-PF boundary must NOT silently become a fixed-net-PF dispatch
  constraint. `scheduler_ready=false` explicitly blocks that interpretation.
- `bounded` has a usable conditional boundary; `origin_infeasible`,
  `origin_unresolved`, `nonprefix_or_unresolved_scan`, `unresolved_boundary`,
  and `search_upper_reached` retain a null `pcc_upper_mw`. A separately stored
  verified lower bound is not a physical maximum. Never fill null caps with zero.
- Constraint names and first-infeasible diagnostics identify the observed
  limiting mechanism. Numerical nonconvergence is unresolved, not collapse.
- Coarse feasible-prefix checks plus bisection are local numerical evidence,
  not global monotonicity or robust-feasibility proofs.
- Source/reference configs and hashes accompany exports. Storage SOC,
  duration, forecast uncertainty and multi-customer allocation are outside this
  boundary calculation and remain separate planning/validation responsibilities.
