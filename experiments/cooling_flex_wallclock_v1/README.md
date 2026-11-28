# Domestic wall-clock firm flexibility

Keep the source trace, physical inputs, previously validated 5-minute joint P/Q envelope and adopted storage constraints. Use the **new wall-clock economic dispatch** as the no-payment counterfactual. The representation of original UTC time is retained separately; the simulated Korean clock uses the same hour and minute on the tariff calendar.

1. On the verified nominal 32 MVA economic schedule, rank all 1,427 consecutive one-hour windows by mean upstream apparent-power headroom. Freeze the lowest; break ties within 1e-10 MVA using the earliest. Ranking does not use service prices or response feasibility.
2. At each supply limit, freeze its own nominal schedule. Require an additional PCC import reduction in every one of the 12 bins of the same hour. Solve the same full-horizon MILP including preparation, replenishment and terminal 50% SOC. No activation payment is included. Compare 0.5 MW at all three limits; also 0.25 and 0.75 MW at 32 MVA.
3. Independently settle delivery, replay storage and PCC P/Q, evaluate AC power flow in all 1,438 intervals, then recover incremental cost and price floor from saved 5-minute schedules. Credit is capped per interval. A certified infeasible case has no delivered energy or price. A near-zero additional cost means there is an alternative near-equivalent schedule; it is not a recommended market price. No claim is made about a stochastic request process, actual operator request, reserve reservation price, or Korean data-centre observations.

Run after the wall-clock nominal economic references have passed their audits:

```powershell
.venv-grid/Scripts/python.exe experiments/cooling_flex_wallclock_v1/run.py
.venv-grid/Scripts/python.exe experiments/cooling_flex_wallclock_v1/run.py --collect-only
```

Configuration: `configs/cooling_flex_wallclock_v1.json`. Outputs: `outputs/cooling_flex_wallclock_v1/`. `event.json` and `baseline_window_ranking.csv` document event selection; `comparison.json`, `comparison.csv` and `report_ko.html` summarize cases. Case directories contain solver certificates and input hashes; feasible cases additionally have full schedules, event intervals and audit diagnostics. Old event indices, local timestamps, cost targets and solutions are not used. The audited implementation of the previous event settlement and AC replay is reused; the wall-clock entry point pins the new event and the new nominal baseline rather than the previous experiment.
