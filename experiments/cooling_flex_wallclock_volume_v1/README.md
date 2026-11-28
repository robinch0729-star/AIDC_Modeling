# 32 MVA fixed-hour, firm PCC reduction: operating-cost sweep

The 32 MVA grid, May 2026 tariff, 1,438 five-minute bins, no-service
economically optimal baseline, and the previously chosen 14:05–15:05 KST
May 12 event are frozen. The **only physical experiment input** that varies
is the additional reduction in *every* one of the twelve event intervals.
The experiment does not test forecast uncertainty or other event hours.

From the repository root, in the project's grid environment:

```powershell
./.venv-grid/Scripts/python.exe experiments/cooling_flex_wallclock_volume_v1/run.py 1 1.25 1.06 1.07
./.venv-grid/Scripts/python.exe experiments/cooling_flex_wallclock_volume_v1/collect.py
```

The quarter-MW sweep extends previously audited 0.25, 0.50 and 0.75 MW
results, stops at the first infeasible coarse request, and checks both sides
of the boundary on a 0.01 MW grid. Existing 0.25–0.75 MW outputs are reused
without editing them. Global MILP bound and fixed-binary numerical polishing
are recorded separately for each new feasible point; prohibiting simultaneous
charge/discharge, storage-energy limits, initial/terminal SOC, and the AC
verification tolerance are unchanged. Mathematical infeasibility is not
reported for time limits or errors; only solver status 2 qualifies.

Outputs: `outputs/cooling_flex_wallclock_volume_v1/comparison.json` and
`comparison.csv`; per-case 5-minute AC/schedule files and contiguous event
rows are stored only for delivered requests. `block_increment_krw_per_kwh`
is the unrounded full-horizon cost difference divided by *additional*
credited energy versus the previous feasible level (zero cost at zero request).
The price is not a market price, remuneration, or realized profit.
