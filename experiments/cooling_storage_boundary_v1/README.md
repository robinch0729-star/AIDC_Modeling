# Storage required under the revised cooling model

Question: Which *tested* upstream MVA limits need no storage, one resource, or both?
Use the literature-based cooling baseline from the previous study, the same 1,438
five-minute inputs, the peak-preserved background, and the same ESS/TES ratings.
Do not apply the previous cooling model's scenario labels to these cases.

## Reproduction

Run from the repository root using the grid Python environment for the AC and MILP
stages. No new data download is needed. Historical 32.5/30 MVA cap outputs and the
40 MVA no-storage baseline are read unchanged from `outputs/cooling_pcc_limits_v1`.

```powershell
$py = '.\.venv-grid\Scripts\python.exe'
$study = 'experiments/cooling_storage_boundary_v1'
$out = 'outputs/cooling_storage_boundary_v1'
& $py -X utf8 -B "$study/caps.py" 32 31.5 31 30.5
& $py -X utf8 -B "$study/physical_screen.py"
foreach ($h in 32.5,32,31.5,31,30.5,30) {
    $cap = if ($h -in 32.5,30) { 'outputs/cooling_pcc_limits_v1' } else { "$out/caps" }
    & $py -X utf8 -B "$study/schedule.py" --cap-root $cap --head $h --out "$out/dispatch/head_$h"
}
& $py -X utf8 -B "$study/report.py"
```

The plot requires matplotlib and a Korean font (Malgun Gothic on the study host).
The phase-2 kernel `bounded_ess_tes_scheduler.py` is versioned separately:
the historical scheduler's bytes are frozen by a previous experiment. The versioned
kernel adds per-period thermal charge and discharge ceilings. Tests guard the
relationship between the versions. No global settings or source rating were changed.

## Reading the results

- Finished scheduling results are under `dispatch/head_X/`. The early engineering runs
  under `schedules/`, if present, are not inputs to the report and must not be used as
  the final results. The final report requires complete per-case output manifests.
- ESS-only uses the exported fixed-facility-Q upper import limits; TES-only and joint
  operation share the conservative upper-Q limits. The 10-second extrema restrict
  five-minute held thermal commands. Grid checks are five-minute AC operating points.
- A verified schedule must satisfy storage state/port limits, recharge and endpoint
  conditions, the PCC cap, and an independent full-interval actual-P/Q AC replay.
  Cost, speculative incentives and price forecasting do not enter this experiment.
- An infeasible scalar-cap model alone is not an unrestricted AC impossibility proof.
  A separate radial-network lower bound in `physical_screen` certifies the impossibility
  labels used in the report. The full-discharge screen is not itself a schedule.
- Equipment and demand are fixed. Results identify representative scenarios on a
  0.5 MVA test grid, not the exact breakpoints, an equipment nameplate, or statistical
  confidence that these labels apply to other workloads.
