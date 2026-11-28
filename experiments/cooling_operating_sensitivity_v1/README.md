# Cooling operating-input sensitivity

This study preserves the existing literature cooling baseline and changes only
explicitly sourced operating/design inputs in independent case snapshots. It
does not fit TUD measurements, modify current source/config files, run grid
power flow, or optimize storage dispatch.

## Reproduce

Run from the project root with the bundled Python runtime and the project's
`src` directory on `PYTHONPATH`, or use an environment where `aidc` is installed:

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
& 'C:\Users\Myungsuk\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -B experiments/cooling_operating_sensitivity_v1/run.py
```

The runner refuses to overwrite a completed root `summary.json`. Changed
parameters after completion require a new study version. A failed incomplete
run may be rerun in this experiment's own output directory. No old study is
overwritten. Focused tests are in `test_analysis.py`.

## Checks and outputs

- Read the same 1-second IT trace; average into 10-second inputs and regenerate
  the full no-storage facility model. Aggregate to the same 1,438 five-minute
  intervals. The unchanged case reproduces prior 10-second and 5-minute data.
- Recalculate fan/pump cached coefficients from their stated physical inputs.
  Electrical/thermal balance, room temperature, chiller capacity, unmet
  cooling control demand and fan reference-flow range are checked separately.
  A finite numerical result is not automatically a usable facility case.
- Calculate conditional TES power relief and charging headroom. Charge bounds
  use each five-minute interval's maximum 10-second chiller heat; discharge
  bounds use its minimum. These screens exclude SOC, duration, recharge and
  grid limits.
- At the same baseline-peak interval in every case, request one hour of rated
  3 MWth TES discharge followed by charging back to the initial 50% SOC. The
  idle-storage counterfactual uses the same horizon and restores its own
  standby losses. Independently check states, port exclusivity, ratings,
  electrical reconstruction and 10-second held-command thermal bounds.
  This episode is a conditional facility test, not an optimized or grid-safe
  schedule. ESS equipment is held fixed but is not dispatched in this test.
- All source/config and earlier literature/TUD study files are hashed before
  and after. Source PDFs and the previous TUD audit are included. Existing
  grids and their feasibility labels are not changed or extrapolated.

Outputs are in `outputs/cooling_operating_sensitivity_v1`. Each case contains
the full configuration, 10-second arrays, five-minute profiles, TES screens,
episode rows and audit summary. Root summaries and manifests support the
separate Korean report. CSVs are derived scientific intermediates, not edits
to any measured workbook.

The fan SFP/air-temperature difference and pump head/efficiency are held
fixed. Literature deltaT substitutions do not prove that the same installed
coil, pump, chiller or TES outlet can deliver those conditions. The reduced
energy TES retains its original 10 MWhth / 3 MWth ratings across cases.
