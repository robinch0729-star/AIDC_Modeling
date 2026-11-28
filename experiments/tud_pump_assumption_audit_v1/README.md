# TUD pump assumption audit

This isolated study checks behavioral compatibility of the current literature
cooling model's simple load-proportional pump assumption using TUD observations.
It does not change the AIDC model, optimize new coefficients, rerun the grid, or
claim validation of a hydraulic law or the whole AIDC cooling plant.

## Protocol

- Read the original March 2025 workbook; preserve all 744 hourly labels.
- Reproduce the earlier verified grouping: DLR KKR01+04 jointly, Capella KKR02,
  and Alpha+Barnard KKR03. Four IT channels and eight pump channels are used once.
  Grouping follows the supplied source-model topology, not measured loop heat.
- Two predeclared behavioral hypotheses only:
  `constant = mean_reference(pump)` and
  `proportional = mean_reference(pump) * IT / mean_reference(IT)`.
  These use empirical scale normalization, not equipment ratings; no free slope,
  intercept, exponent or operating threshold is optimized.
- Reference/evaluation labels: March 1–12 / 13–18; 1–18 / 19–24; 1–24 / 25–31.
  The 456 evaluation timestamps are disjoint. The month was already inspected in
  earlier work, so this is exploratory chronological evaluation, not a fresh
  confirmatory holdout.
- Context bins use reference-input quartiles; IT bands use reference-input
  tertiles. Retain every context/load cell, including empty ones. Flag cells with
  fewer than 24 observations or fewer than 3 distinct dates. This is descriptive,
  not an IID significance test or identification of causal control actions.
- The internal heat-recovery channel is context only. It is neither total IT
  heat nor the cooling load input. Separate DLR temperatures are retained.
- Report all groups and aggregate predictions, input support exceedances, bias,
  MAE/NMAE, RMSE, R2, normalized gain, level/change correlations and cancellation
  of group errors in the total. A small aggregate error can hide group errors.

## Interpretation

The physical model `P = g H Q / (eta cp deltaT)` is proportional to **cooling
heat** only under constant head, efficiency and water temperature difference.
TUD does not provide matching flow, return temperature, pressure or loop heat,
so IT power is only a proxy. Failure of this empirical hypothesis does not
refute the hydraulic power equation. A better constant prediction does not prove
constant-speed pump operation. Correlation or heat-context effects do not imply
controllable flexibility.

No resampling, hourly energy integration, negative-value clipping or inferred
on/off cleaning is performed. Temperature/heat labels are contemporaneous
diagnostics and not assumed known future controller inputs. Absolute power,
35-degree loop temperatures, fitted relationships and reference ratios are not
transplanted to the synthetic AIDC.

## Reproduce

Run from the repository root with bundled scientific Python:

```powershell
& 'C:/Users/Myungsuk/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' -B experiments/tud_pump_assumption_audit_v1/run.py
& 'D:/DC_modeling/NLR_dataset/.venv/Scripts/python.exe' -m pytest experiments/tud_pump_assumption_audit_v1/test_analysis.py -q -p no:cacheprovider
```

The study refuses to overwrite a completed `audit.json`; use a new version for
a changed protocol. `report.py` reads the outputs to create the report/figures.
All output CSVs, summary/audit JSONs and the config snapshot are under
`outputs/tud_pump_assumption_audit_v1/`. Raw workbook and existing model/result
hashes are verified before and after the analysis.

The records in `predictions.csv` use kW for pump power and MW for IT power;
`gain = (pump/pump_ref)/(IT/IT_ref)` is dimensionless. `total` predictions are the
sum of group-specific predictions, not a direct total-IT fit. Its `gain` is a
descriptive aggregate ratio, not a group-invariant prediction coefficient.

Source provenance and limitations are in `config.json`, `config_snapshot.json`
and `audit.json`. Current model references [46]/[50] describe engineering inputs
and pump modeling choices; the TUD audit does not import their absolute values
into the measured facility.
