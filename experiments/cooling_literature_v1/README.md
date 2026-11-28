# Literature-grounded cooling revision

Status: new engineering scenario for continued research. The former cooling
baseline is retained for reproduction, not adjusted to match the new results.
This study does **not** claim measured accuracy for a real AIDC.

## Model and data

- IT input: unchanged NLR–Azure five-day trace, 1,438 five-minute intervals.
- Facility: `configs/pcc_cooling_literature_v1.json`, with parameter provenance.
- CRAH fan: reference airflow/SFP and a cubic variable-flow curve.
- Chilled/condenser water pumps: heat-to-flow balance and hydraulic power.
- Constant COP, cooling-tower proxy, TES pump coefficient, equipment sizes,
  room thermal boundary and other unmeasured assumptions remain identified.
- TUD: measured pump-scale comparison and a separate chronological ambient
  scenario. No new regression, calibration to its pump ratio, or transfer of
  its warm-water temperatures to the AIDC chilled-water/TES model.
- Active storage abstraction: 1 MW / 4 MWh ESS and 3 MWth / 10 MWhth energy TES.
  Legacy mixed-tank geometry fields are inactive in the regenerated baseline.

## Reproduce (from project root)

1. Bundled analysis Python: `experiments/cooling_literature_v1/extract_tud.py`.
2. NLR Python environment: `experiments/cooling_literature_v1/run.py`.
3. Grid environment: `experiments/cooling_literature_v1/grid_revalidate.py --heads 40 32.5 30 29.5`.
4. NLR Python environment: `experiments/cooling_literature_v1/report.py`.

Model and grid runners reject inconsistent inputs and avoid overwriting the
old study. The baseline runner refuses to overwrite its completed version.
Use a new study version for changed parameters. The grid runner resumes only
when its code/input signature still matches. Read the generated summary and
verification records before citing a feasibility conclusion.

## Outputs

`outputs/cooling_literature_v1/` contains the regenerated 10-second and 5-minute
baseline, original-model reproduction, TUD indirect analysis, figures, Korean
HTML report, summary JSON and grid results. All outputs are derived data and
remain excluded from Git by the existing repository rules. Original TUD
workbook and literature files are not modified.

ESS-only uses its fixed facility-Q limits. Joint operation uses a sampled
conservative Q envelope. All accepted schedules must pass independent energy,
port, SOC and cooling-capacity checks and actual-P/Q AC replay at every interval.
Rated-max discharge screens ignore SOC, recharge and duration; they are not
executable schedules. An infeasible conservative-cap optimization alone is
not proof of physical infeasibility.

Supply limits are study assumptions, not transformer nameplate data. New
cooling demand can change the earlier 30/29.5 MVA classifications. No model
parameter or IT scaling is changed to preserve those classifications.

## New references

Paper-list entries [46]–[51] and their original URLs, content hashes and page
counts are recorded in the workspace's
`outputs/cooling_reference_additions_20261104/reference_manifest.json`.
[46] is a historical 2014 reference model, not a universal modern AIDC design.
[48] is a manufacturer training document retained for local reference, not for
public redistribution. [50]–[51] are HTML EnergyPlus documentation from the Big
Ladder mirror, not journal articles or falsely renamed PDFs.
