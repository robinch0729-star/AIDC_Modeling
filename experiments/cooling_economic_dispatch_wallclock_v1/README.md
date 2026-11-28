# Domestic wall-clock economic dispatch, 5-minute bins

Clock treatment only changes the tariff signal. The original UTC chronology and validated SimBench/workload pairing remain intact. The `tariff_timestamp_kst` column denotes a synthetic study date, not the time of a corresponding Korean observation. No flexibility payment or export is included here. The comparator is the feasible, minimum-import-energy joint schedule (repriced using nominal wear and the **same new clock** as the optimized schedule); it is **not** the no-storage load or the former clock's economic optimum.

The shared economic configuration fixes USD/KRW at **1,400 KRW per USD** for all scenarios, independently of the observation dates and the tariff calendar. With the existing pack-cost and lifetime assumptions, nominal wear is 25.9259 KRW per discharged AC kWh. Earlier results at 1,488.396 KRW/USD (27.5629 KRW/kWh) are historical: new dispatch and flexibility results require a new economic baseline, not just a currency relabeling.

From the repository root:

```powershell
.venv-grid/Scripts/python.exe -m pytest -q experiments/cooling_economic_dispatch_wallclock_v1/test_wallclock.py
.venv-grid/Scripts/python.exe experiments/cooling_economic_dispatch_wallclock_v1/run_all.py
```

Outputs: `outputs/cooling_economic_dispatch_wallclock_v1/cost_comparison.csv` and `head_{head}/{case}/` schedules, audit, manifests and clock checks. The unchanged economic engine is imported from `experiments/cooling_economic_dispatch_v1`; the original experiment and its outputs are not overwritten.

The default 40 MVA nominal HiGHS result reached an optimum but was originally rejected by the existing strict charge/discharge-sign replay. This candidate is never reported as feasible. The explicit reproducible `refined.py` step fixes the optimum's integer modes and inactive ports, re-solves its continuous subproblem, checks the resulting bill against the global MILP dual within 0.01 KRW, and retains all original constraints and operational/AC audits. The accepted run records `numerical_refinement.json` and `run_manifest.json`. The original rejected diagnostic, if present, is retained separately in the 40 MVA nominal results.
