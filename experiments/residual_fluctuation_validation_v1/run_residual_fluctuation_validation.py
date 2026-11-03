"""Run PL40-derived validation diagnostics without opening test signals."""
from aidc.common.paths import PROJECT_ROOT, dataset_root
import argparse
import json
from pathlib import Path
import sys

ROOT = PROJECT_ROOT
from aidc.workload.nlr.residual_fluctuation_validation import run_fluctuation_validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--horizon-s", type=float, default=180.0)
    parser.add_argument("--lambda-siw", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    result = run_fluctuation_validation(
        ROOT, draws=args.draws, seeds=args.seeds, horizon_s=args.horizon_s,
        lambda_siw=args.lambda_siw, output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))

