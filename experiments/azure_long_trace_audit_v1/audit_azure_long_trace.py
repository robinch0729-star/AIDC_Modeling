"""Audit the full official Azure trace download; no model/scaling changes."""
from aidc.common.paths import PROJECT_ROOT, dataset_root
import argparse
from pathlib import Path
import sys

ROOT = PROJECT_ROOT
from aidc.workload.azure_trace_audit import run_audit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/azure_inference_2024_full")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/azure_long_trace_audit_v1")
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()
    run_audit(args.raw_dir, args.output_dir, args.chunksize)
