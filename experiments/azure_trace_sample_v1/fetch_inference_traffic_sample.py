"""Fetch a bounded first-common-window sample of official Azure arrival traces."""
from aidc.common.paths import PROJECT_ROOT, dataset_root
import argparse
from pathlib import Path
import sys

ROOT = PROJECT_ROOT
from aidc.workload.arrival_trace import prepare_sample

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/raw/azure_inference_sample")
    parser.add_argument("--duration-s", type=float, default=180)
    parser.add_argument("--bin-s", type=float, default=10)
    parser.add_argument("--max-mib-per-service", type=int, default=8)
    args = parser.parse_args()
    print(prepare_sample(args.output_dir, args.duration_s, args.bin_s, args.max_mib_per_service), flush=True)
