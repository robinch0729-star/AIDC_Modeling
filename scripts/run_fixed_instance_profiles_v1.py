"""Thin entry point for the versioned fixed-instance profile experiment."""
from aidc.common.experiment_runner import run_experiment

if __name__ == "__main__":
    run_experiment("run_fixed_instance_profiles_v1")
