"""Compatibility entry point for saved temporal-scenario verification."""
from aidc.common.experiment_runner import run_experiment

if __name__ == "__main__":
    run_experiment("verify_time_weighted_profiles_v1")
