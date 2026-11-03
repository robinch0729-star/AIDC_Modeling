"""Compatibility entry point for experiments/facility_arrival_scaling_v1/verify_facility_arrival_scaling.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("verify_facility_arrival_scaling")
else:
    _implementation = load_experiment_module("verify_facility_arrival_scaling")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
