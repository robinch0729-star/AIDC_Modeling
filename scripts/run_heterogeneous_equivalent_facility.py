"""Compatibility entry point for experiments/heterogeneous_equivalent_facility_v1/run_heterogeneous_equivalent_facility.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_heterogeneous_equivalent_facility")
else:
    _implementation = load_experiment_module("run_heterogeneous_equivalent_facility")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
