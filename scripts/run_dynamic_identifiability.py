"""Compatibility entry point for experiments/dynamic_identifiability_v1/run_dynamic_identifiability.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_dynamic_identifiability")
else:
    _implementation = load_experiment_module("run_dynamic_identifiability")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
