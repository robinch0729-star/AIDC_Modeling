"""Compatibility entry point for experiments/it_5min_operating_baseline_v1/verify_it_operating_baseline.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("verify_it_operating_baseline")
else:
    _implementation = load_experiment_module("verify_it_operating_baseline")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
