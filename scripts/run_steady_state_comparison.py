"""Compatibility entry point for experiments/steady_state_comparison_v1/run_steady_state_comparison.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_steady_state_comparison")
else:
    _implementation = load_experiment_module("run_steady_state_comparison")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
