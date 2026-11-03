"""Compatibility entry point for experiments/time_varying_it_v1/run_time_varying_it.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_time_varying_it")
else:
    _implementation = load_experiment_module("run_time_varying_it")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
