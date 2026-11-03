"""Compatibility entry point for experiments/grid_connection_screen_v1/report_distribution_connection_v1.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("report_distribution_connection_v1")
else:
    _implementation = load_experiment_module("report_distribution_connection_v1")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
