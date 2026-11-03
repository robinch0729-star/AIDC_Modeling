"""Compatibility entry point for experiments/workload_aggregation_v2/run_workload_aggregation_v2.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_workload_aggregation_v2")
else:
    _implementation = load_experiment_module("run_workload_aggregation_v2")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
