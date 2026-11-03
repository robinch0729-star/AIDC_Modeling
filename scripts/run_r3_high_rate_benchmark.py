"""Compatibility entry point for experiments/r3_high_rate_benchmark_v1/run_r3_high_rate_benchmark.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_r3_high_rate_benchmark")
else:
    _implementation = load_experiment_module("run_r3_high_rate_benchmark")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
