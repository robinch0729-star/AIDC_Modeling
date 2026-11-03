"""Compatibility entry point for experiments/it_transition_diagnosis_v1/run_traffic_bin_diagnostic.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_traffic_bin_diagnostic")
else:
    _implementation = load_experiment_module("run_traffic_bin_diagnostic")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
