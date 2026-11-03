"""Compatibility entry point for experiments/pcc_temperature_conditions_v1/build_pcc_temperature_report.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("build_pcc_temperature_report")
else:
    _implementation = load_experiment_module("build_pcc_temperature_report")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
