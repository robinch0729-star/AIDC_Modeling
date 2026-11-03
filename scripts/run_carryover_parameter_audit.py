"""Compatibility entry point for experiments/carryover_parameter_audit_v1/run_carryover_parameter_audit.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_carryover_parameter_audit")
else:
    _implementation = load_experiment_module("run_carryover_parameter_audit")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
