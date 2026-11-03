"""Compatibility entry point for experiments/azure_long_trace_audit_v1/verify_azure_long_trace_audit.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("verify_azure_long_trace_audit")
else:
    _implementation = load_experiment_module("verify_azure_long_trace_audit")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
