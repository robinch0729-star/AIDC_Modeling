"""Compatibility entry point for experiments/azure_long_trace_audit_v1/summarize_azure_long_trace.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("summarize_azure_long_trace")
else:
    _implementation = load_experiment_module("summarize_azure_long_trace")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
