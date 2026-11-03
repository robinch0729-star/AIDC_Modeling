"""Compatibility entry point for experiments/nlr_processing_diagnostic_v1/verify_nlr_processing_diagnostic.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("verify_nlr_processing_diagnostic")
else:
    _implementation = load_experiment_module("verify_nlr_processing_diagnostic")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
