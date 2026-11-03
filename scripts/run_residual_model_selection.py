"""Compatibility entry point for experiments/residual_model_selection_v1/run_residual_model_selection.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_residual_model_selection")
else:
    _implementation = load_experiment_module("run_residual_model_selection")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
