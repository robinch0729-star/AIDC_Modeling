"""Compatibility entry point for experiments/tes_flexibility_assessment_v1/run_tes_flexibility_assessment.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_tes_flexibility_assessment")
else:
    _implementation = load_experiment_module("run_tes_flexibility_assessment")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
