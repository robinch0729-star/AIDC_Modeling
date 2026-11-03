"""Compatibility entry point for experiments/it_transition_diagnosis_v1/summarize_it_transition_diagnosis.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("summarize_it_transition_diagnosis")
else:
    _implementation = load_experiment_module("summarize_it_transition_diagnosis")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
