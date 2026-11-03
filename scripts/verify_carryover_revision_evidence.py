"""Compatibility entry point for experiments/carryover_revision_evidence_v1/verify_carryover_revision_evidence.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("verify_carryover_revision_evidence")
else:
    _implementation = load_experiment_module("verify_carryover_revision_evidence")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
