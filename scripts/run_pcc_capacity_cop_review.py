"""Compatibility entry point for experiments/pcc_capacity_cop_review_v1/run_pcc_capacity_cop_review.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_pcc_capacity_cop_review")
else:
    _implementation = load_experiment_module("run_pcc_capacity_cop_review")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
