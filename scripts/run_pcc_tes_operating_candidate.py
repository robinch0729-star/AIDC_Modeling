"""Compatibility entry point for experiments/pcc_tes_operating_candidate_v1/run_pcc_tes_operating_candidate.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_pcc_tes_operating_candidate")
else:
    _implementation = load_experiment_module("run_pcc_tes_operating_candidate")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
