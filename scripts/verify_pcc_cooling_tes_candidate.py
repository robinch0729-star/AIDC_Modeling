"""Compatibility entry point for experiments/pcc_cooling_tes_candidate_v1/verify_pcc_cooling_tes_candidate.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("verify_pcc_cooling_tes_candidate")
else:
    _implementation = load_experiment_module("verify_pcc_cooling_tes_candidate")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
