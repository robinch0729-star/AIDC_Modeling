"""Compatibility entry point for experiments/ess_tes_pcc_scheduling_v3_eta90/plot_v9_followup_latest.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("plot_v9_followup_latest")
else:
    _implementation = load_experiment_module("plot_v9_followup_latest")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
