"""Compatibility entry point for experiments/ess_tes_pcc_scheduling_v2_4mwh/run_ess_tes_4mwh.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("run_ess_tes_4mwh")
else:
    _implementation = load_experiment_module("run_ess_tes_4mwh")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
