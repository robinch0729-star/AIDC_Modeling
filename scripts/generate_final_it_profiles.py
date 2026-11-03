"""Compatibility entry point for experiments/final_it_profile_generator_v1/generate_final_it_profiles.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("generate_final_it_profiles")
else:
    _implementation = load_experiment_module("generate_final_it_profiles")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
