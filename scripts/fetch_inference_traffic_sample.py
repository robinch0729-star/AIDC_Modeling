"""Compatibility entry point for experiments/azure_trace_sample_v1/fetch_inference_traffic_sample.py."""
from aidc.common.experiment_runner import load_experiment_module, run_experiment

if __name__ == "__main__":
    run_experiment("fetch_inference_traffic_sample")
else:
    _implementation = load_experiment_module("fetch_inference_traffic_sample")
    globals().update({name: value for name, value in vars(_implementation).items()
                      if not name.startswith("__")})

    def __getattr__(name):
        return getattr(_implementation, name)
