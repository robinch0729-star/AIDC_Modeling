"""Compatibility import for aidc.workload.models.steady_state_models; no model implementation lives here."""
from importlib import import_module
import sys

_impl = import_module("aidc.workload.models.steady_state_models")
if __name__ == "__main__":
    if hasattr(_impl, "main"):
        _impl.main()
else:
    sys.modules[__name__] = _impl
