"""Compatibility import for aidc.workload.transition_model_gate; no model implementation lives here."""
from importlib import import_module
import sys

_impl = import_module("aidc.workload.transition_model_gate")
if __name__ == "__main__":
    if hasattr(_impl, "main"):
        _impl.main()
else:
    sys.modules[__name__] = _impl
