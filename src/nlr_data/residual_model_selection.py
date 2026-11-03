"""Compatibility import for aidc.workload.nlr.residual_model_selection; no model implementation lives here."""
from importlib import import_module
import sys

_impl = import_module("aidc.workload.nlr.residual_model_selection")
if __name__ == "__main__":
    if hasattr(_impl, "main"):
        _impl.main()
else:
    sys.modules[__name__] = _impl
