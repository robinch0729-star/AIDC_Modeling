"""Compatibility import for aidc.workload.nlr.residual_fluctuation_validation; no model implementation lives here."""
from importlib import import_module
import sys

_impl = import_module("aidc.workload.nlr.residual_fluctuation_validation")
if __name__ == "__main__":
    if hasattr(_impl, "main"):
        _impl.main()
else:
    sys.modules[__name__] = _impl
