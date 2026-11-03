"""Compatibility import for aidc.workload.time_varying_it; no model implementation lives here."""
from importlib import import_module
import sys

_impl = import_module("aidc.workload.time_varying_it")
if __name__ == "__main__":
    if hasattr(_impl, "main"):
        _impl.main()
else:
    sys.modules[__name__] = _impl
