"""Compatibility import for aidc.workload.nlr.final_it_profile_generator; no model implementation lives here."""
from importlib import import_module
import sys

_impl = import_module("aidc.workload.nlr.final_it_profile_generator")
if __name__ == "__main__":
    if hasattr(_impl, "main"):
        _impl.main()
else:
    sys.modules[__name__] = _impl
