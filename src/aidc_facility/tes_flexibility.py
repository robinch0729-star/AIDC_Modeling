"""Compatibility import for aidc.facility.tes_flexibility; no model implementation lives here."""
from importlib import import_module
import sys

_impl = import_module("aidc.facility.tes_flexibility")
if __name__ == "__main__":
    if hasattr(_impl, "main"):
        _impl.main()
else:
    sys.modules[__name__] = _impl
