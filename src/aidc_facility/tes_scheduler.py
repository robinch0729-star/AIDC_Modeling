"""Compatibility import for :mod:`aidc.coordination.aidc.tes_scheduler`."""

import sys
from aidc.coordination.aidc import tes_scheduler as _implementation

sys.modules[__name__] = _implementation
