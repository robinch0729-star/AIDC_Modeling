"""Compatibility import for :mod:`aidc.coordination.aidc.ess_tes_scheduler`."""

import sys
from aidc.coordination.aidc import ess_tes_scheduler as _implementation

sys.modules[__name__] = _implementation
