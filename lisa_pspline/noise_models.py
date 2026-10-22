"""Compatibility import; implementation lives in instrument_noise.models."""

import sys
from .instrument_noise import models as _implementation

# Preserve legacy imports and patch targets without duplicating the engine.
sys.modules[__name__] = _implementation
