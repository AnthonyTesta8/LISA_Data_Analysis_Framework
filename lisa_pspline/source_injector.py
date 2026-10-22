"""Historical injection imports; prefer :mod:`lisa_pspline.mojito` for new code.

The new API requires ``allow_resample=True`` explicitly. This compatibility
module retains the former omission behavior with a visible FutureWarning when
cadences differ, so existing notebooks can migrate without silent changes.
"""

from pathlib import Path
import warnings

import numpy as np

from .config import INSTRUMENT_FS
from .mojito.loader import (_sampling, discover_mohito_noise, discover_mohito_sources)
from .mojito.injection import (InjectionResult, combine_mojito_native,
                              inject_mohito_native)
from .mojito.injection import inject_cross_dataset as _inject_cross_dataset


def inject_cross_dataset(
    source_file: str | Path, noise_x2: np.ndarray, fs: float = INSTRUMENT_FS, *,
    allow_resample: bool | None = None, **kwargs,
) -> InjectionResult:
    """Compatibility wrapper with an explicit warning for legacy resampling.

    Use ``lisa_pspline.mojito.inject_cross_dataset`` for a default that rejects
    cadence mismatches. All selection, scaling and conversion arguments are
    forwarded unchanged to that implementation.
    """
    if allow_resample is None:
        info = _sampling(source_file, kwargs.get('channel', 'tdis/X2'))
        if not np.isclose(info['fs'], fs, rtol=1e-10, atol=0):
            warnings.warn(
                'Legacy implicit resampling is deprecated. Pass allow_resample=True '
                'explicitly, or import from lisa_pspline.mojito to reject cadence mismatches.',
                FutureWarning, stacklevel=2,
            )
        allow_resample = True
    return _inject_cross_dataset(source_file, noise_x2, fs, allow_resample=allow_resample, **kwargs)


__all__ = ['InjectionResult', 'discover_mohito_noise', 'discover_mohito_sources',
           'inject_mohito_native', 'inject_cross_dataset', 'combine_mojito_native']
