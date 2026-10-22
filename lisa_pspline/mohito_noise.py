"""Compatibility imports for the :mod:`lisa_pspline.mojito.noise` module."""

from pathlib import Path

from .config import PRODUCTION_DURATION
from .mojito.loader import discover_mohito_noise
from .mojito.noise import MohitoNoiseData
from .mojito.noise import load_mohito_noise as _load_mohito_noise


def load_mohito_noise(
    noise_file: str | Path | None = None, duration: float = PRODUCTION_DURATION,
) -> MohitoNoiseData:
    """Load native NOISE with the historical inclusive-duration/discovery API."""
    return _load_mohito_noise(discover_mohito_noise() if noise_file is None else noise_file, duration)


__all__ = ["MohitoNoiseData", "load_mohito_noise", "discover_mohito_noise"]
