"""Independent official Mojito NOISE loading, preserving native Hz values."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PRODUCTION_DURATION
from .loader import MojitoDataset, TimeSegment, discover_mohito_noise


@dataclass(frozen=True)
class MohitoNoiseData:
    """Native X2 [Hz] and elapsed seconds with original sampling provenance."""

    time: np.ndarray
    x2: np.ndarray
    fs: float
    path: Path
    metadata: dict[str, Any]

    @property
    def dt(self) -> float:
        """Native sample interval [s]."""
        return 1.0 / self.fs

    @property
    def duration(self) -> float:
        """Elapsed seconds between loaded first and last samples."""
        return float(self.time[-1] - self.time[0])

    @property
    def metadata_summary(self) -> dict[str, Any]:
        """Copy sampling and native-unit provenance."""
        return dict(self.metadata)


def load_mohito_noise(
    noise_file: str | Path | None = None,
    duration: float = PRODUCTION_DURATION,
) -> MohitoNoiseData:
    """Read the first requested duration [s] of official NOISE, without scaling.

    ``duration`` includes its final timestamp: the slice contains
    ``floor(duration * fs) + 1`` samples. The default is half a Julian year.
    For arbitrary half-open or absolute windows use ``MojitoDataset.read``.
    No source catalogue, resampling, conversion or source injection is used.
    """
    try:
        duration = float(duration)
    except (TypeError, ValueError) as exc:
        raise ValueError("duration must be finite and positive [s].") from exc
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive [s].")
    dataset = MojitoDataset(discover_mohito_noise() if noise_file is None else noise_file)
    info = dataset.sampling()
    sample_count_float = duration * info["fs"]
    if not np.isfinite(sample_count_float):
        raise ValueError("duration and fs produce an invalid requested sample count.")
    sample_count = int(np.floor(sample_count_float)) + 1
    selected = dataset.read(TimeSegment.samples(0, sample_count))
    metadata = {**selected.metadata, "channel": "tdis/X2",
                "requested_duration_seconds": duration, "segment_selection": "file_start"}
    return MohitoNoiseData(selected.time, selected.x2, selected.fs, dataset.path, metadata)
