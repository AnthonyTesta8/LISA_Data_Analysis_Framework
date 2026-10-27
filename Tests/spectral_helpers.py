"""Periodogram calculations for DEMO; settings and plotting stay in the notebook."""

import numpy as np
from scipy.signal import periodogram


def blocked_periodograms(
    x: np.ndarray,
    fs: float,
    *,
    block_size: int,
    edge_trim: int,
    window: str | tuple | np.ndarray,
    center_blocks: bool,
    detrend: str | bool,
    f_min: float,
    f_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return frequencies [Hz] and one-sided block PSDs [Hz**2/Hz].

    Input ``x`` is a real time series in Hz. Trim the requested number of samples
    at each edge, keep complete non-overlapping blocks, optionally subtract each
    block mean, and use SciPy's ``scaling="density"`` normalization. An incomplete
    trailing block is omitted. The input array is never changed.

    ``block_size`` is an exact sample count supplied by the notebook, with no
    hidden length adjustment. The returned PSD array has shape
    ``(number_of_blocks, number_of_frequencies)``; no block averaging is applied.
    ``f_min`` and ``f_max`` select an inclusive frequency band. All preprocessing
    choices belong in the notebook rather than this helper.
    """
    x = np.asarray(x)
    if x.ndim != 1 or not np.isrealobj(x) or not np.isfinite(x).all():
        raise ValueError("x must be a finite, real, one-dimensional time series.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be a positive sampling frequency in Hz.")
    if (
        isinstance(block_size, (bool, np.bool_))
        or not isinstance(block_size, (int, np.integer))
        or block_size < 2
    ):
        raise ValueError("block_size must be an integer of at least two samples.")
    if (
        isinstance(edge_trim, (bool, np.bool_))
        or not isinstance(edge_trim, (int, np.integer))
        or edge_trim < 0
    ):
        raise ValueError("edge_trim must be a nonnegative integer.")
    if not 0 <= f_min < f_max <= fs / 2:
        raise ValueError("Frequency limits must satisfy 0 <= f_min < f_max <= fs / 2.")

    trimmed = x[edge_trim : -edge_trim or None]
    n_blocks = trimmed.size // block_size
    if n_blocks == 0:
        raise ValueError(
            f"Need at least {block_size + 2 * edge_trim:,} samples for one complete "
            f"block with the chosen edge trim; received {x.size:,}."
        )
    blocks = trimmed[: n_blocks * block_size].reshape(n_blocks, block_size)
    if center_blocks:
        blocks = blocks - blocks.mean(axis=1, keepdims=True)
    frequency, psd = periodogram(
        blocks, fs=fs, window=window, detrend=detrend,
        return_onesided=True, scaling="density", axis=1,
    )
    band = (frequency >= f_min) & (frequency <= f_max)
    if not band.any():
        raise ValueError("No periodogram bins fall inside the selected frequency band.")
    return frequency[band], psd[:, band]
