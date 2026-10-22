"""Configurable blocked periodograms, independent of the simulation backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from scipy.signal import periodogram

from ..config import (
    CENTER_PERIOD_BLOCKS,
    EDGE_TRIM,
    INSTRUMENT_FS,
    PERIODOGRAM_BLOCK_DAYS,
    PERIODOGRAM_WINDOW,
    PSD_FMAX,
    PSD_FMIN,
)


@dataclass(frozen=True)
class BlockedPeriodogramResult:
    """Spectra on one shared frequency grid, with sample accounting.

    ``blocks`` has shape ``(n_blocks, n_frequencies)`` and ``mean`` is its
    arithmetic mean over blocks. ``samples_dropped`` counts the incomplete tail
    after removing ``edge_trim`` samples at each end; it excludes those edges.
    PSD values retain the input time series' unit convention, with density
    scaling per Hz. No conversion to fractional frequency is applied.
    """

    freq: np.ndarray
    blocks: np.ndarray
    mean: np.ndarray
    fs: float
    block_size: int
    block_days: float
    edge_trim: int
    samples_input: int
    samples_used: int
    samples_dropped: int
    window: str | tuple[str, float] | np.ndarray
    center_blocks: bool
    detrend: Literal[False, "constant", "linear"] | Callable = False
    block_sample_adjustment: int = 4
    block_length_convention: str = "round(block_days * 86400 * fs) - 4"

    @property
    def n_blocks(self) -> int:
        """Number of complete time-domain blocks in the Whittle input."""
        return self.blocks.shape[0]

    @property
    def metadata(self) -> dict[str, Any]:
        """Return settings needed to reproduce the Fourier grid and scaling."""
        return {
            "fs": self.fs,
            "block_days": self.block_days,
            "block_size": self.block_size,
            "n_blocks": self.n_blocks,
            "edge_trim": self.edge_trim,
            "samples_input": self.samples_input,
            "samples_used": self.samples_used,
            "samples_dropped": self.samples_dropped,
            "window": self.window,
            "center_blocks": self.center_blocks,
            "scaling": "density",
            "detrend": self.detrend if not callable(self.detrend) else repr(self.detrend),
            "return_onesided": True,
            "block_length_convention": self.block_length_convention,
            "block_sample_adjustment": self.block_sample_adjustment,
            "includes_dc": bool(self.freq[0] == 0),
            "includes_nyquist": bool(self.block_size % 2 == 0 and self.freq[-1] == self.fs / 2),
        }


def compute_blocked_periodograms(
    time_series: np.ndarray,
    fs: float = INSTRUMENT_FS,
    block_days: float | None = None,
    edge_trim: int = EDGE_TRIM,
    f_min: float = PSD_FMIN,
    f_max: float = PSD_FMAX,
    window: str | tuple[str, float] | np.ndarray = PERIODOGRAM_WINDOW,
    center_blocks: bool = CENTER_PERIOD_BLOCKS,
    *,
    block_size: int | None = None,
    detrend: Literal[False, "constant", "linear"] | Callable = False,
    reproduction: bool = True,
) -> BlockedPeriodogramResult:
    """Compute one-sided blocked density spectra with explicit preprocessing.

    Trim both edges, keep complete blocks, optionally subtract each block mean,
    and apply :func:`scipy.signal.periodogram` with the requested detrending and
    ``scaling="density"``. The inclusive frequency band is applied last. All
    block spectra should be passed to the estimator to retain the likelihood's
    block-count weighting; plotting their mean or one block does not alter them.

    The released reproduction uses four fewer samples than a nominal five-day
    block: ``round(block_days * 86400 * fs) - 4``. At 0.4 Hz this is 172,796
    samples. This remains the default for existing research results. Set
    ``reproduction=False`` for the rounded nominal duration, or pass an exact
    ``block_size``. Neither choice applies a hidden four-sample adjustment.

    Parameters
    ----------
    time_series : numpy.ndarray
        Finite, real, one-dimensional samples from any source.
    fs : float
        Positive sampling frequency in Hz.
    block_days : float
        Nominal duration in days. Defaults to the configured five days when
        neither duration nor sample count is supplied. Cannot be supplied along
        with ``block_size``. In exact-sample mode, the result's ``block_days``
        records the actual duration ``block_size / fs / 86400``.
    edge_trim : int
        Nonnegative number of samples removed at each end; zero is supported.
    f_min, f_max : float
        Inclusive band limits in Hz, between zero and the Nyquist frequency.
    window : str, tuple, or numpy.ndarray
        SciPy window specification; an explicit array must match ``block_size``.
    center_blocks : bool
        Subtract each block's mean before windowing when true.
    block_size : int or None
        Exact number of samples in each block, at least two.
    detrend : False, "constant", "linear", or callable
        SciPy detrending applied after optional centering. Defaults to False,
        preserving the original reproduction. A callable follows SciPy's array
        convention, operating on the final sample axis of the block matrix.
    reproduction : bool
        Apply the historical four-sample adjustment in duration mode only.

    Returns
    -------
    BlockedPeriodogramResult
        Frequency grid, all block spectra, mean spectrum, and processing metadata.

    Raises
    ------
    ValueError
        If inputs are invalid, no complete block remains, or the band has no bins.

    Notes
    -----
    DC and (for an even block length) Nyquist bins are retained when included in
    the requested band. SciPy does not double those two one-sided endpoints.
    The preserved spline sampler requires strictly positive frequencies and
    excludes the first and last supplied bins in its likelihood. Select a
    positive band for fitting; no additional endpoint manipulation happens here.
    """
    raw = np.asarray(time_series)
    if raw.ndim != 1 or raw.size == 0 or np.iscomplexobj(raw):
        raise ValueError("time_series must be a nonempty, real, one-dimensional array.")
    x = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("time_series must contain only finite samples.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be finite and strictly positive.")
    if not isinstance(reproduction, (bool, np.bool_)):
        raise ValueError("reproduction must be boolean.")
    if block_size is not None and block_days is not None:
        raise ValueError("Supply either block_size or block_days, not both.")
    if block_size is not None:
        if (
            isinstance(block_size, (bool, np.bool_))
            or not isinstance(block_size, (int, np.integer))
            or block_size < 2
        ):
            raise ValueError("block_size must be an integer >= 2.")
        block_size = int(block_size)
        block_days = block_size / float(fs) / 86400
        sample_adjustment = 0
        length_convention = "explicit block_size (no adjustment)"
    else:
        if block_days is None:
            block_days = PERIODOGRAM_BLOCK_DAYS
        if not np.isfinite(block_days) or block_days <= 0:
            raise ValueError("block_days must be finite and strictly positive.")
        sample_adjustment = 4 if reproduction else 0
        block_size = int(round(block_days * 86400 * fs)) - sample_adjustment
        length_convention = "round(block_days * 86400 * fs)" + (" - 4" if reproduction else "")
        if block_size < 2:
            raise ValueError("block_days and fs must give at least two samples after the block adjustment.")
    if not callable(detrend) and not (
        detrend is False or isinstance(detrend, str) and detrend in ("constant", "linear")
    ):
        raise ValueError("detrend must be False, 'constant', 'linear', or a callable.")
    if (
        isinstance(edge_trim, (bool, np.bool_))
        or not isinstance(edge_trim, (int, np.integer))
        or edge_trim < 0
    ):
        raise ValueError("edge_trim must be a nonnegative integer.")
    if not isinstance(center_blocks, (bool, np.bool_)):
        raise ValueError("center_blocks must be boolean.")
    if not (np.isfinite(f_min) and np.isfinite(f_max)):
        raise ValueError("f_min and f_max must be finite.")
    if not 0 <= f_min < f_max <= fs / 2:
        raise ValueError("Frequency limits must satisfy 0 <= f_min < f_max <= fs / 2.")

    remaining_size = x.size - 2 * edge_trim
    n_blocks = remaining_size // block_size
    if n_blocks < 1:
        raise ValueError(
            "The time series is too short for one complete PSD block: "
            f"need at least {block_size + 2 * edge_trim:,} samples, got {x.size:,}."
        )

    x_work = x[edge_trim : -edge_trim if edge_trim else None]
    samples_used = n_blocks * block_size
    x_blocks = x_work[:samples_used].reshape(n_blocks, block_size)
    if center_blocks:
        x_blocks = x_blocks - np.mean(x_blocks, axis=1, keepdims=True)
    freq, spectra = periodogram(
        x_blocks,
        fs=fs,
        window=window,
        detrend=detrend,
        scaling="density",
        return_onesided=True,
        axis=1,
    )
    mask = (freq >= f_min) & (freq <= f_max)
    if not np.any(mask):
        raise ValueError("The selected band contains no periodogram frequency bins.")
    blocks = spectra[:, mask]
    return BlockedPeriodogramResult(
        freq=freq[mask],
        blocks=blocks,
        mean=np.mean(blocks, axis=0),
        fs=float(fs),
        block_size=block_size,
        block_days=float(block_days),
        edge_trim=int(edge_trim),
        samples_input=x.size,
        samples_used=samples_used,
        samples_dropped=remaining_size - samples_used,
        window=window,
        center_blocks=bool(center_blocks),
        detrend=detrend,
        block_sample_adjustment=sample_adjustment,
        block_length_convention=length_convention,
    )
