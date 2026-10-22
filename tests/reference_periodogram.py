"""Frozen original thesis-notebook preprocessing for numerical regression.

Extracted before archival on 2026-10-22; no plotting or runtime dependencies.
The original function body is retained, with its historical defaults explicit.
"""
import numpy as np
from scipy.signal import periodogram

EDGE_TRIM = 500
PERIODOGRAM_BLOCK_SIZE = 172796
PSD_FMIN = 1e-4
PSD_FMAX = 1e-2
PERIODOGRAM_WINDOW = ("kaiser", 5.0)
CENTER_PERIOD_BLOCKS = True

def paper_style_x_periodograms(x: np.ndarray, fs: float, dt: float, edge_trim: int=EDGE_TRIM, block_size: int=PERIODOGRAM_BLOCK_SIZE, fmin: float=PSD_FMIN, fmax: float=PSD_FMAX, window: tuple[str, float]=PERIODOGRAM_WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Compute the blocked periodograms used by the spline-fit paper.

    The paper partitions the LISA X-channel time series into five-day,
    mean-centered segments and applies the configured Kaiser window before using
    the blocked Whittle likelihood. The 215,996-sample block length matches the
    frequency grid in the authors' released `ddpc_f_*` files.
    """
    x_work = np.asarray(x[edge_trim:-edge_trim], dtype=float)
    nblocks = x_work.size // block_size
    if nblocks < 1:
        raise ValueError('The time series is too short for one complete paper-style PSD block.')
    x_blocks = x_work[:nblocks * block_size].reshape(nblocks, block_size)
    if CENTER_PERIOD_BLOCKS:
        x_blocks = x_blocks - np.mean(x_blocks, axis=1, keepdims=True)
    freq, psd = periodogram(x_blocks, fs=fs, window=window, detrend=False, scaling='density', return_onesided=True, axis=1)
    mask = (freq >= fmin) & (freq <= fmax)
    return (freq[mask], psd[:, mask])
