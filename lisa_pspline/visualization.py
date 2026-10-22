"""Optional figures for native-Hz data and the sampler's uniform 90% PSD band.

Import this module explicitly to load Matplotlib. Main retains its editable
plotting cells; numerical modules never call these helpers. No input is scaled,
resampled or converted. PSDs of Hz-valued samples have units Hz²/Hz.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np

from .config import PSD_FMAX, PSD_FMIN
from .instrument_noise.models import (
    get_combined_tm_oms_model, get_oms_model, get_tdi_transfer_functions, get_tm_model,
)

NATIVE_PSD_LABEL = r"X2 PSD [$\mathrm{Hz}^2/\mathrm{Hz}$]"


def _vector(values: Any, name: str, *, positive: bool = False) -> np.ndarray:
    """Check one finite real display vector without modifying its values."""
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size == 0 or np.iscomplexobj(raw):
        raise ValueError(f"{name} must be a nonempty real vector.")
    array = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(array)) or (positive and np.any(array <= 0)):
        raise ValueError(f"{name} must be finite" + (" and positive." if positive else "."))
    return array


def _style(ax: Any, *, spectrum: bool = True, psd_label: str = NATIVE_PSD_LABEL) -> None:
    """Apply readable styling without imposing the reproduction frequency band."""
    ax.grid(True, which="both", alpha=0.2)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=9, frameon=False)
    if spectrum:
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel(psd_label)


def plot_time_series(data: Any = None, *, time: Any = None, values: Any = None,
                     channel: str = "x2", fs: float | None = None,
                     title: str = "TDI time series", sample_unit: str = "Hz",
                     max_points: int = 10_000) -> Any:
    """Plot NoiseData, a selected segment, or raw samples on a seconds axis.

    Structured input supplies ``time`` and ``channel`` or ``values``. Raw input
    accepts explicit ``time`` or a sampling frequency ``fs`` in Hz. Values and
    timestamps retain their units and origin; ``max_points`` decimates drawing
    only. Returns a Matplotlib Figure without showing or saving it.
    """
    if values is None:
        values = getattr(data, channel, getattr(data, "values", data))
    y = _vector(values, "values")
    if time is None:
        time = getattr(data, "time", None)
    if time is None:
        fs = fs if fs is not None else getattr(data, "fs", None)
        if fs is None or not np.isfinite(fs) or fs <= 0:
            raise ValueError("Provide time or a finite positive fs for raw samples.")
        time = np.arange(y.size, dtype=float) / fs
    t = _vector(time, "time")
    if t.shape != y.shape or np.any(np.diff(t) <= 0):
        raise ValueError("time must increase strictly and match values.")
    if isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)) or max_points < 1:
        raise ValueError("max_points must be a positive integer.")
    stride = max(1, int(np.ceil(y.size / max_points)))
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    ax.plot(t[::stride], y[::stride], linewidth=0.6, label=channel.upper())
    ax.set(xlabel="Time [s]", ylabel=f"Carrier beatnote [{sample_unit}]", title=title)
    _style(ax, spectrum=False)
    return fig


def plot_psd_fit(spectrum: Any = None, fit: Any = None, *, freq: Any = None,
                 periodogram: Any = None, psd_median: Any = None, ci_lower: Any = None,
                 ci_upper: Any = None, parametric_psd: Any = None,
                 reference_psd: Any = None, show_relative_error: bool = False,
                 periodogram_display: str = "first", title: str = "P-spline PSD estimate",
                 psd_label: str = NATIVE_PSD_LABEL) -> Any:
    """Draw the PSD median, boundary lines and filled uniform 90% credible band.

    Accepts a BlockedPeriodogramResult and PSplineResult, a PSplineResult alone,
    or raw ``freq``, ``psd_median``, ``ci_lower``, ``ci_upper`` arrays. Raw curves
    share ``freq``. Structured periodogram and fit grids may differ. Selecting
    ``periodogram_display='first'`` or ``'mean'`` changes drawing only.

    A lower error panel requires ``show_relative_error=True`` and an explicitly
    supplied positive ``reference_psd`` array or callable on the fit grid. It
    shows ``(S-reference)/reference`` as a dimensionless fraction. The helper
    never assumes the parametric component is truth. Returns a Figure without
    showing/saving; supplied arrays are not transformed.
    """
    if fit is None and hasattr(spectrum, "psd_median"):
        fit, spectrum = spectrum, None
    if fit is not None:
        freq = fit.freq if freq is None else freq
        psd_median = fit.psd_median if psd_median is None else psd_median
        ci_lower = fit.psd_lower_5 if ci_lower is None else ci_lower
        ci_upper = fit.psd_upper_95 if ci_upper is None else ci_upper
        parametric_psd = fit.parametric_psd if parametric_psd is None else parametric_psd
    f = _vector(freq, "freq", positive=True)
    curves = [_vector(values, name, positive=True) for values, name in
              ((psd_median, "psd_median"), (ci_lower, "ci_lower"), (ci_upper, "ci_upper"))]
    median, lower, upper = curves
    if np.any(np.diff(f) <= 0) or any(c.shape != f.shape for c in curves) or np.any(lower > upper):
        raise ValueError("Increasing freq and matching curves with ci_lower <= ci_upper are required.")
    if periodogram_display not in {"first", "mean"}:
        raise ValueError("periodogram_display must be 'first' or 'mean'.")
    reference = None
    if reference_psd is not None:
        reference = _vector(reference_psd(f.copy()) if callable(reference_psd) else reference_psd,
                            "reference_psd", positive=True)
        if reference.shape != f.shape:
            raise ValueError("reference_psd must match freq.")
    if show_relative_error and reference is None:
        raise ValueError("An error panel requires explicitly supplied reference_psd.")
    baseline = None if parametric_psd is None else _vector(parametric_psd, "parametric_psd", positive=True)
    if baseline is not None and baseline.shape != f.shape:
        raise ValueError("parametric_psd must match freq.")
    if show_relative_error:
        fig, (ax, error_ax) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True,
            gridspec_kw={"height_ratios": [2, 1]}, layout="constrained")
    else:
        fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    if spectrum is not None:
        pf = spectrum.freq
        p = spectrum.blocks[0] if periodogram_display == "first" else spectrum.mean
        label = "First-block periodogram" if periodogram_display == "first" else "Mean blocked periodogram"
        ax.loglog(pf, p, color="0.4", alpha=0.35, linewidth=0.7, label=label)
    elif periodogram is not None:
        p = _vector(periodogram, "periodogram", positive=True)
        if p.shape != f.shape:
            raise ValueError("periodogram must match freq.")
        ax.loglog(f, p, color="0.4", alpha=0.35, linewidth=0.7, label="Periodogram")
    ax.fill_between(f, lower, upper, color="tab:red", alpha=0.25, label="P-spline uniform 90% band")
    ax.loglog(f, lower, color="tab:red", linewidth=0.65, alpha=0.7)
    ax.loglog(f, upper, color="tab:red", linewidth=0.65, alpha=0.7)
    ax.loglog(f, median, color="tab:red", linewidth=1.2, label="P-spline median")
    if baseline is not None:
        ax.loglog(f, baseline, color="tab:purple", linestyle="--", label="Parametric component")
    if reference is not None:
        ax.loglog(f, reference, color="black", linestyle=":", label="Explicit reference")
    ax.set(title=title, xlim=(float(f[0]), float(f[-1])))
    _style(ax, psd_label=psd_label)
    if show_relative_error:
        error_ax.fill_between(f, (lower-reference)/reference, (upper-reference)/reference,
                              color="tab:red", alpha=0.25)
        error_ax.semilogx(f, (median-reference)/reference, color="tab:red", linewidth=1)
        error_ax.axhline(0, color="black", linestyle=":", linewidth=0.8)
        error_ax.set(xlabel="Frequency [Hz]", ylabel="Relative PSD error\n[dimensionless]")
        _style(error_ax, spectrum=False)
        ax.set_xlabel("")
    return fig


def plot_pspline_fit(spectrum: Any, fit: Any, **kwargs: Any) -> Any:
    """Compatibility alias retaining the old helper's mean-periodogram default."""
    kwargs.setdefault("periodogram_display", "mean")
    return plot_psd_fit(spectrum, fit, **kwargs)


def plot_noise_overview(noise: Any, spectrum: Any) -> Any:
    """Show native X2 in seconds and the mean PSD against unchanged TM/OMS models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    stride = max(1, int(np.ceil(noise.x2.size / 10_000)))
    axes[0].plot(noise.time[::stride], noise.x2[::stride], linewidth=0.5, label="Generated X2")
    axes[0].set(xlabel="Elapsed time [s]", ylabel="Carrier beatnote X2 [Hz]")
    _style(axes[0], spectrum=False)
    f = spectrum.freq
    axes[1].loglog(f, spectrum.mean, color="0.5", alpha=0.7, label="Mean blocked periodogram")
    for model, label in ((get_tm_model, "TM"), (get_oms_model, "OMS"),
                         (get_combined_tm_oms_model, "TM+OMS")):
        axes[1].loglog(f, model(f), label=label)
    _style(axes[1])
    return fig


def plot_transfer_functions() -> Any:
    """Plot unchanged dimensionless equal-arm amplitude responses."""
    f = np.geomspace(PSD_FMIN, PSD_FMAX, 2048)
    tm, oms = get_tdi_transfer_functions(f)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    for curve, label in ((tm, "TM transfer"), (oms, "OMS transfer"),
                         (np.sqrt(tm**2 + oms**2), "Quadrature combined response")):
        ax.loglog(f, curve, label=label)
    _style(ax, psd_label="Dimensionless amplitude response")
    return fig


def plot_injection_comparison(noise_spectrum: Any, source_spectrum: Any,
                              combined_spectrum: Any, noise_fit: Any = None,
                              combined_fit: Any = None, *, method: str = "selected segments") -> Any:
    """Compare structured spectra or raw mappings containing ``freq`` and ``mean``.

    Spectra must share the sample-unit convention. No scaling, interpolation,
    resampling, or theoretical-reference assumption is performed.
    """
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for spectrum, label in ((noise_spectrum, "Noise-only mean periodogram"),
                             (source_spectrum, "Source-only mean periodogram"),
                             (combined_spectrum, "Source + noise mean periodogram")):
        f, mean = ((spectrum["freq"], spectrum["mean"]) if isinstance(spectrum, Mapping)
                   else (spectrum.freq, spectrum.mean))
        ax.loglog(f, mean, alpha=0.65, label=label)
    for fit, label, color in ((noise_fit, "Noise-only P-spline", "tab:red"),
                              (combined_fit, "Source + noise P-spline", "tab:green")):
        if fit is not None:
            ax.fill_between(fit.freq, fit.psd_lower_5, fit.psd_upper_95, color=color, alpha=0.15)
            ax.loglog(fit.freq, fit.psd_lower_5, color=color, linewidth=0.6, alpha=0.6)
            ax.loglog(fit.freq, fit.psd_upper_95, color=color, linewidth=0.6, alpha=0.6)
            ax.loglog(fit.freq, fit.psd_median, color=color, label=label)
    ax.set_title(f"Injection method: {method}")
    _style(ax)
    return fig


def save_figure(fig: Any, directory: str | Path, filename: str) -> Path:
    """Save a PNG and return its absolute path without changing data or axes."""
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    return path


__all__ = ["plot_time_series", "plot_psd_fit", "plot_pspline_fit", "plot_noise_overview",
           "plot_transfer_functions", "plot_injection_comparison", "save_figure"]
