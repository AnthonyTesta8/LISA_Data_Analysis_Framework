"""Native Mojito stacking and explicit segment injection, without hidden scaling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Sequence
import warnings

import h5py
import numpy as np
from scipy.signal import resample_poly

from ..config import INSTRUMENT_FS, PRODUCTION_DURATION
from .loader import (MojitoDataset, MojitoSegment, TimeSegment, _channel_name,
                     _read_slice, _sampling, discover_mohito_noise)


@dataclass(frozen=True)
class InjectionResult:
    """Aligned frequency fluctuations [Hz] and elapsed seconds with provenance."""

    time: np.ndarray
    source: np.ndarray
    noise: np.ndarray
    combined: np.ndarray
    fs: float
    metadata: dict[str, Any]

    @property
    def source_rms(self) -> float:
        """Root mean square of the scaled source, without mean subtraction."""
        return float(np.sqrt(np.mean(np.square(self.source))))

    @property
    def noise_rms(self) -> float:
        """Root mean square of aligned noise, without mean subtraction."""
        return float(np.sqrt(np.mean(np.square(self.noise))))

    @property
    def rms_ratio(self) -> float:
        """Source/noise RMS ratio (infinity for zero noise)."""
        return self.source_rms / self.noise_rms if self.noise_rms else float("inf")


def _scale_source(values: np.ndarray, scale: float, mode: str, laser_frequency: float) -> np.ndarray:
    """Apply only explicitly requested scaling/conversion, with visible warning."""
    if not np.isfinite(scale):
        raise ValueError("amplitude_scale must be finite.")
    if mode == "native_hz_assumed":
        factor = scale
    elif mode == "fractional_to_hz":
        if not np.isfinite(laser_frequency) or laser_frequency <= 0:
            raise ValueError("fractional_to_hz requires a positive laser_frequency attribute.")
        factor = scale * laser_frequency
        warnings.warn(f"Explicit fractional-frequency to Hz conversion: multiply source by laser_frequency={laser_frequency:g} Hz.", UserWarning, stacklevel=3)
    else:
        raise ValueError("combination_mode must be 'native_hz_assumed' or 'fractional_to_hz'.")
    if scale != 1.0:
        warnings.warn(f"Explicit source amplitude_scale={scale:g} applied.", UserWarning, stacklevel=3)
    result = values * factor
    if not np.isfinite(result).all():
        raise ValueError("Scaled source contains nonfinite values.")
    return result


def _compatible(infos: Sequence[dict[str, Any]]) -> None:
    """Require compatible native clocks, units, conventions and carrier metadata.

    ``pipeline_name`` is retained as provenance, not an equality constraint:
    official source and noise bricks intentionally use different pipelines.
    """
    base = infos[0]
    for convention in ("tdi_generation", "tdi_convention", "normalization", "time_system"):
        declared = [item["conventions"][convention] for item in infos if convention in item["conventions"]]
        if declared and any(not np.array_equal(value, declared[0]) for value in declared[1:]):
            raise ValueError(f"Native {convention} convention metadata differ.")
    carriers = [item["laser_frequency"] for item in infos if np.isfinite(item["laser_frequency"])]
    if carriers and not np.allclose(carriers, carriers[0], rtol=1e-10, atol=0):
        raise ValueError("Native carrier laser_frequency metadata differ.")
    for other in infos[1:]:
        for key in ("fs", "dt"):
            if not np.isclose(base[key], other[key], rtol=1e-10, atol=0):
                raise ValueError(f"Native {key} differ; resampling must be requested through cross-dataset injection.")
        if base["units"] != other["units"]:
            raise ValueError("Native channel units differ; no automatic conversion is performed.")
        if np.isclose(base["t0"], other["t0"], rtol=0, atol=1e-6) and base["index_start"] != other["index_start"]:
            raise ValueError("Native first valid index_start metadata differ.")


def combine_mojito_native(
    files: Iterable[str | Path], *, segment: TimeSegment | None = None,
    channels: str | Iterable[str] = ("tdis/X2",),
    scales: Sequence[float] | None = None, chunk_size: int = 262_144,
) -> MojitoSegment:
    """Sum any number of compatible Mojito files on an absolute native grid.

    Parameters
    ----------
    files : iterable of path
        Arbitrary source/noise bricks; input files are opened read-only.
    segment : TimeSegment, optional
        A shared selection. An absolute interval can select common coverage
        from records with different origins. Without a segment, complete
        records must align; coverage is never silently intersected or clipped.
    channels : str or iterable of str
        TDI paths or short names, such as ``('X2', 'Y2', 'Z2')``.
    scales : sequence of float, optional
        Explicit per-file amplitude factors; defaults to unity. Nonunity
        factors are warned about and retained in result metadata.
    chunk_size : int
        Maximum samples read per component/channel at once. Only output
        arrays and one input chunk are retained, not all full components.

    Returns
    -------
    MojitoSegment
        Summed channels, elapsed time [s], cadence and component provenance.
        Native units are retained; no conversion or resampling is performed.
        Accumulation uses float64; integer input samples that cannot be exactly
        represented in that format are rejected. Selected grid endpoints must
        agree within one microsecond, including accumulated cadence drift.
    """
    paths = [Path(path).expanduser().resolve() for path in files]
    if not paths:
        raise ValueError("Provide at least one Mojito file.")
    names = [_channel_name(ch) for ch in ([channels] if isinstance(channels, str) else channels)]
    if not names or len(names) != len(set(names)):
        raise ValueError("Provide at least one distinct channel.")
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    factors = np.ones(len(paths)) if scales is None else np.asarray(scales, dtype=float)
    if factors.shape != (len(paths),) or not np.isfinite(factors).all():
        raise ValueError("scales must contain one finite amplitude factor per file.")
    for path, factor in zip(paths, factors):
        if factor != 1:
            warnings.warn(f"Explicit Mojito amplitude scale {factor:g} applied to {path.name}.", UserWarning, stacklevel=2)
    infos = [[_sampling(path, ch) for ch in names] for path in paths]
    for channel_index in range(len(names)):
        _compatible([items[channel_index] for items in infos])
    for channel_infos in infos:
        base = channel_infos[0]
        if any(any(item[key] != base[key] for key in ("fs", "dt", "t0", "size", "index_start")) for item in channel_infos[1:]):
            raise ValueError("Requested channels do not share native sampling metadata.")
    chosen = segment or TimeSegment()
    slices = [chosen.to_slice(fs=item[0]["fs"], t0=item[0]["t0"], size=item[0]["size"]) for item in infos]
    starts = [item[0]["t0"] + selection.start / item[0]["fs"] for item, selection in zip(infos, slices)]
    ends = [item[0]["t0"] + (selection.stop - 1) / item[0]["fs"] for item, selection in zip(infos, slices)]
    counts = [selection.stop - selection.start for selection in slices]
    if (
        any(count != counts[0] for count in counts)
        or not np.allclose(starts, starts[0], rtol=0, atol=1e-6)
        or not np.allclose(ends, ends[0], rtol=0, atol=1e-6)
    ):
        raise ValueError("Selected native timestamps/coverage differ; choose an explicit common absolute segment.")
    values = {name: np.zeros(counts[0], dtype=float) for name in names}
    for path, selection, factor in zip(paths, slices, factors):
        with h5py.File(path, "r") as hdf:
            for name in names:
                for offset in range(0, counts[0], chunk_size):
                    length = min(chunk_size, counts[0] - offset)
                    piece = np.asarray(hdf[name][selection.start + offset:selection.start + offset + length])
                    if not np.isfinite(piece).all():
                        raise ValueError(f"Nonfinite selected samples in {path.name}:{name}.")
                    # Accumulation uses float64. Do not silently round large
                    # integer samples, even for a one-file native sum.
                    if np.issubdtype(piece.dtype, np.integer):
                        with np.errstate(invalid="ignore", over="ignore"):
                            roundtrip = piece.astype(float).astype(piece.dtype)
                        if not np.array_equal(piece, roundtrip):
                            raise ValueError("Native integer samples cannot be represented exactly in float64 for stacking.")
                    values[name][offset:offset + length] += piece * factor
    if any(not np.isfinite(value).all() for value in values.values()):
        raise ValueError("Native sum contains nonfinite samples.")
    fs = infos[0][0]["fs"]
    metadata = {
        "method": "combine_mojito_native", "absolute_start_seconds": starts[0],
        "segment": asdict(chosen),
        "samples_loaded": counts[0], "scales": factors.tolist(),
        "channel_units": {name: item["units"] for name, item in zip(names, infos[0])},
        "unit_handling": "native_values_unchanged" if np.all(factors == 1) else "explicit_amplitude_scales",
        "components": [{**items[0], "segment_start_index": selection.start,
                        "segment_stop_index": selection.stop, "amplitude_scale": float(factor)}
                       for items, selection, factor in zip(infos, slices, factors)],
    }
    return MojitoSegment(np.arange(counts[0], dtype=float) / fs, values, fs, None, metadata)


def inject_mohito_native(
    source_file: str | Path, noise_file: str | Path | None = None,
    duration: float = PRODUCTION_DURATION, *, amplitude_scale: float = 1.0,
    channel: str = "tdis/X2",
) -> InjectionResult:
    """Preserve historical file-start X2 injection with inclusive duration [s].

    Complete source/noise records must share cadence, origin, first valid
    index and size. For arbitrary N-file selections use
    :func:`combine_mojito_native`. No units are inferred from carrier metadata.
    """
    if channel != "tdis/X2":
        raise ValueError("This X2 injection API requires channel='tdis/X2'.")
    source_info = _sampling(source_file, channel)
    if noise_file is None:
        noise_file = discover_mohito_noise(Path(source_info["path"]).parent)
    noise_info = _sampling(noise_file, channel)
    _compatible([source_info, noise_info])
    if source_info["units"] != "Hz":
        raise ValueError("Native injection requires source/noise in Hz; no automatic conversion is performed.")
    if not np.isclose(source_info["t0"], noise_info["t0"], rtol=0, atol=1e-6):
        raise ValueError("Native source and noise absolute start times differ.")
    for key in ("index_start", "size"):
        if source_info[key] != noise_info[key]:
            raise ValueError(f"Native source and noise {key} differ.")
    if abs((source_info["size"] - 1) / source_info["fs"] - (noise_info["size"] - 1) / noise_info["fs"]) > 1e-6:
        raise ValueError("Native source and noise clocks drift across the complete record.")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive.")
    fs = source_info["fs"]
    size = int(np.floor(duration * fs)) + 1
    selection = TimeSegment.samples(0, size).to_slice(fs=fs, t0=source_info["t0"], size=source_info["size"])
    source = _scale_source(_read_slice(source_file, channel, selection), amplitude_scale, "native_hz_assumed", source_info["laser_frequency"])
    noise = _read_slice(noise_file, channel, selection)
    return InjectionResult(np.arange(size, dtype=float) / fs, source, noise, source + noise, fs, {
        "method": "mohito_native", "channel": channel, "source": source_info, "noise": noise_info,
        "segment_selection": "file_start", "segment_start_seconds": 0.0,
        "absolute_start_seconds": source_info["t0"], "combination_mode": "native_hz_assumed",
        "amplitude_scale": float(amplitude_scale),
    })


def inject_cross_dataset(
    source_file: str | Path, noise_x2: np.ndarray, fs: float = INSTRUMENT_FS, *,
    source_segment: TimeSegment | None = None, noise_segment: TimeSegment | None = None,
    noise_t0: float = 0.0, amplitude_scale: float = 1.0,
    combination_mode: str = "native_hz_assumed", channel: str = "tdis/X2",
    allow_resample: bool = False,
) -> InjectionResult:
    """Add independently selected source/noise windows on an elapsed grid.

    ``source_segment`` selects native Mojito timestamps; ``noise_segment``
    independently selects indices or seconds in the supplied generated-noise
    array. ``noise_t0`` gives that array's absolute origin [s] when needed.
    Both windows are rebased to zero explicitly and must have matching sample
    counts at the target cadence. With no selections the historical file-start
    convention is retained. Resampling, source amplitude scaling and the
    optional ``fractional_to_hz`` conversion require explicit arguments and
    produce warnings. The input noise array and the HDF5 file are never changed.
    Cadences treated as equivalent, and rational resampling approximations,
    must accumulate no more than one microsecond of drift over the window.
    """
    if channel != "tdis/X2":
        raise ValueError("This X2 injection API requires channel='tdis/X2'.")
    noise_record = np.asarray(noise_x2)
    if noise_record.ndim != 1 or noise_record.size < 2 or not np.issubdtype(noise_record.dtype, np.number) or np.iscomplexobj(noise_record) or not np.isfinite(noise_record).all():
        raise ValueError("noise_x2 must be a finite one-dimensional real series of at least two samples.")
    if not np.isfinite(fs) or fs <= 0 or not np.isfinite(noise_t0):
        raise ValueError("fs must be finite and positive; noise_t0 must be finite.")
    noise_selection = (noise_segment or TimeSegment()).to_slice(fs=fs, t0=noise_t0, size=noise_record.size)
    noise = noise_record[noise_selection].copy()
    info = _sampling(source_file, channel)
    if combination_mode == "native_hz_assumed" and info["units"] != "Hz":
        raise ValueError("Source units are not Hz; explicitly request a verified conversion before injection.")
    # Relative metadata tolerances alone can admit a cumulative clock drift
    # over a multi-year segment. Compare elapsed endpoints before treating
    # two cadences as interchangeable without resampling.
    same_fs = (
        np.isclose(info["fs"], fs, rtol=1e-10, atol=0)
        and abs((noise.size - 1) / info["fs"] - (noise.size - 1) / fs) <= 1e-6
    )
    if not same_fs and not allow_resample:
        raise ValueError("Source/noise cadences differ and allow_resample is false.")
    if source_segment is None:
        if (noise.size - 1) / fs > (info["size"] - 1) / info["fs"] + 1e-8:
            raise ValueError("Source file is too short for the selected noise duration.")
        read_count = noise.size if same_fs else min(info["size"], int(np.ceil(noise.size * info["fs"] / fs)) + 256)
        source_selection = slice(0, read_count)
    else:
        source_selection = source_segment.to_slice(fs=info["fs"], t0=info["t0"], size=info["size"])
    source = _read_slice(source_file, channel, source_selection)
    up = down = 1
    if same_fs:
        if source.size != noise.size:
            raise ValueError("Selected source and noise segments must have matching sample counts; no clipping is performed.")
    else:
        ratio = Fraction(float(fs / info["fs"])).limit_denominator(10_000)
        up, down = ratio.numerator, ratio.denominator
        represented_fs = info["fs"] * up / down
        if (
            not np.isclose(up / down, fs / info["fs"], rtol=1e-10, atol=0)
            or abs((noise.size - 1) / represented_fs - (noise.size - 1) / fs) > 1e-6
        ):
            raise ValueError("Cadence ratio cannot be accurately represented for resampling.")
        output_size = int(np.ceil(source.size * up / down))
        if source_segment is not None and output_size != noise.size:
            raise ValueError("Explicit source/noise segment lengths differ at target cadence; no clipping is performed.")
        warnings.warn(f"Explicit polyphase resampling of source: {info['fs']:g} Hz to {fs:g} Hz (up={up}, down={down}).", UserWarning, stacklevel=2)
        source = resample_poly(source, up, down)[:noise.size]
        if source.size != noise.size:
            raise ValueError("Resampling produced fewer than the required samples.")
    source = _scale_source(source, amplitude_scale, combination_mode, info["laser_frequency"])
    source_start = source_selection.start / info["fs"]
    noise_start = noise_selection.start / fs
    return InjectionResult(np.arange(noise.size, dtype=float) / fs, source, noise, source + noise, float(fs), {
        "method": "cross_dataset", "channel": channel, "source": info,
        "segment_selection": "file_start" if source_segment is None and noise_segment is None else "explicit_segments",
        "segment_start_seconds": source_start, "alignment": "selected_segments_rebased_to_elapsed_time",
        "source_absolute_start_seconds": info["t0"] + source_start,
        "noise_absolute_start_seconds": noise_t0 + noise_start,
        "source_segment_start_index": source_selection.start,
        "source_segment_stop_index": source_selection.stop,
        "noise_segment_start_index": noise_selection.start,
        "noise_segment_stop_index": noise_selection.stop,
        "source_segment": asdict(source_segment) if source_segment is not None else None,
        "noise_segment": asdict(noise_segment) if noise_segment is not None else None,
        "combination_mode": combination_mode, "amplitude_scale": float(amplitude_scale),
        "resample_up": up, "resample_down": down,
    })
