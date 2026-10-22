"""Inspect and slice native Mojito HDF5 TDI data without modifying samples.

Mojito carrier beatnote TDI streams are frequency fluctuations in Hz; their
ordinary, unnormalised PSD is therefore in Hz²/Hz. A dataset may declare a
different unit explicitly, in which case it is reported, never converted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np

from ..config import MOHITO_DATA_DIR


def _plain(value: Any) -> Any:
    """Convert HDF5 attribute scalars/arrays to serialisable metadata."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return _plain(value.item()) if value.ndim == 0 else [_plain(item) for item in value.tolist()]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    return value


def _channel_name(channel: str) -> str:
    """Accept either the HDF5 path ``tdis/X2`` or its short name ``X2``."""
    return channel if channel.startswith("tdis/") else f"tdis/{channel}"


@dataclass(frozen=True)
class TimeSegment:
    """Explicit bounds for selecting native samples.

    Parameters
    ----------
    start, stop : float or int or None
        Bounds in seconds, or indices for ``reference='samples'``. ``None``
        selects the corresponding record boundary. No out-of-record bound is
        silently clipped. Fractional second bounds select the samples inside
        the interval; they do not interpolate or move timestamps.
    reference : {'elapsed', 'absolute', 'samples', 'coalescence'}
        Elapsed seconds are relative to the file's first stored sample.
        Absolute seconds use the same origin as ``tdis/sampling.t0``.
        Coalescence offsets require a caller-supplied absolute anchor.
    closed : {'left', 'both'}
        ``left`` selects [start, stop); ``both`` selects [start, stop]. The
        half-open default makes adjacent day-long windows nonoverlapping.
    coalescence_time : float or None
        Absolute coalescence timestamp [s], never inferred from a catalogue.
    """

    start: float | int | None = 0.0
    stop: float | int | None = None
    reference: str = "elapsed"
    closed: str = "left"
    coalescence_time: float | None = None

    @classmethod
    def elapsed(cls, start: float, stop: float, *, closed: str = "left") -> TimeSegment:
        """Select elapsed seconds from a file's first stored sample."""
        return cls(start, stop, "elapsed", closed)

    @classmethod
    def absolute(cls, start: float, stop: float, *, closed: str = "left") -> TimeSegment:
        """Select absolute timestamps in the native sampling time system."""
        return cls(start, stop, "absolute", closed)

    @classmethod
    def samples(cls, start: int, stop: int, *, closed: str = "left") -> TimeSegment:
        """Select native sample indices without duration rounding."""
        return cls(start, stop, "samples", closed)

    @classmethod
    def relative_to_coalescence(
        cls, start: float, stop: float, *, coalescence_time: float,
        closed: str = "left",
    ) -> TimeSegment:
        """Select second offsets from an explicitly supplied absolute anchor."""
        return cls(start, stop, "coalescence", closed, coalescence_time)

    def to_slice(self, *, fs: float, t0: float, size: int) -> slice:
        """Resolve native indices; reject invalid or out-of-record intervals."""
        if self.closed not in {"left", "both"}:
            raise ValueError("closed must be 'left' ([start, stop)) or 'both' ([start, stop]).")
        if self.reference not in {"elapsed", "absolute", "samples", "coalescence"}:
            raise ValueError("reference must be elapsed, absolute, samples or coalescence.")
        origin = 0.0
        if self.reference == "absolute":
            origin = -t0
        elif self.reference == "coalescence":
            if self.coalescence_time is None or not np.isfinite(self.coalescence_time):
                raise ValueError("Coalescence selection requires a finite absolute coalescence_time.")
            origin = float(self.coalescence_time) - t0

        def position(value: float | int | None, *, is_stop: bool) -> float:
            if value is None:
                return float(size if is_stop and self.closed == "left" else size - 1 if is_stop else 0)
            if not np.isfinite(value):
                raise ValueError("Segment bounds must be finite.")
            if self.reference == "samples":
                if float(value) != int(value):
                    raise ValueError("Sample bounds must be integers.")
                return float(value)
            return (float(value) + origin) * fs

        first, last = position(self.start, is_stop=False), position(self.stop, is_stop=True)
        # t0 is often about 1e8 s. Permit floating-point subtraction noise,
        # not a tolerance proportional to that absolute mission timestamp.
        tol = max(1e-8, 4 * abs(float(np.spacing(t0))) * fs)
        maximum = size if self.closed == "left" else size - 1
        if first < -tol or first > size - 1 + tol or last < -tol or last > maximum + tol:
            raise ValueError("Requested segment exceeds the available record; no clipping is performed.")
        begin = int(np.ceil(first - tol))
        end = int(np.ceil(last - tol)) if self.closed == "left" else int(np.floor(last + tol)) + 1
        if end <= begin or end - begin < 2:
            raise ValueError("The requested segment must contain at least two samples.")
        return slice(begin, end)


@dataclass(frozen=True)
class MojitoSegment:
    """Native channel arrays and selection provenance, with elapsed time [s]."""

    time: np.ndarray
    channels: dict[str, np.ndarray]
    fs: float
    path: Path | None
    metadata: dict[str, Any]

    @property
    def x2(self) -> np.ndarray:
        """Return native ``tdis/X2`` samples [Hz unless explicitly declared]."""
        return self.channels["tdis/X2"]

    @property
    def dt(self) -> float:
        """Sampling interval [s]."""
        return 1.0 / self.fs

    @property
    def duration(self) -> float:
        """Difference between the last and first selected timestamps [s]."""
        return float(self.time[-1] - self.time[0])

    @property
    def absolute_time(self) -> np.ndarray:
        """Absolute selected timestamps in the HDF5 sampling time system [s]."""
        return self.time + self.metadata["absolute_start_seconds"]

    @property
    def metadata_summary(self) -> dict[str, Any]:
        """Selection provenance, including explicit native unit handling."""
        return dict(self.metadata)


def _sampling(path: str | Path, channel: str) -> dict[str, Any]:
    """Validate native sampling metadata while leaving channel arrays on disk."""
    path = Path(path).expanduser().resolve()
    channel = _channel_name(channel)
    if not path.is_file():
        raise FileNotFoundError(f"Mojito file does not exist: {path}")
    with h5py.File(path, "r") as hdf:
        if channel not in hdf or "tdis/sampling" not in hdf:
            raise ValueError(f"{path.name} must contain {channel!r} and 'tdis/sampling'.")
        dataset = hdf[channel]
        if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 1:
            raise ValueError(f"{channel} must be a one-dimensional HDF5 dataset.")
        if not np.issubdtype(dataset.dtype, np.number) or np.issubdtype(dataset.dtype, np.complexfloating):
            raise ValueError(f"{channel} must contain real numeric samples.")
        attrs = hdf["tdis/sampling"].attrs
        try:
            fs, dt, t0, declared_size = (float(attrs[k]) for k in ("fs", "dt", "t0", "size"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path.name} requires numeric sampling attributes fs, dt, t0 and size.") from exc
        if not np.isfinite([fs, dt, t0]).all() or fs <= 0 or dt <= 0:
            raise ValueError(f"Invalid sampling metadata in {path.name}.")
        if not np.isclose(fs * dt, 1.0, rtol=1e-10, atol=0):
            raise ValueError(f"Inconsistent fs and dt in {path.name}.")
        size = int(dataset.shape[0])
        if size < 2:
            raise ValueError("A native channel must contain at least two samples.")
        if not np.isfinite(declared_size) or declared_size != size:
            raise ValueError(f"Sampling size must match the {channel} dataset.")
        units = _plain(dataset.attrs.get("units", dataset.attrs.get("unit", "Hz")))
        if str(units).lower() in {"hertz", "hz"}:
            units = "Hz"
        raw_index_start = dataset.attrs.get("index_start", 0)
        if isinstance(raw_index_start, (bool, np.bool_)) or np.ndim(raw_index_start) != 0:
            raise ValueError("index_start must be a finite nonnegative integer.")
        try:
            # Convert integers directly so a large index is never rounded
            # through an intermediate float64 representation.
            if not np.isfinite(raw_index_start):
                raise ValueError("Nonfinite index_start.")
            index_start = int(raw_index_start)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("index_start must be a finite nonnegative integer.") from exc
        if index_start < 0 or raw_index_start != index_start:
            raise ValueError("index_start must be a finite nonnegative integer.")
        return {
            "path": str(path), "channel": channel, "fs": fs, "dt": dt, "t0": t0,
            "size": size, "units": str(units),
            "unit_origin": "dataset_attribute" if "units" in dataset.attrs or "unit" in dataset.attrs else "documented_mojito_native",
            "laser_frequency": float(hdf.attrs.get("laser_frequency", np.nan)),
            "index_start": int(index_start),
            "pipeline_name": str(_plain(hdf.attrs.get("pipeline_name", "unknown"))),
            "conventions": {
                key: _plain(hdf["tdis"].attrs.get(key, hdf.attrs.get(key)))
                for key in ("tdi_generation", "tdi_convention", "normalization", "time_system")
                if key in hdf["tdis"].attrs or key in hdf.attrs
            },
        }


def _read_slice(path: str | Path, channel: str, selection: slice) -> np.ndarray:
    """Read a single native slice and reject nonfinite values without scaling."""
    with h5py.File(path, "r") as hdf:
        values = np.asarray(hdf[_channel_name(channel)][selection])
    if values.size != selection.stop - selection.start or not np.isfinite(values).all():
        raise ValueError(f"{Path(path).name} has insufficient or nonfinite samples in {channel}.")
    return values


class MojitoDataset:
    """Lazy HDF5 inspector and explicit native TDI segment reader.

    Construction and :meth:`inspect` never materialise multi-year TDI arrays.
    ``tdis/sampling`` stores fs [Hz], dt [s], t0 [s] and sample count; native
    Michelson arrays live at ``tdis/X2``, ``tdis/Y2`` and ``tdis/Z2``. Other
    datasets, including ``noise_estimates``, are reported by the inspector but
    are not assumed to be true spectra or transformed automatically.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Mojito file does not exist: {self.path}")

    def inspect(self) -> dict[str, Any]:
        """Return group/dataset metadata, shapes and units without array reads."""
        with h5py.File(self.path, "r") as hdf:
            objects: dict[str, Any] = {}

            def describe(name: str, obj: h5py.Group | h5py.Dataset) -> None:
                entry = {"attributes": {key: _plain(val) for key, val in obj.attrs.items()}}
                if isinstance(obj, h5py.Dataset):
                    entry.update(shape=list(obj.shape), dtype=str(obj.dtype))
                objects[name] = entry

            hdf.visititems(describe)
            return {"path": str(self.path), "attributes": {key: _plain(val) for key, val in hdf.attrs.items()}, "objects": objects}

    @property
    def channels(self) -> tuple[str, ...]:
        """List one-dimensional TDI channel paths without loading values."""
        with h5py.File(self.path, "r") as hdf:
            return tuple(f"tdis/{name}" for name, obj in hdf.get("tdis", {}).items()
                         if isinstance(obj, h5py.Dataset) and obj.ndim == 1)

    def sampling(self, channel: str = "tdis/X2") -> dict[str, Any]:
        """Read validated sampling and unit metadata for a native channel."""
        return _sampling(self.path, channel)

    def read(
        self, segment: TimeSegment | None = None, *,
        channels: str | Iterable[str] = ("tdis/X2",),
    ) -> MojitoSegment:
        """Read selected channel slices in their original dtype and units.

        All requested channels must share sample count, cadence and origin.
        No scaling, detrending, unit conversion or resampling occurs.
        """
        names = [_channel_name(ch) for ch in ([channels] if isinstance(channels, str) else channels)]
        if not names or len(names) != len(set(names)):
            raise ValueError("Request at least one distinct channel.")
        infos = [_sampling(self.path, ch) for ch in names]
        info = infos[0]
        selection = (segment or TimeSegment()).to_slice(fs=info["fs"], t0=info["t0"], size=info["size"])
        for other in infos[1:]:
            if any(other[key] != info[key] for key in ("fs", "dt", "t0", "size", "index_start")):
                raise ValueError("Requested channels do not share native sampling metadata.")
        values = {ch: _read_slice(self.path, ch, selection) for ch in names}
        time = np.arange(selection.stop - selection.start, dtype=float) / info["fs"]
        metadata = {
            **info, "segment": asdict(segment or TimeSegment()),
            "segment_start_index": selection.start, "segment_stop_index": selection.stop,
            "segment_start_seconds": selection.start / info["fs"],
            "absolute_start_seconds": info["t0"] + selection.start / info["fs"],
            "samples_loaded": time.size, "record_size": info["size"],
            "channel_units": {item["channel"]: item["units"] for item in infos},
            "unit_handling": "native_values_unchanged",
        }
        return MojitoSegment(time, values, info["fs"], self.path, metadata)


def discover_mohito_sources(data_dir: str | Path = MOHITO_DATA_DIR) -> list[Path]:
    """List individual source bricks without opening their TDI arrays."""
    directory = Path(data_dir).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Mohito data directory does not exist: {directory}")
    prefixes = ("MBHB_", "EMRI_", "SOBHB_", "GB_", "VGB_")
    return sorted(p for p in directory.glob("*.h5")
                  if p.name.upper().startswith(prefixes) and "_source" in p.name.lower())


def discover_mohito_noise(data_dir: str | Path = MOHITO_DATA_DIR) -> Path:
    """Return the unique NOISE brick, requiring explicit choice if ambiguous."""
    directory = Path(data_dir).expanduser().resolve()
    candidates = sorted(p for p in directory.glob("*.h5") if p.name.upper().startswith("NOISE_"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected exactly one NOISE_*.h5 in {directory}; found {len(candidates)}. Pass noise_file explicitly.")
    return candidates[0]
