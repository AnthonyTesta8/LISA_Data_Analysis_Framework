"""Generate native carrier-frequency X2/Y2/Z2 channels with reusable caches."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Iterator

import numpy as np

from .._dependencies import load_instrument_stack
from ..config import (
    DEFAULT_CACHE_DIR,
    INSTRUMENT_CENTRAL_FREQ,
    INSTRUMENT_FS,
    INSTRUMENT_PHYSICS_UPSAMPLING,
    INSTRUMENT_SEED,
    INSTRUMENT_T0,
    LOCK_CONFIGURATION,
    OMS_ASD,
    PAPER_OMS_FKNEE,
    PAPER_TM_FKNEE,
    PRODUCTION_DURATION,
    STATIC_LIGHT_TRAVEL_TIME,
    TM_ASD,
)

logger = logging.getLogger(__name__)
_SIMULATION_LOCK = threading.RLock()
_CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class NoiseData:
    """A generated or cached set of second-generation Michelson channels.

    ``time`` is in seconds. ``x2``, ``y2``, and ``z2`` retain native pytdi
    carrier beatnote frequency fluctuations [Hz], with no laser normalization.
    ``metadata`` records every configurable generation setting and cache status.
    """

    time: np.ndarray
    x2: np.ndarray
    y2: np.ndarray
    z2: np.ndarray
    fs: float
    cache_path: Path
    metadata: dict[str, Any]

    @property
    def dt(self) -> float:
        """Sampling interval in seconds."""
        return 1.0 / self.fs

    @property
    def duration(self) -> float:
        """Elapsed time between the first and final samples in seconds."""
        return float(self.time[-1] - self.time[0])


    @property
    def metadata_summary(self) -> dict[str, Any]:
        """Return concise sampling, physical units and cache provenance.

        Returns
        -------
        dict
            Sample count, cadence [Hz], elapsed duration [s], native channel
            units [Hz], PSD density units [Hz²/Hz], and generation settings.
        """
        return {
            "samples": self.x2.size, "fs_hz": self.fs, "dt_seconds": self.dt,
            "duration_seconds": self.duration, "channel_units": "Hz",
            "psd_units": "Hz^2/Hz", "cache_path": str(self.cache_path),
            "cache_hit": self.metadata.get("cache_hit", False),
            "settings": dict(self.metadata.get("settings", {})),
        }


@contextmanager
def _seed_simulator(pyplnoise: Any, seed: int | None) -> Iterator[None]:
    """Seed independent pyplnoise streams through their public seed argument.

    The bundled simulator constructs ``default_rng(None)`` internally, which is
    unaffected by ``np.random.seed``. A temporary subclass supplies independent
    SeedSequence children to its WhiteNoise constructors, retaining the exact
    noise/filter algorithms. The original class and legacy RNG state are always
    restored. The enclosing simulation lock serializes calls from this package.
    """
    if seed is None:
        yield
        return
    original_white_noise = pyplnoise.WhiteNoise
    legacy_state = np.random.get_state()
    seed_sequence = np.random.SeedSequence(seed)

    class SeededWhiteNoise(original_white_noise):
        def __init__(self, f_sample: float, psd: float = 1.0, seed: Any = None) -> None:
            stream_seed = seed_sequence.spawn(1)[0] if seed is None else seed
            super().__init__(f_sample, psd=psd, seed=stream_seed)

    try:
        np.random.seed(seed)
        pyplnoise.WhiteNoise = SeededWhiteNoise
        yield
    finally:
        pyplnoise.WhiteNoise = original_white_noise
        np.random.set_state(legacy_state)


def _load_cache(cache_path: Path, settings: dict[str, Any], fs: float) -> NoiseData:
    """Load and check a cache without importing the simulation dependencies."""
    try:
        with np.load(cache_path, allow_pickle=False) as cached:
            metadata = json.loads(str(cached["metadata_json"].item()))
            if metadata.get("settings") != settings:
                raise ValueError("cached settings do not match this request")
            arrays = [np.asarray(cached[name], dtype=float) for name in ("time", "x2", "y2", "z2")]
        size = int(settings["size"])
        if any(array.ndim != 1 or array.size != size for array in arrays):
            raise ValueError("cached channel lengths do not match the requested sample count")
        metadata["cache_hit"] = True
        metadata["psd_units"] = "Hz^2/Hz"
        return NoiseData(*arrays, fs=fs, cache_path=cache_path, metadata=metadata)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            f"Cannot read noise cache {cache_path}: {exc}. "
            "Pass force_recompute=True to replace it."
        ) from exc


def generate_lisa_instrument_noise(
    duration: float = PRODUCTION_DURATION,
    fs: float = INSTRUMENT_FS,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_recompute: bool = False,
    *,
    allow_generate: bool = True,
    seed: int | None = INSTRUMENT_SEED,
    t0: float = INSTRUMENT_T0,
    physics_upsampling: int = INSTRUMENT_PHYSICS_UPSAMPLING,
    light_travel_time: float = STATIC_LIGHT_TRAVEL_TIME,
    lock: str = LOCK_CONFIGURATION,
    tm_asd: float = TM_ASD,
    oms_asd: float = OMS_ASD,
) -> NoiseData:
    """Return simulated X2/Y2/Z2 or reuse an identical request's NPZ cache.

    Parameters
    ----------
    duration, fs
        Requested duration [s] and sample frequency [Hz]. The notebook's sample
        convention is retained: ``size = int(duration // (1 / fs)) + 1``.
    cache_dir
        Output directory, created if needed. Both cache and temporary simulation
        files live here; intermediate instrument HDF5 files are removed afterward.
    force_recompute
        Replace the matching cache with a freshly generated realization.
    allow_generate
        If False, require an existing matching cache and never run a simulation.
        Combining False with force_recompute=True is an invalid request.
    seed
        Integer in [0, 2**32) for reproducible independent noise streams, or None
        for system entropy. An unseeded realization is still reusable from disk.
    t0, physics_upsampling, light_travel_time, lock, tm_asd, oms_asd
        Simulation settings from the original static equal-arm workflow. Only
        test-mass acceleration noise and ISI carrier OMS noise are enabled.

    Notes
    -----
    Duration, fs, seed, generation version, and all exposed instrument settings
    determine the cache key. The underlying releases are bundled under Project/.
    Seeding is an explicit reproducibility addition; the notebook did not seed
    instrument generation. The simulation equations and TDI math are unchanged.
    """
    duration, fs, t0 = float(duration), float(fs), float(t0)
    light_travel_time, tm_asd, oms_asd = float(light_travel_time), float(tm_asd), float(oms_asd)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive [s].")
    if force_recompute and not allow_generate:
        raise ValueError("force_recompute=True requires allow_generate=True.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be finite and positive [Hz].")
    if not np.isfinite(t0):
        raise ValueError("t0 must be finite [s].")
    if not np.isfinite(light_travel_time) or light_travel_time <= 0:
        raise ValueError("light_travel_time must be finite and positive [s].")
    if any(not np.isfinite(value) or value < 0 for value in (tm_asd, oms_asd)):
        raise ValueError("tm_asd and oms_asd must be finite and nonnegative.")
    if isinstance(physics_upsampling, bool) or not isinstance(physics_upsampling, (int, np.integer)) or physics_upsampling < 1:
        raise ValueError("physics_upsampling must be a positive integer.")
    if not isinstance(lock, str) or not lock.strip():
        raise ValueError("lock must be a nonempty LISAInstrument lock configuration string.")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
            raise ValueError("seed must be None or an integer in [0, 2**32).")
        seed = int(seed)
    dt = 1.0 / fs
    size = int(duration // dt) + 1
    if size < 2:
        raise ValueError("duration must span at least two samples at the requested fs.")
    settings: dict[str, Any] = {
        "cache_schema_version": _CACHE_SCHEMA_VERSION,
        "duration": duration,
        "fs": fs,
        "dt": dt,
        "size": size,
        "seed": seed,
        "t0": t0,
        "physics_upsampling": int(physics_upsampling),
        "light_travel_time": light_travel_time,
        "lock": lock,
        "tm_asd": tm_asd,
        "oms_asd": oms_asd,
        "central_frequency_hz": INSTRUMENT_CENTRAL_FREQ,
        "testmass_fknee_hz": PAPER_TM_FKNEE,
        "oms_fknee_hz": PAPER_OMS_FKNEE,
        "aafilter": None,
        "signals": "fluctuations",
        "backend": "lisainstrument-1.7.1_pytdi-2.2.1",
    }
    settings_json = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(settings_json.encode("utf-8")).hexdigest()
    cache_directory = Path(cache_dir).expanduser().resolve()
    cache_path = cache_directory / f"instrument_noise_{key[:24]}.npz"
    if cache_path.is_file() and not force_recompute:
        logger.info("Loading instrument noise from %s", cache_path)
        return _load_cache(cache_path, settings, fs)
    if not allow_generate:
        raise FileNotFoundError(
            f"No matching instrument-noise cache exists at {cache_path}. "
            "Set allow_generate=True to create it with these duration/fs/seed/settings."
        )

    Instrument, ForEachMOSA, Data, michelson, pyplnoise = load_instrument_stack()
    cache_directory.mkdir(parents=True, exist_ok=True)
    logger.info("Generating %.6g days of instrument noise at %.6g Hz", duration / 86400, fs)
    with _SIMULATION_LOCK, tempfile.TemporaryDirectory(prefix="lisa_simulation_", dir=cache_directory) as scratch:
        instrument_path = Path(scratch) / "instrument.h5"
        with _seed_simulator(pyplnoise, seed):
            instrument = Instrument(
                t0=t0, dt=dt, size=size,
                physics_upsampling=int(physics_upsampling),
                aafilter=None, lock=lock, orbits=light_travel_time,
                central_freq=INSTRUMENT_CENTRAL_FREQ,
            )
            instrument.disable_dopplers()
            instrument.disable_all_noises()
            instrument.testmass_asds = ForEachMOSA(tm_asd)
            instrument.oms_isi_carrier_asds = ForEachMOSA(oms_asd)
            instrument.write(instrument_path, mode="w")
        data = Data.from_instrument(str(instrument_path), signals="fluctuations")
        time = np.asarray(instrument.t, dtype=float)
        channels = []
        for name in ("X2", "Y2", "Z2"):
            logger.info("Computing second-generation Michelson %s", name)
            channel = getattr(michelson, name).build(**data.args)(data.measurements)
            channels.append(np.asarray(channel, dtype=float))

    metadata: dict[str, Any] = {
        "settings": settings,
        "cache_key": key,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_hit": False,
        "analysis_unit": "paper_carrier_frequency_scaling",
        "channel_units": "Hz",
        "psd_units": "Hz^2/Hz",
        "psd_label_convention": "Hz^2/Hz",
        "seed_method": "independent_pyplnoise_SeedSequence_streams" if seed is not None else "system_entropy",
    }
    temporary_cache: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".noise_cache_", suffix=".npz", dir=cache_directory, delete=False) as stream:
            temporary_cache = Path(stream.name)
            np.savez(stream, time=time, x2=channels[0], y2=channels[1], z2=channels[2], metadata_json=json.dumps(metadata, sort_keys=True))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_cache, cache_path)
    finally:
        if temporary_cache is not None and temporary_cache.exists():
            temporary_cache.unlink()
    return NoiseData(time, *channels, fs=fs, cache_path=cache_path, metadata=metadata)



@dataclass(frozen=True)
class LISANoiseGenerator:
    """Configure pure-data LISAInstrument/pytdi noise generation.

    Only test-mass acceleration and ISI carrier OMS noise are enabled, exactly
    as in the thesis reproduction. The six-laser lock and second-generation
    Michelson construction are delegated to the unchanged functional engine.
    No methods plot, normalize native Hz samples, or modify source datasets.

    Parameters
    ----------
    duration : float
        Last elapsed timestamp [s], including sample zero.
    fs : float
        Output cadence [Hz].
    cache_dir : str or Path
        Directory for settings-hashed NPZ results and transient simulation data.
    seed : int or None
        Reproducible independent noise-stream seed; None uses system entropy.
    t0 : float
        Simulation start [s].
    physics_upsampling : int
        Internal instrument sampling multiplier.
    light_travel_time : float
        Static equal-arm propagation time [s].
    lock : str
        LISAInstrument laser-lock configuration.
    tm_asd, oms_asd : float
        Test-mass acceleration ASD [m s⁻²/√Hz] and OMS displacement ASD [m/√Hz].
    """

    duration: float = PRODUCTION_DURATION
    fs: float = INSTRUMENT_FS
    cache_dir: str | Path = DEFAULT_CACHE_DIR
    seed: int | None = INSTRUMENT_SEED
    t0: float = INSTRUMENT_T0
    physics_upsampling: int = INSTRUMENT_PHYSICS_UPSAMPLING
    light_travel_time: float = STATIC_LIGHT_TRAVEL_TIME
    lock: str = LOCK_CONFIGURATION
    tm_asd: float = TM_ASD
    oms_asd: float = OMS_ASD

    def generate(self, *, force_recompute: bool = False,
                 allow_generate: bool = True) -> NoiseData:
        """Generate or load unchanged X2/Y2/Z2 arrays in Hz.

        Parameters
        ----------
        force_recompute : bool
            Explicitly replace a matching cached realization.
        allow_generate : bool
            False requires a matching cache, without importing the simulator.

        Returns
        -------
        NoiseData
            Time [s], native carrier fluctuations [Hz], and cache provenance.
        """
        return generate_lisa_instrument_noise(
            **asdict(self), force_recompute=force_recompute,
            allow_generate=allow_generate,
        )
