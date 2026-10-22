"""Portable, pickle-free NPZ output for independent analysis notebooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _json_value(value: Any) -> Any:
    """Convert scientific metadata to portable JSON values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported metadata type: {type(value).__name__}")


def _npz_path(path: str | Path) -> Path:
    """Return the actual path NumPy will write, including the archive suffix."""
    path = Path(path).expanduser().resolve()
    return path if path.suffix == ".npz" else Path(str(path) + ".npz")


def save_periodograms(spectrum: Any, path: str | Path) -> Path:
    """Persist the full block matrix, its mean, frequency grid and sampling rate."""
    path = _npz_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, freq=spectrum.freq, blocks=spectrum.blocks,
                        mean=spectrum.mean, fs=spectrum.fs,
                        metadata_json=json.dumps(spectrum.metadata, default=_json_value))
    return path


def save_pspline_result(result: Any, path: str | Path) -> Path:
    """Save all retained chains and summaries without pickled Python objects."""
    path = _npz_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(result.metadata)
    metadata["acceptance_rate"] = result.acceptance_rate
    metadata["artifact_schema_version"] = 2
    optional_arrays = {}
    for name in ("reference_psd", "relative_error"):
        values = getattr(result, name, None)
        if values is not None:
            optional_arrays[name] = values
    np.savez_compressed(
        path, freq=result.freq, psd_median=result.psd_median,
        psd_lower_5=result.psd_lower_5, psd_upper_95=result.psd_upper_95,
        parametric_psd=result.parametric_psd, knots=result.knots,
        metadata_json=json.dumps(metadata, default=_json_value),
        **{f"chain_{name}": values for name, values in result.mcmc_chains.items()},
        **optional_arrays,
    )
    return path
