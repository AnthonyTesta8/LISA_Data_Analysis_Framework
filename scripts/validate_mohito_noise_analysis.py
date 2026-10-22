"""Fit the official Mohito NOISE first six months independently of any source.

The default run checks a short chain on the same 36-block input before running
the requested 15,000-iteration production chain. Outputs are isolated from all
generated instrument-noise and source-injection studies.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from lisa_pspline import config, compute_blocked_periodograms, fit_pspline_psd
from lisa_pspline.artifacts import save_periodograms, save_pspline_result
from lisa_pspline.mohito_noise import load_mohito_noise
from lisa_pspline.noise_models import get_combined_tm_oms_model, get_oms_model, get_tm_model


def _json_value(value):
    """Keep saved provenance pickle-free and readable outside Python."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}.")


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, default=_json_value), encoding="utf-8")


MODELS = {
    "TM": ("tm", get_tm_model),
    "OMS": ("oms", get_oms_model),
    "TM+OMS": ("tm_plus_oms", get_combined_tm_oms_model),
}


def _normalized(value):
    """Compare metadata consistently across JSON lists and Python tuples."""
    return json.loads(json.dumps(value, default=_json_value))


def _validate_existing_input(directory: Path, spectrum, metadata: dict, settings: dict) -> None:
    """Require identical native input, blocked data and model-specific settings."""
    metadata_path = directory / "noise_metadata.json"
    spectrum_path = directory / "noise_periodograms.npz"
    if not metadata_path.is_file() or not spectrum_path.is_file():
        raise ValueError(f"Cannot reuse {directory}: input metadata or periodograms are missing.")
    saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if saved_metadata.get("fit_settings") != settings:
        raise ValueError(f"Cannot reuse {directory}: fit settings differ.")
    required_keys = (
        "analysis", "path", "channel", "fs", "dt", "absolute_start_seconds",
        "record_size", "samples_loaded", "requested_duration_seconds",
        "segment_selection", "segment_start_seconds", "segment_start_index",
        "unit_handling", "first_file_sample_index", "last_file_sample_index",
        "sample_count", "duration_seconds", "elapsed_start_seconds",
        "elapsed_stop_seconds", "analysis_frequency_range_hz", "periodogram",
    )
    for key in required_keys:
        if key == "periodogram":
            continue  # Complete saved arrays and processing keys are checked below.
        if _normalized(saved_metadata.get(key)) != _normalized(metadata[key]):
            raise ValueError(f"Cannot reuse {directory}: input provenance differs at {key}.")
    for key in ("native_x2_sha256", "source_file_stat"):
        # Older combined-model output predates these fingerprints. Its native
        # provenance and complete saved periodogram are still checked exactly.
        if key in saved_metadata and saved_metadata[key] != metadata[key]:
            raise ValueError(f"Cannot reuse {directory}: input fingerprint differs at {key}.")
    with np.load(spectrum_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["freq"], spectrum.freq)
        np.testing.assert_array_equal(saved["blocks"], spectrum.blocks)
        np.testing.assert_array_equal(saved["mean"], spectrum.mean)
        assert float(saved["fs"].item()) == spectrum.fs
        saved_processing = json.loads(saved["metadata_json"].item())
        for key, value in saved_processing.items():
            assert value == _normalized(spectrum.metadata[key]), (key, value)


def _load_existing_fit(fit_path: Path, settings: dict):
    """Load the summaries and diagnostic chains needed for reuse verification."""
    with np.load(fit_path, allow_pickle=False) as saved:
        fit_metadata = json.loads(saved["metadata_json"].item())
        for key in ("parametric_model", "n_knots", "n_iter", "burnin", "thin", "seed"):
            if fit_metadata.get(key) != settings[key]:
                raise ValueError(f"Cannot reuse {fit_path}: saved sampler setting {key} differs.")
        if fit_metadata.get("initialization") != "log_periodogram_least_squares_interior":
            raise ValueError(f"Cannot reuse {fit_path}: log-periodogram initialization is not verified.")
        if not fit_metadata.get("blocked") or fit_metadata.get("n_blocks") != 36:
            raise ValueError(f"Cannot reuse {fit_path}: saved blocked likelihood differs.")
        chains = {
            name: saved[f"chain_{name}"]
            for name in ("log_psd", "log_posterior", "log_likelihood", "iteration")
        }
        return SimpleNamespace(
            freq=saved["freq"], parametric_psd=saved["parametric_psd"],
            psd_lower_5=saved["psd_lower_5"], psd_median=saved["psd_median"],
            psd_upper_95=saved["psd_upper_95"], log_draws=chains["log_psd"],
            mcmc_chains=chains, acceptance_rate=fit_metadata.get("acceptance_rate"),
        )


def _check_fit(result, spectrum, model: str, settings: dict) -> None:
    """Check exact reference PSD, frequency/iteration grids and finite summaries."""
    np.testing.assert_array_equal(result.freq, spectrum.freq)
    np.testing.assert_array_equal(result.parametric_psd, MODELS[model][1](spectrum.freq))
    assert np.all(result.psd_lower_5 > 0)
    assert np.all(result.psd_lower_5 <= result.psd_median)
    assert np.all(result.psd_median <= result.psd_upper_95)
    assert np.all(np.isfinite(result.psd_upper_95))
    expected_iterations = np.arange(settings["burnin"], settings["n_iter"], settings["thin"])
    np.testing.assert_array_equal(result.mcmc_chains["iteration"], expected_iterations)
    assert result.log_draws.shape == (expected_iterations.size, spectrum.freq.size)
    assert np.all(np.isfinite(result.log_draws))
    for name in ("log_posterior", "log_likelihood"):
        assert result.mcmc_chains[name].shape == expected_iterations.shape
        assert np.all(np.isfinite(result.mcmc_chains[name]))


def _fit_and_save(spectrum, metadata: dict, directory: Path, *, production: bool,
                  model: str, reuse_existing: bool) -> dict:
    """Run one unchanged npc chain and retain summaries plus coarse trace data."""
    directory.mkdir(parents=True, exist_ok=True)
    fit_path = directory / "noise_pspline.npz"
    n_iter, burnin, thin = (15000, 1000, 2) if production else (1000, 500, 5)
    settings = dict(
        parametric_model=model, n_knots=15, n_iter=n_iter, burnin=burnin,
        thin=thin, seed=498, initial_weights="log_periodogram",
    )
    metadata = dict(metadata, parametric_model=model,
                    reference_note=f"{model} is a parametric reference, not a known true native PSD.")
    run_metadata = dict(metadata, fit_settings=settings)
    if fit_path.exists():
        if not reuse_existing:
            raise FileExistsError(f"A fit already exists at {fit_path}; use --reuse-existing to verify it.")
        start = time.monotonic()
        _validate_existing_input(directory, spectrum, metadata, settings)
        existing = _load_existing_fit(fit_path, settings)
        _check_fit(existing, spectrum, model, settings)
        report = {
            "status": "reused_verified", "production": production, "model": model,
            "settings": settings, "fit": str(fit_path),
            "validation_seconds": round(time.monotonic() - start, 3),
            "n_retained": existing.log_draws.shape[0],
            "checks": ["exact input provenance", "exact blocked periodograms", "exact model baseline",
                       "exact retained iteration grid", "finite chains", "positive ordered credible band"],
        }
        print(json.dumps(report), flush=True)
        return report
    save_periodograms(spectrum, directory / "noise_periodograms.npz")
    _write_json(directory / "noise_metadata.json", run_metadata)
    label = "production" if production else "same-data short-chain validation"
    print(f"Starting {label}: {settings}; shape={spectrum.blocks.shape}", flush=True)
    start = time.monotonic()
    result = fit_pspline_psd(spectrum.freq, spectrum.blocks, **settings)
    fit_seconds = time.monotonic() - start
    _check_fit(result, spectrum, model, settings)
    posterior = result.mcmc_chains["log_posterior"]
    likelihood = result.mcmc_chains["log_likelihood"]
    assert np.all(np.isfinite(posterior)) and np.all(np.isfinite(likelihood))
    integrated_ratio = float(
        np.trapezoid(result.psd_median, result.freq) / np.trapezoid(spectrum.mean, spectrum.freq)
    )
    chunks = np.array_split(np.arange(posterior.size), 10)
    trace = [dict(
        first_iteration=int(result.mcmc_chains["iteration"][indices[0]]),
        last_iteration=int(result.mcmc_chains["iteration"][indices[-1]]),
        mean_log_posterior=float(np.mean(posterior[indices])),
        std_log_posterior=float(np.std(posterior[indices])),
        mean_log_likelihood=float(np.mean(likelihood[indices])),
    ) for indices in chunks if indices.size]
    report = {
        "status": "passed", "production": production, "model": model,
        "input": metadata, "settings": settings,
        "fit_seconds": round(fit_seconds, 3), "n_retained": result.log_draws.shape[0],
        "parametric_model_verified": f"exact {MODELS[model][1].__name__}(freq)",
        "checks": ["unchanged native file-start X2", "36 complete five-day beta-5 blocks",
                   "exact model baseline", "exact retained iteration grid", "finite chains",
                   "positive ordered credible band"],
        "median_psd_min_max": [float(result.psd_median.min()), float(result.psd_median.max())],
        "mean_periodogram_min_max": [float(spectrum.mean.min()), float(spectrum.mean.max())],
        "uniform_band_min_max": [float(result.psd_lower_5.min()), float(result.psd_upper_95.max())],
        "integrated_median_to_mean_periodogram_ratio": integrated_ratio,
        "acceptance_rate": result.acceptance_rate,
        "retained_trace_deciles": trace,
        "interpretation": "Single-chain execution and numerical checks; these do not establish MCMC convergence.",
        "reference_note": f"{model} is a parametric reference for native Mohito NOISE, not a known true native PSD.",
    }
    print(f"Fit finished in {fit_seconds:.1f}s; saving retained chains to {fit_path}", flush=True)
    start = time.monotonic()
    save_pspline_result(result, fit_path)
    report["save_seconds"] = round(time.monotonic() - start, 3)
    report["fit_file_bytes"] = fit_path.stat().st_size
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(directory / "validation_report.json", report)
    print(json.dumps({
        "run": label, "model": model, "fit": str(fit_path), "fit_seconds": report["fit_seconds"],
        "save_seconds": report["save_seconds"], "retained": report["n_retained"],
        "median_psd_min_max": report["median_psd_min_max"], "integrated_ratio": integrated_ratio,
    }), flush=True)
    return report


def main() -> None:
    """Load file-start X2, verify the block grid, then run the requested chains."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-file", type=Path, help="Override the official NOISE_*.h5 path.")
    parser.add_argument("--quick-only", action="store_true", help="Only run the 1000/500 chain on the six-month input.")
    parser.add_argument("--skip-quick", action="store_true", help="Run production after an already reviewed short-chain check.")
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS),
                        help="Parametric references to fit, in order (default: TM OMS TM+OMS).")
    parser.add_argument("--reuse-existing", action="store_true",
                        help="Validate identical input/settings/baseline and reuse matching fits without writing them.")
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not repeat a model")
    if args.quick_only and args.skip_quick:
        parser.error("--quick-only and --skip-quick cannot be combined")
    print("Loading first six months of official Mohito NOISE X2; no source file is used.", flush=True)
    noise = load_mohito_noise(args.noise_file, duration=config.PRODUCTION_DURATION)
    assert noise.x2.size == 6311521
    assert noise.time[0] == 0.0 and noise.time[-1] == 15778800.0
    spectrum = compute_blocked_periodograms(noise.x2, fs=noise.fs)
    assert spectrum.block_size == 172796 and spectrum.n_blocks == 36
    metadata = dict(noise.metadata)
    metadata.update(
        analysis="official_mohito_noise_only", path=str(noise.path), channel="tdis/X2",
        segment_selection="file_start", first_file_sample_index=0,
        last_file_sample_index=int(noise.x2.size - 1), sample_count=int(noise.x2.size),
        duration_seconds=float(config.PRODUCTION_DURATION),
        elapsed_start_seconds=float(noise.time[0]), elapsed_stop_seconds=float(noise.time[-1]),
        fs=float(noise.fs), dt=float(noise.dt),
        native_x2_sha256=hashlib.sha256(np.ascontiguousarray(noise.x2).view(np.uint8)).hexdigest(),
        source_file_stat={"bytes": noise.path.stat().st_size, "mtime_ns": noise.path.stat().st_mtime_ns},
        analysis_frequency_range_hz=[float(spectrum.freq[0]), float(spectrum.freq[-1])],
        periodogram=spectrum.metadata,
        reference_note="Named paper models are parametric references, not native-noise truth curves.",
    )
    print(f"Loaded {noise.path.name}: {noise.x2.size:,} samples, {spectrum.blocks.shape}; "
          f"elapsed {noise.time[0]:g}..{noise.time[-1]:g}s", flush=True)
    for model in args.models:
        model_directory = MODELS[model][0]
        if not args.skip_quick:
            _fit_and_save(
                spectrum, metadata,
                config.DEFAULT_CACHE_DIR / "validation" / "mohito_noise_only" / model_directory,
                production=False, model=model, reuse_existing=args.reuse_existing,
            )
        if not args.quick_only:
            _fit_and_save(
                spectrum, metadata,
                config.DEFAULT_CACHE_DIR / "production" / "mohito_noise_only" / model_directory,
                production=True, model=model, reuse_existing=args.reuse_existing,
            )


if __name__ == "__main__":
    main()
