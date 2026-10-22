"""Render Main's inline plotting cells from saved fits, without rerunning MCMC.

Production caches are the default. Pass --quicktest for the isolated validation
caches, and --method mohito_native to inspect that saved injection study.
"""

from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nbformat
import numpy as np
from h5py import File
from scipy.signal import welch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import lisa_pspline
from lisa_pspline import config

ROLES = {
    "tdi_time_plot", "transfer_plot", "noise_models_plot", "noise_fit_plot",
    "source_overview_plot", "comparison_plot",
}
LEGACY_HELPERS = {
    "plot_noise_overview", "plot_transfer_functions", "plot_pspline_fit",
    "plot_injection_comparison", "save_figure",
}


def _load_summary(path: Path, *, fit: bool = False) -> SimpleNamespace:
    """Read named NPZ summaries only; never decompress saved posterior chains."""
    keys = ("freq", "psd_lower_5", "psd_median", "psd_upper_95", "parametric_psd") if fit else (
        "freq", "blocks", "mean", "fs"
    )
    with np.load(path, allow_pickle=False) as saved:
        values = {key: saved[key] for key in keys}
        metadata = json.loads(str(saved["metadata_json"].item()))
    for key, array in values.items():
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Nonfinite saved {key}: {path}")
    if not fit:
        if values["blocks"].shape[-1] != values["freq"].size:
            raise ValueError(f"Saved periodogram dimensions disagree: {path}")
        np.testing.assert_array_equal(values["mean"], values["blocks"].mean(axis=0))
        values.update({"n_blocks": values["blocks"].shape[0], "block_size": metadata["block_size"]})
    else:
        if any(values[key].shape != values["freq"].shape for key in keys[1:]):
            raise ValueError(f"Saved fit dimensions disagree: {path}")
    return SimpleNamespace(**values, metadata=metadata)


def load_saved_state(method: str = "cross_dataset", quicktest: bool = False) -> dict:
    """Reconstruct the plotting namespace using existing cache files only."""
    if method not in {"cross_dataset", "mohito_native"}:
        raise ValueError("Unknown injection method.")
    cache_root = config.DEFAULT_CACHE_DIR / "validation" if quicktest else config.DEFAULT_CACHE_DIR
    run = "quicktest" if quicktest else "production"
    saved_output = cache_root / run
    duration = config.QUICKTEST_DURATION if quicktest else config.PRODUCTION_DURATION
    required = (
        "matched_noise_periodograms.npz", "matched_noise_pspline.npz",
        "source_periodograms.npz", "source_plus_noise_periodograms.npz",
        "source_plus_noise_pspline.npz",
    )
    studies = [path for path in (saved_output / method).rglob("injection_metadata.json")
               if all((path.parent / name).is_file() for name in required)]
    if not studies:
        raise FileNotFoundError(f"No complete saved {run} {method} study under {saved_output / method}")
    metadata_path = max(studies, key=lambda path: path.stat().st_mtime_ns)
    saved_study = metadata_path.parent
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["method"] != method:
        raise ValueError(f"Method/provenance mismatch: {metadata_path}")
    source_file = Path(metadata["source"]["path"])
    noise = lisa_pspline.generate_lisa_instrument_noise(
        duration=duration, cache_dir=cache_root, allow_generate=False,
    )
    source_scale = metadata.get("amplitude_scale", 1.0)
    if method == "mohito_native":
        injection = lisa_pspline.inject_mohito_native(
            source_file, Path(metadata["noise"]["path"]), duration=duration,
            amplitude_scale=source_scale,
        )
    else:
        injection = lisa_pspline.inject_cross_dataset(
            source_file, noise.x2, fs=noise.fs, amplitude_scale=source_scale,
            combination_mode=metadata["combination_mode"],
        )
    noise_spectrum = _load_summary(saved_output / "noise_periodograms.npz")
    noise_fit = _load_summary(saved_output / "noise_pspline.npz", fit=True)
    matched_spectrum = _load_summary(saved_study / "matched_noise_periodograms.npz")
    matched_fit = _load_summary(saved_study / "matched_noise_pspline.npz", fit=True)
    source_spectrum = _load_summary(saved_study / "source_periodograms.npz")
    combined_spectrum = _load_summary(saved_study / "source_plus_noise_periodograms.npz")
    combined_fit = _load_summary(saved_study / "source_plus_noise_pspline.npz", fit=True)
    for result in (matched_spectrum, matched_fit, source_spectrum, combined_fit):
        np.testing.assert_array_equal(result.freq, combined_spectrum.freq)
    if injection.time[0] != 0 or not np.isclose(injection.time[-1], duration, atol=1 / injection.fs):
        raise AssertionError("Reconstructed injection does not cover the selected duration from file start.")
    np.testing.assert_array_equal(injection.combined, injection.source + injection.noise)
    validation = config.DEFAULT_CACHE_DIR / "validation" / "main_inline_plots" / run / method
    validation.mkdir(parents=True, exist_ok=True)
    inputs = [noise.cache_path, saved_output / "noise_periodograms.npz", saved_output / "noise_pspline.npz",
              metadata_path, *(saved_study / name for name in required)]
    state = {name: getattr(lisa_pspline, name) for name in lisa_pspline.__all__}
    state.update(
        np=np, plt=plt, Path=Path, File=File, welch=welch, config=config,
        noise=noise, noise_spectrum=noise_spectrum, noise_fit=noise_fit,
        injection=injection, source_spectrum=source_spectrum,
        matched_noise_spectrum=matched_spectrum, matched_noise_fit=matched_fit,
        combined_spectrum=combined_spectrum, combined_fit=combined_fit,
        QUICKTEST=quicktest, RUN_PSPLINE=True, RUN_INJECTION=True,
        INJECTION_METHOD=method, MOHITO_SOURCE_FILE=source_file,
        SOURCE_COMBINATION_MODE=metadata["combination_mode"], SOURCE_AMPLITUDE_SCALE=source_scale,
        DURATION=duration, FS=noise.fs, FIGURE_DPI=200,
        PSPLINE_RELATIVE_ERROR_LIMITS=(-0.03, 0.03),
        OUTPUT_DIR=validation, PLOT_DIR=validation / "plots", STUDY_DIR=validation / "study",
        SAVED_OUTPUT_DIR=saved_output, SAVED_STUDY_DIR=saved_study,
        _validation_dir=validation, _saved_inputs=inputs,
    )
    for path in (state["PLOT_DIR"], state["STUDY_DIR"] / "plots"):
        path.mkdir(parents=True, exist_ok=True)
    return state


def _check_inline_sources(notebook: nbformat.NotebookNode) -> list:
    """Reject legacy helper imports/calls and select the exact six plotting cells."""
    selected = []
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        tree = ast.parse(cell.source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if (node.module or "").startswith("lisa_pspline.plotting") or (
                    node.module == "lisa_pspline" and any(alias.name == "plotting" for alias in node.names)
                ):
                    raise AssertionError("Main still imports lisa_pspline.plotting.")
            if isinstance(node, ast.Import) and any(alias.name.startswith("lisa_pspline.plotting") for alias in node.names):
                raise AssertionError("Main still imports lisa_pspline.plotting.")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in LEGACY_HELPERS:
                raise AssertionError(f"Main still calls shared plotting helper {node.func.id}.")
        role = cell.metadata.get("lisa_role")
        if role in ROLES:
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {
                    "fit_pspline_psd", "generate_lisa_instrument_noise", "inject_mohito_native", "inject_cross_dataset"
                }:
                    raise AssertionError(f"Plot cell {role} contains pipeline computation {node.func.id}.")
            selected.append(cell)
    roles = [cell.metadata["lisa_role"] for cell in selected]
    if len(roles) != len(ROLES) or set(roles) != ROLES:
        raise AssertionError(f"Expected six Main plotting roles; found {roles}. Rebuild Main first.")
    return selected


def _check_source_seconds(figure, injection) -> dict:
    """Verify plotted x data and full-duration limits, rather than just its label."""
    axis = figure.axes[1]
    if "[s]" not in axis.get_xlabel():
        raise AssertionError("Source overview's second axis must label elapsed seconds [s].")
    displayed = np.asarray(axis.lines[0].get_xdata(), dtype=float)
    stride = int(round((displayed[1] - displayed[0]) * injection.fs))
    if stride < 1:
        raise AssertionError("Invalid source overview display stride.")
    np.testing.assert_array_equal(displayed, injection.time[::stride])
    np.testing.assert_allclose(axis.get_xlim(), (0, injection.time[-1]), rtol=1e-12, atol=1e-8)
    return {"xlabel": axis.get_xlabel(), "xlim_seconds": list(axis.get_xlim()),
            "display_stride": stride, "displayed_last_second": float(displayed[-1]),
            "record_last_second": float(injection.time[-1])}


def main() -> None:
    """Capture inline figures and an executed, reproducible inspection notebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quicktest", action="store_true")
    parser.add_argument("--method", choices=("cross_dataset", "mohito_native"), default="cross_dataset")
    args = parser.parse_args()
    notebook = nbformat.read(PROJECT / "notebooks" / "Main_Pipeline.ipynb", as_version=4)
    cells = _check_inline_sources(notebook)
    state = load_saved_state(args.method, args.quicktest)
    directory = state["_validation_dir"]
    stamps = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in state["_saved_inputs"]}
    bootstrap = nbformat.v4.new_code_cell(
        "# Load existing summaries and raw time series; no generation or MCMC.\n"
        "from pathlib import Path\nimport runpy\n"
        f"helpers = runpy.run_path(str(Path({str(PROJECT)!r}) / 'scripts' / 'validate_main_plots.py'))\n"
        f"globals().update(helpers['load_saved_state']({args.method!r}, {args.quicktest!r}))\n"
    )
    bootstrap.execution_count = 1
    executed = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
        "# Main inline plot validation\n\nThese exact Main plotting cells were rendered from saved "
        "periodogram and posterior summaries. The bootstrap reloads the same caches and injection "
        "provenance without regenerating noise or rerunning MCMC. PNG copies are beside this notebook."
    ), bootstrap])
    executed.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    report = {"method": args.method, "quicktest": args.quicktest,
              "saved_study": str(state["SAVED_STUDY_DIR"]), "saved_inputs": stamps, "plots": []}
    original_show = plt.show
    try:
        for index, source in enumerate(cells, start=2):
            cell = copy.deepcopy(source)
            cell.execution_count, cell.outputs = index, []
            role = cell.metadata["lisa_role"]
            row = {"role": role, "pngs": []}

            def show(*unused_args, **unused_kwargs):
                for number in plt.get_fignums():
                    figure = plt.figure(number)
                    path = directory / f"{role}_{len(row['pngs']) + 1}.png"
                    figure.savefig(path, dpi=200, bbox_inches="tight")
                    row["pngs"].append(str(path))
                    if role == "source_overview_plot":
                        row["source_seconds_check"] = _check_source_seconds(figure, state["injection"])
                    cell.outputs.append(nbformat.v4.new_output(
                        "display_data", data={"image/png": base64.b64encode(path.read_bytes()).decode("ascii")}, metadata={}
                    ))
                    plt.close(figure)

            plt.show = show
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                exec(compile(cell.source, f"Main_Pipeline:{role}", "exec"), state)
            if stream.getvalue():
                cell.outputs.insert(0, nbformat.v4.new_output("stream", name="stdout", text=stream.getvalue()))
            if not row["pngs"]:
                raise AssertionError(f"Main plot cell {role} did not show a figure.")
            executed.cells.append(cell)
            report["plots"].append(row)
            print(f"Rendered {role}: {len(row['pngs'])} figure(s)", flush=True)
    finally:
        plt.show = original_show
        plt.close("all")
    for filename, stamp in stamps.items():
        path = Path(filename)
        if (path.stat().st_size, path.stat().st_mtime_ns) != stamp:
            raise AssertionError(f"A saved input changed during plotting: {filename}")
    nbformat.validate(executed)
    nbformat.write(executed, directory / "Main_inline_plots.executed.ipynb")
    (directory / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Passed: {directory}")


if __name__ == "__main__":
    main()
