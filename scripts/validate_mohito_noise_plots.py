"""Redraw Main's three-baseline Mohito NOISE figures from saved production fits.

Run ``python scripts/validate_mohito_noise_plots.py`` to create an inspection
notebook/report and the canonical PNGs. Add ``--write-main`` to replace only the
two matching Main plot cells' outputs and snapshot metadata. This tool reads
NPZ summaries only: it never opens raw HDF5 files or runs generation or MCMC.
"""

from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import copy
from datetime import datetime
import io
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nbformat
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from lisa_pspline import config, get_combined_tm_oms_model, get_oms_model, get_tm_model
from validate_main_plots import _load_summary

ROLES = ("mohito_noise_model_plot", "mohito_noise_fit_plot")
MODELS = ("TM", "OMS", "TM+OMS")
MODEL_FUNCTIONS = (get_tm_model, get_oms_model, get_combined_tm_oms_model)
INSPECTION_DIR = config.DEFAULT_CACHE_DIR / "validation" / "mohito_noise_three_baselines_plots"
MAIN_PATH = PROJECT / "notebooks" / "Main_Pipeline.ipynb"


def load_saved_state() -> dict:
    """Load just the common spectrum and each model's small posterior summaries."""
    root = config.DEFAULT_CACHE_DIR / "production" / "mohito_noise_only"
    directories = dict(zip(MODELS, (root / name for name in ("tm", "oms", "tm_plus_oms"))))
    spectrum = _load_summary(directories["TM+OMS"] / "noise_periodograms.npz")
    fits = {model: _load_summary(path / "noise_pspline.npz", fit=True)
            for model, path in directories.items()}
    assert spectrum.blocks.shape == (36, 4276)
    assert spectrum.metadata["window"] == ["kaiser", 5.0]
    for (model, fit), function in zip(fits.items(), MODEL_FUNCTIONS):
        np.testing.assert_array_equal(fit.freq, spectrum.freq)
        np.testing.assert_array_equal(fit.parametric_psd, function(spectrum.freq))
        for key, expected in dict(parametric_model=model, n_iter=15000, burnin=1000,
                                  thin=2, seed=498, n_knots=15, n_blocks=36,
                                  n_kept=7000, initialization="log_periodogram_least_squares_interior").items():
            assert fit.metadata[key] == expected, (model, key, fit.metadata[key])
        assert np.all((fit.psd_lower_5 > 0) & (fit.psd_lower_5 <= fit.psd_median)
                      & (fit.psd_median <= fit.psd_upper_95))
    return dict(
        config=config, np=np, plt=plt, Path=Path,
        get_tm_model=get_tm_model, get_oms_model=get_oms_model,
        get_combined_tm_oms_model=get_combined_tm_oms_model,
        MOHITO_NOISE_PARAMETRIC_MODELS=MODELS, MOHITO_NOISE_MODEL_DIRS=directories,
        MOHITO_NOISE_OUTPUT_DIR=directories["TM+OMS"], FIGURE_DPI=200,
        mohito_noise_spectrum=spectrum, mohito_noise_fits=fits,
        mohito_noise_fit=fits["TM+OMS"], DURATION=config.PRODUCTION_DURATION,
    )


def _plot_cells(notebook) -> list:
    selected = [cell for cell in notebook.cells if cell.cell_type == "code"
                and cell.metadata.get("lisa_role") in ROLES]
    assert [cell.metadata["lisa_role"] for cell in selected] == list(ROLES)
    forbidden = {"fit_pspline_psd", "load_mohito_noise", "generate_lisa_instrument_noise",
                 "compute_blocked_periodograms", "File"}
    for cell in selected:
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node, ast.Call):
                name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
                assert name not in forbidden, f"Unexpected analysis/read call in plot cell: {name}"
    return selected


def _check_line(line, freq, values) -> None:
    np.testing.assert_array_equal(line.get_xdata(), freq)
    np.testing.assert_array_equal(line.get_ydata(), values)


def _check_figure(figure, role: str, position: int, state: dict) -> dict:
    """Inspect plotted arrays, including both sides of the credible-band polygon."""
    assert len(figure.axes) == 1, "These PSD figures must not contain relative-error axes."
    axis = figure.axes[0]
    spectrum = state["mohito_noise_spectrum"]
    assert axis.get_xscale() == axis.get_yscale() == "log"
    assert "error" not in axis.get_ylabel().lower()
    _check_line(axis.lines[0], spectrum.freq, spectrum.blocks[0])
    if role == "mohito_noise_model_plot":
        assert len(axis.lines) == 5 and position == 0
        _check_line(axis.lines[1], spectrum.freq, spectrum.mean)
        for line, function in zip(axis.lines[2:], MODEL_FUNCTIONS):
            _check_line(line, spectrum.freq, function(spectrum.freq))
        model = "all reference models"
    else:
        model = MODELS[position]
        fit = state["mohito_noise_fits"][model]
        assert len(axis.lines) == 5
        assert axis.get_title().endswith(f"{model} baseline")
        assert axis.lines[4].get_label() == f"{model} parametric component"
        _check_line(axis.lines[1], fit.freq, fit.psd_lower_5)
        _check_line(axis.lines[2], fit.freq, fit.psd_upper_95)
        _check_line(axis.lines[3], fit.freq, fit.psd_median)
        _check_line(axis.lines[4], fit.freq, fit.parametric_psd)
        assert len(axis.collections) == 1
        polygons = axis.collections[0].get_paths()
        assert len(polygons) == 1
        expected = np.vstack((np.column_stack((fit.freq, fit.psd_lower_5)),
                              np.column_stack((fit.freq, fit.psd_upper_95))))
        np.testing.assert_array_equal(np.unique(polygons[0].vertices, axis=0),
                                      np.unique(expected, axis=0))
        assert axis.get_ylim()[0] <= fit.psd_lower_5.min()
        assert axis.get_ylim()[1] >= fit.psd_upper_95.max()
    return dict(model=model, title=axis.get_title(), axes=1,
                line_labels=[line.get_label() for line in axis.lines],
                ylim=list(axis.get_ylim()), xlabel=axis.get_xlabel(), ylabel=axis.get_ylabel())


def _write_main_outputs(rendered: list, snapshot: dict) -> None:
    """Preserve all current Main content outside the two selected output cells."""
    current = nbformat.read(MAIN_PATH, as_version=4)
    before = copy.deepcopy(current)
    by_role = {cell.metadata["lisa_role"]: cell for cell in rendered}
    for cell in _plot_cells(current):
        role = cell.metadata["lisa_role"]
        assert cell.source == by_role[role].source, "Main plot source changed during rendering."
        cell.outputs = copy.deepcopy(by_role[role].outputs)
        cell.execution_count = None
        cell.metadata["lisa_saved_result_snapshot"] = dict(
            snapshot, layout="single_psd_panel" if role.endswith("fit_plot") else "single_model_panel"
        )
    assert current.metadata == before.metadata
    for old, new in zip(before.cells, current.cells):
        if old.metadata.get("lisa_role") not in ROLES:
            assert old == new
        else:
            assert old.source == new.source
    nbformat.validate(current)
    nbformat.write(current, MAIN_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-main", action="store_true")
    args = parser.parse_args()
    source = nbformat.read(MAIN_PATH, as_version=4)
    cells = _plot_cells(source)
    state = load_saved_state()
    inputs = [state["MOHITO_NOISE_OUTPUT_DIR"] / "noise_periodograms.npz",
              *(path / "noise_pspline.npz" for path in state["MOHITO_NOISE_MODEL_DIRS"].values())]
    stamps = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in inputs}
    snapshot = dict(analysis="official_noise_three_baselines", date=datetime.now(ZoneInfo("America/New_York")).date().isoformat(),
                    duration_seconds=config.PRODUCTION_DURATION, models=list(MODELS), n_iter=15000)
    INSPECTION_DIR.mkdir(parents=True, exist_ok=True)
    bootstrap = nbformat.v4.new_code_cell(
        "from pathlib import Path\nimport runpy\n"
        f"helpers = runpy.run_path(str(Path({str(PROJECT)!r}) / 'scripts' / 'validate_mohito_noise_plots.py'))\n"
        "globals().update(helpers['load_saved_state']())\n"
    )
    bootstrap.execution_count = 1
    inspection = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
        "# Saved production Mohito NOISE: three baseline fits\n\n"
        "These exact Main plotting cells use the same first-six-month periodogram matrix and "
        "saved 15,000-iteration TM, OMS, and TM+OMS fits. No raw HDF5 reading, generation, "
        "or MCMC is performed here. The bootstrap reproduces the saved-result redraw."
    ), bootstrap], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    report = dict(snapshot=snapshot, saved_inputs=stamps, figures=[])
    rendered = []
    original_show = plt.show
    try:
        for count, source_cell in enumerate(cells, start=2):
            cell = copy.deepcopy(source_cell)
            cell.execution_count, cell.outputs = count, []
            role, shown = cell.metadata["lisa_role"], []

            def show(*unused_args, **unused_kwargs):
                for number in plt.get_fignums():
                    figure = plt.figure(number)
                    checked = _check_figure(figure, role, len(shown), state)
                    path = INSPECTION_DIR / f"{role}_{len(shown) + 1}.png"
                    figure.savefig(path, dpi=200, bbox_inches="tight")
                    cell.outputs.append(nbformat.v4.new_output("display_data", data={
                        "image/png": base64.b64encode(path.read_bytes()).decode("ascii")}, metadata={}))
                    report["figures"].append(dict(role=role, path=str(path), **checked))
                    shown.append(path)
                    plt.close(figure)

            plt.show = show
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                exec(compile(cell.source, f"Main_Pipeline:{role}", "exec"), state)
            if stream.getvalue():
                cell.outputs.insert(0, nbformat.v4.new_output("stream", name="stdout", text=stream.getvalue()))
            assert len(shown) == (1 if role == ROLES[0] else 3), (role, len(shown))
            rendered.append(cell)
            inspection.cells.append(cell)
            print(f"Validated {role}: {len(shown)} figure(s)", flush=True)
    finally:
        plt.show = original_show
        plt.close("all")
    for filename, stamp in stamps.items():
        path = Path(filename)
        assert (path.stat().st_size, path.stat().st_mtime_ns) == stamp, f"Saved scientific input changed: {path}"
    nbformat.validate(inspection)
    nbformat.write(inspection, INSPECTION_DIR / "Mohito_noise_three_baselines.executed.ipynb")
    if args.write_main:
        _write_main_outputs(rendered, snapshot)
    report.update(status="passed", wrote_main=args.write_main)
    (INSPECTION_DIR / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Passed: {INSPECTION_DIR}")


if __name__ == "__main__":
    main()
