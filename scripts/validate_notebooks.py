"""Execute quick-test notebook copies with the invoking Python interpreter.

All kernels, caches, figures and executed copies stay in data_cache/validation.
The production notebook sources and their six-month defaults remain untouched.
"""

from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import io
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback

import nbformat

PROJECT = Path(__file__).resolve().parents[1]


def execute_direct(notebook: nbformat.NotebookNode, *, workdir: Path) -> None:
    """Execute exact Python code cells in order without starting a kernel.

    One namespace is shared across cells. Matplotlib uses Agg; explicit ``show``
    calls and figures left open at a cell boundary become embedded PNG outputs.
    Standard output/error and execution counts are retained. Failed cells record
    a notebook error before re-raising, so the caller can save the executed prefix.
    IPython magics and shell escapes are unsupported and fail with a clear error.
    This runner does not claim to emulate the rest of the IPython display system.
    """
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    namespace = {"__name__": "__main__"}
    stdout, stderr = io.StringIO(), io.StringIO()
    current_outputs: list = []
    original_show, original_cwd = plt.show, Path.cwd()
    root_logger = logging.getLogger()
    original_handlers, original_log_level = root_logger.handlers[:], root_logger.level
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    def flush_streams() -> None:
        """Keep stream text in order with figures within the current cell."""
        for name, stream in (("stdout", stdout), ("stderr", stderr)):
            value = stream.getvalue()
            if value:
                current_outputs.append(nbformat.v4.new_output("stream", name=name, text=value))
                stream.seek(0)
                stream.truncate(0)

    def capture_figures(*_args: object, **_kwargs: object) -> None:
        """Embed all currently open figures; display changes no scientific arrays."""
        flush_streams()
        for number in plt.get_fignums():
            fig = plt.figure(number)
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
            current_outputs.append(nbformat.v4.new_output("display_data", data={
                "image/png": base64.b64encode(buffer.getvalue()).decode("ascii"),
                "text/plain": "<Matplotlib Figure rendered with Agg>",
            }))
        plt.close("all")

    execution_count = 0
    notebook.metadata["lisa_execution"] = {
        "mode": "direct", "python": sys.executable, "matplotlib_backend": "Agg",
        "note": "Exact Python cells; no Jupyter kernel or IPython display emulation.",
    }
    try:
        os.chdir(workdir)
        plt.close("all")
        plt.show = capture_figures
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            execution_count += 1
            cell.execution_count = execution_count
            current_outputs = cell.outputs
            print(f"  Direct code cell {index} (execution {execution_count})", flush=True)
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    try:
                        ast.parse(cell.source)
                    except SyntaxError as exc:
                        if any(line.lstrip().startswith(("%", "!", "?"))
                               for line in cell.source.splitlines()):
                            raise NotImplementedError(
                                "Direct notebook execution supports Python cells only; "
                                "IPython magics/shell escapes require the default kernel runner."
                            ) from exc
                        raise
                    exec(compile(cell.source, f"<notebook cell {index}>", "exec"), namespace)
                    capture_figures()
                except BaseException as exc:
                    flush_streams()
                    # Preserve any valid figure produced before the failing line.
                    try:
                        capture_figures()
                    except Exception:
                        plt.close("all")
                    current_outputs.append(nbformat.v4.new_output(
                        "error", ename=type(exc).__name__, evalue=str(exc),
                        traceback=traceback.format_exception(type(exc), exc, exc.__traceback__),
                    ))
                    raise
    finally:
        plt.show = original_show
        plt.close("all")
        # A notebook's basicConfig may bind a handler to this run's stderr.
        # Restore root logging so the next notebook captures its own messages.
        root_logger.handlers[:] = original_handlers
        root_logger.setLevel(original_log_level)
        os.chdir(original_cwd)


def main() -> None:
    """Validate both injection methods plus standalone and generation notebooks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("all", "cross_dataset", "mohito_native"), default="all")
    parser.add_argument("--only-master", action="store_true", help="Run only the requested master pipeline method(s).")
    parser.add_argument("--direct", action="store_true",
                        help="Execute Python cells with Agg directly; skip Jupyter/kernel IPC.")
    parser.add_argument("--output-dir", type=Path,
                        help="Directory for isolated caches, executed copies and report (default: data_cache/validation).")
    args = parser.parse_args()
    output = (args.output_dir or PROJECT / "data_cache" / "validation").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    directories = [("TEMP", "temp"), ("TMP", "temp")]
    if not args.direct:
        directories.extend([("JUPYTER_DATA_DIR", "jupyter_data"),
                            ("JUPYTER_CONFIG_DIR", "jupyter_config"),
                            ("JUPYTER_RUNTIME_DIR", "jupyter_runtime")])
    for key, folder in directories:
        directory = output / folder
        directory.mkdir(exist_ok=True)
        os.environ[key] = str(directory)
    kernel_name = "lisa-project-validation"
    if not args.direct:
        kernel_dir = output / "jupyter_data" / "kernels" / kernel_name
        kernel_dir.mkdir(parents=True, exist_ok=True)
        (kernel_dir / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "LISA project validation", "language": "python",
        }), encoding="utf-8")
    os.environ.update({
        "LISA_QUICKTEST": "1", "LISA_RUN_PSPLINE": "1",
        "LISA_GENERATE_NOISE": "1", "LISA_RUN_INJECTION": "1",
        "LISA_FORCE_RECOMPUTE": "0", "LISA_CACHE_DIR": str(output),
        "LISA_RUN_MOHITO_NOISE_ANALYSIS": "1",
        "MPLBACKEND": "Agg" if args.direct else "module://matplotlib_inline.backend_inline",
    })
    # Use the notebook's reviewed quick-test controls rather than inherited
    # production or ad-hoc iteration overrides.
    os.environ.pop("LISA_PSPLINE_N_ITER", None)
    os.environ.pop("LISA_PSPLINE_BURNIN", None)
    jobs = [("01_generate_noise.ipynb", "generation", None),
            ("02_pspline_standalone.ipynb", "standalone_synthetic", None),
            ("02_pspline_standalone.ipynb", "standalone_file_input", str(output / "quicktest" / "noise_periodograms.npz"))]
    if args.only_master:
        jobs = []
    methods = ("cross_dataset", "mohito_native") if args.method == "all" else (args.method,)
    jobs.extend(("Main_Pipeline.ipynb", method, None) for method in methods)
    report = {"python": sys.executable, "quicktest": True, "runs": []}
    report_path = output / "validation_report.json"
    if args.only_master and report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    report["execution_mode"] = "direct" if args.direct else "kernel"
    for notebook_name, label, input_npz in jobs:
        os.environ["LISA_INJECTION_METHOD"] = label if label in methods else "cross_dataset"
        if input_npz:
            os.environ["LISA_INPUT_NPZ"] = input_npz
        else:
            os.environ.pop("LISA_INPUT_NPZ", None)
        source_path = PROJECT / "notebooks" / notebook_name
        notebook = nbformat.read(source_path, as_version=4)
        nbformat.validate(notebook)
        print(f"Executing {notebook_name} ({label})", flush=True)
        start = time.monotonic()
        failure: BaseException | None = None
        try:
            if args.direct:
                execute_direct(notebook, workdir=PROJECT / "notebooks")
            else:
                from nbclient import NotebookClient
                client = NotebookClient(notebook, timeout=600, kernel_name=kernel_name,
                                        resources={"metadata": {"path": str(PROJECT / "notebooks")}})
                client.execute()
        except BaseException as exc:
            failure = exc
        finally:
            # Preserve the executed prefix even when a cell fails, for diagnosis.
            nbformat.write(notebook, output / f"{label}.executed.ipynb")
        images = sum("image/png" in item.get("data", {})
                     for cell in notebook.cells for item in cell.get("outputs", []))
        row = {"notebook": notebook_name, "run": label,
               "seconds": round(time.monotonic() - start, 2), "embedded_pngs": images,
               "executed_code_cells": sum(cell.cell_type == "code" and cell.execution_count is not None
                                          for cell in notebook.cells),
               "execution_mode": report["execution_mode"],
               "status": "failed" if failure else "passed"}
        if failure:
            row["error"] = f"{type(failure).__name__}: {failure}"
        report["runs"] = [item for item in report["runs"] if item["run"] != label] + [row]
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(row), flush=True)
        if failure:
            raise failure
    print(f"All notebook runs passed. Report: {output / 'validation_report.json'}", flush=True)


if __name__ == "__main__":
    main()
