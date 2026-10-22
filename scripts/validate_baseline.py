"""Check the refactor against the original notebook and real local Mohito bricks."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.signal import periodogram

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from lisa_pspline import config
from lisa_pspline import (compute_blocked_periodograms, discover_mohito_sources,
                         inject_cross_dataset, inject_mohito_native)


def main() -> None:
    """Compare old and new six-month blocked periodograms exactly, when present."""
    reference = PROJECT / "tests" / "reference_periodogram.py"
    function = next((node for node in ast.parse(reference.read_text(encoding="utf-8")).body
                     if isinstance(node, ast.FunctionDef) and node.name == "paper_style_x_periodograms"), None)
    if function is None:
        raise RuntimeError("Could not find the original periodogram function for comparison.")
    context = {key: value for key, value in vars(config).items() if key.isupper()}
    context.update({"np": np, "periodogram": periodogram})
    exec(compile(ast.Module(body=[function], type_ignores=[]), "legacy_periodogram", "exec"), context)
    report = {"reference": "tests/reference_periodogram.py", "periodograms": []}
    x2_noise = None
    for name in ("generated_lisa_noise_quicktest_2p5s", "generated_lisa_noise_6_months_2p5s"):
        path = PROJECT / name / "tdi.h5"
        if not path.is_file():
            continue
        with h5py.File(path, "r") as hdf:
            x2 = np.asarray(hdf["X2"][:], dtype=float)
            fs = 1.0 / float(hdf.attrs["dt"])
        original_freq, original_blocks = context["paper_style_x_periodograms"](x2, fs, 1 / fs)
        actual = compute_blocked_periodograms(x2, fs)
        assert np.array_equal(original_freq, actual.freq)
        assert np.array_equal(original_blocks, actual.blocks)
        report["periodograms"].append({"input": name, "blocks": actual.n_blocks,
                                       "frequency_bins": actual.freq.size, "exact_match": True})
        x2_noise = x2[:2401].copy()
        print(f"Exact original/new periodogram match: {name}, shape={actual.blocks.shape}", flush=True)
    if x2_noise is None:
        raise FileNotFoundError("Existing generated noise data is required for this reference audit.")
    sources = discover_mohito_sources()
    rows = []
    for source in sources:
        cross = inject_cross_dataset(source, x2_noise)
        native = inject_mohito_native(source, duration=6000)
        with h5py.File(source, "r") as hdf:
            raw = np.asarray(hdf["tdis/X2"][:2401], dtype=float)
        assert np.array_equal(cross.source, raw)
        assert np.array_equal(native.source, raw)
        assert np.array_equal(cross.combined, raw + x2_noise)
        assert np.array_equal(native.combined, raw + native.noise)
        rows.append({"file": source.name, "fs": cross.fs,
                     "source_t0": cross.metadata["source"]["t0"],
                     "native_and_cross_file_start_match": True})
    report["mohito_sources"] = rows
    output = PROJECT / "data_cache" / "validation" / "baseline_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Validated file-start injection using both methods for {len(rows)} real sources.", flush=True)
    print(output)


if __name__ == "__main__":
    main()
