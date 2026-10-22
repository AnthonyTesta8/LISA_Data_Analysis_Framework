# Migration from the flat package

The three sections isolate instrument simulation, spectral estimation and
Mojito data handling. Existing flat modules delegate to the new locations:

| Previous import | Preferred import |
| --- | --- |
| `lisa_pspline.noise_generator` | `lisa_pspline.instrument_noise.generator` |
| `lisa_pspline.noise_models` | `lisa_pspline.instrument_noise.models` |
| `lisa_pspline.periodogram` | `lisa_pspline.spline_analysis.periodogram` |
| `lisa_pspline.pspline_estimator` | `lisa_pspline.spline_analysis.estimator` |
| `lisa_pspline.source_injector` | `lisa_pspline.mojito.injection` |
| `lisa_pspline.mohito_noise` | `lisa_pspline.mojito.noise` |
| `lisa_pspline.plotting` | `lisa_pspline.visualization` |

Old `mohito` spellings remain supported for compatibility. New section and
dataset names use the ESA spelling `mojito`. Old functional entry points remain
available; `LISANoiseGenerator` and `PSplineEstimator` provide reusable settings
objects without duplicating the numerical implementations.

The sampler source moved from `Github_Code/npc/` to `Splines/npc/`. Recreate
virtual environments instead of relying on moved launchers with stale absolute
paths. Keep `archive/upstream_npc_git/` locally as upstream Git provenance.

The production cache directory layout is retained, including
`mohito_noise_only/tm/`, `oms/` and `tm_plus_oms/`. The combined folder retains the
shared periodograms. Main retains editable inline plotting cells and three
separate Mojito NOISE fit figures, without relative-error panels.

Native PSD labels now read Hz²/Hz. This is a label/metadata correction only; no
normalization or rescaling of existing data accompanies it. The uniform 90%
band also retains its values. Prefer `ci_lower`/`ci_upper` over the historical
`psd_lower_5`/`psd_upper_95` field names, which did not describe pointwise
percentiles.

Cross-dataset injection now requires an explicit choice to resample mismatched
cadences. If an earlier caller relied on automatic resampling, pass
`allow_resample=True` deliberately and inspect the transformation metadata.
The legacy flat `source_injector` compatibility wrapper retains its earlier
resampling default with a visible warning; migrate to the explicit new API.
Calls with matching cadences need no resampling. Explicit `TimeSegment`
selections use half-open bounds; the legacy file-start duration API retains its
historical endpoint convention. Do not mix those conventions when comparing
sample counts.

Historical notebooks, generated HDF5 files and production chains are scientific
reference material and remain local. Build output, duplicate copies and moved
environments are not required to install or use the package.

Maintained notebook files are now the source of truth. The older notebook
generation scripts (`build_notebooks.py` and `main_plot_cells.py`) are retained
locally under ignored `archive/legacy_tools/`. Do not run those historical
generators over edited notebooks. Supported validation scripts read the current
notebook cells, so plotting edits remain directly reviewable in Main.
