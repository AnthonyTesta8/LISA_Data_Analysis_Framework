# Reproducibility and verification

The refactor preserves the `npc` sampler equations and the TM/OMS transfer-model
calculations. New settings classes delegate to the existing functional engines.
The folder rename is `Github_Code/npc/` to `Splines/npc/`; the sampler's Python
import name remains `npc`.

## Periodograms and likelihood input

The default reproduction preset uses nominal five-day blocks, four samples
shorter than their nominal duration, a Kaiser window with beta 5, mean centering,
500 samples trimmed at each record edge, no additional detrending, and the
inclusive 10⁻⁴–10⁻² Hz band. Existing custom notebook settings are retained.
Output metadata records the actual sample count, window and dropped tail.

An exact `block_size` request uses exactly that many samples. With `block_days`,
`reproduction=False` removes the historical four-sample adjustment. Custom
windows, detrending and bands are valid preprocessing choices, but change the
data entering the fit. Record them alongside the result.

The sampler accepts positive uniformly spaced frequency bins and one or many
periodograms. For multiple blocks, the retained sampler averages them and keeps
the block count in the Whittle likelihood. Selecting the first block or mean
for plotting does not alter inference. Irregular frequency grids require a
separate mathematical extension and are rejected by this wrapper.

## Posterior bands and references

The shaded band is the retained sampler's **uniform 90% credible band**, computed
on log-PSD draws and exponentiated. Its boundaries are not pointwise fifth and
ninety-fifth percentiles. New `ci_lower`/`ci_upper` properties name the preserved
values accurately; historical field names remain compatibility aliases.

Optional numerical `relative_error` is `(median-reference)/reference`, a
dimensionless fraction, available only with an explicitly supplied positive
reference PSD. The optional visualization panel uses that same linear-PSD
definition. Main preserves the historical generated-noise *normalized log-PSD*
error plot and labels its distinct definition explicitly. Neither definition is
a percent until multiplied by 100. The Mojito TM, OMS and TM+OMS components are
parametric choices; their selection alone does not justify an error panel.

## What to save

Save simulation settings and seed; periodogram metadata; selected file paths,
timestamps and units; model identity; sampler controls and initialization;
software revisions; and posterior summaries/chains. Generator caches are hashed
by their complete settings and verified on read. A saved cache is a scientific
artifact, not proof that the current run was recomputed.

Current production controls are six months, 15,000 iterations, 1,000 burn-in,
thinning 2 and 15 knots. Official Mojito NOISE uses an explicit separate run for
each of TM, OMS and TM+OMS. Native fits use the existing `log_periodogram` warm
start. A result from one model must not be silently reused for another.

## Levels of verification

1. Unit tests check shapes, sample values, grid validation, exact custom window
   calculations, deterministic wrapper behavior and metadata.
2. Short synthetic sampler runs check execution and broad recovery behavior;
   short chains are not convergence evidence.
3. Numerical regression checks compare preserved outputs and unchanged core math
   with the reference state.
4. Scientific conclusions require chain diagnostics, initialization/seed checks,
   adequate sampling, and sensitivity to preprocessing and model choice.

Use `python -m unittest discover -s tests -v` for routine verification. Tutorials
write synthetic fixtures and execution artifacts into ignored `data_cache/`
folders. Expensive instrument and production studies are deliberate opt-ins.
The pre-refactor validation history remains in `VALIDATION.md`.

For an isolated end-to-end Main quick-test using actual instrument generation,
official Mojito NOISE and source data, run from `Project/`:

```powershell
python scripts/validate_notebooks.py --only-master --method cross_dataset --direct --output-dir data_cache/validation/refactor_main_run
```

This forces the notebook's reviewed quick-test controls, fits all three official
NOISE parametric components, and writes caches, figures, an executed notebook and
a JSON report under the selected directory. It does not overwrite Main's saved
production outputs. Raw files still come from `LISA_MOJITO_DATA_DIR` or the
configured sibling directory. Existing production iteration overrides are
removed for this verification run.

`--direct` runs the exact Python cells in order with one shared namespace and
Matplotlib Agg, avoiding a Jupyter kernel when sandbox IPC is unavailable. It
captures stdout/stderr, figure PNGs, execution counts and error outputs, and
saves the executed prefix on failure. It supports ordinary Python cells rather
than IPython magics or shell escapes. Without `--direct`, the existing
NotebookClient/kernel execution path remains available. Removing `--only-master`
also checks the generation and standalone spline notebooks; `--method all`
includes both injection methods.
