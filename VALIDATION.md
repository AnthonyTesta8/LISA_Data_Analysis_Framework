# Validation record

## Three-section package refactor — October 22, 2026

- **66 tests passed**, covering original numerical parity, real seeded simulator
  generation/caching, strict timestamp alignment, native HDF5 value preservation,
  custom blocks/windows/detrending, three-baseline estimation, explicit reference
  errors, and uniform-band plotting. Synthetic white-noise recovery is checked;
  these tests are not a posterior-convergence certification.
- The exact current Main cells passed a ten-day direct Python/Agg run in
  **119.13 seconds**: **18 code cells, 12 figures, no errors**. Its production
  notebook embeds redrawn six-month results; the quick-test snapshot is separate.
- DEMO and Mojito tutorials executed directly with **4** and **3** figures.
  Sandbox ZeroMQ restrictions prevent kernel-based validation here; the default
  Jupyter runner is retained, with an explicit `--direct` alternative.
- A built **0.2.0 wheel** was installed into an isolated target and imported with
  Python's isolated mode outside the checkout import path. Its bundled simulator
  generated real channels and its bundled sampler fitted a periodogram without
  the historical simulator folder. Original upstream licence files are included.
- All **13 retained sampler source files** match the pre-refactor SHA256 manifest.
  Default periodograms match the original frozen calculation exactly on both
  existing ten-day and six-month data. Both injection methods preserve native
  file-start values for **35 actual source files**.
- Production posterior archives and raw HDF5 files remain unchanged. Historical
  notebooks, moved environments, duplicate templates and upstream Git provenance
  are preserved in ignored `archive/`; a rollback snapshot is under
  `data_cache/refactor_2026-10-22/`. No automatic long production fits were rerun.

Detailed local reports and executed copies:
`data_cache/refactor_2026-10-22/implementation_report.json`,
`data_cache/validation/refactor_main_run/`,
`data_cache/validation/refactor_tutorials/`.
The tested dependency versions are recorded in `constraints-tested.txt`.

## Three-component official NOISE comparison — October 18, 2026

The current Main update fits the same official first-six-month NOISE block
matrix independently with TM, OMS and TM+OMS parametric components, in that
order. Shared production controls remain 15,000 iterations, 1,000 burn-in and
thinning by 2, with the native least-squares warm start for each component.
Each result has a separate single-panel PSD figure showing the first five-day
periodogram, fitted PSD and 90% band, and its selected parametric reference.
No relative-error panels are shown because the true native spectrum is unknown.
The component-comparison plot uses both the first five-day periodogram and the
mean periodogram for visual context; all fits still receive every block.

Each component saves its fit and provenance under
`mohito_noise_only/tm/`, `oms/` or `tm_plus_oms/` in the selected run folder.
Shared blocked periodograms retain the existing `tm_plus_oms/` location.
The combined result retains its `mohito_noise_fit` alias; the ordered
`mohito_noise_fits` dictionary holds all three independent results.

Completed checks:

- TM and OMS production fits completed in 276.2 and 277.8 seconds respectively,
  each retaining 7,000 draws. The existing combined fit was reused unchanged.
  All three use the identical 36-by-4,276 block matrix with Kaiser beta 5.
- Each fit passed exact model-PSD, frequency-grid, iteration-grid, finite-chain
  and positive ordered credible-band checks. Read-only reuse validation passed
  for all three models without changing the saved fit archives.
- The exact Main model-comparison cell and three-fit plotting cell were redrawn
  from production summaries. Checks verified both displayed periodograms, all
  model curves, each fitted median and full 90% band, and one axis per figure.
  All four figures were visually checked and embedded in Main.
- The exact Main setup and independent-NOISE cells also passed direct Python
  execution with ten days of data and three 1,000-iteration quick-test fits.
  All five expected figures were captured, and disabling fitting or the whole
  analysis cleared prior results. Jupyter kernel validation was replaced by
  this direct execution because sandbox ZeroMQ context creation was denied.

Per-model production reports are in
`data_cache/production/mohito_noise_only/{tm,oms}/validation_report.json`.
The production plot inspection and report are in
`data_cache/validation/mohito_noise_three_baselines_plots/`; the direct
quick-test notebook and report are in
`data_cache/validation/mohito_noise_three_baselines_quicktest/`.
These execution and numerical checks do not establish MCMC convergence.
The earlier combined-baseline validation record follows.

## Initial combined-baseline official Mohito NOISE section — October 18, 2026

Validation of the new Main section is complete. The section loads the first
six months of official `NOISE_*.h5` X2 samples independently of source injection,
computes the unchanged five-day blocked periodograms, and fits an explicit
`TM+OMS` baseline with the native least-squares warm start. Its time-series and
PSD plots remain inline in Main, with elapsed seconds for the raw NOISE record.
The fit figure has one PSD panel showing the first five-day periodogram,
P-spline median and 90% band, and TM+OMS parametric component. It has no
relative-error panel because the official NOISE true spectrum is unknown.

The default production fit uses 15,000 iterations, 1,000 burn-in iterations and
thinning by 2. The ten-day quick test uses 1,000 iterations, 500 burn-in
iterations and thinning by 5. `RUN_MOHITO_NOISE_ANALYSIS` gates this independent
section; `RUN_PSPLINE` gates fitting. It does not depend on `RUN_INJECTION` or
the selected injection method. Existing generated-noise and native injection
OMS defaults remain separate from this section's combined baseline.

Results:

- All **31** unit tests pass, including eight new independent-NOISE loader
  tests for file-start selection, raw units, metadata, discovery and shortages.
- The full first-six-month record contains **6,311,521 samples**, from elapsed
  **0 to 15,778,800 seconds**, and produces **36 x 4,276** periodogram values.
- The production fit completed **15,000 iterations**, with 1,000 burn-in and
  thinning by 2, retaining **7,000 draws**. The supplied parametric PSD exactly
  matches `get_combined_tm_oms_model(freq)`. Fitting took about 266 seconds.
- PSD summaries, credible bands and retained traces are finite. Integrated
  median PSD power differs from the mean blocked periodogram by about 0.061%.
  These numerical and single-chain checks do not establish MCMC convergence.
- Exact new Main cells executed in isolation with source injection disabled;
  the disabled-analysis guard also passed. A complete Jupyter quick-test Main
  run passed with **10 embedded figures**.
- All three new inline figures were redrawn from the actual six-month
  production fit and visually checked. The generated-noise and injection
  figures were also redrawn from their saved production results. Main embeds
  the combined snapshot, with its five stages and grouped settings.

New section outputs are `noise_periodograms.npz`, `noise_pspline.npz`,
`noise_metadata.json`, `validation_report.json` and plots beneath
`data_cache/production/mohito_noise_only/tm_plus_oms/`. The isolated section
check is in `data_cache/validation/mohito_noise_notebook/`; the exact production
plot inspection notebook is under
`data_cache/validation/mohito_noise_only/production_plot_validation/`.

The previous Main, including its user-selected Kaiser beta-5 Welch window, is
preserved at
`data_cache/validation/main_before_mohito_noise_section_2026-10-18.ipynb`.
That window choice is retained in the updated notebook and its templates.

## Refactor validation — October 15, 2026

The modular workflow was validated locally with Python 3.14.2, NumPy 2.4.2,
SciPy 1.17.0, and the bundled LISAInstrument/pyTDI and npc sources.

- All **23** unittest regressions pass, including exact original model formulas,
  original blocked periodograms, raw npc chain/credible-band agreement,
  reproducible instrument generation, caching, units and time-grid checks.
- All **five** Jupyter runs pass with embedded figures: noise generation,
  standalone synthetic input, standalone saved periodograms, master
  cross-dataset injection, and master native Mohito injection.
- The new ten-day generator produced **345,601** samples per X2/Y2/Z2 channel.
  Its periodogram contains one complete block and **4,276** frequency bins.
- New periodograms match the original notebook **exactly** on the saved
  ten-day and six-month X2 records. The six-month record supplies **36** blocks
  of **172,796** time-domain samples each.
- Both injection functions were checked against the first 2,401 raw samples
  of **all 35** local individual Mohito sources. Native source/noise grids were
  compatible, and addition preserved the raw source values without implicit
  carrier-frequency conversion.
- Editable installation and wheel packaging were checked offline. The complete
  source checkout is required for fresh simulation; the wheel bundles the PSD
  package and local sampler, as explained in the README.

Native noise concentrates power in its lowest frequency bins. The original
sampler's default initialization produced enormous transient PSDs in this new
method. Native notebook fits therefore explicitly use the original sampler's
warm-start interface with a least-squares initial log-periodogram correction.
Its spline basis, OMS baseline, priors, likelihood and update equations remain
the original implementation. A regression compares the opt-in wrapper directly
with the original sampler. The cross-dataset reproduction keeps the original
initialization. Native quick tests use 1,000 iterations with 500 burn-in;
production defaults remain 15,000 iterations with 1,000 burn-in.

These were execution and regression checks. A newly generated six-month run and
full production MCMC were **not** run as part of the October 15 validation above.
Short chains do not establish convergence or source detection.

## Inline plotting update — October 16, 2026

Completed six-month production results were subsequently available in
`data_cache/production/`. The Main plotting update was checked against those
saved results, and against the saved native Mohito quick test. All six inline
plotting cells rendered seven figures for each method. No generation or MCMC
was needed for this redraw, and saved data/fit inputs were unchanged.

The selected six-month Mohito time-series axis was checked against the actual
sample times: its limits are **0 to 15,778,800 seconds**. The full-file context
panel retains days. At that point Main embedded the redrawn production figures
and labeled them as a saved-result snapshot. The previous executed Main is preserved at
`data_cache/validation/main_before_inline_plotting_2026-10-16.ipynb`.

Reproduce the figure-only checks using existing saved results:

```powershell
python scripts/validate_main_plots.py
python scripts/validate_main_plots.py --quicktest --method mohito_native
```

Rendered inspection notebooks, PNGs and reports are under
`data_cache/validation/main_inline_plots/`.

The ignored `data_cache/validation/` directory contains executed notebook
copies, figures, saved fits, `validation_report.json` and
`baseline_comparison.json`. Reproduce the checks from `Project/`:

```powershell
python -m unittest discover -s tests -v
python scripts/validate_notebooks.py
python scripts/validate_baseline.py
```

Notebook execution requires local Jupyter kernels to start. In the Codex
session this needed execution outside the restricted sandbox; normal VS Code
execution uses the selected local Python kernel.
