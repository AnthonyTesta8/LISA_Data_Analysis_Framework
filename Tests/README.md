# Tests: DEMO and DEMO2

These notebooks bring together noise generation, P-spline PSD estimation and
Mojito data. Use the shared **Python (Framework Project)** kernel and run each
notebook from the `Tests` folder. Settings are declared directly in the
notebooks. See [ENVIRONMENT.md](../ENVIRONMENT.md) for setup.

| Notebook | Input | Parametric component | Results |
| --- | --- | --- | --- |
| [DEMO.ipynb](DEMO.ipynb) | Generated TM+OMS noise; Section 6 adds a local SOBHB slice | OMS PSD | `data/`, `data/results/` and `data/results/mojito_sobhb/` |
| [DEMO2.ipynb](DEMO2.ipynb) | First month of the local SOBHB source alone | Flat PSD | `data/results/demo2/` |

DEMO Sections 1–5 generate their own input. Section 6 and DEMO2 require the
local file `SOBHB_731d_2.5s_L1_source0_0_20251215T183326586390Z-006.h5`.
The default path points to `Mohito Data/` beside Framework Project; change the
path in the notebook if the file is stored elsewhere. The source file is not
included in this repository.

## DEMO: generate the noise

The current settings generate one month (30.4375 days) at 0.4 Hz, with test-mass
acceleration and ISI-carrier OMS noise enabled. Laser noise and Dopplers are
disabled. The record contains 1,051,921 samples, including time zero and the
endpoint.

`Software/` contains the supplied simulation releases. `noise_helpers.py`
provides the noise-model and TDI functions. Instrument measurements are saved
in `data/instrument.h5`; `data/tdi.h5` contains time in seconds, X2/Y2/Z2 in Hz
and instrument metadata.

Run again from the Instrument construction cell to generate a new realization
and replace the local output files. Writing the same simulated Instrument
again reuses its in-memory data. No noise-generation seed is fixed.

## DEMO: X-channel noise PSD

Section 4 splits X2 into complete five-day blocks, subtracts each block's mean
and applies a Kaiser window with beta 5. The 500-sample trim at each edge
affects spectral estimation; the saved time series remains complete. An
incomplete trailing block is omitted. The current record gives six blocks.

Plot one block periodogram with the TM, OMS and combined TM+OMS PSDs in Hz²/Hz.
Keep all complete blocks for the spline fit. The model functions return ASDs,
so each contribution is squared before the independent PSDs are added.

This section saves `data/x_channel_noise_model.png` and
`data/x_channel_psd.npz`. The NPZ includes every block and the model curves.
DEMO starts with this PSD comparison; NGS and NTutorial provide the ASD plots.

## DEMO: P-spline estimation

Section 5 follows [Spline_T.ipynb](<../Spline Tutorial/Spline_T.ipynb>) using
the generated periodograms. It declares Nazeela Aimen's
`tdi_transfer_functions`, `oms_noise_asd` and `testmass_noise_asd` functions
directly. The continuous **OMS PSD** is the parametric component, allowing
the spline to estimate the additional structure. The combined TM+OMS model
is the comparison curve. Section 4 retains its separate discrete-filter models.

 Settings follow the LISA example in
[Aimen et al.'s spline paper](https://arxiv.org/abs/2510.00533v3): 15,000 MCMC
steps, 1,000 burn-in, thinning by 2 and 15 logarithmically placed knots,
retaining 7,000 PSD draws. All six complete periodograms enter the sampler.
Its likelihood uses their mean and their count.

The result shows the median, both boundary curves and the filled nominal 90%
band from `compute_ci`. This band is calculated from log-PSD
draws, then exponentiated for plotting. The `u05` and `u95` fields are boundary
names, rather than pointwise fifth/ninety-fifth percentiles.

The lower panel uses the combined TM+OMS
model as the benchmark and is not multiplied by 100.
Spline_T uses the linear relative PSD difference from Aimen's LISA demo, so
the two error plots have different numerical scales.

Read the median and its uncertainty band separately. A six-block record can
have a wider band near the low-frequency boundary, and generating a new noise
realization changes the result. The plot cell prints both low-frequency
ranges. Longer three-, six- and twelve-month cases in the paper use 18, 36
and 73 blocks; change the duration in Section 1 to try those cases.

The figure and linear/log summary arrays are saved as
`data/results/pspline_psd.png` and `data/results/pspline_psd.npz`.

## DEMO: add a Mojito SOBHB source

Section 6 selects the first `len(X2)` source samples. With the current simulation
settings, the source and noise both span 30.4375 days at 2.5-second spacing.
The code checks cadence and laser frequency before adding the native-Hz arrays
with Mojito's `LazySumDataset`. The source amplitude is unchanged.

Plot the full source record, the selected slice and its Welch PSD. Then form
the source-plus-noise periodograms and fit them with the OMS parametric PSD.
Reuse the block and sampler settings from Sections 4–5, extending the fit band
to **1e-4–0.02 Hz** to include the source peak near 0.0153 Hz.

The final plot shows a block periodogram, the estimated total PSD, its nominal
90% band and the OMS baseline.
The source is weak relative to the simulated noise, so the fitted PSD may not
show a prominent source peak.

Outputs stay in `data/results/mojito_sobhb/`:

- `sobhb_full_x2.png`, `sobhb_slice_x2.png` and `sobhb_slice_welch_psd.png`:
  source time-series and PSD plots.
- `sobhb_noise_input.npz`: the source, simulated noise, their sum, time grid,
  source metadata and Welch settings/arrays.
- `sobhb_noise_pspline.png` and `sobhb_noise_pspline.npz`: the combined-data
  fit, OMS baseline, linear/log summaries and settings.

## DEMO2: source-only PSD with a flat baseline

DEMO2 estimated the PSD of a 1 month slice of a Mojito source

The source supplies its sampling interval. Select
`int(duration / sampling.dt) + 1` samples from index zero, including the
endpoint when it lies on the sample grid. With the current file, this gives
the same 30.4375-day slice as DEMO's default run. 

Use a constant parametric PSD whose level is the mean of the input block
periodograms. This adapts the flat white-noise baseline in Section III of
[Aimen et al.'s paper](https://arxiv.org/abs/2510.00533v3). The baseline supplies
no frequency-dependent shape; the spline retains its smoothing prior.
The source is a chirping signal, so this is an example of a spectral
approximation rather than a source-detection result.

The settings use 20 quantile-based knots, 20,000 iterations, 1,000 burn-in and
thinning by 10, retaining 1,900 PSD draws. The final plot compares the Welch
PSD, spline median, both nominal 90% band boundaries, shaded band and flat
baseline. The fit uses six complete five-day blocks over 1e-4–0.02 Hz.

Outputs stay in `data/results/demo2/`:

- `sobhb_slice_x2.png`: the selected source time series.
- `sobhb_flat_pspline_psd.png`: the PSD comparison and band.
- `sobhb_input.npz`: the source slice, elapsed time, Welch PSD and metadata.
- `sobhb_flat_pspline_psd.npz`: block spectra, baseline, linear/log median and
  band boundaries, knots and settings. These summaries allow later plot updates.

## Plotting and local files

A display stride of 10 draws every tenth time-series sample; use 1 to draw
every sample. It affects drawing only. Spectral calculations keep the original
cadence and apply the declared trimming and complete-block settings.

Generated data and fitted results remain in `data/` and are excluded from Git.
Small reference plots are included in `expected/`, with a `demo2_` prefix for
the source-only example. New noise realizations can produce different curves.

## Scientific sources

- Jean-Baptiste Bayle: [LISA SGWB Dataset (noise-4a)](https://doi.org/10.5281/zenodo.15698080).
- Jean-Baptiste Bayle and Olaf Hartwig: [Unified model for the LISA measurements and instrument simulations](https://doi.org/10.1103/PhysRevD.107.083019).
- Nazeela Aimen, Patricio Maturana-Russel, Avi Vajpeyi, Nelson Christensen and
  Renate Meyer: [Bayesian power spectral density estimation for LISA noise based on penalized splines with a parametric boost](https://arxiv.org/abs/2510.00533v3).
- Nazeela Aimen: [NPC implementation and worked examples](https://github.com/NazeelaAimen/npc).
