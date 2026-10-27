# DEMO: generated noise, PSDs and P-spline fitting

Open **DEMO.ipynb**, select **Python (Framework Project)** and run its cells in
order. Open Framework Project as the VS Code workspace; outputs remain local to
`Tests/data/`. Settings are declared directly in the notebook. See
[ENVIRONMENT.md](../ENVIRONMENT.md) for installation and recreation.

The current generation settings are **one month at 0.4 Hz**. Only test-mass
acceleration and ISI-carrier OMS noise are enabled. `Software/` contains the
simulation releases supplied with Jean-Baptiste Bayle's dataset.
`noise_helpers.py` supplies the generation and TDI functions, and `spectral_helpers.py` calculates blocked density periodograms.
HDF5 time is in seconds and native X2/Y2/Z2 samples are in Hz.

## X-channel periodograms

Section 4 uses complete five-day blocks, mean centering and a Kaiser-beta-5
window. Edge trim, band limits and the displayed block are declared there. The
current record yields **six** complete blocks. One periodogram is plotted in
Hz²/Hz against TM, OMS and combined model PSDs.

It saves `data/x_channel_noise_model.png` and `data/x_channel_psd.npz`. The NPZ
retains every block and the model arrays. This section reuses the generated X2.

## P-spline estimation

Section 5 follows the standalone Spline Tutorial. It declares Nazeela Aimen's
`tdi_transfer_functions`, `oms_noise_asd` and `testmass_noise_asd` functions
directly, explains the analytic **OMS parametric component**, then passes all
complete block periodograms to Aimen's NPC sampler. The preceding PSD section
retains its separate simulator-based model comparison.

The visible settings from the P-spline study by Aimen et al. are 15,000 MCMC
iterations, 1,000 burn-in, thinning by 2 and 15 logarithmically placed knots, yielding 7,000 retained draws. The
notebook imports the shared local NPC source from
`../Spline Tutorial/Software/`; no NPC installation is needed.

The result plot shows the median and both boundary curves with Aimen's
nominal 90% band. Its lower panel follows Figure 2 of the
[P-spline study by Aimen et al.](https://arxiv.org/abs/2510.00533v3):
`(q_log - log(benchmark)) / abs(log(benchmark))`, where `q_log` is the posterior
median or band boundary on the log-PSD scale. This normalized log-PSD
difference has not been multiplied by 100. The standalone
Spline Tutorial follows Aimen's `LISA_demo.ipynb` and uses a linear-PSD relative
difference instead, so the two lower panels have different numerical scales.
The combined analytic TM+OMS model is an approximate benchmark. There are no
iteration or likelihood-trace plots.

The section saves `data/results/pspline_psd.png` and the fitted summary arrays
in `data/results/pspline_psd.npz`, including `log_median_psd`, `log_lower_psd`
and `log_upper_psd` for its lower panel. It does not download the tutorial dataset:
DEMO fits its own generated record. The standalone
[Spline Tutorial](<../Spline Tutorial/README.md>) instead uses the released
six-month, 36-block dataset with the shorter settings from Aimen's LISA demo.

## Local outputs

Generated instrument/TDI files, periodograms and spline results remain in
**data/**. Rerunning from Instrument construction replaces generated outputs
with a new realization. Rerunning only the spline section reuses the in-memory
periodograms. A month of noise is useful for the staged demonstration; the
longer records in the study by Aimen et al. require changing the generation
duration explicitly. Their three-, six- and twelve-month analyses used 18, 36
and 73 blocks; the current six-block demonstration generally has greater
sampling uncertainty.

See the parent README for units, source differences and prior environment
checks. Running successfully does not establish posterior convergence.

## Scientific sources

The simulation follows Jean-Baptiste Bayle's
[LISA SGWB Dataset (noise-4a)](https://doi.org/10.5281/zenodo.15698080).
The instrument framework is described by Jean-Baptiste Bayle and Olaf Hartwig
in [Unified model for the LISA measurements and instrument simulations
(2023)](https://doi.org/10.1103/PhysRevD.107.083019).
The spline section is based on
[Bayesian power spectral density estimation for LISA noise based on penalized
splines with a parametric boost](https://arxiv.org/abs/2510.00533v3), by
Nazeela Aimen, Patricio Maturana-Russel, Avi Vajpeyi, Nelson Christensen and
Renate Meyer, using [Nazeela Aimen's NPC implementation](https://github.com/NazeelaAimen/npc).
