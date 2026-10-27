# Framework Project

This project covers LISA
instrument-noise generation, blocked PSDs and the P-spline estimator developed
by Nazeela Aimen, Patricio Maturana-Russel, Avi Vajpeyi, Nelson Christensen and
Renate Meyer. Mojito analysis can be added as a later section.

| Folder | Notebook | Purpose | Current default input |
| --- | --- | --- | --- |
| Noise Generation Showcase | `NGS.ipynb` | Jean-Baptiste Bayle's walkthrough, with five diagnostic figures and functions inline | Generated 365.25 days at 0.5 Hz |
| Noise Tutorial | `NTutorial.ipynb` | Condensed noise generation; imported helpers; final ASD figure | Generated 365.25 days at 0.5 Hz |
| Spline Tutorial | `Spline_T.ipynb` | Nazeela Aimen's LISA spline demo using the supplied blocked periodograms | Six-month frequency-domain dataset: 36 blocks × 4,276 bins |
| Tests | `DEMO.ipynb` | Generated noise, X2 PSD and appended paper-settings P-spline fit | User-selected one month at 0.4 Hz |

All four folders share **`.venv/`** at this project root. Each notebook runs from
its own folder and keeps its generated `data/` local. Numerical settings are
visible in the notebooks. DEMO currently generates one month of data and starts
its spectral analysis with the X-channel PSD comparison.

## Repository contents

Clone or download this repository, then follow the environment setup below.
It includes the notebooks, supporting software, tests and the small `expected/`
reference plots. Generated measurements, downloads and fitted results stay in
each notebook's local `data/` directory and are excluded from Git. Empty data
folders are included; the notebooks also create their required subfolders.

Notebook outputs stay local too. Git stores clean notebook source while your
working notebook can keep its displayed results. For Git clones, install the
filter described in [ENVIRONMENT.md](ENVIRONMENT.md).

## Start here

1. Open **Framework Project** as the folder in VS Code.
2. Select **Python (Framework Project)** as the notebook kernel.
3. Read the settings, then run the notebook from top to bottom. Instrument
   generation and production-length MCMC can take substantial time and memory.

The shared environment is installed on this computer. Start Jupyter from this
folder with `.\.venv\Scripts\python.exe -m notebook`. See
[ENVIRONMENT.md](ENVIRONMENT.md) for recreation and compatibility notes.
`requirements.txt` at the project root is the single dependency file for all
four notebook folders. It records the tested package versions, including the
LISA, spline and Jupyter dependencies. Install it once into the shared environment.

The noise folders retain the dataset's local simulation releases. Their
`Software/README.md` files record versions, provenance and licences. The spline
section has a separate, single copy of Nazeela Aimen's NPC source under
`Spline Tutorial/Software/`, reused by DEMO. It does not install a different NPC
package from PyPI or GitHub. Restart a kernel after importing a different NPC or
simulator version.

## Noise generation and PSDs

The setup disables all noise sources, then enables only test-mass acceleration
and ISI-carrier OMS noise. Laser locking remains configured; laser noise is
turned off. Instrument generation and TDI combinations retain the released
software and physical settings. No native channel is rescaled or resampled.

Every noise notebook writes `data/instrument.h5` and `data/tdi.h5`. The latter
stores time in seconds and X2/Y2/Z2 carrier-frequency fluctuations in Hz, along
with instrument metadata. The showcase and Noise Tutorial additionally save
`tdi_asd.npz` and `tdi_asd.png`; the showcase saves its intermediate figures too.
DEMO currently omits the ASD figure and saves its X2 PSD comparison as
`x_channel_noise_model.png` and `x_channel_psd.npz`.

DEMO's PSD settings remain in its X-channel section: complete five-day blocks,
mean centering, Kaiser beta 5, edge trimming, frequency limits and the displayed
block index. The figure shows one representative block with TM, OMS and combined
model PSDs. All complete blocks are retained for inference; plotting one block
does not restrict the fit to that block. The current one-month, 0.4 Hz record
provides six complete five-day blocks after the configured trim. Aimen et al.
used 18, 36 and 73 blocks for their three-, six- and twelve-month analyses;
DEMO's shorter record generally yields greater sampling uncertainty.

Only spectral estimation and drawing use edge trimming or display decimation;
HDF5 channels remain complete. Rerun from Instrument construction to generate a
fresh realization and replace local outputs. Writing the same simulated
Instrument again reuses its in-memory data, as in Bayle's dataset software. No seed
was fixed in that noise walkthrough, so new realizations vary.

A full year contains 15,778,801 samples per channel at 0.5 Hz, or 31,557,601 at
1 Hz. Intermediate instrument arrays require substantial RAM and disk space.
The execution timing recorded in Bayle's supplied one-year showcase is about
3 hours 23 minutes; another machine's runtime will differ.

## P-spline analysis

[Spline Tutorial/README.md](<Spline Tutorial/README.md>) explains the standalone
`Spline_T.ipynb` workflow. Its input is the original released **periodogram
matrix**, not six months of time-series samples. The notebook downloads the two
source text files under its own `data/downloads/` using Nazeela Aimen's simple
streaming-download pattern in `LISA_demo.ipynb`.
It does not generate instrument noise or reapply a Kaiser window to those PSDs.

The two spline uses deliberately have different visible controls:

| Analysis | Iterations | Burn-in | Thin | Knots | Retained PSD draws |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spline_T defaults from Aimen's LISA demo | 1,500 | 1,000 | 10 | 10, logarithmic placement | 50 |
| Appended DEMO settings from Aimen et al. | 15,000 | 1,000 | 2 | 15, logarithmic placement | 7,000 |

Both use **OMS** as the parametric component. Spline_T fits all 36 released
blocks. DEMO fits all complete blocks from its own generated record. Both
notebooks declare Nazeela Aimen's `tdi_transfer_functions`, `oms_noise_asd` and
`testmass_noise_asd` functions directly, then calculate their analytic OMS
baseline on the input frequency grid. Aimen's copied NPC
sampler averages blocks internally and retains their count in its likelihood.
No mean-only vector is substituted for the block matrix.

The figures show the posterior median, both boundary curves and the filled band
returned by Aimen's `compute_ci`. This is its nominal 90% band,
not pointwise fifth/ninety-fifth percentiles. Spline_T follows Nazeela Aimen's
`LISA_demo.ipynb` and plots the linear-PSD fractional difference
`(q - benchmark) / benchmark` in its lower panel. DEMO follows Figure 2 of the
[P-spline study by Aimen et al.](https://arxiv.org/abs/2510.00533v3) and instead
plots `(q_log - log(benchmark)) / abs(log(benchmark))`, where `q_log` is a
posterior summary of the log PSD. Both metrics are dimensionless and neither
is multiplied by 100. They have different scales and should not be compared
directly. The combined analytic TM+OMS model is an approximate benchmark.

Each notebook saves `pspline_psd.png` and the fitted summary arrays in
`data/results/pspline_psd.npz`. DEMO also saves its log-PSD summary curves
(`log_median_psd`, `log_lower_psd` and `log_upper_psd`) for its lower panel. Spline_T also saves
`input_periodogram_and_models.png`. The notebooks contain the fit and its result
plots, without iteration or likelihood-trace plots. Nazeela Aimen's supplied tests
are described and included in `Spline Tutorial/`.

## Units and source differences

Native TDI samples are in **Hz**, density PSDs in **Hz²/Hz**, and ASD in
**Hz/√Hz**. Correct labels do not imply any numerical unit conversion. Pass
linear density PSDs to the sampler, not ASD values or logarithmic periodograms.
The frequency grid remains in Hz. Logarithmic knot placement does not mean an
irregular Fourier grid: Aimen's NPC sampler expects uniformly spaced bins.

The noise showcase is adapted from Jean-Baptiste Bayle's
[LISA SGWB Dataset (noise-4a)](https://doi.org/10.5281/zenodo.15698080),
including the supplied `noise-4.ipynb`.
Changes remove cluster-specific paths and shell-copy commands, make settings
explicit and keep outputs local. Its retained versions are LISAInstrument 1.5,
PyTDI 1.3.1, LISAConstants 1.3.4 and LISAOrbits 2.3. A newer simulator can change
the noise model. The spline study by Aimen et al. states one year at 1 Hz and names LISAInstrument
1.1.1; the released showcase/data use 0.5 Hz and requirements pin Instrument
1.5. This is a documented reconstruction, not a bit-for-bit reproduction of an
unavailable run from Aimen et al. The instrument framework is described by
Jean-Baptiste Bayle and Olaf Hartwig in
[Unified model for the LISA measurements and instrument simulations
(2023)](https://doi.org/10.1103/PhysRevD.107.083019).

The spline method is based on Nazeela Aimen, Patricio Maturana-Russel,
Avi Vajpeyi, Nelson Christensen and Renate Meyer's
[Bayesian power spectral density estimation for LISA noise based on penalized
splines with a parametric boost](https://arxiv.org/abs/2510.00533v3).
The tutorial uses the [LISA periodogram data released by Aimen et al.](https://doi.org/10.5281/zenodo.17169792)
and [Nazeela Aimen's NPC implementation](https://github.com/NazeelaAimen/npc).
Thirteen runtime Python files are copied locally; twelve are byte-identical.
Exactly two scalar `.item()` return fixes in the remaining file accommodate
NumPy 2.4, without changing the random draws or sampler equations. See
[SOURCE.md](<Spline Tutorial/Software/SOURCE.md>) for hashes and attribution.
The original scikit-fda spline backend is retained. No licence is invented for
an upstream source snapshot without a licence declaration.

## Verification

The 23 October 2026 noise checks executed all code cells of the then-current
three noise notebooks using separate two-day verification copies. Generation,
TDI channels, HDF5 metadata, saved ASD arrays and figures passed. These were
shorter checks; they did not run the full-year default generation.

The existing DEMO PSD section was checked against the user's one-month, 0.4 Hz
record and produced six complete five-day blocks. Density normalization and its
sampling-frequency scaling were checked. On 26 October, the shared environment
was also checked with actual kernels from those three noise folders. These
historical checks predate the new spline sections.

The simplified Spline_T executed top to bottom in the shared kernel on
26 October 2026, including its direct downloads and all 36 periodogram blocks.
Every revised DEMO spline cell also executed in a fresh shared kernel using its
six saved generated periodograms; the unchanged generation cells were preserved.
Saved summaries were finite, positive and correctly ordered, and their inputs
matched the downloaded/generated spectra. The inline noise functions matched
Nazeela Aimen's implementation numerically, all seven original unit checks passed, and
the plots were reviewed. Execution alone does not establish convergence.
