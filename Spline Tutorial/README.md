# Spline Tutorial

Open **Spline_T.ipynb**, select **Python (Framework Project)** and run from top
to bottom. The notebook follows Nazeela Aimen's
[`LISA_demo.ipynb`](https://github.com/NazeelaAimen/npc/blob/main/tests/LISA_demo.ipynb), with additional
explanations of the settings, parametric component and output. Settings and
functions are visible in the notebook; downloads and results stay in **data/**.
The method is developed by Nazeela Aimen, Patricio Maturana-Russel, Avi Vajpeyi,
Nelson Christensen and Renate Meyer in
[Bayesian power spectral density estimation for LISA noise based on penalized
splines with a parametric boost](https://arxiv.org/abs/2510.00533v3).
The supplied code is from [Nazeela Aimen's NPC repository](https://github.com/NazeelaAimen/npc).

## Input data

The notebook downloads two files from
[LISA periodogram data released by Aimen et al.](https://doi.org/10.5281/zenodo.17169792), using Nazeela Aimen's
simple streaming-download pattern:

| File | Meaning | Shape |
| --- | --- | --- |
| `ddpc_f_6mon.txt` | Uniform Fourier frequencies in Hz | 4,276 |
| `ddpc_x2_per_6mon.txt` | Six months of blocked X2 density periodograms | 36 × 4,276 |

Downloads go to `data/downloads/`. These are frequency-domain inputs rather than
raw time-series samples; the five-day processing has already been applied.
The notebook does not apply another window or divide the data into new blocks.
Frequencies span approximately 10⁻⁴–10⁻² Hz and PSD values have units **Hz²/Hz**.

## Workflow

The notebook first explains the estimator controls. It then declares
`tdi_transfer_functions`, `oms_noise_asd` and `testmass_noise_asd`, and explains 
how **OMS** supplies the parametric component. The combined analytic TM+OMS model 
is an approximate benchmark for the plots.

After loading and plotting the data, the notebook fits all periodogram
blocks. Its settings from Aimen's LISA demo are **1,500 iterations**, **1,000 burn-in**,
**thinning by 10**, and **10 equidistant placed knots**, giving 50 retained
draws. Aimen's NPC sampler averages the blocks internally while retaining the
block count in its likelihood. Showing one block in a plot does not restrict
the fit to that block.

The result figure shows the posterior median, boundary lines and filled nominal
90% band from Nazeela Aimen's `compute_ci`. These boundaries are not pointwise
fifth and ninety-fifth percentiles. The lower panel shows the dimensionless
linear-PSD fractional difference `(q - benchmark) / benchmark`; it has not been
multiplied by 100. There are no iteration or likelihood-trace plots.

The tutorial saves `data/results/input_periodogram_and_models.png`,
`data/results/pspline_psd.png` and the fitted summary arrays in
`data/results/pspline_psd.npz`. Running successfully with 50 retained draws does
not establish posterior convergence.

## Local source and shared environment

`Software/npc/` contains the shared copy of Nazeela Aimen's estimator, reused by
`../Tests/DEMO.ipynb`. Twelve of its 13 runtime files are unchanged; the remaining
file has two scalar `.item()` return fixes for NumPy 2.4.
[Software/SOURCE.md](Software/SOURCE.md) records provenance and hashes. The
NPC sampler and scikit-fda spline construction are retained.

Both notebooks add this source directory to their import paths directly. No
notebook installation cell or extra helper module is needed. The shared
`../.venv/` includes **scikit-fda 0.10.1** and **multimethod 1.12**; this folder has
no separate environment or requirements file. See
[ENVIRONMENT.md](../ENVIRONMENT.md) for recreation. Restart a kernel after using
a different NPC source copy.

## Nazeela Aimen's supplied tests

- [test_splines.py](test_splines.py) has two tests for the spline penalty matrix: its square,
  nonsingular form and the shape of the linear penalty matrix.
- [test_core_fun.py](test_core_fun.py) has five `unittest` checks for the likelihood, posterior
  sum and coefficient, smoothing and hyperparameter priors.

Use the shared **Python (Framework Project)** environment with `Software/` on
Python's import path, as in `Spline_T.ipynb`. The tests need no data downloads.
These are focused mathematical checks
