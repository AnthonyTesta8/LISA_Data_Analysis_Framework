# LISA noise, P-spline spectra and Mojito data

A scientific Python workflow for generating LISA second-generation Michelson
X2/Y2/Z2 instrument noise, fitting blocked periodograms with the retained local
`npc` sampler, and combining explicitly selected Mojito TDI segments. Numerical
methods return structured data. Plotting is optional.

The three independent sections are:

| Section | Responsibility |
| --- | --- |
| `lisa_pspline.instrument_noise` | LISAInstrument/pytdi generation, caches and unchanged TM/OMS models |
| `lisa_pspline.spline_analysis` | Configurable periodograms and the P-spline estimator |
| `lisa_pspline.mojito` | Lazy HDF5 inspection, native stacking and selected-segment injection |

## Installation

Use Python 3.12 or newer. From the repository root (your local `Project/` directory), create an
environment and install the package:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[notebooks]'
```

For library use, `python -m pip install -e .` installs the core dependencies.
Use the resulting interpreter as the notebook kernel. No user-wide kernel
registration or `sys.path` edits are needed. The four retained simulation releases are bundled under
`lisa_pspline/instrument_noise/_vendor/`, so the editable package and built wheel
use the same versions. See [installation](docs/installation.md)
for dependency layout, portability and licence considerations.

Raw HDF5 files belong outside the repository, normally in the sibling
`../Mohito Data/` directory. To choose another directory before launching Python:

```powershell
$env:LISA_MOJITO_DATA_DIR = 'D:\data\Mojito'
$env:LISA_CACHE_DIR = 'D:\results\lisa_cache'
```

## Start with a tutorial

- [DEMO_Pipeline.ipynb](notebooks/DEMO_Pipeline.ipynb) executes a small synthetic
  example by default and provides an explicit switch for instrument simulation.
  It demonstrates custom blocks, a short sampler run and native file stacking.
- [Mojito_Tutorial.ipynb](notebooks/Mojito_Tutorial.ipynb) creates tiny illustrative
  HDF5 fixtures and demonstrates inspection, native stacking, independent source
  and noise selections, and a user-supplied coalescence-time anchor.
- [Main_Pipeline.ipynb](notebooks/Main_Pipeline.ipynb) retains the research
  dashboard, production settings and directly editable plotting cells. Its five
  stages generate instrument noise, fit it, fit official Mojito NOISE with three
  parametric components, inject a source, and fit the combined data.

Tutorial fixtures are synthetic examples of the HDF5 layout, not ESA data or
instrument simulations. Short MCMC runs check execution; they do not establish
convergence. Main's `QUICKTEST=True` uses ten days. Its production duration is
six months, with 15,000 iterations, 1,000 burn-in iterations and thinning by 2.
Instrument generation and production fitting can take substantial time; select
them deliberately. Existing research notebooks remain available as references.

## Library examples

Each section can be imported directly. The public top-level API also retains
the existing functional names and adds the settings classes.

```python
from lisa_pspline.instrument_noise import LISANoiseGenerator
from lisa_pspline.config import QUICKTEST_DURATION

generator = LISANoiseGenerator(duration=QUICKTEST_DURATION, seed=498)
noise = generator.generate()  # Matching settings-hashed caches are reused.
print(noise.x2.shape, noise.fs, noise.dt, noise.duration)
print(noise.metadata_summary)
```

Only test-mass acceleration and ISI carrier OMS noise are enabled in this
reproduction. Second-generation Michelson channels retain native carrier
frequency fluctuations in Hz, without laser-frequency normalization.

Spline estimation accepts a uniformly spaced positive frequency vector and a
single periodogram or a matrix of block periodograms. It does not require the
instrument generator or Mojito loader:

```python
import numpy as np
from lisa_pspline.spline_analysis import compute_blocked_periodograms, PSplineEstimator

samples = np.random.default_rng(498).normal(size=8192)
spectrum = compute_blocked_periodograms(
    samples, fs=1.0, block_size=512, edge_trim=0,
    window="hann", center_blocks=True, detrend=False,
    f_min=1 / 512, f_max=0.4,
)
estimator = PSplineEstimator(
    parametric_model=lambda f: np.full_like(f, 2.0),  # White-noise one-sided PSD.
    n_knots=8, n_iter=100, burnin=50, thin=2, seed=498,
    initial_weights="log_periodogram",
)
fit = estimator.fit(spectrum.freq, spectrum.blocks)
```

This short chain is an execution example. Use diagnostics and adequate sampling
for inference. Named parametric components are `"TM"`, `"OMS"` and `"TM+OMS"`;
a positive array or callable supports another application. Selecting a component
does not declare it the true spectrum.

```python
from lisa_pspline.visualization import plot_psd_fit

fig = plot_psd_fit(spectrum, fit)  # One panel; first block shown by default.
fig.savefig("example_psd.png", dpi=180)
```

The figure includes the median, both boundary curves, and the filled **uniform
90% credible band** returned by `npc`. These boundaries are not pointwise 5th
and 95th percentiles. `fit.ci_lower` and `fit.ci_upper` are accurately named
aliases; legacy `psd_lower_5`/`psd_upper_95` names remain for compatibility.
An error panel is optional and requires an explicitly supplied `reference_psd`.
The supplied Mojito noise estimates are estimated covariances, not guaranteed
theoretical truth.

Native Mojito selection does not transform sample values:

```python
from lisa_pspline.mojito import MojitoDataset, TimeSegment

dataset = MojitoDataset("../Mohito Data/your_file.h5")
print(dataset.channels)
print(dataset.inspect())  # Metadata and shapes; no full TDI read.
selected = dataset.read(TimeSegment.elapsed(86400, 2 * 86400))
print(selected.metadata_summary)
```

Selections default to half-open intervals `[start, stop)`. Use absolute
timestamps, sample indices or an explicitly supplied coalescence anchor when
needed. Native stacking validates shared cadence, timestamps, units and coverage.
Cross-dataset injection supports independent selections of source and generated
noise. Resampling and amplitude/unit transformations require explicit choices
and are reported and recorded. See the Mojito tutorial for executable examples.

## Scientific conventions

Native time-series units are **Hz**. A density periodogram of those samples has
units **Hz²/Hz**. No numerical normalization accompanies the corrected labels.
Fractional-frequency data would instead have PSD units Hz⁻¹; do not mix these
conventions. See [units and data integrity](docs/units_and_data.md).

Default periodograms reproduce the historical five-day Kaiser-windowed
calculation, including its four-sample block adjustment. At 0.4 Hz this gives
172,796 samples per block. Custom `block_size` uses that exact sample count;
`reproduction=False` uses the nominal `block_days` duration without the historical
adjustment. Mean centering, detrending, window, edge trim and band are explicit
settings recorded with the output.

The estimator receives **all blocks**, averaging them internally while retaining
their count in the likelihood. Drawing `spectrum.blocks[0]` changes only the
display. Main's Mojito model comparison draws both the first-block and mean
periodograms. Its TM-only, OMS-only and TM+OMS fits each use the same complete
input matrix and show no theoretical-error panel.

The underlying sampler equations, transfer functions, existing numerical values
and production caches are retained. See [reproducibility](docs/reproducibility.md)
and the existing [validation record](VALIDATION.md) for the distinction between
numerical preservation, execution checks and statistical convergence.

## Structure and compatibility

```text
Project/
├── lisa_pspline/
│   ├── instrument_noise/     # generator.py, models.py
│   ├── spline_analysis/      # periodogram.py, estimator.py
│   ├── mojito/               # loader.py, injection.py, noise.py
│   ├── config.py
│   ├── artifacts.py
│   └── visualization.py      # Optional Matplotlib dependency at import time
├── Splines/npc/src/npc/      # Retained sampler; previously Github_Code/npc/
├── notebooks/
├── tests/
├── scripts/
├── docs/
└── data_cache/               # Ignored arrays, chains, tutorial fixtures, figures
```

Old flat imports remain compatibility shims: `noise_generator`, `noise_models`,
`periodogram`, `pspline_estimator`, `source_injector`, `mohito_noise`, and
`plotting`. New code should use the three sections and `visualization`.
See [migration notes](docs/migration.md) before changing existing notebooks.

## Verification and repository hygiene

From `Project/`, run the small synthetic/unit suite with:

```powershell
python -m unittest discover -s tests -v
```

Large raw HDF5 files, generated NPZ files, MCMC chains, local environments,
temporary files and notebook checkpoint directories are ignored. They are not
needed to download the source or execute the synthetic tutorials. Preserve
scientific results separately; ignoring them does not delete existing files.
Keep `archive/upstream_npc_git/` as local upstream provenance.

Bundled software retains its attribution and licence files. A licence for the
local `npc` source has not yet been identified; this project does not invent
redistribution permission for that code. Resolve that before public distribution
of a combined package. A private repository does not replace upstream licence
obligations.
