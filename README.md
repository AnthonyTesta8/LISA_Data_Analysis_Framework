# Framework Project

This project covers LISA instrument-noise generation, spline PSD estimation, and introduces Mojito
data. The official interface maintained by Jean-Baptiste Bayle and the
LISA Distributed Data Processing Center (DDPC).

The tutorials cover the three parts. The notebooks in `Tests/`
bring them together and provide examples for further analysis.

| Folder | Notebook | Purpose | Current default input |
| --- | --- | --- | --- |
| Noise Generation Showcase | `NGS.ipynb` | A walkthrough, with functions and diagnostic plots inline | Generated 30.4375 days at 0.5 Hz |
| Noise Tutorial | `NTutorial.ipynb` | Condensed noise generation, imported helpers and the final TDI ASD comparison | Generated 30.4375 days at 0.5 Hz |
| Spline Tutorial | `Spline_T.ipynb` | Tutorial to using P-splines and LISA spline example with added explanations | Released six-month X2 periodograms: 36 blocks |
| Mojito Documentation | `Mojito Tutorial.ipynb` | Read, inspect, combine and create Mojito data | One day from the local NOISE brick, plus three SOBHB sources for stacking |
| Tests | `DEMO.ipynb` | Generate noise, compare PSDs, fit P-splines and add a Mojito source | Generated 30.4375 days at 0.4 Hz |
| Tests | `DEMO2.ipynb` | Fit a source-only spectrum with a flat parametric component | First 30.4375 days of SOBHB source 0 |

## Start here

1. Open **Framework Project** as the folder in VS Code.
2. Follow [ENVIRONMENT.md](ENVIRONMENT.md) to create the shared environment
   and register the **Python (Framework Project)** kernel.
3. Select that kernel, read the notebook's settings and run its cells in order.
   Each notebook runs with its own folder as the working directory.

All five folders share **`.venv/`** at this project root.
[requirements.txt](requirements.txt) is the single dependency file. Settings
stay in the notebooks; helper files contain numerical functions. To use
Jupyter instead of VS Code, start it from this folder:

```powershell
.\.venv\Scripts\python.exe -m notebook
```

**On Apple computers (macOS)**, create a new environment on the Mac and use
`.venv/bin/python` in place of the Windows `.venv/Scripts/python.exe` path.
See [Running on macOS](ENVIRONMENT.md#running-on-macos-apple-computers) for
Python installation, Terminal commands, VS Code kernel selection and the Git
notebook filter. The requirements file skips the Windows-only `pywinpty`
package on Macs. The project has been tested on Windows; the macOS setup
still needs verification. The current Numba/llvmlite pins have ARM64 wheels
for Apple Silicon but no Intel-Mac wheels; Intel Macs need further dependency
work, as described in the environment guide.

The noise notebooks use the simulation releases in their local `Software/`
folders. Spline_T, DEMO and DEMO2 share the NPC source under
`Spline Tutorial/Software/`. Mojito is installed in the shared environment.
[ENVIRONMENT.md](ENVIRONMENT.md) explains the package versions and setup.

## Noise generation

[Noise Generation Showcase](<Noise Generation Showcase/README.md>) adapts
 `noise-4.ipynb`. It keeps the functions visible and shows
instrument measurements, carrier-noise diagnostics, second-generation
Michelson TDI and amplitude spectral densities.

[Noise Tutorial](<Noise Tutorial/README.md>) follows the same pipeline with
functions imported from `noise_helpers.py`. Intermediate plots are omitted;
its only figure is the final TDI ASD comparison. This aims to condense the NGS 
notebook.

The default setup enables test-mass (TM) and ISI-carrier optical-metrology
system (OMS) noise. Simulation settings and optional noise choices are shown
in the notebooks. Each folder writes its own `data/instrument.h5` and
`data/tdi.h5`, together with its plots and spectral arrays. Running again from
Instrument construction generates a new unseeded realization and replaces
that folder's outputs.

## Spline PSD estimation

[Spline Tutorial](<Spline Tutorial/README.md>) gives a tutorial on how to use the spline estimation with 
explanations of the estimator's inputs and settings.
It declares the analytical noise functions, downloads the released six-month
periodogram matrix, uses the OMS PSD as its parametric component and plots
the fitted PSD. The downloaded data are already periodograms, so they are
not windowed or squared again. Aimen's `test_core_fun.py` and
`test_splines.py` are included in this folder and described in its README.


The spline code in the `npc` folders was downloaded from
[Nazeela Aimen's NPC repository](https://github.com/NazeelaAimen/npc) on
**October 26, 2026**. No release number was listed on GitHub at the time
of download. At the time this note was written, the latest commit from
Nazeela Aimen was dated **September 19, 2025**.

## Mojito data

[Mojito Documentation](<Mojito Documentation/README.md>) introduces the brick
files, metadata, sampling grids, native TDI and Doppler units, geometry and
supplied noise covariances. The tutorial reads a selected interval, compares
its Welch PSD with a supplied noise estimate and saves a local analysis subset.

Section 8 incrementally adds three SOBHB sources, then the NOISE brick, using
Mojito's `LazySumDataset` and `LazyStackedDataset`. It plots the original
signals alongside the cumulative sums. Section 9 creates a small synthetic
XYZ file, writes its metadata and sampling grid, then reopens it to modify
samples. This is an XYZ-only example rather than a complete L1 brick.

The examples use the installed **Mojito 0.5.0** interface. Existing delivery
files are read from `Mohito Data/` beside Framework Project; **This is a locally downloaded folder**. 
In order to download the Mojito dataset files you needed certain credentials. The Mohito
section run assuming that either you have the credentials to download the files or you have them installed locally.
The notebook shows the official
credential-based download workflow. Its README explains the required files.

## DEMO and DEMO2

[Tests/README.md](Tests/README.md) explains both demonstrations and their
settings, figures and output files.

**DEMO** generates one month of X2 noise at 0.4 Hz. Section 4 compares its
five-day periodograms with TM, OMS and combined noise models. Section 5 fits
the generated record using OMS as the parametric component and the sampler
settings from Aimen et al.'s LISA study. Its lower panel uses the normalized
log-PSD error from their paper; Spline_T uses the linear-PSD relative error
from Aimen's tutorial. 

Section 6 reads the beginning of SOBHB source 0, matching the generated
noise's sample count. It plots the full source, the selected slice and its
Welch PSD, then fits the source-plus-noise X2 record with OMS as the
parametric component. The addition preserves the native amplitudes and
checks cadence and laser-frequency compatibility.

**DEMO2** Selects the
first month of the SOBHB source directly, with cadence read from that file. The flat parametric PSD
supplies a constant level, and the spline estimates the source spectrum.
The final figure compares the Welch PSD, spline median, both band boundaries
and the flat baseline. This illustrates a possible application of the method
to a source spectrum.

## Units and local outputs

Native X2/Y2/Z2 samples are in **Hz**, density PSDs in **Hz²/Hz**, and ASDs in
**Hz/√Hz**. Time axes are in seconds and frequency axes in Hz. The notebooks
pass linear density PSDs to NPC; its returned PSD draws are natural
logarithms, which are exponentiated for the PSD figures.

Each notebook keeps generated or downloaded files in its own **`data/`**
directory. Spline_T uses `data/downloads/` and `data/results/`; DEMO saves its
spline results under `data/results/`, with the source-injection results in
`mojito_sobhb/`. DEMO2 writes to `data/results/demo2/`. Its saved summaries
include the median and band boundaries on both linear and log-PSD scales,
so the result can be replotted without repeating the sampler.

Git includes the notebooks, supporting code, tests and small **`expected/`**
reference plots. Generated measurements, downloads, fitted results and the
shared environment remain local. Notebook outputs also stay local: the Git
filter described in [ENVIRONMENT.md](ENVIRONMENT.md) keeps committed notebooks
free of displayed outputs.

## Sources

- **Jean-Baptiste Bayle:** [LISA SGWB Dataset (noise-4a)](https://doi.org/10.5281/zenodo.15698080),
  including the original `noise-4.ipynb` showcase. **Jean-Baptiste Bayle and
  Olaf Hartwig:** [Unified model for the LISA measurements and instrument simulations](https://doi.org/10.1103/PhysRevD.107.083019).
- **Nazeela Aimen, Patricio Maturana-Russel, Avi Vajpeyi, Nelson Christensen
  and Renate Meyer:** [Bayesian power spectral density estimation for LISA noise based on penalized splines with a parametric boost](https://arxiv.org/abs/2510.00533v3),
  with [NPC code](https://github.com/NazeelaAimen/npc) and the
  [released LISA periodograms](https://doi.org/10.5281/zenodo.17169792).
  [SOURCE.md](<Spline Tutorial/Software/SOURCE.md>) records the copied NPC
  files and compatibility changes.
- **Jean-Baptiste Bayle / LISA DDPC:** [Mojito documentation](https://mojito-e66317.io.esa.int/).
  The [Mojito README](<Mojito Documentation/README.md>) records the installed
  release and links to installation, reading and citation guidance.

## Due diligence

OpenAI Codex (GPT-6) was used to assist with writing the code in this
project. I stand by the work presented in this project.
