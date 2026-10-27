# Shared Python environment

All four notebook folders use **Framework Project/.venv**, created with Python
3.14.2 on Windows x64. The notebook kernel is **Python (Framework Project)**.
The environment is isolated from globally installed and user-site packages.

## Use the environment

Open **Framework Project** as the folder in VS Code. Its workspace settings point
to `.venv/Scripts/python.exe`, and each notebook's kernel metadata names the
shared kernel. Select **Python (Framework Project)** if the editor asks for a
kernel. A running notebook keeps its current process until you switch kernels;
switching does not rerun generation automatically.

Each notebook still runs from its own folder and writes into its own `data/`.
The noise folders' `Software.activate()` calls select the LISA
sources supplied with Jean-Baptiste Bayle's dataset. Spline_T and DEMO select
the shared local NPC source under `Spline Tutorial/Software/`. Simulation, periodogram and fit settings remain in
their notebooks; changing kernels does not substitute another dataset.

To start Jupyter from PowerShell in the Framework Project folder:

```powershell
.\.venv\Scripts\python.exe -m notebook
```

To install an additional package into this environment:

```powershell
.\.venv\Scripts\python.exe -m pip install PACKAGE_NAME
```

These commands use the environment directly and do not require shell activation
or changes to PowerShell execution policy.

## Requirements

**`requirements.txt` at the Framework Project root is the only project
requirements file.** All four notebook folders use it and the same `.venv/`.
It includes exact versions for the tested Windows/Python 3.14 environment,
including transitive dependencies, plus the retained platform-specific entries
from the adapted requirements supplied with Jean-Baptiste Bayle's dataset.

Install dependencies once from Framework Project:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The LISA releases remain **Instrument 1.5**, **PyTDI 1.3.1**, **Constants 1.3.4**
and **Orbits 2.3**, as in Bayle's dataset requirements. They are also installed in the
environment; the notebooks continue to use their identical bundled sources.
The scientific-library versions already tested with these notebooks are fixed:
NumPy 2.4.2, SciPy 1.17.0, h5py 3.15.1 and Matplotlib 3.10.8.
The spline extension additionally pins **scikit-fda 0.10.1** and
**multimethod 1.12** in the root requirements. These retain Nazeela Aimen's
scikit-fda backend with the tested dispatch API; they are compatible runtime
choices for this environment, not a claim that the entire original NPC
environment used by Aimen has been reconstructed.

Bayle's requirements file is a complete 2023 Linux-environment snapshot. Its
older binary packages cannot be installed unchanged on Python 3.14. The shared requirements
retain the original package names, with compatible versions and these exceptions:

- `ptplot`: the private Linux filesystem path in Bayle's snapshot is unavailable. The
  notebooks do not import it, and no unrelated package with that name is used.
- `healpy` and `lisagwresponse`: kept as non-Windows requirements for Bayle's
  GW-response/sky workflow. They are not needed for these noise-only notebooks;
  [Healpy does not support Windows](https://pypi.org/project/healpy/).
- `pexpect` and `ptyprocess`: Unix terminal dependencies, enabled only outside Windows.
- `backports.zoneinfo`: enabled only for Python versions older than 3.9, since
  newer Python includes `zoneinfo` in its standard library.

Other original tools, including Papermill, Black and Django, are included in the
compatible environment even though the current noise notebooks do not use them.
This is a working modern environment with Bayle's supplied LISA releases and the
retained spline backend, rather than a claim that the entire historical
environment was reproduced unchanged. NPC itself is imported from the copied
local source; do not install another NPC release from a package index.

## Recreate the environment

From Framework Project, using a Windows x64 Python 3.14 installation:

```powershell
python -m venv --prompt "Framework Project" .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name framework-project --display-name "Python (Framework Project)"
.\.venv\Scripts\python.exe -m ipykernel install --user --name framework-project --display-name "Python (Framework Project)"
.\.venv\Scripts\python.exe -m pip check
```

These exact versions were tested on Windows x64 with Python 3.14.2. A different
platform or Python version may need compatible versions and notebook validation.
Environments are recreated when the project moves; the source, requirements file
and notebook data are kept separately from `.venv`.

After an intentional dependency change, update the versions in this same
`requirements.txt`, retain the platform-specific entries and run `pip check`.
Keep future dependency updates in this single file.

`.venv/` is excluded from Git. The requirements file and workspace settings can
be tracked normally.

## Git and local results

Generated and downloaded files remain in each notebook's `data/` folder.
Git excludes those files, the Python environment and notebook caches; the
small `expected/` reference plots are included as examples.

After cloning with Git, install the notebook-output filter once from the
project root using the newly created environment:

```powershell
.\.venv\Scripts\python.exe tools/notebook_git_filter.py --install
```

This keeps plots and execution output in your working notebooks while commits
store their source without those outputs. The filter uses Python's standard
library and needs no additional dependency. It is configured locally for each
clone. Downloading a ZIP and running notebooks does not require this Git step.

## Validation

On 26 October 2026, dependency checks passed and an actual shared Jupyter kernel
was started from each of the three notebook folders. Each kernel imported the
original local LISA releases, generated a temporary 2,401-sample noise record,
computed X2/Y2/Z2 and rendered an ASD figure. The tutorial TDI writers and DEMO
periodogram helper also passed their environment checks. The existing notebook
cells, outputs and generated datasets were preserved.

## Spline extension

`Spline Tutorial/Spline_T.ipynb` and the appended section of `Tests/DEMO.ipynb`
use the same copied NPC source by Nazeela Aimen at
`Spline Tutorial/Software/npc/`. Its 13 runtime files retain the original sampler and scikit-fda construction; exactly
two scalar `.item()` returns in one file accommodate NumPy 2.4. See the local
`SOURCE.md` for attribution and SHA-256 records. There is no alternate spline
backend or new pip-installed NPC package.

VS Code analysis paths include `Spline Tutorial/` and its `Software/` directory.
These editor paths aid completion; each notebook adds the local `Software/`
directory to its import path before importing NPC. Restart a kernel after
importing another NPC copy. The analytic noise functions and download code are
declared directly in the notebooks. All notebooks keep data and results local.

The shared spline dependencies are installed, `pip check` passes, and the
single requirements file records the tested package versions. On 26 October 2026, the
simplified Spline_T executed completely in the shared kernel, including the
downloads and all 36 released blocks. All revised DEMO spline cells also ran in
a fresh shared kernel against its six saved generated blocks. Nazeela Aimen's
seven supplied unit checks passed with the same environment and local NPC source.
These checks establish compatibility and execution, rather than convergence.

## Scientific sources

The retained simulation releases come from Jean-Baptiste Bayle's
[LISA SGWB Dataset (noise-4a)](https://doi.org/10.5281/zenodo.15698080).
The instrument framework is described by Jean-Baptiste Bayle and Olaf Hartwig
in [Unified model for the LISA measurements and instrument simulations
(2023)](https://doi.org/10.1103/PhysRevD.107.083019).
The copied [NPC implementation by Nazeela Aimen](https://github.com/NazeelaAimen/npc)
supports the [P-spline study by Aimen, Maturana-Russel, Vajpeyi, Christensen
and Meyer](https://arxiv.org/abs/2510.00533v3).
