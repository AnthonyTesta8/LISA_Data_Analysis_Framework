# Shared Python environment

All six notebooks in the five project folders use **Framework Project/.venv**,
created with Python 3.14.2 on Windows x64. Select the notebook kernel
**Python (Framework Project)**. The environment is isolated from globally
installed and user-site packages.

## Use the environment

Open **Framework Project** as the folder in VS Code. Its workspace settings point
to `.venv/Scripts/python.exe`, and each notebook's kernel metadata names the
shared kernel. Select **Python (Framework Project)** if the editor asks for a
kernel. A running notebook keeps its current process until you switch kernels;
switching does not rerun generation automatically.

Each notebook runs from its containing folder and writes into that folder's `data/`.
The noise notebooks' `Software.activate()` calls select the LISA sources
supplied with Jean-Baptiste Bayle's dataset. Spline_T, DEMO and DEMO2 select the
shared local NPC source under `Spline Tutorial/Software/`. Mojito Tutorial and
DEMO2 use the installed Mojito package directly. Simulation, periodogram, fit
and data-selection settings remain in their notebooks.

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
requirements file.** All five notebook folders use it and the same `.venv/`.
It includes exact versions for the tested Windows/Python 3.14 environment,
including transitive dependencies, plus the retained platform-specific entries
from the adapted requirements supplied with Jean-Baptiste Bayle's dataset.

Install dependencies once from Framework Project:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The noise folders retain bundled **Instrument 1.5**, **PyTDI 1.3.1**,
**Constants 1.3.4** and **Orbits 2.3**.
`Software.activate()` selects those copies for noise generation. The shared
environment installs **LISAConstants 2.0.2** for Mojito, while the noise
notebooks continue using their unchanged local 1.3.4 source and metadata.
The scientific-library versions already tested with these notebooks are fixed:
NumPy 2.4.2, SciPy 1.17.0, h5py 3.15.1 and Matplotlib 3.10.8.
The spline extension additionally pins **scikit-fda 0.10.1** and
**multimethod 1.12** in the root requirements. These retain Nazeela Aimen's
scikit-fda backend with the tested dispatch API. NPC itself is imported from
the local source; no separate NPC installation is needed. The source and its
NumPy compatibility changes are documented in
[SOURCE.md](<Spline Tutorial/Software/SOURCE.md>).

Mojito is pinned to **0.5.0**, with **cattrs 26.2.1**, **setuptools 84.2.1**
and **LISAConstants 2.0.2**. The notebooks use its `MojitoL1File` reader.
Documentation for other releases may use a different API, such as `open_l1`.
See the [official installation guide](https://mojito-e66317.io.esa.int/content/installation.html)
and [Mojito section README](<Mojito Documentation/README.md>) for the release-specific examples.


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

**After cloning with Git**, install the notebook-output filter once from the
project root using the newly created environment:

```powershell
.\.venv\Scripts\python.exe tools/notebook_git_filter.py --install
```

This keeps plots and execution output in your working notebooks while commits
store their source without those outputs. The filter uses Python's standard
library and needs no additional dependency. It is configured locally for each
clone. Downloading a ZIP and running notebooks does not require this Git step.

## Local imports and fresh kernels

Use a fresh kernel when moving between the noise notebooks and the Mojito
Tutorial. They share an environment but select different LISAConstants sources:

| Workflow | LISAConstants source | Mojito use |
| --- | --- | --- |
| NGS and NTutorial | Bundled 1.3.4 selected by `Software.activate()` | None. |
| DEMO | Bundled 1.3.4 selected for noise generation | Section 6 uses the core reader and lazy addition alongside the simulation releases. |
| Mojito Tutorial and DEMO2 | Installed 2.0.2; no noise-folder activation | Direct reader use. Mojito Tutorial also uses orbital helpers that require the 2.x indexing API. |

DEMO's source-plus-noise example does not import Mojito's orbital helpers.
For the geometry and coordinate examples, run Mojito Tutorial in a fresh
kernel so that it selects the installed LISAConstants 2.0.2. Switching the
environment selector alone does not unload modules in an existing Python process.

The spline notebooks add `Spline Tutorial/Software/` to their import paths
before importing the NPC source. VS Code's extra analysis paths
provide completion for the same files. Restart the kernel if a different NPC
copy has already been imported.

## Scientific sources

The retained simulation releases come from Jean-Baptiste Bayle's
[LISA SGWB Dataset (noise-4a)](https://doi.org/10.5281/zenodo.15698080).
The instrument framework is described by Jean-Baptiste Bayle and Olaf Hartwig
in [Unified model for the LISA measurements and instrument simulations
(2023)](https://doi.org/10.1103/PhysRevD.107.083019).
The copied [NPC implementation by Nazeela Aimen](https://github.com/NazeelaAimen/npc)
supports the [P-spline study by Aimen, Maturana-Russel, Vajpeyi, Christensen
and Meyer](https://arxiv.org/abs/2510.00533v3).
The reader and data infrastructure come from
[Jean-Baptiste Bayle and the LISA DDPC Mojito project](https://mojito-e66317.io.esa.int/).
