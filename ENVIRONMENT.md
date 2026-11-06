# Shared Python environment

All six notebooks in the five project folders use **Framework Project/.venv**,
created with Python 3.14.2 on Windows x64. Select the notebook kernel
**Python (Framework Project)**. The environment is isolated from globally
installed and user-site packages.

## Use the environment

Open **Framework Project** as the folder in VS Code. Its workspace settings point
to the Windows interpreter `.venv/Scripts/python.exe`. Each notebook's kernel
metadata names the shared kernel. Select **Python (Framework Project)** if the editor asks for a
kernel. A running notebook keeps its current process until you switch kernels;
switching does not rerun generation automatically.

For Apple computers, follow [Running on macOS](#running-on-macos-apple-computers)
below to create the environment and select `.venv/bin/python`.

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
from the adapted requirements.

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

## Running on macOS (Apple computers)

The notebooks and root `requirements.txt` are shared across computers. The
recorded runtime checks were performed on Windows x64 with Python 3.14.2.

The requirments doc notes some platform-specific entries that Bayle used 
in the noise generation that are not used when running this project on windows 11.


See the [Numba platform-support change](https://numba.readthedocs.io/en/latest/release/0.63.0-notes.html#deprecation-of-macos-x86-64-intel-support)
and the release files for [Numba 0.68.0](https://pypi.org/project/numba/0.68.0/#files)
and [llvmlite 0.50.0](https://pypi.org/project/llvmlite/0.50.0/#files).

### Create the environment on Apple Silicon

1. Clone or download Framework Project onto the Mac. Create its `.venv` there;
   an environment copied from Windows cannot be reused. Python's
   [venv documentation](https://docs.python.org/3.14/library/venv.html)
   explains why environments are recreated on a new computer.
2. Install the standard Python 3.14 build. The
   [Python macOS installation guide](https://docs.python.org/3.14/using/mac.html)
   describes the `python.org` universal2 installer for Intel and Apple Silicon.
   With that installer, also run its `Install Certificates.command` step.
   On Apple Silicon, `python3.14 -c "import platform; print(platform.machine())"`
   should report `arm64` before installing the compiled dependencies.
3. Open Terminal in **Framework Project**, replace the example path below,
   and run:

```bash
cd "/path/to/Framework Project"
python3.14 -m venv --prompt "Framework Project" .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --prefix .venv --name framework-project --display-name "Python (Framework Project)"
.venv/bin/python -m ipykernel install --user --name framework-project --display-name "Python (Framework Project)"
.venv/bin/python -m pip check
```

`python3.14 --version` shows the installed version. The commands use the
environment's interpreter directly, so shell activation is optional. Keep
the existing Windows environment on the Windows computer; each computer
has its own `.venv` built from the shared requirements.

### Select the interpreter and run a notebook

Open Framework Project in VS Code. Its checked-in interpreter default is a
Windows path. On the Mac, press **Cmd+Shift+P**, choose **Python: Select
Interpreter**, and select this project's **`.venv/bin/python`**. If it is
not listed, use the interpreter-path option to locate that file. In the
notebook's kernel picker, select **Python (Framework Project)**, or the
same `.venv` Python environment. Interpreter and notebook kernel selection
are described in the [VS Code environment guide](https://code.visualstudio.com/docs/python/environments).

To use Jupyter instead, start it from Framework Project:

```bash
.venv/bin/python -m notebook
```

Run each notebook from its containing folder. Provide the local Mojito
files where required and edit their input paths if needed; generated and
downloaded data are not included in Git. The notebooks keep results in
their existing `data/` folders on the Mac.

For a Git clone, install the notebook-output filter once on the Mac as well:

```bash
.venv/bin/python tools/notebook_git_filter.py --install
```

This records the Mac's interpreter and project paths in the clone's local
Git configuration. A ZIP download does not need the filter step.

### Dependencies and verification

`pywinpty` provides Windows terminal support. Its requirement now has the
marker `sys_platform == "win32"`, so pip skips it on macOS. See the
[PyWinpty package documentation](https://pypi.org/project/pywinpty/3.1.0/).
Keep using the single root requirements file.

The other version pins come from the tested Windows environment. A compiled
dependency may lack a wheel for a particular Python version, Mac architecture
or macOS release. If installation fails, identify the failing package and
follow its macOS build instructions; additional compiler tools or a reviewed
version adjustment may be needed. The existing non-Windows entries include
`healpy` and `lisagwresponse` from Bayle's requirements, so they are also
selected on Macs.

Run `pip check`, confirm the selected interpreter and kernel, and check the
imports and results of the notebook you intend to use. A successful dependency
check alone does not verify noise generation, spline fits or Mojito access.
Record any required version changes in the same `requirements.txt` and
verify them before treating that Mac setup as tested.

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
