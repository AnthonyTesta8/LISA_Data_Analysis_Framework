# Noise Tutorial

Open **NTutorial.ipynb** and run its cells in order. All numerical settings are
declared in the notebook. Select the shared **Python (Framework Project)** kernel.
Open the parent Framework Project folder in VS Code; the notebook still runs
from this folder. Dependencies are listed in the root
[requirements.txt](../requirements.txt).
See [environment instructions](../ENVIRONMENT.md) for setup and recreation.

This notebook is based on [Jean-Baptiste Bayle's *LISA SGWB Dataset (noise-4a)*](https://doi.org/10.5281/zenodo.15698080) (June 2025).
The measurement and noise model follows [Jean-Baptiste Bayle and Olaf Hartwig's *Unified model for the LISA measurements and instrument simulations*](https://doi.org/10.1103/PhysRevD.107.083019) (2023).

`Software/` contains the simulation dependency versions pinned by Bayle's dataset.
`noise_helpers.py` contains the ASD, carrier-model, TDI-transfer and TDI-writing
functions. Simulation and spectral settings stay in the notebook.

## Difference from the Noise Generation Showcase

[NGS.ipynb](<../Noise Generation Showcase/NGS.ipynb>) keeps the numerical helper
definitions inline and includes intermediate diagnostics. NTutorial follows the
same instrument-measurement → second-generation Michelson TDI → ASD pipeline,
but imports its helpers and shows only the final TDI ASD comparison. Its
documentation explains the same units, transfer factors, edge trimming and
discrete-versus-continuous model choices in this shorter workflow. The idea 
of this notebook is to show a way to generate code but in a more condensed 
way.

Each notebook declares its own settings and generates its own realization.
NTutorial writes to this folder's `data/` and does not load the showcase's
generated files. Bayle's original one-year, 0.5 Hz example is the reference;
the visible `instru_duration` and `instru_fs` settings determine this run.

Generated HDF5 data, ASD arrays and the final figure are stored in **data/**.
Rerun from Instrument construction to replace outputs with a new realization.
Full-year generation and TDI calculation can take hours and use substantial memory.

See the parent README for the source history and units.
