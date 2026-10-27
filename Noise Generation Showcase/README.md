# Noise Generation Showcase

Open **NGS.ipynb** and run its cells in order. All numerical settings are
declared in the notebook. Select the shared **Python (Framework Project)** kernel.
Open the parent Framework Project folder in VS Code; the notebook still runs
from this folder. Dependencies are listed in the root
[requirements.txt](../requirements.txt).
See [environment instructions](../ENVIRONMENT.md) for setup and recreation.

This notebook is based on [Jean-Baptiste Bayle's *LISA SGWB Dataset (noise-4a)*](https://doi.org/10.5281/zenodo.15698080) (June 2025).
The measurement and noise model follows [Jean-Baptiste Bayle and Olaf Hartwig's *Unified model for the LISA measurements and instrument simulations*](https://doi.org/10.1103/PhysRevD.107.083019) (2023).

`Software/` contains the simulation dependency versions pinned by Bayle's dataset. The original numerical helper definitions stay inline in the notebook.

Generated HDF5 data, ASD arrays and figures are stored in **data/**. Rerun from
Instrument construction to replace outputs with a new realization. Full-year
generation and TDI calculation can take hours and use a lot memory.

See the parent README for the source history and units.
