# Jean-Baptiste Bayle's noise-4a dependency releases

This folder contains the small Python runtime packages specified in the
`requirements.txt` supplied with [Jean-Baptiste Bayle's *LISA SGWB Dataset (noise-4a)*](https://doi.org/10.5281/zenodo.15698080)
(June 2025). The instrument and noise model is described in
[Jean-Baptiste Bayle and Olaf Hartwig's *Unified model for the LISA measurements and instrument simulations*](https://doi.org/10.1103/PhysRevD.107.083019) (2023).

| Package | Bayle's version | Verified source |
|---|---|---|
| LISA Instrument | 1.5 | [PyPI release metadata](https://pypi.org/pypi/lisainstrument/1.5/json) |
| PyTDI | 1.3.1 | [PyPI release metadata](https://pypi.org/pypi/pytdi/1.3.1/json) |
| LISA Constants | 1.3.4 | [PyPI release metadata](https://pypi.org/pypi/lisaconstants/1.3.4/json) |
| LISA Orbits | 2.3 | [PyPI release metadata](https://pypi.org/pypi/lisaorbits/2.3/json) |

Each official wheel was downloaded into memory and checked against its published
SHA256 before extraction. `sources.json` records every artifact URL and SHA256,
and both upstream and installed SHA256 values for each retained file. No archive,
environment, examples, or build directory is needed to run the notebooks.

## Use

```python
from Software import activate
activate()

from lisainstrument import Instrument
from pytdi import Data, michelson
```

`activate()` gives the local source and `_metadata` directories precedence for
this Python process. It contains no simulation parameters. All numerical settings
belong in the notebook. If another simulator release was already imported, restart
the kernel and run the notebook from the beginning. Nothing is installed globally.

The only compatibility provision uses Python's standard `importlib.metadata` API
under the older `importlib_metadata` import name. No upstream scientific source
has been edited: noise generation, filters, interpolation, and TDI are the original
releases. This stack was exercised on Python 3.14.2, NumPy 2.4.2, SciPy 1.17.0,
h5py 3.15.1, and Matplotlib 3.10.8.

The original PyTDI version may report that Instrument 1.5 files are outside its
advertised version range. Bayle's original notebook records the same warning.
The measurement interface and all three TDI combinations were checked with an
actual local simulation; the warning has not been hidden or patched away.

These notebooks use numeric, constant light-travel times, so LISA Orbits is not
imported. Its original source is retained for provenance. Its optional ephemeris
features require additional packages (`oem`, `astropy`, `pooch`, and their
dependencies); those features are outside these noise-generation notebooks.

## Licenses

Original license notices remain in the source. The published PyTDI and Constants
license files are in `_metadata`, and the separate BSD-3-Clause license for
Instrument's bundled `pyplnoise` generator is retained in
`lisainstrument/pyplnoise/LICENSE`, recovered from the verified Instrument 1.5
source distribution. Instrument 1.5 and Orbits 2.3 declare BSD-3-Clause in their
published metadata but omit separate top-level license files from their wheels
and source distributions; that metadata is retained unchanged. No replacement
copyright notice has been invented.

Each notebook folder has its own identical copy of this folder so it can run
independently. Keep those copies together with their notebook when moving it.
