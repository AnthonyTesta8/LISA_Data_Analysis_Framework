# Installation and dependency layout

Python 3.12+ is required. Create a fresh environment and install from the repository root (the local `Project/` directory):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[notebooks]'
```

The core package needs NumPy, SciPy, h5py, Matplotlib and packaging. The
`notebooks` extra adds Jupyter and notebook execution tools. An existing
environment that already contains the required runtime/build dependencies can
use `python -m pip install --no-build-isolation --no-deps -e .` without downloading
packages. That command does not install missing dependencies.

After editable installation, the library can be imported from outside the
repository directory. Choose that environment as the Jupyter kernel. Do not
depend on historical environments under the relocated sampler directory.

The retained `npc` source lives at `Splines/npc/src/`. Its numerical code is
imported by the wrapper from that location; install this package rather than
installing the historical `npc/pyproject.toml` separately. Optional historical
Bilby/scikit-fda dependencies are unnecessary for the wrapper's SciPy path.

Instrument generation uses four pinned upstream package directories bundled in
`lisa_pspline/instrument_noise/_vendor/`: lisaconstants 2.0.2, lisaorbits 3.0.0,
lisainstrument 1.7.1 and pytdi 2.2.1. Their source math is retained unchanged and
the dependency loader activates them only for generation. Editable installation
and a built wheel include these releases; no simulator upgrade is implied by
the refactor. The larger historical `LISA SGWB Dataset/` tree remains local
reference material and is not required to download or install the new package.
See [third-party code](third_party.md) for provenance and licence boundaries.

Raw Mojito HDF5 files and scientific caches are never fetched during package
installation. Use `LISA_MOJITO_DATA_DIR` and `LISA_CACHE_DIR` to choose external
locations before starting Python. The synthetic tutorials need no ESA data.

The bundled simulator releases retain their BSD notices and other upstream
attribution. A licence declaration for the local `npc` source has not been
located. Do not add an umbrella open-source licence that purports to grant
rights to third-party code without verifying its terms. Resolve the sampler's
redistribution permission before public distribution of a combined package.
