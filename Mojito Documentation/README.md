# Mojito Documentation

[Mojito Tutorial.ipynb](<Mojito Tutorial.ipynb>) introduces the LISA verification
data interface developed by **Jean-Baptiste Bayle and the LISA Distributed Data
Processing Center (DDPC)**. It covers the data delivery, official reader,
downloads, metadata, sampling grids, TDI channels, geometry and supplied noise
covariances, followed by time-series, PSD, source-stacking and file-creation examples.

## Run the tutorial

Use the shared **Python (Framework Project)** kernel and run the notebook from
this folder, top to bottom. Start a fresh kernel if it has already imported a
noise folder's bundled software. All paths, selection and plotting settings are
declared in the notebook. The shared environment is already installed here;
recreation uses the single [root requirements file](../requirements.txt) and
[environment instructions](../ENVIRONMENT.md).

The tested package is the official **Mojito 0.5.0** release. It provides
`from mojito import MojitoL1File`. Some current website pages describe a newer
`open_l1` interface, so their examples and unit conventions must be checked
against the installed release before use. This notebook follows the installed
0.5.0 source. Mojito uses installed LISAConstants 2.0.2; noise generation keeps
using its existing bundled 1.3.4 source in separate kernels.

## Existing files and future downloads

By default the notebook reads the existing file
`NOISE_731d_2.5s_L1_source0_0_20251206T220508924302Z-038.h5` in the
`Mohito Data/` folder beside Framework Project. The existing delivery is read
in place. Its companion playground notebook contains examples, but does not
install Mojito itself. The tutorial read data files that are stores locally because 
in order to download Mojito files you need an ESA account and access token. When 
the dataset is made public, the commented out download code portion will work 
assuming of course that the syntax remain the same. May need to be altered if
syntax is changed.

On another machine, set `source_dir` and `noise_filename` in the notebook to
your delivery. When the sibling data folder is absent, the default input
directory is this tutorial's `data/downloads/`. Section 2 also includes
commented examples of Mojito's downloader, catalogue and source-parameter APIs.
 `download_brick` returns the input path.

The official downloader needs personal **Nextcloud credentials**. It supports
interactive credentials or the `MOJITO_USERNAME` and `MOJITO_TOKEN` environment
variables. Keep credentials out of notebook source and outputs. The example's
explicit `cache_dir` stores downloaded content in `data/downloads/`. Existing
local files need no authentication. A data-release `version` is independent of
the installed software version; `reduced=True` requests development data rather
than official L1 files. See the [download guide](https://mojito-e66317.io.esa.int/content/pouring/download.html).

## Quantities and sampling

| Mojito 0.5.0 quantity | Units / interpretation |
| --- | --- |
| `data.tdis.x2`, `y2`, `z2`, `a2`, `e2`, `t2` | Frequency fluctuations, Hz |
| `data.tdis.xyz_doppler`, `aet_doppler` | Dimensionless; native channels divided by the file's laser frequency |
| Time arrays | Seconds; absolute grids use the LISA epoch, and elapsed grids remove their own start |
| `data.ltts.ltts` | Light travel times, seconds, for six links |
| `data.orbits.positions`, `velocities` | BCRS positions in m and velocities in m/s |
| `data.noise_estimates.xyz`, `aet` | Complex covariance spectra in Hz²/Hz; shape `(noise times, frequencies, 3, 3)` |

The supplied covariance is already in native-frequency PSD units in this
release. Do not multiply it by the laser frequency squared. Its logarithmic
frequency grid differs from the empirical Welch frequency grid. TDI, orbit,
light-travel-time and noise-estimate groups also have separate time grids.

The default selection is one day: **34,560 samples per channel** at a 2.5-second
cadence. Lazy slices keep the analysis small; unsliced dataset proxies require
an open `MojitoL1File` context. The source filename says 731 days, while its
sampling metadata gives approximately 730.51 days. Use that metadata to select
intervals rather than calculating lengths from filenames.

This legacy NOISE brick lacks TDI and eta quality flags, so `is_complete` is
false even though its TDI and ancillary data can be read. Missing flags do not
establish good data quality. If a different brick provides flags, choose a
contiguous unflagged interval for Welch estimation. Deleting individual samples
would invalidate the original uniform cadence.

The raw time plot retains the original samples and their offsets. Section 6
compares two Welch PSDs with the same samples, window, segment length, overlap
and density normalization. The gray curve removes each segment's mean only;
the dashed orange curve also removes its fitted linear trend. The blue curve
is the supplied covariance diagonal on its own grid, without rescaling.

`welch_detrend="linear"` is the primary default. Choosing `"constant"` or
`"linear"` changes the compatible `x2_psd` output; the figure always shows
both comparisons. Other choices are rejected explicitly. In the default
one-day example, linear detrending greatly reduces the low-frequency excess
from the slopes left by mean removal alone. This comparison does not establish
the physical origin of the slow variation. Detrending also removes genuine
slow variation, so closer agreement is not a precision low-frequency
validation. The supplied covariance remains a comparison estimate, and no
relative-error panel is used.

## Local outputs

The notebook creates the following under `data/results/`:

- `noise_tdi_selection.png`: XYZ time series, with elapsed time in seconds.
- `noise_x2_psd.png`: mean-only (gray), linearly detrended (dashed orange)
  X2 Welch PSDs and the supplied covariance diagonal (blue).
- `noise_selection.npz`: complete selected XYZ arrays in Hz and Doppler units,
  AET Doppler arrays, elapsed times, sampling information and quality flags.
  If flags were not supplied, `xyz_flags` is empty and `flags_available` is false.
- `noise_x2_psd.npz`: both `x2_psd_constant` and `x2_psd_linear`, the
  selected primary `x2_psd` and `primary_detrend`, plus the supplied PSD and
  both frequency grids.
- `analysis_metadata.json`: source provenance, versions, selection, units,
  shared Welch settings, both comparison methods, the primary detrending
  choice and availability of quality flags.
- `source_stacking.png`: original source 0, source 1, source 2 and NOISE on the
  left, with the four cumulative X2 stacks on the right. Time is in seconds and
  each panel has its own vertical scale.
- `source_stacking.npz`: `original_x2_hz` and `stacked_x2_hz` arrays with shape
  `(4, selected samples)`, plus input/stage labels and the time grid. Section 8
  focuses on X2; the earlier NOISE example retains its XYZ and AET arrays.
- `source_stacking_metadata.json`: input filenames, labels, selection, units,
  flag availability and whether a full geometry comparison was performed.
- `creating_modifying_example.h5`: four synthetic XYZ samples and their time
  grid, created and then modified in Section 9 using Mojito and its HDF5 file.

These are analysis products, not a complete exported Mojito L1 brick. Rerunning
replaces these files. Downloads and generated results remain local and are
excluded from Git by the project's existing rules.

## Section 8: source stacking

The runnable example uses individual SOBHB sources **0, 1 and 2**, then adds
the existing NOISE brick. Settings and filenames are declared in Section 8.
All four inputs have matching TDI grids, laser frequencies and lolipops 0.4.5
simulation-version metadata. The same selection used earlier in the notebook
is retained; the default plot shows its first hour without decimation.

The example opens the four files once with `MojitoL1File(stack_paths)` and gets
the original X2 datasets from `combined.tdis.x2.datasets`, in input-file order.
It explicitly calls Mojito's `LazySumDataset` for the four cumulative sums and
`LazyStackedDataset` to arrange the originals and results as rows. Both classes
come from `mojito.lazy`.
Slicing `[:, selection]` reads the chosen interval while the files are open.
Time coordinates come from `tdis.time_sampling.t(idx=selection, elapsed=True)`.
NOISE enters once, at the final stage. The already-combined 0.25-second file is
not included. Section 4 also uses `LazyStackedDataset` to read all XYZ channels.

The example uses Mojito's `tdis.check_consistent()`,
`ltts.check_consistent(quick=True)` and `orbits.check_consistent(quick=True)`
once for all four inputs to check sampling grids. Mojito also checks laser
frequencies when accessing TDI and simulation versions when accessing
`lolipops_version`.
The quick geometry checks do not compare complete geometry arrays.
For a full L1 combination, `check_consistent()` additionally compares the shared
ancillary data and can read large datasets. Compatible inputs' covariance
spectra sum and their available flags combine with logical OR. Missing flags
remain unknown; the printed list reports their availability, and the saved
stacked analysis arrays do not export quality flags.

## Section 9: creating and modifying files

This example follows the [Creating and modifying files documentation](https://mojito-e66317.io.esa.int/content/drinking/reader.html#creating-and-modifying-files).
It creates a small synthetic XYZ file, sets metadata and the TDI time grid,
and writes four samples in Hz. It then reopens the file with `mode="r+"`,
changes the pipeline-name metadata and replaces the first two X2 samples.
A final read-only open displays the saved metadata, times and modified XYZ.

The section explains the file modes and maps the website's newer
`create_l1`/`open_l1` API to the installed Mojito 0.5.0 functions. The website's
`"1.0.0"` creation argument is a file-format version. The example uses
`MojitoL1File`, `write_attrs` and `write_uniform_time_sampling`, with writes
through the underlying HDF5 file because 0.5.0's TDI lazy proxies are read-only.
It also distinguishes native-Hz channels from the newer API's Doppler-unit XYZ.

The local output is `data/results/creating_modifying_example.h5`. Rerunning
replaces it. This is an XYZ-only teaching file. Its values are synthetic and
do not modify the source bricks or the Section 8 analysis. Generated files are
excluded from Git with the other results.

## Writer notes for release 0.5.0

The examples save bounded analysis subsets rather than a large duplicate delivery.
The inspected 0.5.0 implementation has these relevant limitations:

- `create_tdis(..., data=...)` materializes each supplied field using `[:]`.
  Slice and prepare a small export deliberately before writing.
- Its flag-copy field is named `tdi_flags`, whereas the reader exposes
  `xyz_flags`. Passing `data=reader.tdis` does not preserve that flag field.
  Prepare an explicit input object with `tdi_flags=reader.tdis.xyz_flags[selection]`
  when those flags exist. The same mismatch affects `combine_bricks`.
- Missing fields can be created empty. Do not turn this NOISE file's missing
  flags into an assertion of good data, or describe a TDI-only subset as a
  complete L1 product.
- Assignment through `output.tdis.x2[:]` is unsupported by the lazy reader
  proxy. Use the writer functions and preserve the appropriate provenance,
  sampling, geometry and quality information.

## Sources

- [Mojito installation](https://mojito-e66317.io.esa.int/content/installation.html)
  and [Getting Started](https://mojito-e66317.io.esa.int/content/getting-started.html).
- [Official Mojito 0.5.0 release](https://pypi.org/project/mojito/0.5.0/)
  and [reader documentation](https://mojito-e66317.io.esa.int/content/drinking/reader.html).
- [DDPC citation guidance](https://mojito-e66317.io.esa.int/content/citing.html)
  and [license](https://mojito-e66317.io.esa.int/content/license.html).
  Check DDPC's current verification-data publication policy before publishing analyses.
- The supplied companion notebook links to
  [deichdeich/mojito_notebook](https://github.com/deichdeich/mojito_notebook).
