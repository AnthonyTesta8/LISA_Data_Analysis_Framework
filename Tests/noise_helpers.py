"""Small numerical helpers for the noise-generation notebooks.

The ASD and transfer-function formulas follow Jean-Baptiste Bayle's
``noise-4.ipynb`` in the LISA SGWB Dataset (noise-4a, June 2025):
https://doi.org/10.5281/zenodo.15698080 . The transfer model is described by
Jean-Baptiste Bayle and Olaf Hartwig (2023):
https://doi.org/10.1103/PhysRevD.107.083019 .
Settings and plotting belong in the notebook;
this file contains no simulation preset, output directory, or plotting code.
"""

from pathlib import Path

from Software import activate

activate()

import numpy as np
from h5py import File
from lisaconstants import c
from lisainstrument import Instrument
from pytdi import Data, michelson
from scipy.signal import welch


def asd(
    x: np.ndarray,
    fs: float,
    *,
    window: str | tuple | np.ndarray,
    nperseg: int,
    noverlap: int | None,
    detrend: str | bool | None,
    skip_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Welch frequencies [Hz] and ASD [Hz/sqrt(Hz)] for a series in Hz.

    All spectral choices are supplied by the notebook. ``noverlap=None`` uses
    Welch's half-segment overlap. ``skip_bins`` removes the low-frequency bins
    after estimation, exactly as in Bayle's notebook.
    """
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be a positive sampling frequency in Hz.")
    if not isinstance(nperseg, (int, np.integer)) or nperseg < 2:
        raise ValueError("nperseg must be an integer of at least two samples.")
    if noverlap is not None and (
        not isinstance(noverlap, (int, np.integer)) or not 0 <= noverlap < nperseg
    ):
        raise ValueError("noverlap must be None or an integer from zero to nperseg - 1.")
    if not isinstance(skip_bins, (int, np.integer)) or skip_bins < 0:
        raise ValueError("skip_bins must be a nonnegative integer.")

    freq, psd = welch(
        x,
        fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=detrend,
    )
    if skip_bins >= len(freq):
        raise ValueError("skip_bins removes every frequency bin; use fewer skipped bins.")
    return freq[skip_bins:], np.sqrt(psd[skip_bins:])


def oms_in_isi_carrier(
    freq: np.ndarray,
    instru: Instrument,
    mosa: str = "12",
    filter_approx: bool = True,
) -> np.ndarray:
    """Return Bayle's ISI OMS ASD model [Hz/sqrt(Hz)].

    ``mosa`` identifies one optical assembly. ``filter_approx=True`` uses the
    Bayle's discrete simulation-filter approximation; ``False`` gives the
    continuous-frequency model. Frequencies must be positive and in Hz.
    """
    freq = np.asarray(freq, dtype=float)
    if np.any(~np.isfinite(freq)) or np.any(freq <= 0):
        raise ValueError("Model frequencies must be finite and positive, in Hz.")
    amplitude = instru.oms_isi_carrier_asds[mosa]
    fknee = instru.oms_fknees[mosa]
    fmin = 1.0 / instru.duration
    if not filter_approx:
        psd_meters = amplitude**2 * (1 + (fknee / freq) ** 4)
        psd_hertz = (2 * np.pi * freq * instru.central_freq / c) ** 2 * psd_meters
    else:
        psd_highfreq = (amplitude * instru.fs * instru.central_freq / c) ** 2 * np.sin(
            2 * np.pi * freq / instru.fs
        ) ** 2
        psd_lowfreq = (
            (2 * np.pi * amplitude * instru.central_freq * fknee**2 / c) ** 2
            * np.abs(
                (2 * np.pi * fmin)
                / (
                    1
                    - np.exp(-2 * np.pi * fmin / instru.fs)
                    * np.exp(-2j * np.pi * freq / instru.fs)
                )
            )
            ** 2
            * 1
            / (instru.fs * fmin) ** 2
        )
        psd_hertz = psd_highfreq + psd_lowfreq
    return np.sqrt(psd_hertz)


def testmass_in_tmi_carrier(
    freq: np.ndarray,
    instru: Instrument,
    mosa: str = "12",
    filter_approx: bool = True,
) -> np.ndarray:
    """Return Bayle's LISAInstrument 1.5 TMI test-mass ASD [Hz/sqrt(Hz)].

    ``filter_approx`` selects the discrete-filter or continuous model as above.
    The original formula is retained for the red and infrared test-mass noise
    used by version 1.5. It does not describe the high-frequency break added in
    later simulator releases. Frequencies must be positive and in Hz.
    """
    freq = np.asarray(freq, dtype=float)
    if np.any(~np.isfinite(freq)) or np.any(freq <= 0):
        raise ValueError("Model frequencies must be finite and positive, in Hz.")
    amplitude = instru.testmass_asds[mosa]
    fknee = instru.testmass_fknees[mosa]
    fmin = 1.0 / instru.duration
    if not filter_approx:
        psd_acc = amplitude**2 * (1 + (fknee / freq) ** 2)
        psd_hertz = (2 * instru.central_freq / (2 * np.pi * c * freq)) ** 2 * psd_acc
    else:
        psd_highfreq = (
            (2 * amplitude * instru.central_freq / (2 * np.pi * c)) ** 2
            * np.abs(
                (2 * np.pi * fmin)
                / (
                    1
                    - np.exp(-2 * np.pi * fmin / instru.fs)
                    * np.exp(-2j * np.pi * freq / instru.fs)
                )
            )
            ** 2
            * 1
            / (instru.fs * fmin) ** 2
        )
        psd_lowfreq = (
            (2 * amplitude * instru.central_freq * fknee / (2 * np.pi * c)) ** 2
            * np.abs(
                (2 * np.pi * fmin)
                / (
                    1
                    - np.exp(-2 * np.pi * fmin / instru.fs)
                    * np.exp(-2j * np.pi * freq / instru.fs)
                )
            )
            ** 2
            * 1
            / (instru.fs * fmin) ** 2
            * np.abs(1 / (1 - np.exp(-2j * np.pi * freq / instru.fs))) ** 2
            * (2 * np.pi / instru.fs) ** 2
        )
        psd_hertz = psd_lowfreq + psd_highfreq
    return np.sqrt(psd_hertz)


def tdi_common(
    freq: np.ndarray, instru: Instrument, mosa: str = "12"
) -> np.ndarray:
    """Return the dimensionless common PSD factor for equal-arm X2/Y2/Z2.

    ``instru.pprs[mosa]`` supplies the light travel time in seconds. The formula
    follows Bayle's notebook and Bayle and Hartwig's instrument model
    (2023), https://doi.org/10.1103/PhysRevD.107.083019 .
    """
    armlength = np.mean(instru.pprs[mosa])
    return (
        16
        * np.sin(2 * np.pi * freq * armlength) ** 2
        * np.sin(4 * np.pi * freq * armlength) ** 2
    )


def tdi_tf_oms(
    freq: np.ndarray, instru: Instrument, mosa: str = "12"
) -> np.ndarray:
    """Return the dimensionless ASD transfer factor for ISI OMS noise."""
    psd = 4 * tdi_common(freq, instru, mosa)
    return np.sqrt(psd)


def tdi_tf_testmass(
    freq: np.ndarray, instru: Instrument, mosa: str = "12"
) -> np.ndarray:
    """Return the dimensionless ASD transfer factor for TMI test-mass noise.

    The factor of two from reflection at the test mass is already included in
    ``testmass_in_tmi_carrier``, following Bayle's convention.
    """
    armlength = np.mean(instru.pprs[mosa])
    psd = tdi_common(freq, instru, mosa) * (3 + np.cos(4 * np.pi * freq * armlength))
    return np.sqrt(psd)


def compute_tdi(
    instrument: Instrument,
    instrument_path: str | Path,
    tdi_path: str | Path,
) -> Path:
    """Write X2/Y2/Z2 from an already generated instrument file; return its path.

    
    ``instrument`` must be the object used to write ``instrument_path``. The
    caller supplies both paths and creates the output directory. An existing
    ``tdi_path`` is overwritten. Instrument settings are copied into an HDF5
    metadata group; no simulation is generated or hidden behind this call.
    """
    instrument_path = Path(instrument_path)
    tdi_path = Path(tdi_path)
    if instrument_path.resolve() == tdi_path.resolve():
        raise ValueError("The instrument and TDI files must have different paths.")

    data = Data.from_instrument(str(instrument_path), signals="fluctuations")
    with File(instrument_path, "r") as source, File(tdi_path, "w") as hdf:
        hdf.attrs["t0"] = instrument.t0
        hdf.attrs["size"] = instrument.size
        hdf.attrs["dt"] = instrument.dt
        hdf.attrs["units"] = "Hz"
        hdf.attrs["source_instrument_file"] = instrument_path.name

        settings = hdf.create_group("instrument_settings")
        for name, value in source.attrs.items():
            settings.attrs[name] = value

        hdf.create_dataset("t", data=instrument.t).attrs["units"] = "s"
        # Compute and write each channel in turn, without retaining three arrays.
        for name, combination in (
            ("X2", michelson.X2),
            ("Y2", michelson.Y2),
            ("Z2", michelson.Z2),
        ):
            channel = combination.build(**data.args)(data.measurements)
            hdf.create_dataset(name, data=channel).attrs["units"] = "Hz"
    return tdi_path
