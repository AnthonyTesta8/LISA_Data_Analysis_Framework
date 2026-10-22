"""Analytical second-generation Michelson noise PSDs from the main notebook.

The functions retain carrier-frequency factors; X2 density PSDs have units
Hz²/Hz. No laser-frequency normalization is applied.
These are the analytic paper curves used for the P-spline parametric baseline.
The instrument simulator's finite-cadence digital-filter approximation is a
different diagnostic model in the original notebook.
"""

import numpy as np

from ..config import (
    OMS_ASD,
    PAPER_ARM_LENGTH_M,
    PAPER_CENTRAL_FREQ,
    PAPER_OMS_FKNEE,
    PAPER_TM_FKNEE,
    SPEED_OF_LIGHT,
    TM_ASD,
)


def _positive_frequencies(f: np.ndarray) -> np.ndarray:
    """Convert an array of strictly positive, finite frequencies to floats."""
    frequencies = np.asarray(f, dtype=float)
    if frequencies.size == 0 or not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0):
        raise ValueError("Frequencies must be nonempty, finite, and strictly positive [Hz].")
    return frequencies


def get_tdi_transfer_functions(
    f: np.ndarray, armlength_m: float = PAPER_ARM_LENGTH_M
) -> tuple[np.ndarray, np.ndarray]:
    """Return dimensionless TM and OMS amplitude transfers for equal arms.

    This is ``paper_tdi_transfer_functions`` from the original notebook; the
    light time here is ``2.5e9 / c``, as used in its analytic P-spline baseline.
    """
    frequencies = _positive_frequencies(f)
    if not np.isfinite(armlength_m) or armlength_m <= 0:
        raise ValueError("armlength_m must be finite and positive.")
    light_time = armlength_m / SPEED_OF_LIGHT
    common = (
        16 * np.sin(2 * np.pi * frequencies * light_time) ** 2
        * np.sin(4 * np.pi * frequencies * light_time) ** 2
    )
    tm = np.sqrt(common * (3 + np.cos(4 * np.pi * frequencies * light_time)))
    oms = np.sqrt(4 * common)
    return tm, oms


def get_tm_model(f: np.ndarray) -> np.ndarray:
    """Return the paper's test-mass X2 PSD at positive frequencies in Hz.

    Uses ``TM_ASD=2.4e-15``, the ``4e-4 Hz`` knee, and the paper's
    ``2.81e14 Hz`` carrier frequency, preserving the notebook's numerical scale.
    """
    frequencies = _positive_frequencies(f)
    psd_acc = TM_ASD**2 * (1 + (PAPER_TM_FKNEE / frequencies) ** 2)
    tf_tm, _ = get_tdi_transfer_functions(frequencies)
    asd = np.sqrt(
        (2 * PAPER_CENTRAL_FREQ / (2 * np.pi * SPEED_OF_LIGHT * frequencies)) ** 2 * psd_acc
    ) * tf_tm
    return asd**2


def get_oms_model(f: np.ndarray) -> np.ndarray:
    """Return the paper's OMS X2 PSD at positive frequencies in Hz.

    Uses ``OMS_ASD=7.9e-12`` and the ``2e-3 Hz`` knee. This is the original
    notebook's default P-spline parametric PSD, without changing its units.
    """
    frequencies = _positive_frequencies(f)
    psd_meters = OMS_ASD**2 * (1 + (PAPER_OMS_FKNEE / frequencies) ** 4)
    _, tf_oms = get_tdi_transfer_functions(frequencies)
    asd = np.sqrt(
        (2 * np.pi * frequencies * PAPER_CENTRAL_FREQ / SPEED_OF_LIGHT) ** 2 * psd_meters
    ) * tf_oms
    return asd**2


def get_combined_tm_oms_model(f: np.ndarray) -> np.ndarray:
    """Return the sum of the paper's independent TM and OMS X2 PSDs."""
    return get_tm_model(f) + get_oms_model(f)

