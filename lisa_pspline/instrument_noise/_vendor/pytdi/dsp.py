#
# BSD 3-Clause License
#
# Copyright (c) 2022, California Institute of Technology and
# Max Planck Institute for Gravitational Physics (Albert Einstein Institute)
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# This software may be subject to U.S. export control laws. By accepting this
# software, the user agrees to comply with all applicable U.S. export laws and
# regulations. User has the responsibility to obtain export licenses, or other
# export authority as may be required before exporting such information to
# foreign countries or providing access to foreign persons.
#
"""
Collections of methods for digital signal processing.
"""

import logging
from typing import TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=NDArray | float)


def _as_floating_array(data: ArrayLike) -> NDArray:
    """
    Convert input data to a floating-point array.

    If the input data has already a floating-point data type, it is returned
    as-is. If not, it is converted to a floating-point array.

    Parameters
    ----------
    data
        Input data.

    Returns
    -------
        The input data as a floating-point array.
    """
    data = np.asarray(data)

    if not np.issubdtype(data.dtype, np.floating):
        return data.astype(float)
    return data


def diff(data: NDArray | float, dt: float) -> NDArray:
    """
    Compute the numerical derivative using central finite differences.

    If the input is a scalar, the output is a Numpy scalar zero. Otherwise, the
    output is computed using ``numpy.gradient`` with the given sampling time
    ``dt``.

    Parameters
    ----------
    data
        Input array.
    dt
        Sampling time [s].

    Returns
    -------
        Numerical derivative of the input data, of the same shape as ``data``.
    """
    if np.isscalar(data) or (isinstance(data, np.ndarray) and data.ndim == 0):
        return np.array(0.0)
    return np.gradient(data, dt)


def timeshift(data: T, shifts: ArrayLike, order: int = 31) -> T:
    """
    Time-shift data (delay or advancement) using Lagrange interpolation.

    The method computes the Lagrange coefficients for the possibly time-varying
    shifts, and apply them as a fractional-delay finite-impulse response
    Lagrange filter.

    If ``data`` is a scalar, it is interpreted as a constant time series with
    infinite support. In this case, time-shifting the data is equivalent to
    returning the same constant value and we return the scalar value. Note that
    if ``shifts`` contains NaN values, a ValueError is raised.

    If ``shifts`` is a scalar, it is interpreted as a constant time shift. In
    this case, the method uses a correlation product to return the array of
    shifted data.

    If both ``data`` and ``shifts`` are arrays, they must have the same size. In
    this case, the method uses a sliding window view to compute the time-shifted
    data and we return the array of shifted data.

    Note
    ----

    The ``shifts`` are given as dimensionless numbers of samples.

    Example
    -------

    .. code-block:: python

        # Apply fractional time-varying delay
        data = np.array(...)
        delays = np.array(...)
        shifted = timeshift(data, -delays, order=11)

        # Apply fractional time-varying advancement
        advancements = np.array(...)
        shifted = timeshift(data, advancements, order=11)

    Parameters
    ----------
    data : Array-like of shape (N,) or scalar
        Input data to be time-shifted.
    shifts : Array-like of shape (N,) or scalar
        Time shifts to apply, in number of samples. Can be a scalar for constant
        shifts.
    order
        Interpolation order, must be an odd integer. The number of points used
        for interpolation is ``order + 1``.

    Returns
    -------
    NDArray of shape (N,) or scalar
        Shifted data, whose dimension is adapted to accomodate the time shifts.

    Raises
    ------
    ValueError
        If ``order`` is not an odd integer, or if ``data`` and ``shifts`` are
        both arrays but have different sizes, or if ``data`` is a scalar and
        ``shifts`` contains NaN values.
    """
    if order % 2 == 0:
        raise ValueError(f"`order` must be an odd integer (got {order})")

    data_arr = _as_floating_array(data)
    shifts_arr = _as_floating_array(shifts)
    logger.debug("Time shifting data samples (order=%d)", order)

    # Check for NaN values in shifts
    shift_is_nan = np.isnan(shifts_arr)

    # Handle constant input
    if data_arr.size == 1:
        if np.any(shift_is_nan):
            raise ValueError(
                "Shifts contain NaN values, cannot shift constant data; "
                "broadcast data to to an array of the same size as shifts"
            )
        logger.debug("Input data is constant, skipping time-shift operation")
        return data_arr.item()

    # Handle vanishing shifts
    if np.all(shifts_arr == 0):
        logger.debug("Time shifts are vanishing, skipping time-shift operation")
        return data

    logger.debug("Computing Lagrange coefficients")
    halfp = (order + 1) // 2
    shift_ints = (np.where(shift_is_nan, 0.0, np.floor(shifts_arr))).astype(int)
    shift_fracs = np.where(shift_is_nan, 0.0, shifts_arr - shift_ints)
    taps = lagrange_taps(shift_fracs, halfp)

    assert isinstance(data, np.ndarray)

    # Handle constant shifts
    if shifts_arr.size == 1:

        if np.any(shift_is_nan):
            # If all shifts are NaN, return an array of NaN values
            # We're sure that T is NDArray, but mypy needs explicit casting
            return cast(T, np.full(data.size, np.nan, dtype=data.dtype))

        logger.debug("Constant shifts, using correlation method")

        shift_int: int = shift_ints.item()
        i_min = shift_int - (halfp - 1)
        i_max = shift_int + halfp + data.size

        if i_max - 1 < 0 or i_min > data.size - 1:
            # We're sure that T is NDArray, but mypy needs explicit casting
            return cast(T, np.zeros(data.size))

        pad_left = max(0, -i_min)
        pad_right = max(0, i_max - data.size)

        logger.debug("Padding data (left=%d, right=%d)", pad_left, pad_right)
        data_trimmed = data_arr[max(0, i_min) : min(data_arr.size, i_max)]
        data_padded = np.pad(data_trimmed, (pad_left, pad_right))

        logger.debug("Computing correlation product")
        # We're sure that T is NDArray, but mypy needs explicit casting
        return cast(T, np.correlate(data_padded, taps[0], mode="valid"))

    # Check that sizes or compatible
    if data_arr.size != shifts_arr.size:
        raise ValueError("data and shift must be of the same size")

    # Handle time-varying shifts
    logger.debug("Time-varying shifts, using sliding window view")
    indices = np.clip(
        np.arange(data_arr.size) + shift_ints, -(halfp + 1), data_arr.size + (halfp - 1)
    )
    padded = np.pad(data_arr, 2 * halfp)
    slices = np.lib.stride_tricks.sliding_window_view(padded, 2 * halfp)
    slices = slices[indices + 2 * halfp - (halfp - 1)]
    shifted = np.einsum("ij,ij->i", taps, slices)
    shifted[shift_is_nan] = np.nan

    return shifted


def lagrange_taps(shift_fracs: ArrayLike, halfp: int) -> NDArray:
    """
    Compute the Lagrange coefficients.

    Computes the Lagrange interpolating polynomial coefficients for a centered
    fractional delay filter.

    Parameters
    ----------
    shift_fracs : Array-like of shape (N,)
        Fractional time shifts [samples].
    halfp
        Number of points on each side, equivalent to ``(order + 1) // 2``.

    Returns
    -------
    NDArray of shape (N, 2 * halfp)
        Lagrange coefficients.
    """
    shift_fracs = np.asarray(shift_fracs)
    taps = np.zeros((2 * halfp, shift_fracs.size), dtype=shift_fracs.dtype)

    if halfp > 1:
        factor = np.ones(shift_fracs.size, dtype=shift_fracs.dtype)
        factor *= shift_fracs * (1 - shift_fracs)

        for j in range(1, halfp):
            factor *= (-1) * (1 - j / halfp) / (1 + j / halfp)
            taps[halfp - 1 - j] = factor / (j + shift_fracs)
            taps[halfp + j] = factor / (j + 1 - shift_fracs)

        taps[halfp - 1] = 1 - shift_fracs
        taps[halfp] = shift_fracs

        for j in range(2, halfp):
            taps *= 1 - (shift_fracs / j) ** 2

        taps *= (1 + shift_fracs) * (1 - shift_fracs / halfp)
    else:
        taps[halfp - 1] = 1 - shift_fracs
        taps[halfp] = shift_fracs

    return taps.T


def calculate_advancements(
    delays: ArrayLike,
    fs: float,
    order: int = 5,
    delta: float = 1e-12,
    maxiter: int = 10,
) -> NDArray:
    r"""
    Solve for advancements using delays as inputs.

    This solves iteratively for the advancement :math:`a_{ij}(t)`.

    .. math::

        a_{ij}(t) = d_{ji}(t + a_{ij}(t)),

    with :math:`d_{ji}(t)` being the associated delay.

    Parameters
    ----------
    delays : Array-like of shape (N,)
        Time delays [s] for which to compute the advancements.
    fs
        Sampling frequency [Hz].
    order
        Interpolation order to evaluate the delays, must be an odd integer.
    delta
        Allowed root mean-square error between two successive iterations [s].
    maxiter
        Maximum number of iterations to perform.

    Returns
    -------
    NDArray of shape (N,)
        Time advancements.
    """
    logger.debug(
        "Computing advancements from delays, solving for implicit equation "
        "(order=%d, delta=%f, maxiter=%d)",
        order,
        delta,
        maxiter,
    )

    delays = np.asarray(delays)
    if delays.size == 1:
        logger.debug("Delays are constant, skipping advancement calculation")
        return delays

    advancements = delays.copy()
    delta2 = delta**2
    mean_squared_error = delta2

    count = 0
    while mean_squared_error >= delta2:
        logger.debug("Computing iteration %d", count + 1)
        if count >= maxiter:
            logger.warning(
                "Maximum number of iterations %d reached, "
                "returning current advancement",
                maxiter,
            )
            break
        advancements_prev = advancements
        advancements = timeshift(delays, advancements_prev * fs, order=order)
        advancement_max = np.max(advancements_prev)
        num_tabs = order + 1
        k_max = int(advancement_max * fs)
        cut_start = max(-(k_max + 1) + num_tabs // 2, 0)
        cut_end = k_max + num_tabs // 2
        difference = (advancements - advancements_prev)[cut_start:-cut_end]
        mean_squared_error = np.mean(difference**2)
        logger.debug(
            "Mean squared error of iteration %d: '%f' (aim at %f)",
            count + 1,
            mean_squared_error,
            delta2,
        )
        count += 1

    return advancements
