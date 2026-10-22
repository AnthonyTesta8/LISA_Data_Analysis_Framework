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
r"""
Defines TDI intermediary variables :math:`\xi` (xi) and :math:`\eta` (eta).
"""


from numpy.typing import NDArray

from . import core
from .interface import Data

XI_12 = core.LISATDICombination(
    {
        "sci_12": [(1.0, [])],
        "ref_12": [(0.5, [])],
        "ref_21": [(0.5, ["D_12"])],
        "tmi_12": [(-0.5, [])],
        "tmi_21": [(-0.5, ["D_12"])],
    }
)
r""":math:`\xi_{12}` spacecraft jitter-reducing intermediary variable."""

XI_23 = XI_12.rotated()
r""":math:`\xi_{23}` spacecraft jitter-reducing intermediary variable."""

XI_31 = XI_23.rotated()
r""":math:`\xi_{31}` spacecraft jitter-reducing intermediary variable."""

XI_13 = XI_12.reflected(1)
r""":math:`\xi_{13}` spacecraft jitter-reducing intermediary variable."""

XI_21 = XI_23.reflected(2)
r""":math:`\xi_{21}` spacecraft jitter-reducing intermediary variable."""

XI_32 = XI_31.reflected(3)
r""":math:`\xi_{32}` spacecraft jitter-reducing intermediary variable."""

XI_SET = {
    "xi_12": XI_12,
    "xi_23": XI_23,
    "xi_31": XI_31,
    "xi_13": XI_13,
    "xi_21": XI_21,
    "xi_32": XI_32,
}
r"""
Dictionary of all 6 :math:`\xi_{ij}` variables.

This dictionary is intended to be used for composition of combinations.
"""

ETA_12_XI = core.LISATDICombination(
    {
        "xi_12": [(1.0, [])],
        "ref_23": [(-0.5, ["D_12"])],
        "ref_21": [(0.5, ["D_12"])],
    },
    allow_reflections=False,
)
r"""
:math:`\eta_{12}` intermediary variable to reduce the problem to 3 lasers.

This combination is defined as a function of :math:`\xi` measurements in
addition to the reference beatnotes.
"""

ETA_23_XI = ETA_12_XI.rotated()
r"""
:math:`\eta_{23}` intermediary variable to reduce the problem to 3 lasers.

This combination is defined as a function of :math:`\xi` measurements in
addition to the reference beatnotes.
"""

ETA_31_XI = ETA_23_XI.rotated()
r"""
:math:`\eta_{31}` intermediary variable to reduce the problem to 3 lasers.

This combination is defined as a function of :math:`\xi` measurements in
addition to the reference beatnotes.
"""

ETA_13_XI = core.LISATDICombination(
    {
        "xi_13": [(1.0, [])],
        "ref_12": [(0.5, [])],
        "ref_13": [(-0.5, [])],
    },
    allow_reflections=False,
)
r"""
:math:`\eta_{13}` intermediary variable to reduce the problem to 3 lasers.

This combination is defined as a function of :math:`\xi` measurements in
addition to the reference beatnotes.
"""

ETA_21_XI = ETA_13_XI.rotated()
r"""
:math:`\eta_{21}` intermediary variable to reduce the problem to 3 lasers.

This combination is defined as a function of :math:`\xi` measurements in
addition to the reference beatnotes.
"""

ETA_32_XI = ETA_21_XI.rotated()
r"""
:math:`\eta_{32}` intermediary variable to reduce the problem to 3 lasers.

This combination is defined as a function of :math:`\xi` measurements in
addition to the reference beatnotes.
"""

ETA_XI_SET = {
    "eta_12": ETA_12_XI,
    "eta_23": ETA_23_XI,
    "eta_31": ETA_31_XI,
    "eta_13": ETA_13_XI,
    "eta_21": ETA_21_XI,
    "eta_32": ETA_32_XI,
}
r"""
Dictionary of all 6 :math:`\eta_{ij}` variables.

The :math:`\eta_{ij}` are defined as a function of the :math:`\xi` measurements.

This dictionary is intended to be used for composition of combinations.
"""

ETA_SET = {
    "eta_12": ETA_12_XI @ XI_SET,
    "eta_23": ETA_23_XI @ XI_SET,
    "eta_31": ETA_31_XI @ XI_SET,
    "eta_13": ETA_13_XI @ XI_SET,
    "eta_21": ETA_21_XI @ XI_SET,
    "eta_32": ETA_32_XI @ XI_SET,
}
r"""
Dictionary of all 6 :math:`\eta_{ij}` variables.

The :math:`\eta_{ij}` are defined as a function of the beatnotes.

This dictionary is intended to be used for composition of combinations.
"""


def compute_etas(
    data: Data,
    *,
    order: int = 45,
    delay_order: int = 5,
    unit: core.MeasurementUnit = "frequency",
) -> dict[str, NDArray]:
    r"""
    Evaluate intermediary variables :math:`\eta_{ij}`.

    This can be used as an alternative to concatenation, to evaluate numerically
    intermediary variables and use them as input to construct other variables.
    It might save time if the same intermediary variables are used multiple
    times.

    Parameters
    ----------
    data
        Data object containing the measurements and delays to evaluate the
        intermediary variables.
    order
        Interpolation order to evaluate the measurements, must be an odd
        integer.
    delay_order
        Interpolation order to evaluate the delays, must be an odd integer.
    unit
        Unit of the input data, either 'frequency' or 'phase'. This is used to
        determine how to evaluate the intermediary variables, as they are
        defined as a function of the beatnotes, which can be either in frequency
        or phase units.

    Returns
    -------
        Dictionary of evaluated intermediary variables :math:`\eta_{ij}`.
    """
    return {
        key: eta.build(**data.args, order=delay_order)(
            data.measurements, order=order, unit=unit
        )
        for key, eta in ETA_SET.items()
    }
