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
Collections of methods for naming.
"""

from typing import Generator


def split_indices(string: str) -> tuple[str, int, int]:
    """
    Split variable name and two indices from a string.

    Parameters
    ----------
    string
        String of the form ``name_ij`` where ``i`` and ``j`` are single-digit
        integers.

    Returns
    -------
    name
        Variable name.
    i
        Receiver index.
    j
        Emitter index.
    """
    name, indices = string.rsplit("_", 1)
    return name, int(indices[0]), int(indices[1])


def join_indices(name: str, i: int, j: int) -> str:
    """
    Join variable name and two indices into a string.

    Parameters
    ----------
    name
        Variable name.
    i
        Receiver index.
    j
        Emitter index.

    Returns
    -------
    string
        String of the form ``name_ij`` where ``i`` and ``j`` are single-digit
        integers.
    """
    return f"{name}_{i}{j}"


def lisa_indices() -> Generator[tuple[int, int], None, None]:
    """
    Generate all pairs of LISA indices.

    Yields
    ------
    i, j
        Receiver and emitter indices, where ``i`` and ``j`` are integers in
        the set {1, 2, 3} and ``i != j``.
    """
    yield from [(1, 2), (2, 3), (3, 1), (1, 3), (2, 1), (3, 2)]
