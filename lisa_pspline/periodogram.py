"""Compatibility imports; new code may use :mod:`lisa_pspline.spline_analysis`."""

from .spline_analysis.periodogram import BlockedPeriodogramResult, compute_blocked_periodograms
from .spline_analysis import periodogram as _implementation

__all__ = ["BlockedPeriodogramResult", "compute_blocked_periodograms"]


def __getattr__(name):
    return getattr(_implementation, name)
