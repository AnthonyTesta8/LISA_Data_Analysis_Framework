"""Compatibility imports for the relocated spline-analysis implementation."""

from .spline_analysis.estimator import (
    PSplineEstimator, PSplineResult, fit_pspline_psd,
)
from .spline_analysis import estimator as _implementation

__all__ = ["PSplineEstimator", "PSplineResult", "fit_pspline_psd"]


def __getattr__(name):
    return getattr(_implementation, name)
