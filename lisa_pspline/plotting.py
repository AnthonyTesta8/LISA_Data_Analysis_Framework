"""Compatibility imports; new code uses :mod:`lisa_pspline.visualization`."""

from .visualization import (
    plot_injection_comparison, plot_noise_overview, plot_psd_fit,
    plot_pspline_fit, plot_time_series, plot_transfer_functions, save_figure,
)

__all__ = ["plot_time_series", "plot_psd_fit", "plot_pspline_fit", "plot_noise_overview",
           "plot_transfer_functions", "plot_injection_comparison", "save_figure"]
