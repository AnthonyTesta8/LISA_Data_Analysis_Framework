"""Check scientific plot semantics with tiny arrays, without simulation/MCMC."""

from types import SimpleNamespace
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lisa_pspline.visualization import plot_psd_fit, plot_time_series


class VisualizationAPITests(unittest.TestCase):
    """Protect credible-band, native-unit and explicit-reference semantics."""

    def tearDown(self):
        """Close figures to keep tests independent and avoid display state."""
        plt.close("all")

    def test_uniform_band_has_boundary_curves_and_fill_without_error_panel(self):
        """An unreferenced fit must have one panel and its exact bound curves."""
        f = np.linspace(0.01, 0.1, 20)
        lower, median, upper = np.full(20, 1.), np.full(20, 2.), np.full(20, 3.)
        fit = SimpleNamespace(freq=f, psd_lower_5=lower, psd_median=median,
                              psd_upper_95=upper, parametric_psd=np.full(20, 4.))
        fig = plot_psd_fit(fit)
        self.assertEqual(len(fig.axes), 1)
        ax = fig.axes[0]
        self.assertEqual(len(ax.collections), 1)
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), lower)
        np.testing.assert_array_equal(ax.lines[1].get_ydata(), upper)
        self.assertIn(r"\mathrm{Hz}^2/\mathrm{Hz}", ax.get_ylabel())
        self.assertIn("uniform 90%", ax.get_legend_handles_labels()[1][0])

    def test_error_panel_requires_explicit_reference(self):
        """A parametric baseline must never silently become the known truth."""
        f = np.linspace(0.01, 0.1, 20)
        args = dict(freq=f, psd_median=np.full(20, 2.), ci_lower=np.ones(20),
                    ci_upper=np.full(20, 3.), parametric_psd=np.ones(20))
        with self.assertRaisesRegex(ValueError, "explicitly supplied reference"):
            plot_psd_fit(**args, show_relative_error=True)
        fig = plot_psd_fit(**args, show_relative_error=True, reference_psd=np.ones(20))
        self.assertEqual(len(fig.axes), 2)
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(), np.ones(20))

    def test_raw_time_series_preserves_values_and_seconds(self):
        """Native samples and explicitly selected timestamps retain their values."""
        t, y = np.arange(20) * 2.5 + 100, np.arange(20) * 1e-4
        fig = plot_time_series(time=t, values=y)
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), t)
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), y)
        self.assertEqual(fig.axes[0].get_xlabel(), "Time [s]")


if __name__ == "__main__":
    unittest.main()
