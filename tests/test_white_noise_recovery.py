"""Synthetic PSD amplitude recovery; this short check is not convergence proof."""

import unittest

import numpy as np

from lisa_pspline import PSplineEstimator, compute_blocked_periodograms


class WhiteNoiseRecoveryTests(unittest.TestCase):
    """Check recovery against independently known white-noise spectral power."""

    def test_known_white_psd_from_all_blocks_is_recovered_with_finite_band(self):
        # For independent real samples with variance sigma², the interior
        # one-sided density is 2*sigma²/fs. Exclude DC/Nyquist, whose scaling
        # differs, and feed all J=64 spectra to the preserved Whittle sampler.
        fs, variance, block_size, block_count = 1.0, 3.0, 256, 64
        true_psd = 2 * variance / fs
        series = np.random.default_rng(731).normal(0, np.sqrt(variance), block_size * block_count)
        spectrum = compute_blocked_periodograms(
            series, fs=fs, block_size=block_size, edge_trim=0,
            f_min=0.01, f_max=0.45, window="boxcar", center_blocks=True,
            detrend=False,
        )
        baseline = lambda frequencies: np.full_like(frequencies, true_psd)
        estimate = PSplineEstimator(
            parametric_model=baseline, n_knots=4, n_iter=800, burnin=400,
            thin=4, seed=313, initial_weights="log_periodogram",
        ).fit(spectrum.freq, spectrum.blocks, reference_psd=baseline)

        # Broad scientific recovery tolerances catch PSD normalization or
        # material amplitude errors without treating a short chain as a
        # convergence assessment. Coverage calibration needs separate studies.
        fractional_error = np.abs(estimate.psd_median / true_psd - 1)
        self.assertLess(abs(np.mean(estimate.psd_median) / true_psd - 1), 0.15)
        self.assertLess(np.percentile(fractional_error, 90), 0.20)
        self.assertEqual(estimate.metadata["n_blocks"], block_count)
        self.assertTrue(estimate.metadata["blocked"])
        self.assertEqual(estimate.metadata["credible_interval_kind"], "uniform")
        for values in (estimate.ci_lower, estimate.psd_median, estimate.ci_upper):
            self.assertEqual(values.shape, spectrum.freq.shape)
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(np.all(values > 0))
        self.assertTrue(np.all(estimate.ci_lower <= estimate.psd_median))
        self.assertTrue(np.all(estimate.psd_median <= estimate.ci_upper))
        np.testing.assert_allclose(estimate.relative_error, estimate.psd_median / true_psd - 1)


if __name__ == "__main__":
    unittest.main()
