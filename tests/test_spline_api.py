"""Fast data-independent checks for the independent spline-analysis API."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.signal import periodogram

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lisa_pspline.spline_analysis import (
    PSplineEstimator, compute_blocked_periodograms, fit_pspline_psd,
)


class PeriodogramConfigurationTests(unittest.TestCase):
    def test_default_retains_original_periodogram_exactly(self):
        samples = np.random.default_rng(95).normal(size=350000)
        result = compute_blocked_periodograms(samples)
        legacy = samples[500:-500][:2 * 172796].reshape(2, 172796)
        legacy = legacy - legacy.mean(axis=1, keepdims=True)
        freq, powers = periodogram(
            legacy, fs=0.4, window=("kaiser", 5), detrend=False,
            scaling="density", return_onesided=True, axis=1,
        )
        selected = (freq >= 1e-4) & (freq <= 1e-2)
        np.testing.assert_array_equal(result.freq, freq[selected])
        np.testing.assert_array_equal(result.blocks, powers[:, selected])
        self.assertEqual(result.metadata["block_sample_adjustment"], 4)

    def test_exact_samples_window_and_detrend_match_scipy(self):
        samples = np.random.default_rng(40).normal(size=1030) + np.arange(1030) * 0.2
        result = compute_blocked_periodograms(
            samples, fs=4, block_size=128, edge_trim=3, window="hann",
            center_blocks=False, detrend="linear", f_min=0, f_max=2,
        )
        expected = samples[3:-3].reshape(8, 128)
        freq, powers = periodogram(
            expected, fs=4, window="hann", detrend="linear", axis=1,
            scaling="density", return_onesided=True,
        )
        np.testing.assert_array_equal(result.freq, freq)
        np.testing.assert_array_equal(result.blocks, powers)
        self.assertEqual(result.block_size, 128)
        self.assertEqual(result.samples_dropped, 0)
        self.assertEqual(result.metadata["block_sample_adjustment"], 0)
        self.assertEqual(result.metadata["detrend"], "linear")
        self.assertTrue(result.metadata["includes_dc"])
        self.assertTrue(result.metadata["includes_nyquist"])

    def test_nominal_duration_has_explicit_reproduction_switch(self):
        samples = np.arange(256, dtype=float)
        options = dict(fs=1, block_days=128 / 86400, edge_trim=0, f_min=0, f_max=0.5)
        reproduction = compute_blocked_periodograms(samples, **options)
        exact_duration = compute_blocked_periodograms(samples, reproduction=False, **options)
        self.assertEqual(reproduction.block_size, 124)
        self.assertEqual(exact_duration.block_size, 128)
        self.assertEqual(exact_duration.samples_used, 256)
        self.assertEqual(exact_duration.metadata["block_sample_adjustment"], 0)

    def test_odd_length_does_not_claim_a_nyquist_bin(self):
        result = compute_blocked_periodograms(
            np.arange(127, dtype=float), fs=1, block_size=127,
            edge_trim=0, f_min=0, f_max=0.5,
        )
        self.assertFalse(result.metadata["includes_nyquist"])
        self.assertLess(result.freq[-1], 0.5)

    def test_rejects_ambiguous_or_invalid_preprocessing(self):
        samples = np.ones(128)
        for kwargs, message in (
            ({"block_size": 32, "block_days": 1}, "either"),
            ({"block_size": 32.5}, "block_size"),
            ({"block_size": True}, "block_size"),
            ({"block_size": 1}, "block_size"),
            ({"block_size": 32, "detrend": True}, "detrend"),
            ({"block_size": 32, "reproduction": "yes"}, "reproduction"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                compute_blocked_periodograms(samples, **kwargs)


class IndependentEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.freq = np.linspace(1e-3, 0.5, 64)
        self.powers = np.random.default_rng(63).exponential(size=(3, 64))
        self.options = dict(n_knots=4, n_iter=80, burnin=40, thin=2, seed=44)

    def test_class_matches_function_without_implicit_reference(self):
        baseline = np.full_like(self.freq, 1.2)
        functional = fit_pspline_psd(
            self.freq, self.powers, parametric_model=baseline, **self.options
        )
        estimator = PSplineEstimator(parametric_model=baseline, **self.options)
        configured = estimator.fit(self.freq, self.powers)
        np.testing.assert_array_equal(configured.log_draws, functional.log_draws)
        np.testing.assert_array_equal(configured.ci_lower, functional.psd_lower_5)
        np.testing.assert_array_equal(configured.ci_upper, functional.psd_upper_95)
        self.assertEqual(configured.metadata["n_blocks"], 3)
        self.assertEqual(configured.metadata["credible_interval_kind"], "uniform")
        self.assertIn("90% uniform", configured.credible_interval)
        self.assertIsNone(configured.relative_error)
        self.assertIsNone(configured.reference_psd)

    def test_reference_enables_only_explicit_fractional_metric(self):
        estimator = PSplineEstimator(parametric_model=lambda f: np.ones_like(f), **self.options)
        reference = np.full_like(self.freq, 2.0)
        result = estimator.fit(self.freq, self.powers, reference_psd=reference)
        without = estimator.fit(self.freq, self.powers)
        np.testing.assert_array_equal(result.log_draws, without.log_draws)
        np.testing.assert_array_equal(result.relative_error, (result.psd_median - 2) / 2)
        np.testing.assert_array_equal(result.reference_psd, reference)
        self.assertEqual(result.metadata["relative_error_units"], "dimensionless fraction")
        reference[:] = 10
        np.testing.assert_array_equal(result.reference_psd, np.full_like(self.freq, 2.0))

    def test_class_accepts_per_call_baseline_and_callable_reference(self):
        estimator = PSplineEstimator(parametric_model="OMS", **self.options)
        result = estimator.fit(
            self.freq, self.powers, parametric_model=np.ones_like(self.freq),
            reference_psd=lambda f: np.ones_like(f) * 3,
        )
        self.assertEqual(result.metadata["parametric_model"], "custom array")
        np.testing.assert_array_equal(result.reference_psd, self.freq * 0 + 3)

    def test_invalid_reference_and_irregular_grid_fail_before_sampling(self):
        estimator = PSplineEstimator(parametric_model=np.ones_like(self.freq), **self.options)
        for reference in (
            np.ones(63), np.zeros(64), np.full(64, -1),
            np.full(64, np.nan), np.full(64, 1j),
        ):
            with self.subTest(reference=reference[0]), self.assertRaisesRegex(ValueError, "reference_psd"):
                estimator.fit(self.freq, self.powers, reference_psd=reference)
        with self.assertRaisesRegex(ValueError, "uniformly spaced"):
            estimator.fit(np.geomspace(1e-3, 0.5, 64), self.powers)

    def test_legacy_imports_are_identical_and_private_loader_remains_available(self):
        from lisa_pspline import periodogram as legacy_periodogram
        from lisa_pspline.pspline_estimator import _load_local_sampler
        from lisa_pspline import pspline_estimator as legacy_estimator
        self.assertIs(legacy_periodogram.compute_blocked_periodograms, compute_blocked_periodograms)
        self.assertIs(legacy_estimator.fit_pspline_psd, fit_pspline_psd)
        self.assertTrue(callable(_load_local_sampler))


if __name__ == "__main__":
    unittest.main()
