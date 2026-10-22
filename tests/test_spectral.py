"""Regression checks against the existing notebook and unmodified npc sampler."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
from scipy.signal import periodogram

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lisa_pspline.noise_models import get_oms_model
from lisa_pspline.periodogram import compute_blocked_periodograms
from lisa_pspline.pspline_estimator import fit_pspline_psd


class BlockedPeriodogramTests(unittest.TestCase):
    """The refactor must retain the notebook's sample and Fourier conventions."""

    def test_matches_original_five_day_calculation(self) -> None:
        series = np.random.default_rng(30).normal(size=350000)
        result = compute_blocked_periodograms(series)
        block_size = int(round(5 * 86400 * 0.4)) - 4
        trimmed = series[500:-500]
        n_blocks = trimmed.size // block_size
        blocks = trimmed[: n_blocks * block_size].reshape(n_blocks, block_size)
        blocks = blocks - np.mean(blocks, axis=1, keepdims=True)
        freq, spectra = periodogram(
            blocks,
            fs=0.4,
            window=("kaiser", 5.0),
            detrend=False,
            scaling="density",
            return_onesided=True,
            axis=1,
        )
        mask = (freq >= 1e-4) & (freq <= 1e-2)
        np.testing.assert_array_equal(result.freq, freq[mask])
        np.testing.assert_array_equal(result.blocks, spectra[:, mask])
        np.testing.assert_array_equal(result.mean, spectra[:, mask].mean(axis=0))
        self.assertEqual(result.block_size, 172796)
        self.assertEqual(result.n_blocks, 2)
        self.assertEqual(result.samples_used, 345592)
        self.assertEqual(result.samples_dropped, 3408)

    def test_zero_trim_and_uncentered_blocks(self) -> None:
        series = np.random.default_rng(9).normal(size=172796) + 5.0
        result = compute_blocked_periodograms(series, edge_trim=0, center_blocks=False)
        freq, spectrum = periodogram(
            series,
            fs=0.4,
            window=("kaiser", 5.0),
            detrend=False,
            scaling="density",
            return_onesided=True,
        )
        mask = (freq >= 1e-4) & (freq <= 1e-2)
        np.testing.assert_array_equal(result.freq, freq[mask])
        np.testing.assert_array_equal(result.blocks[0], spectrum[mask])
        self.assertEqual(result.n_blocks, 1)
        self.assertEqual(result.samples_dropped, 0)

    def test_malformed_or_insufficient_series(self) -> None:
        invalid = (np.array([]), np.ones((2, 4)), np.array([np.nan]), np.array([2j]))
        for series in invalid:
            with self.subTest(shape=series.shape):
                with self.assertRaises(ValueError):
                    compute_blocked_periodograms(series)
        with self.assertRaisesRegex(ValueError, "too short"):
            compute_blocked_periodograms(np.ones(172796))
        with self.assertRaisesRegex(ValueError, "edge_trim"):
            compute_blocked_periodograms(np.ones(180000), edge_trim=-1)


class PSplineTests(unittest.TestCase):
    """Check decoupled inputs, exact sampler parity, and RNG containment."""

    def test_arbitrary_1d_and_2d_and_direct_sampler_parity(self) -> None:
        freq = np.linspace(1e-4, 1e-2, 128)
        spectrum = np.random.default_rng(30).exponential(size=freq.size)
        options = dict(n_iter=100, burnin=50, thin=2, n_knots=5, seed=498)
        before = np.random.get_state()
        unblocked = fit_pspline_psd(
            freq, spectrum, parametric_model=np.ones_like(freq), **options
        )
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        blocked = fit_pspline_psd(
            freq, spectrum[None, :], parametric_model=lambda f: np.ones_like(f), **options
        )
        np.testing.assert_array_equal(unblocked.log_draws, blocked.log_draws)
        self.assertFalse(unblocked.metadata["blocked"])
        self.assertTrue(blocked.metadata["blocked"])
        self.assertIsNone(blocked.acceptance_rate)
        self.assertEqual(blocked.log_draws.shape, (25, freq.size))

        # Import after the wrapper has selected the relocated local npc source.
        from npc.npcor.mcmc import mcmc
        from npc.utils import compute_ci

        before_direct = np.random.get_state()
        try:
            np.random.seed(options["seed"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                direct = mcmc(
                    n=options["n_iter"],
                    f=freq,
                    per=spectrum[None, :],
                    Spar=np.ones_like(freq),
                    burnin=options["burnin"],
                    thin=options["thin"],
                    n_knots=options["n_knots"],
                    blocked=True,
                    equidistant=True,
                )
        finally:
            np.random.set_state(before_direct)
        np.testing.assert_array_equal(blocked.log_draws, direct.noise_psd)
        ci = compute_ci(direct.noise_psd)
        np.testing.assert_array_equal(blocked.psd_median, np.exp(ci.med))
        np.testing.assert_array_equal(blocked.psd_lower_5, np.exp(ci.u05))
        np.testing.assert_array_equal(blocked.psd_upper_95, np.exp(ci.u95))

    def test_multiple_blocks_retain_blocked_likelihood(self) -> None:
        freq = np.linspace(1e-4, 1e-2, 96)
        spectra = np.random.default_rng(6).exponential(size=(3, freq.size)) * get_oms_model(freq)
        result = fit_pspline_psd(freq, spectra, n_iter=150, burnin=75, thin=3, n_knots=5)
        self.assertEqual(result.metadata["n_blocks"], 3)
        self.assertTrue(np.all(np.isfinite(result.psd_median)))
        from npc.npcor.mcmc import mcmc

        before = np.random.get_state()
        try:
            np.random.seed(498)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                direct = mcmc(
                    n=150, f=freq, per=spectra, Spar=get_oms_model(freq),
                    burnin=75, thin=3, n_knots=5, blocked=True, equidistant=True,
                )
        finally:
            np.random.set_state(before)
        np.testing.assert_array_equal(result.log_draws, direct.noise_psd)

    def test_opt_in_initialization_uses_original_basis_and_sampler(self) -> None:
        freq = np.linspace(1e-4, 1e-2, 96)
        spectrum = np.random.default_rng(38).exponential(size=(2, freq.size))
        result = fit_pspline_psd(
            freq, spectrum, parametric_model=np.ones_like(freq),
            n_iter=100, burnin=50, thin=2, n_knots=5,
            initial_weights="log_periodogram",
        )
        from npc.logSplines.logspline_data import LogSplineData
        from npc.logSplines.log_Psplines import logPsplines
        from npc.npcor.mcmc import mcmc

        spline = logPsplines(LogSplineData(
            data=spectrum.mean(axis=0), Spar=np.ones_like(freq),
            n=1, n_knots=5, n_weights=7, degree=3, f=freq,
            data_bin_edges=None, data_bin_weights=None,
            log_data=False, equidistant=True,
        ))
        weights = np.linalg.lstsq(
            spline.splines[1:-1], np.log(spectrum.mean(axis=0))[1:-1], rcond=None
        )[0]
        np.testing.assert_array_equal(result.metadata["initial_weights"], weights)
        self.assertEqual(result.metadata["initialization"], "log_periodogram_least_squares_interior")
        before = np.random.get_state()
        try:
            np.random.seed(498)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                direct = mcmc(
                    n=100, f=freq, per=spectrum, Spar=np.ones_like(freq),
                    burnin=50, thin=2, n_knots=5, blocked=True, equidistant=True,
                    mean_w=weights, cov_mat=np.eye(7), amh=False,
                )
        finally:
            np.random.set_state(before)
        np.testing.assert_array_equal(result.log_draws, direct.noise_psd)
        supplied = fit_pspline_psd(
            freq, spectrum, parametric_model=np.ones_like(freq),
            n_iter=100, burnin=50, thin=2, n_knots=5, initial_weights=weights,
        )
        np.testing.assert_array_equal(result.log_draws, supplied.log_draws)
        self.assertEqual(supplied.metadata["initialization"], "supplied_spline_weights")

    def test_rejects_invalid_inputs_and_nonuniform_frequencies(self) -> None:
        freq = np.linspace(1e-4, 1e-2, 96)
        for data in (
            np.ones((3, 4, 96)), np.zeros(96), np.full(96, -1.0),
            np.full(96, np.inf), np.ones(95), np.ones((0, 96)),
        ):
            with self.subTest(shape=data.shape):
                with self.assertRaises(ValueError):
                    fit_pspline_psd(freq, data, n_iter=5, burnin=1)
        with self.assertRaisesRegex(ValueError, "uniformly spaced"):
            fit_pspline_psd(np.geomspace(1e-4, 1e-2, 96), np.ones(96))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            fit_pspline_psd(freq[::-1], np.ones(96))
        with self.assertRaisesRegex(ValueError, "burnin"):
            fit_pspline_psd(freq, np.ones(96), n_iter=10, burnin=10)
        with self.assertRaisesRegex(ValueError, "parametric PSD"):
            fit_pspline_psd(freq, np.ones(96), parametric_model=np.ones(95))
        for weights in (np.ones(3), np.full(17, np.inf), "unknown"):
            with self.subTest(initial_weights=weights):
                with self.assertRaisesRegex(ValueError, "initial_weights"):
                    fit_pspline_psd(freq, np.ones(96), initial_weights=weights)


if __name__ == "__main__":
    unittest.main()
