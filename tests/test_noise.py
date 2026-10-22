"""Regressions for the original analytic models and real simulator caching."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lisa_pspline.noise_generator import generate_lisa_instrument_noise
from lisa_pspline.noise_models import (
    get_combined_tm_oms_model,
    get_oms_model,
    get_tm_model,
)


class NoiseModelParityTests(unittest.TestCase):
    """Keep the original notebook's carrier scaling and transfer equations."""

    def test_models_match_original_notebook_expressions(self) -> None:
        # These frozen constants and expressions come from cell 19 of
        # LISA_Instrument_Noise_6_Months.ipynb. In particular the paper carrier
        # frequency and arm length differ from the simulation defaults.
        frequencies = np.geomspace(1.0e-4, 1.0e-2, 100)
        c = 299792458.0
        light_time = 2.5e9 / c
        common = (
            16 * np.sin(2 * np.pi * frequencies * light_time) ** 2
            * np.sin(4 * np.pi * frequencies * light_time) ** 2
        )
        tm_transfer = np.sqrt(common * (3 + np.cos(4 * np.pi * frequencies * light_time)))
        oms_transfer = np.sqrt(4 * common)
        tm_asd = np.sqrt(
            (2 * 2.81e14 / (2 * np.pi * c * frequencies)) ** 2
            * (2.4e-15)**2 * (1 + (4.0e-4 / frequencies) ** 2)
        ) * tm_transfer
        oms_asd = np.sqrt(
            (2 * np.pi * frequencies * 2.81e14 / c) ** 2
            * (7.9e-12)**2 * (1 + (2.0e-3 / frequencies) ** 4)
        ) * oms_transfer
        # Very tight tolerance allows harmless multiplication-order rounding,
        # while catching changed knee powers, carrier factors, or transfers.
        np.testing.assert_allclose(get_tm_model(frequencies), tm_asd**2, rtol=1.0e-15, atol=0)
        np.testing.assert_allclose(get_oms_model(frequencies), oms_asd**2, rtol=1.0e-15, atol=0)
        np.testing.assert_allclose(
            get_combined_tm_oms_model(frequencies), tm_asd**2 + oms_asd**2,
            rtol=1.0e-15, atol=0,
        )

    def test_invalid_frequencies_fail_explicitly(self) -> None:
        for model in (get_tm_model, get_oms_model, get_combined_tm_oms_model):
            for frequencies in ([], [0.0], [-1.0e-4], [np.nan], [np.inf]):
                with self.subTest(model=model.__name__, frequencies=frequencies):
                    with self.assertRaisesRegex(ValueError, "strictly positive"):
                        model(frequencies)


class InstrumentNoiseCacheTests(unittest.TestCase):
    """Exercise real LISAInstrument/pytdi generation on a short simulation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.sandbox = tempfile.TemporaryDirectory(
            prefix=".noise_test_", dir=Path(__file__).resolve().parent
        )
        cls.addClassCleanup(cls.sandbox.cleanup)
        cls.cache_dir = Path(cls.sandbox.name)
        cls.duration = 6000.0
        cls.fs = 0.4
        cls.seed = 123
        cls.baseline = generate_lisa_instrument_noise(
            cls.duration, cls.fs, cls.cache_dir, seed=cls.seed
        )

    def test_generation_retains_notebook_sample_and_unit_convention(self) -> None:
        noise = self.baseline
        expected_size = int(self.duration // (1.0 / self.fs)) + 1
        self.assertEqual(noise.time.size, expected_size)
        self.assertEqual(noise.dt, 2.5)
        self.assertEqual(noise.duration, self.duration)
        np.testing.assert_array_equal(noise.time, np.arange(expected_size) / self.fs)
        for channel in (noise.x2, noise.y2, noise.z2):
            self.assertEqual(channel.shape, noise.time.shape)
            self.assertTrue(np.all(np.isfinite(channel)))
            self.assertGreater(np.std(channel), 0.0)
        self.assertEqual(noise.metadata["channel_units"], "Hz")
        self.assertEqual(noise.metadata["analysis_unit"], "paper_carrier_frequency_scaling")
        self.assertEqual(noise.metadata["settings"]["central_frequency_hz"], 2.816e14)
        self.assertEqual(noise.metadata["settings"]["light_travel_time"], 8.3)
        self.assertFalse(noise.metadata["cache_hit"])
        self.assertTrue(noise.cache_path.is_file())
        self.assertFalse(any(self.cache_dir.glob("lisa_simulation_*")))

    def test_cache_hit_needs_no_simulator_import(self) -> None:
        with patch(
            "lisa_pspline.noise_generator.load_instrument_stack",
            side_effect=AssertionError("A cache hit must not import the simulation stack"),
        ):
            cached = generate_lisa_instrument_noise(
                self.duration, self.fs, self.cache_dir,
                seed=self.seed, allow_generate=False,
            )
        self.assertTrue(cached.metadata["cache_hit"])
        self.assertEqual(cached.cache_path, self.baseline.cache_path)
        for name in ("time", "x2", "y2", "z2"):
            np.testing.assert_array_equal(getattr(cached, name), getattr(self.baseline, name))

    def test_cache_key_includes_duration_sampling_seed_and_noise_settings(self) -> None:
        variations = (
            {"duration": self.duration + 1.0},
            {"fs": 0.5},
            {"seed": self.seed + 1},
            {"tm_asd": 3.0e-15},
            {"oms_asd": 8.0e-12},
        )
        for variation in variations:
            request = {
                "duration": self.duration, "fs": self.fs,
                "cache_dir": self.cache_dir, "seed": self.seed,
                "allow_generate": False,
            }
            request.update(variation)
            with self.subTest(variation=variation):
                with self.assertRaisesRegex(FileNotFoundError, "matching instrument-noise cache"):
                    generate_lisa_instrument_noise(**request)

    def test_force_recompute_is_reproducible_and_restores_numpy_rng(self) -> None:
        previous_state = np.random.get_state()
        try:
            np.random.seed(24)
            expected_draws = np.random.random(5)
            np.random.seed(24)
            regenerated = generate_lisa_instrument_noise(
                self.duration, self.fs, self.cache_dir,
                seed=self.seed, force_recompute=True,
            )
            np.testing.assert_array_equal(np.random.random(5), expected_draws)
        finally:
            np.random.set_state(previous_state)
        self.assertFalse(regenerated.metadata["cache_hit"])
        self.assertEqual(regenerated.cache_path, self.baseline.cache_path)
        for name in ("time", "x2", "y2", "z2"):
            np.testing.assert_array_equal(getattr(regenerated, name), getattr(self.baseline, name))

    def test_different_seeds_generate_different_realizations(self) -> None:
        another = generate_lisa_instrument_noise(
            self.duration, self.fs, self.cache_dir, seed=self.seed + 731,
        )
        self.assertNotEqual(another.cache_path, self.baseline.cache_path)
        self.assertFalse(np.array_equal(another.x2, self.baseline.x2))
        self.assertFalse(np.array_equal(another.y2, self.baseline.y2))
        self.assertFalse(np.array_equal(another.z2, self.baseline.z2))

    def test_conflicting_cache_only_switches_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires allow_generate=True"):
            generate_lisa_instrument_noise(
                self.duration, self.fs, self.cache_dir,
                force_recompute=True, allow_generate=False,
            )


if __name__ == "__main__":
    unittest.main()

