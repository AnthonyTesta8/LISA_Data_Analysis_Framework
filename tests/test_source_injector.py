"""Scientific alignment and unit regressions using small synthetic Mohito files."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from lisa_pspline.source_injector import inject_cross_dataset, inject_mohito_native


class SourceInjectorTests(unittest.TestCase):
    """Protect file-start selection and explicit source scaling contracts."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            prefix="source_injector_", dir=Path(__file__).resolve().parent
        )
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.laser_frequency = 2.816e14
        self.t0 = 97729939.827664

    def make_brick(
        self,
        name: str,
        values: np.ndarray,
        *,
        fs: float = 0.4,
        t0: float | None = None,
        index_start: int = 40,
        laser_frequency: float | None = 2.816e14,
    ) -> Path:
        """Write the same X2/sampling schema as the raw local Mohito bricks."""
        path = self.directory / name
        with h5py.File(path, "w") as hdf:
            if laser_frequency is not None:
                hdf.attrs["laser_frequency"] = laser_frequency
            x2 = hdf.create_dataset("tdis/X2", data=np.asarray(values, dtype=float))
            x2.attrs["index_start"] = index_start
            x2.attrs["index_stop"] = index_start + len(values)
            attrs = hdf.create_group("tdis/sampling").attrs
            attrs["fs"] = fs
            attrs["dt"] = 1.0 / fs
            attrs["t0"] = self.t0 if t0 is None else t0
            attrs["size"] = len(values)
            attrs["duration"] = len(values) / fs
        return path

    def test_native_preserves_units_scale_dc_and_inclusive_duration(self) -> None:
        # A DC component detects accidental centering, and a huge carrier
        # attribute detects unintended fractional-frequency normalization.
        source = 1e-9 * (2 + np.sin(np.arange(64)))
        noise = 1e-6 * np.cos(np.arange(64) / 3)
        source_path = self.make_brick("SOBHB_source2.h5", source)
        noise_path = self.make_brick("NOISE_test.h5", noise)

        result = inject_mohito_native(
            source_path, noise_path, duration=25.0, amplitude_scale=3.0
        )
        expected_source = source[:11] * 3
        np.testing.assert_array_equal(result.source, expected_source)
        np.testing.assert_array_equal(result.noise, noise[:11])
        np.testing.assert_array_equal(result.combined, expected_source + noise[:11])
        np.testing.assert_array_equal(result.time, np.arange(11) * 2.5)
        self.assertEqual(result.time[-1], 25.0)
        self.assertAlmostEqual(result.source_rms, np.sqrt(np.mean(expected_source**2)))
        self.assertEqual(result.metadata["absolute_start_seconds"], self.t0)

    def test_native_rejects_equal_length_records_on_different_grids(self) -> None:
        source_path = self.make_brick("source.h5", np.arange(64.0))
        variants = {
            "cadence": {"fs": 0.8},
            # At t0 ~ 1e8 a relative tolerance can incorrectly accept this.
            "time_origin": {"t0": self.t0 + 0.25},
            "first_valid_index": {"index_start": 41},
        }
        for label, kwargs in variants.items():
            with self.subTest(label=label):
                noise_path = self.make_brick(f"NOISE_{label}.h5", np.ones(64), **kwargs)
                with self.assertRaises(ValueError):
                    inject_mohito_native(source_path, noise_path, duration=25.0)

    def test_native_rejects_record_size_mismatch_and_overlong_request(self) -> None:
        source_path = self.make_brick("source.h5", np.ones(64))
        unequal_noise = self.make_brick("NOISE_short.h5", np.ones(63))
        with self.assertRaises(ValueError):
            inject_mohito_native(source_path, unequal_noise, duration=25.0)
        same_noise = self.make_brick("NOISE_full.h5", np.ones(64))
        with self.assertRaises(ValueError):
            inject_mohito_native(source_path, same_noise, duration=160.0)

    def test_cross_uses_file_start_and_keeps_native_numbers(self) -> None:
        # Large late-file samples would reveal accidental event or peak selection.
        source = np.r_[np.linspace(1e-10, 2e-10, 21), np.full(43, 1e3)]
        source_path = self.make_brick("MBHB_source0.h5", source)
        noise = np.linspace(-2e-6, 3e-6, 21)
        saved_noise = noise.copy()
        result = inject_cross_dataset(source_path, noise, amplitude_scale=7.0)

        np.testing.assert_array_equal(result.source, source[:21] * 7)
        np.testing.assert_array_equal(result.combined, saved_noise + source[:21] * 7)
        np.testing.assert_array_equal(noise, saved_noise)
        self.assertEqual(result.time[0], 0.0)
        self.assertEqual(result.metadata["segment_selection"], "file_start")
        self.assertEqual(result.metadata["segment_start_seconds"], 0.0)
        self.assertEqual(result.metadata["source_absolute_start_seconds"], self.t0)

    def test_cross_short_source_does_not_silently_truncate_noise(self) -> None:
        source_path = self.make_brick("source.h5", np.ones(20))
        with self.assertRaises(ValueError):
            inject_cross_dataset(source_path, np.zeros(21))

    def test_fractional_conversion_requires_explicit_mode_and_carrier(self) -> None:
        fractional = np.linspace(-2e-18, 3e-18, 32)
        source_path = self.make_brick("fractional.h5", fractional)
        noise = np.full(21, 1e-6)
        native = inject_cross_dataset(source_path, noise)
        converted = inject_cross_dataset(
            source_path, noise, combination_mode="fractional_to_hz", amplitude_scale=2
        )
        np.testing.assert_array_equal(native.source, fractional[:21])
        np.testing.assert_array_equal(
            converted.source, fractional[:21] * (2 * self.laser_frequency)
        )
        np.testing.assert_array_equal(converted.combined, noise + converted.source)
        missing_carrier = self.make_brick("missing_carrier.h5", fractional, laser_frequency=None)
        with self.assertRaises(ValueError):
            inject_cross_dataset(missing_carrier, noise, combination_mode="fractional_to_hz")

    def test_resampling_preserves_a_low_frequency_signal_on_elapsed_grid(self) -> None:
        source_fs, target_fs, frequency = 0.8, 0.4, 0.02
        source_time = np.arange(4096) / source_fs
        source = np.sin(2 * np.pi * frequency * source_time)
        source_path = self.make_brick("different_cadence.h5", source, fs=source_fs)
        noise = np.zeros(1800)
        with self.assertRaises(ValueError):
            inject_cross_dataset(source_path, noise, fs=target_fs, allow_resample=False)
        result = inject_cross_dataset(source_path, noise, fs=target_fs)
        expected = np.sin(2 * np.pi * frequency * np.arange(noise.size) / target_fs)
        # Ignore filter boundary transients; test amplitude/phase against the
        # analytic signal rather than duplicating the resampling implementation.
        np.testing.assert_allclose(result.source[128:-128], expected[128:-128], atol=0.002)
        self.assertEqual(result.source.shape, noise.shape)
        self.assertAlmostEqual(result.time[-1], (noise.size - 1) / target_fs)

    def test_malformed_sampling_and_nonfinite_data_are_rejected(self) -> None:
        source_path = self.make_brick("bad_sampling.h5", np.ones(32))
        with h5py.File(source_path, "r+") as hdf:
            hdf["tdis/sampling"].attrs["dt"] = 2.0
        with self.assertRaises(ValueError):
            inject_cross_dataset(source_path, np.zeros(21))
        bad_data = np.ones(32)
        bad_data[5] = np.nan
        source_path = self.make_brick("bad_values.h5", bad_data)
        with self.assertRaises(ValueError):
            inject_cross_dataset(source_path, np.zeros(21))


if __name__ == "__main__":
    unittest.main()
