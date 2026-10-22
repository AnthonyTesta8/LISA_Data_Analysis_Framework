"""Independent NOISE loading regressions using small synthetic HDF5 records."""

from functools import partial
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from lisa_pspline.config import PRODUCTION_DURATION
from lisa_pspline.mohito_noise import load_mohito_noise
from lisa_pspline.source_injector import discover_mohito_noise


class MohitoNoiseTests(unittest.TestCase):
    """Protect file-start selection, native values and input validation."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            prefix="mohito_noise_", dir=Path(__file__).resolve().parent
        )
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.absolute_t0 = 97729939.827664

    def make_noise(
        self, name: str = "NOISE_test.h5", *,
        values: np.ndarray | None = None, fs: float = 0.4,
    ) -> Path:
        """Write only the NOISE X2 and sampling schema, with no source data."""
        if values is None:
            values = np.arange(64.0) * 1e-8 + 5e-7
        path = self.directory / name
        with h5py.File(path, "w") as hdf:
            hdf.attrs["laser_frequency"] = 2.816e14
            hdf.create_dataset("tdis/X2", data=values)
            attrs = hdf.create_group("tdis/sampling").attrs
            attrs["fs"] = fs
            attrs["dt"] = 1.0 / fs
            attrs["t0"] = self.absolute_t0
            attrs["size"] = len(values)
        return path

    def test_reads_exact_native_file_start_with_inclusive_duration(self) -> None:
        values = np.r_[np.linspace(2e-7, 3e-7, 11), np.full(53, 1000.0)]
        path = self.make_noise(values=values)
        result = load_mohito_noise(path, duration=25.0)
        np.testing.assert_array_equal(result.x2, values[:11])
        np.testing.assert_array_equal(result.time, np.arange(11) * 2.5)
        self.assertEqual(result.time[0], 0.0)
        self.assertEqual(result.duration, 25.0)
        self.assertEqual(result.fs, 0.4)
        self.assertEqual(result.dt, 2.5)
        self.assertEqual(result.path, path.resolve())
        self.assertEqual(result.metadata["absolute_start_seconds"], self.absolute_t0)
        self.assertEqual(result.metadata["segment_selection"], "file_start")
        self.assertEqual(result.metadata["segment_start_index"], 0)
        self.assertEqual(result.metadata["unit_handling"], "native_values_unchanged")

    def test_default_duration_is_first_six_months_without_source_dependency(self) -> None:
        # A low cadence verifies the production-duration calculation using only
        # hundreds of samples, rather than allocating six months at 0.4 Hz.
        fs = 1.0e-5
        expected_count = int(np.floor(PRODUCTION_DURATION * fs)) + 1
        values = np.arange(expected_count + 40, dtype=float) + 3.0
        path = self.make_noise(values=values, fs=fs)
        with patch(
            "lisa_pspline.source_injector.discover_mohito_sources",
            side_effect=AssertionError("Independent NOISE loading must not discover sources"),
        ), patch(
            "lisa_pspline.source_injector.inject_mohito_native",
            side_effect=AssertionError("Independent NOISE loading must not inject sources"),
        ):
            result = load_mohito_noise(path)
        self.assertEqual(result.x2.size, expected_count)
        self.assertEqual(result.metadata["requested_duration_seconds"], PRODUCTION_DURATION)
        np.testing.assert_array_equal(result.x2, values[:expected_count])
        self.assertLessEqual(result.time[-1], PRODUCTION_DURATION)
        self.assertLess(PRODUCTION_DURATION - result.time[-1], result.dt)

    def test_default_discovery_requires_one_noise_file(self) -> None:
        with patch(
            "lisa_pspline.mohito_noise.discover_mohito_noise",
            side_effect=partial(discover_mohito_noise, self.directory),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "found 0"):
                load_mohito_noise(duration=25.0)
            path = self.make_noise()
            result = load_mohito_noise(duration=25.0)
            self.assertEqual(result.path, path.resolve())
            self.make_noise("NOISE_another.h5")
            with self.assertRaisesRegex(FileNotFoundError, "found 2"):
                load_mohito_noise(duration=25.0)
            # An explicit choice resolves discovery ambiguity.
            self.assertEqual(load_mohito_noise(path, duration=25.0).path, path.resolve())

    def test_missing_file_and_required_hdf_objects_fail(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            load_mohito_noise(self.directory / "missing.h5", duration=25.0)
        for name in ("tdis/X2", "tdis/sampling"):
            with self.subTest(missing=name):
                path = self.make_noise()
                with h5py.File(path, "r+") as hdf:
                    del hdf[name]
                with self.assertRaisesRegex(ValueError, "must contain"):
                    load_mohito_noise(path, duration=25.0)

    def test_missing_or_invalid_sampling_attributes_fail(self) -> None:
        for name in ("fs", "dt", "t0", "size"):
            with self.subTest(missing=name):
                path = self.make_noise()
                with h5py.File(path, "r+") as hdf:
                    del hdf["tdis/sampling"].attrs[name]
                with self.assertRaisesRegex(ValueError, "requires numeric sampling attributes"):
                    load_mohito_noise(path, duration=25.0)
        invalid_values = (
            ("fs", 0.0), ("fs", -0.4), ("fs", np.inf),
            ("dt", 0.0), ("dt", 2.0), ("t0", np.nan),
            ("size", 63), ("size", 64.5), ("size", np.nan),
        )
        for name, value in invalid_values:
            with self.subTest(attribute=name, value=value):
                path = self.make_noise()
                with h5py.File(path, "r+") as hdf:
                    hdf["tdis/sampling"].attrs[name] = value
                with self.assertRaises(ValueError):
                    load_mohito_noise(path, duration=25.0)

    def test_invalid_durations_and_insufficient_data_fail(self) -> None:
        path = self.make_noise()
        for duration in (0, -1, np.nan, np.inf, "invalid", 1.0, 160.0):
            with self.subTest(duration=duration):
                with self.assertRaises(ValueError):
                    load_mohito_noise(path, duration=duration)
        short_path = self.make_noise("NOISE_one_sample.h5", values=np.ones(1))
        with self.assertRaisesRegex(ValueError, "at least two samples"):
            load_mohito_noise(short_path, duration=25.0)

    def test_nonfinite_selected_values_fail_without_scanning_unselected_tail(self) -> None:
        values = np.ones(64)
        values[-1] = np.nan
        path = self.make_noise(values=values)
        np.testing.assert_array_equal(load_mohito_noise(path, duration=25.0).x2, np.ones(11))
        values[5] = np.inf
        path = self.make_noise(values=values)
        with self.assertRaisesRegex(ValueError, "nonfinite samples"):
            load_mohito_noise(path, duration=25.0)

    def test_nonnumeric_complex_and_multidimensional_channels_fail(self) -> None:
        for values in (np.full(64, b"text"), np.ones(64, dtype=complex), np.ones((64, 2))):
            with self.subTest(dtype=values.dtype, shape=values.shape):
                path = self.make_noise(values=values)
                with self.assertRaises(ValueError):
                    load_mohito_noise(path, duration=25.0)


if __name__ == "__main__":
    unittest.main()

