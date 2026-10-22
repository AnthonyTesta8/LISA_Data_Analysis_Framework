"""Native-data and alignment contracts on tiny, generated Mojito fixtures."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from lisa_pspline.mojito import (MojitoDataset, TimeSegment,
                                combine_mojito_native, inject_cross_dataset,
                                inject_mohito_native)


class MojitoApiTests(unittest.TestCase):
    """Verify selections against native values, not duplicated algorithms."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mojito_api_", dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.t0 = 97_729_939.827664

    def brick(self, name, values=None, *, fs=0.4, t0=None, unit="Hz", pipeline="v1", carrier=2.816e14):
        """Create a read-only test input in the documented Mojito TDI schema."""
        values = np.arange(128.0) if values is None else np.asarray(values)
        path = self.directory / name
        with h5py.File(path, "w") as hdf:
            hdf.attrs["pipeline_name"] = pipeline
            hdf.attrs["laser_frequency"] = carrier
            sampling = hdf.create_group("tdis/sampling")
            sampling.attrs.update(fs=fs, dt=1 / fs, t0=self.t0 if t0 is None else t0, size=len(values))
            for channel, offset in (("X2", 0), ("Y2", 1), ("Z2", 2)):
                dataset = hdf.create_dataset(f"tdis/{channel}", data=values + offset)
                dataset.attrs["units"] = unit
                dataset.attrs["index_start"] = 40
        return path

    def test_inspection_never_reads_tdi_values(self):
        path = self.brick("source.h5")
        with patch.object(h5py.Dataset, "__getitem__", side_effect=AssertionError("Inspection must be metadata only")):
            result = MojitoDataset(path).inspect()
        self.assertEqual(result["objects"]["tdis/X2"]["shape"], [128])
        self.assertEqual(result["objects"]["tdis/X2"]["attributes"]["units"], "Hz")

    def test_native_dtype_and_dc_preserved_without_carrier_conversion(self):
        values = np.arange(32, dtype=np.int64) + 2 ** 54
        path = self.brick("integers.h5", values)
        result = MojitoDataset(path).read(TimeSegment.samples(3, 12))
        self.assertEqual(result.x2.dtype, values.dtype)
        np.testing.assert_array_equal(result.x2, values[3:12])
        np.testing.assert_array_equal(result.time, np.arange(9) * 2.5)
        np.testing.assert_array_equal(result.absolute_time, self.t0 + np.arange(3, 12) * 2.5)
        self.assertEqual(result.metadata["unit_handling"], "native_values_unchanged")

    def test_half_open_closed_and_coalescence_selection(self):
        dataset = MojitoDataset(self.brick("source.h5"))
        np.testing.assert_array_equal(dataset.read(TimeSegment.elapsed(10, 20)).x2, [4, 5, 6, 7])
        np.testing.assert_array_equal(dataset.read(TimeSegment.elapsed(10, 20, closed="both")).x2, [4, 5, 6, 7, 8])
        selected = dataset.read(TimeSegment.relative_to_coalescence(-10, 0, coalescence_time=self.t0 + 30))
        np.testing.assert_array_equal(selected.x2, [8, 9, 10, 11])
        with self.assertRaisesRegex(ValueError, "coalescence_time"):
            dataset.read(TimeSegment(-10, 0, reference="coalescence"))

    def test_invalid_outside_and_short_windows_are_rejected(self):
        dataset = MojitoDataset(self.brick("source.h5"))
        for segment in (TimeSegment.elapsed(-2.5, 20), TimeSegment.elapsed(0, 400),
                        TimeSegment.samples(0.5, 5), TimeSegment.samples(0, 1),
                        TimeSegment.elapsed(20, 10), TimeSegment.elapsed(0, np.inf)):
            with self.subTest(segment=segment), self.assertRaises(ValueError):
                dataset.read(segment)

    def test_three_file_multichannel_sum_keeps_native_inputs(self):
        paths = [self.brick(f"source{i}.h5", np.arange(128.0) + i * 10) for i in range(3)]
        result = combine_mojito_native(paths, segment=TimeSegment.samples(12, 20), channels=("X2", "Y2", "Z2"), chunk_size=3)
        for channel, offset in (("X2", 0), ("Y2", 1), ("Z2", 2)):
            expected = 3 * np.arange(12.0, 20.0) + 30 + 3 * offset
            np.testing.assert_array_equal(result.channels[f"tdis/{channel}"], expected)
        for i, path in enumerate(paths):
            np.testing.assert_array_equal(MojitoDataset(path).read().x2, np.arange(128.0) + i * 10)
        self.assertEqual(len(result.metadata["components"]), 3)
        self.assertEqual(result.metadata["absolute_start_seconds"], self.t0 + 30)

    def test_explicit_common_absolute_window_allows_different_origins(self):
        first = self.brick("first.h5")
        later = self.brick("later.h5", np.arange(120.0) + 100, t0=self.t0 + 20)
        with self.assertRaisesRegex(ValueError, "timestamps/coverage"):
            combine_mojito_native([first, later])
        selected = combine_mojito_native([first, later], segment=TimeSegment.absolute(self.t0 + 30, self.t0 + 50))
        np.testing.assert_array_equal(selected.x2, np.arange(12.0, 20.0) + np.arange(4.0, 12.0) + 100)

    def test_native_incompatible_metadata_and_sampling_fail(self):
        first = self.brick("first.h5")
        for name, kwargs in (("cadence", {"fs": 0.8}), ("phase", {"t0": self.t0 + 0.25}),
                             ("units", {"unit": "strain"}),
                             ("carrier", {"carrier": 3e14})):
            with self.subTest(name=name):
                second = self.brick(f"{name}.h5", **kwargs)
                with self.assertRaises(ValueError):
                    combine_mojito_native([first, second], segment=TimeSegment.elapsed(0, 20))

    def test_fractional_bounds_select_only_native_samples_inside_interval(self):
        dataset = MojitoDataset(self.brick("off_grid.h5"))
        # Samples are at 0, 2.5, 5, ... s; an off-grid bound must not be
        # rounded to an outside sample or cause interpolation.
        selected = dataset.read(TimeSegment.elapsed(0.1, 10.1))
        np.testing.assert_array_equal(selected.x2, [1, 2, 3, 4])
        np.testing.assert_array_equal(selected.absolute_time, self.t0 + np.array([2.5, 5, 7.5, 10]))
        selected = dataset.read(TimeSegment.absolute(self.t0 + 0.1, self.t0 + 10.1))
        np.testing.assert_array_equal(selected.x2, [1, 2, 3, 4])

    def test_malformed_index_start_is_not_silently_truncated(self):
        path = self.brick("bad_index.h5")
        for value in (40.9, -1, True, np.nan, np.inf, [1, 2]):
            with self.subTest(value=value):
                with h5py.File(path, "r+") as hdf:
                    hdf["tdis/X2"].attrs["index_start"] = value
                with self.assertRaisesRegex(ValueError, "index_start"):
                    MojitoDataset(path).read()
        with h5py.File(path, "r+") as hdf:
            hdf["tdis/X2"].attrs["index_start"] = 2 ** 54 + 1
        self.assertEqual(MojitoDataset(path).sampling()["index_start"], 2 ** 54 + 1)

    def test_nearly_equal_cadences_cannot_accumulate_unchecked_clock_drift(self):
        first = self.brick("first_clock.h5", np.zeros(100000), fs=1)
        later = self.brick("second_clock.h5", np.zeros(100000), fs=1 + 5e-11)
        # fs values pass a relative 1e-10 metadata tolerance, but their
        # last timestamps differ by 5 microseconds over this record.
        with self.assertRaisesRegex(ValueError, "timestamps/coverage"):
            combine_mojito_native([first, later])
        with self.assertRaisesRegex(ValueError, "clocks drift"):
            inject_mohito_native(first, later, duration=1000)
        with self.assertRaisesRegex(ValueError, "allow_resample is false"):
            inject_cross_dataset(later, np.zeros(99999), fs=1)
        with self.assertRaisesRegex(ValueError, "accurately represented"):
            inject_cross_dataset(later, np.zeros(99999), fs=1, allow_resample=True)

    def test_stacking_rejects_integer_values_that_would_be_silently_rounded(self):
        path = self.brick("large_integer.h5", np.array([2 ** 54 + 1, 2 ** 54 + 3], dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "represented exactly"):
            combine_mojito_native([path])
        small = self.brick("small_integer.h5", np.array([1, 3, 5, 7], dtype=np.int64))
        np.testing.assert_array_equal(combine_mojito_native([small, small]).x2, [2, 6, 10, 14])

    def test_source_and_noise_pipeline_names_are_provenance_not_conventions(self):
        first = self.brick("source.h5", pipeline="mojito-signal")
        second = self.brick("noise.h5", pipeline="mojito-noise-simple-total")
        result = combine_mojito_native([first, second], segment=TimeSegment.samples(0, 8))
        np.testing.assert_array_equal(result.x2, 2 * np.arange(8.0))
        for path, convention in ((first, "native_hz"), (second, "fractional")):
            with h5py.File(path, "r+") as hdf:
                hdf["tdis"].attrs["normalization"] = convention
        with self.assertRaisesRegex(ValueError, "normalization"):
            combine_mojito_native([first, second])

    def test_nonunity_scales_are_explicit_warned_and_recorded(self):
        paths = [self.brick("one.h5", np.ones(16)), self.brick("two.h5", np.ones(16) * 2)]
        with self.assertWarnsRegex(UserWarning, "scale 3"):
            result = combine_mojito_native(paths, scales=[3, 1])
        np.testing.assert_array_equal(result.x2, np.full(16, 5))
        self.assertEqual(result.metadata["scales"], [3.0, 1.0])
        with self.assertRaises(ValueError):
            combine_mojito_native(paths, scales=[1])

    def test_independent_source_and_noise_windows_with_explicit_anchor(self):
        source = self.brick("source.h5")
        noise = np.arange(200.0) * 10
        original = noise.copy()
        result = inject_cross_dataset(
            source, noise, source_segment=TimeSegment.relative_to_coalescence(-20, 0, coalescence_time=self.t0 + 70),
            noise_segment=TimeSegment.elapsed(100, 120),
        )
        np.testing.assert_array_equal(result.source, np.arange(20.0, 28.0))
        np.testing.assert_array_equal(result.noise, original[40:48])
        np.testing.assert_array_equal(result.combined, np.arange(20.0, 28.0) + original[40:48])
        np.testing.assert_array_equal(noise, original)
        self.assertEqual(result.metadata["source_absolute_start_seconds"], self.t0 + 50)
        self.assertEqual(result.metadata["noise_segment_start_index"], 40)
        with self.assertRaisesRegex(ValueError, "matching sample counts"):
            inject_cross_dataset(source, noise, source_segment=TimeSegment.samples(0, 8))

    def test_new_api_rejects_implicit_resampling_and_explicit_resampling_warns(self):
        source_fs, target_fs, frequency = 0.8, 0.4, 0.02
        values = np.sin(2 * np.pi * frequency * np.arange(4096) / source_fs)
        source = self.brick("source.h5", values, fs=source_fs)
        noise = np.zeros(1200)
        with self.assertRaisesRegex(ValueError, "allow_resample is false"):
            inject_cross_dataset(source, noise, fs=target_fs)
        with self.assertWarnsRegex(UserWarning, "polyphase resampling"):
            result = inject_cross_dataset(source, noise, fs=target_fs, allow_resample=True,
                                          source_segment=TimeSegment.samples(0, 2400))
        expected = np.sin(2 * np.pi * frequency * np.arange(1200) / target_fs)
        np.testing.assert_allclose(result.source[128:-128], expected[128:-128], atol=0.002)


if __name__ == "__main__":
    unittest.main()
