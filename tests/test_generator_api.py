"""Public generator API parity using real short LISAInstrument simulations."""

from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lisa_pspline import LISANoiseGenerator, generate_lisa_instrument_noise


class GeneratorApiTests(unittest.TestCase):
    """The settings object must delegate without changing scientific settings."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="generator_api_", dir=Path(__file__).resolve().parent)
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.generator = LISANoiseGenerator(duration=1200.0, fs=0.4,
                                           seed=712, cache_dir=cls.temporary.name,
                                           tm_asd=2.5e-15, oms_asd=8.0e-12)
        cls.settings_before = asdict(cls.generator)
        cls.data = cls.generator.generate()

    def test_class_matches_function_with_real_seeded_generation(self):
        regenerated = generate_lisa_instrument_noise(**self.settings_before, force_recompute=True)
        for field in ("time", "x2", "y2", "z2"):
            np.testing.assert_array_equal(getattr(self.data, field), getattr(regenerated, field))
        self.assertEqual(regenerated.cache_path, self.data.cache_path)
        self.assertEqual(regenerated.metadata["settings"], self.data.metadata["settings"])
        self.assertEqual(asdict(self.generator), self.settings_before)
        self.assertEqual(self.data.x2.size, 481)
        self.assertEqual(self.data.duration, 1200.0)
        self.assertEqual(self.data.metadata["settings"]["tm_asd"], 2.5e-15)
        self.assertEqual(self.data.metadata["settings"]["oms_asd"], 8.0e-12)

    def test_class_cache_only_uses_identical_settings_without_loading_simulator(self):
        with patch("lisa_pspline.instrument_noise.generator.load_instrument_stack",
                   side_effect=AssertionError("Cache reads must not load the simulator")):
            loaded = self.generator.generate(allow_generate=False)
            with self.assertRaisesRegex(FileNotFoundError, "matching instrument-noise cache"):
                LISANoiseGenerator(**{**self.settings_before, "seed": 713}).generate(allow_generate=False)
        self.assertTrue(loaded.metadata["cache_hit"])
        self.assertEqual(loaded.cache_path, self.data.cache_path)
        np.testing.assert_array_equal(loaded.x2, self.data.x2)
        with self.assertRaisesRegex(ValueError, "requires allow_generate=True"):
            self.generator.generate(allow_generate=False, force_recompute=True)

    def test_metadata_summary_reports_units_and_returns_independent_settings(self):
        summary = self.data.metadata_summary
        self.assertEqual(summary["samples"], 481)
        self.assertEqual(summary["fs_hz"], 0.4)
        self.assertEqual(summary["dt_seconds"], 2.5)
        self.assertEqual(summary["duration_seconds"], 1200.0)
        self.assertEqual(summary["channel_units"], "Hz")
        self.assertEqual(summary["psd_units"], "Hz^2/Hz")
        self.assertEqual(Path(summary["cache_path"]), self.data.cache_path)
        summary["settings"]["tm_asd"] = 0
        self.assertEqual(self.data.metadata["settings"]["tm_asd"], 2.5e-15)

    def test_fresh_public_import_loads_neither_plots_nor_simulation(self):
        project = Path(__file__).resolve().parents[1]
        script = (
            "import sys; import lisa_pspline; "
            "assert 'matplotlib' not in sys.modules; "
            "assert 'lisainstrument' not in sys.modules; "
            "assert 'pytdi' not in sys.modules; "
            "assert 'npc' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-c", script], cwd=project,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
