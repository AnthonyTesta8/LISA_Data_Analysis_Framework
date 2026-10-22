"""Check pinned simulator and sampler provenance without changing algorithms."""

import hashlib
import json
from pathlib import Path
from types import ModuleType
import unittest
from unittest.mock import patch

from lisa_pspline._dependencies import load_instrument_stack
from lisa_pspline.config import NPC_SRC_DIR


class DependencyIsolationTests(unittest.TestCase):
    """Prevent accidental use of a different already-imported simulator."""

    def test_unrelated_simulator_module_is_rejected(self):
        """A module already in sys.modules must not silently bypass pinning."""
        fake = ModuleType("lisainstrument")
        fake.__file__ = str(Path(__file__).parent / "unrelated_simulator.py")
        with patch.dict("sys.modules", {"lisainstrument": fake}):
            with self.assertRaisesRegex(ImportError, "unrelated lisainstrument"):
                load_instrument_stack()

    def test_retained_sampler_source_hashes_are_unchanged(self):
        """Compare every retained numerical source file with the initial snapshot."""
        manifest = NPC_SRC_DIR.parents[1] / "SOURCE_HASHES.json"
        # NPC_SRC_DIR is Splines/npc/src, so the manifest lives in Splines/.
        for relative, expected in json.loads(manifest.read_text(encoding="utf-8")).items():
            actual = hashlib.sha256((NPC_SRC_DIR / relative).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, relative)


if __name__ == "__main__":
    unittest.main()
