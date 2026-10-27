"""Activate Jean-Baptiste Bayle's noise-4a dependency releases before importing them.

Call ``activate()`` once near the beginning of a notebook. This module contains
no simulation settings and does not install anything into the Python environment.
"""

import importlib.metadata
from pathlib import Path
import sys


VERSIONS = {
    "lisainstrument": "1.5",
    "pytdi": "1.3.1",
    "lisaconstants": "1.3.4",
    "lisaorbits": "2.3",
}


def activate():
    """Use this notebook folder's original dependency releases.

    A simulator already imported from another location cannot be safely replaced
    in a running kernel. In that case, restart the kernel and call this function
    before importing any LISA packages. Repeated calls in the same folder are safe.
    """
    software = Path(__file__).resolve().parent
    metadata = software / "_metadata"
    for name, version in VERSIONS.items():
        if not (software / name / "__init__.py").is_file():
            raise ImportError(f"Missing local dependency: {software / name}")
        if not (metadata / f"{name}-{version}.dist-info" / "METADATA").is_file():
            raise ImportError(f"Missing local metadata for {name} {version}.")
        loaded = sys.modules.get(name)
        if loaded is not None:
            origin = getattr(loaded, "__file__", None)
            if origin is None or not Path(origin).resolve().is_relative_to(software):
                raise ImportError(
                    f"{name} is already imported from {origin}, outside this notebook's "
                    f"Software folder. This notebook requires its bundled {name} {version}. "
                    "Restart the kernel and call Software.activate() before importing "
                    "any LISA packages."
                )

    # These releases use the historical backport import name. Python's standard
    # library provides the same metadata API, avoiding a separate installation.
    sys.modules.setdefault("importlib_metadata", importlib.metadata)
    for path in reversed((software, metadata)):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    importlib.invalidate_caches()
    for name, expected in VERSIONS.items():
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise ImportError(
                f"Expected the bundled {name} {expected}, found {actual}. "
                "Restart the kernel and activate this notebook's Software folder first."
            )


__all__ = ["activate"]
