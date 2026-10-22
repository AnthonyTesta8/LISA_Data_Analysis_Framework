"""Load the bundled LISA simulation stack only when generation is requested."""

import importlib.metadata
import sys
from pathlib import Path
from typing import Any

VENDOR_DIR = Path(__file__).resolve().parent / "instrument_noise" / "_vendor"
LOCAL_PACKAGE_PATHS: tuple[Path, ...] = (VENDOR_DIR, VENDOR_DIR / "metadata")


def load_instrument_stack() -> tuple[Any, Any, Any, Any, Any]:
    """Return Instrument, ForEachMOSA, Data, michelson and pyplnoise.

    Imports use the exact pinned, licensed sources shipped in this package.
    Cached channels and analytic models do not load the simulator. Both editable
    checkouts and installed wheels contain this same source stack.
    """
    missing = [name for name in ("lisaconstants", "lisaorbits", "lisainstrument", "pytdi")
               if not (VENDOR_DIR / name).is_dir()]
    if missing:
        raise ImportError(
            "The bundled LISA simulation stack is incomplete. Restore the local source "
            f"directories under {VENDOR_DIR}. Missing: {', '.join(missing)}. "
            "Existing noise caches can still be loaded without these dependencies."
        )
    for path in reversed(LOCAL_PACKAGE_PATHS):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    for name in ("lisaconstants", "lisaorbits", "lisainstrument", "pytdi"):
        module = sys.modules.get(name)
        if module is not None:
            origin = getattr(module, "__file__", None)
            if origin is None or not Path(origin).resolve().is_relative_to(VENDOR_DIR.resolve()):
                raise ImportError(
                    f"An unrelated {name} package is already loaded. Restart the interpreter "
                    "and use LISANoiseGenerator before importing another simulator release."
                )
    # lisainstrument 1.7.1 uses the backport name; the stdlib exposes its API.
    sys.modules.setdefault("importlib_metadata", importlib.metadata)
    try:
        from lisainstrument import Instrument
        from lisainstrument.containers import ForEachMOSA
        from lisainstrument.pyplnoise import pyplnoise
        from pytdi import Data, michelson
    except ImportError as exc:
        raise ImportError(
            "Could not import the bundled LISA simulator. Install the runtime "
            "dependencies with `python -m pip install -e .` from Project/. "
            f"Underlying import error: {exc}"
        ) from exc
    return Instrument, ForEachMOSA, Data, michelson, pyplnoise

