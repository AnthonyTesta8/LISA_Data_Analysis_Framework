"""Default scientific settings and paths for the LISA P-spline workflow.

Paths are resolved from this package rather than the working directory, so an
editable install and notebooks launched from ``notebooks/`` use the same data.
Raw Mohito files are the only external project input.
"""

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = Path(os.getenv("LISA_CACHE_DIR", str(PROJECT_DIR / "data_cache"))).expanduser()
MOHITO_DATA_DIR = Path(os.getenv("LISA_MOJITO_DATA_DIR", str(PROJECT_DIR.parent / "Mohito Data"))).expanduser()
SOFTWARE_DIR = PROJECT_DIR / "LISA SGWB Dataset" / "Software"
NPC_SRC_DIR = PROJECT_DIR / "Splines" / "npc" / "src"

SECONDS_PER_DAY = 86400
SECONDS_PER_YEAR = 365.25 * SECONDS_PER_DAY
SPEED_OF_LIGHT = 299792458.0

INSTRUMENT_FS = 0.4
INSTRUMENT_DT = 2.5
INSTRUMENT_T0 = 0.0
INSTRUMENT_PHYSICS_UPSAMPLING = 1
INSTRUMENT_CENTRAL_FREQ = 2.816e14
INSTRUMENT_SEED = 498
STATIC_LIGHT_TRAVEL_TIME = 8.3
LOCK_CONFIGURATION = "six"
PRODUCTION_DURATION = 0.5 * SECONDS_PER_YEAR
QUICKTEST_DURATION = 10 * SECONDS_PER_DAY

TM_ASD = 2.4e-15
OMS_ASD = 7.9e-12
PAPER_ARM_LENGTH_M = 2.5e9
PAPER_CENTRAL_FREQ = 2.81e14
PAPER_TM_FKNEE = 4.0e-4
PAPER_OMS_FKNEE = 2.0e-3

EDGE_TRIM = 500
PSD_FMIN = 1.0e-4
PSD_FMAX = 1.0e-2
PERIODOGRAM_BLOCK_DAYS = 5
PERIODOGRAM_BLOCK_SIZE = int(round(PERIODOGRAM_BLOCK_DAYS * SECONDS_PER_DAY * INSTRUMENT_FS)) - 4
PERIODOGRAM_WINDOW = ("kaiser", 5.0)
CENTER_PERIOD_BLOCKS = True

PSPLINE_PARAMETRIC_MODEL = "OMS"
PSPLINE_N_ITER = 15000
PSPLINE_BURNIN = 1000
PSPLINE_THIN = 2
PSPLINE_N_KNOTS = 15
PSPLINE_SEED = 498

# Native Mohito's concentrated low-frequency power needs a stable starting
# state; this opt-in uses the sampler's existing mean_w interface, not new math.
NATIVE_PSPLINE_INITIAL_WEIGHTS = "log_periodogram"
NATIVE_QUICKTEST_N_ITER = 1000
NATIVE_QUICKTEST_BURNIN = 500

# The official NOISE-only study uses the combined model independently of the
# OMS baseline retained for the generated-noise reproduction and injection.
MOHITO_NOISE_PARAMETRIC_MODEL = "TM+OMS"

SOURCE_COMBINATION_MODE = "native_hz_assumed"
SOURCE_SEGMENT_SELECTION = "file_start"
SOURCE_SEGMENT_START_SECONDS = 0.0
SOURCE_AMPLITUDE_SCALE = 1.0

