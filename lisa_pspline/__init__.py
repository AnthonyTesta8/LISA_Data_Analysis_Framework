"""Three independent LISA workflows with native-Hz data and explicit processing.

Instrument generation, spectral inference, and Mojito analysis are separate
subpackages. Import visualization explicitly when plotting is needed.
"""

from .instrument_noise import (
    LISANoiseGenerator, NoiseData, generate_lisa_instrument_noise,
    get_tm_model, get_oms_model, get_combined_tm_oms_model, get_tdi_transfer_functions,
)
from .spline_analysis import (
    BlockedPeriodogramResult, compute_blocked_periodograms,
    PSplineEstimator, PSplineResult, fit_pspline_psd,
)
from .mojito import (
    MojitoDataset, MojitoSegment, TimeSegment, MohitoNoiseData, load_mohito_noise,
    InjectionResult, discover_mohito_sources, discover_mohito_noise,
    inject_cross_dataset, inject_mohito_native, combine_mojito_native,
)

__version__ = "0.2.0"
__all__ = [
    "LISANoiseGenerator", "NoiseData", "generate_lisa_instrument_noise",
    "get_tm_model", "get_oms_model", "get_combined_tm_oms_model", "get_tdi_transfer_functions",
    "BlockedPeriodogramResult", "compute_blocked_periodograms",
    "PSplineEstimator", "PSplineResult", "fit_pspline_psd",
    "MojitoDataset", "MojitoSegment", "TimeSegment", "MohitoNoiseData", "load_mohito_noise",
    "InjectionResult", "discover_mohito_sources", "discover_mohito_noise",
    "inject_cross_dataset", "inject_mohito_native", "combine_mojito_native",
]
