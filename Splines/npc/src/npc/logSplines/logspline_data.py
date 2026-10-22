"""
Data container for the paper's log-spline PSD correction.

The sampler passes periodogram data, the parametric PSD baseline, the frequency
grid, and knot-placement settings through this object before constructing the
B-spline model. Keeping these values together makes it easier to see how the
paper's ingredients enter the nonparametric correction step.
"""


class LogSplineData:
    """
    Store inputs needed to build the fixed-knot B-spline correction.

    Parameters correspond to the paper's frequency-domain model: ``data`` is the
    periodogram or averaged periodogram, ``Spar`` is the parametric PSD, ``f`` is
    the Fourier-frequency grid, and the knot fields control the fixed knot
    allocation used before MCMC begins.
    """

    def __init__(
        self,
        data,
        Spar,
        n,
        n_knots,
        n_weights,
        degree,
        f,
        data_bin_edges,
        data_bin_weights,
        log_data,
        equidistant,
    ):
        # Frequency-domain observations used by the Whittle likelihood.
        self.data = data
        # Parametric PSD baseline; the spline correction is applied on top of it.
        self.Spar = Spar
        # MCMC length and spline dimensions chosen by the caller/notebook.
        self.n = n
        self.n_knots = n_knots
        self.degree = degree
        # Fourier frequencies where the PSD and B-spline basis are evaluated.
        self.f = f
        # Optional binning controls for allocating more knots in important regions.
        self.data_bin_edges = data_bin_edges
        self.data_bin_weights = data_bin_weights
        # Whether knot allocation uses log residuals or raw periodogram ratios.
        self.log_data = log_data
        self.equidistant = equidistant
        self.n_weights = n_weights
