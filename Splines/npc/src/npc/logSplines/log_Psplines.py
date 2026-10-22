
import numpy as np

from .knot_allocation import knot_loc
from .utils import generate_basis_matrix, panelty_mat

"""
Object that builds the paper's penalized log-spline PSD correction.

The paper decomposes the log PSD into a parametric term plus a flexible
B-spline correction. This class constructs the fixed knots, evaluates the basis
on the frequency grid, builds the roughness penalty matrix, and allocates the
MCMC storage for lambda, phi, and delta.
"""


class logPsplines:
    """
    Penalized log-spline model attached to a periodogram data object.
    """

    def __init__(self, dataobj):
        """
        Initialize knots, basis functions, penalty matrix, and MCMC state.
        """
        # The paper fixes the knot vector before sampling. This call chooses the
        # requested knot strategy and returns knots on the physical frequency grid.
        self.knots = knot_loc(
            pdgrm=dataobj.data,
            Spar=dataobj.Spar,
            n_knots=dataobj.n_knots,
            degree=dataobj.degree,
            f=dataobj.f,
            data_bin_edges=dataobj.data_bin_edges,
            data_bin_weights=dataobj.data_bin_weights,
            log_data=dataobj.log_data,
            equidistant=dataobj.equidistant,
        )
        # Evaluate the B-spline basis on a grid with the same length as the
        # periodogram so lambda coefficients map directly to PSD frequencies.
        self.gridp = np.linspace(
            self.knots[0], self.knots[-1], len(dataobj.data)
        )
        self.splines = generate_basis_matrix(
            knots=self.knots, grid_points=self.gridp, degree=dataobj.degree
        )
        self.n_gridpoints, self.n_basis = self.splines.shape
        # P is the roughness penalty in the Gaussian prior on lambda.
        self.P = panelty_mat(
            d=1, knots=self.knots, degree=dataobj.degree, k=dataobj.n_weights,
        )
        # Initialize lambda from the normalized periodogram so the first PSD draw
        # starts near the observed spectral shape rather than at an arbitrary zero.
        lam = dataobj.data / np.sum(dataobj.data)
        lam = lam[
            np.round(np.linspace(0, len(lam) - 1, dataobj.n_weights)).astype(int)
        ]
        lam[lam == 0] = 1e-50
        # Store the full MCMC path for lambda and the reconstructed spline PSD.
        self.lam_mat = np.zeros((dataobj.n, dataobj.n_weights))
        self.lam_mat[0, :] = lam
        self.delta = np.zeros(dataobj.n)
        self.phi = np.zeros(dataobj.n)
        self.splines_mat = np.zeros(
            (dataobj.n, len(dataobj.data))
        )  # splines PSD
        self.delta[0] = 1
        self.phi[0] = 1
        # Hyperparameters match the gamma hierarchy used for the smoothing prior.
        self.a_phi = dataobj.n_weights / 2 + 1
        self.a_delta = 1 + 1e-4
        # Random-walk Metropolis tuning values for lambda updates.
        self.sigma = 1
        self.accept_frac = 0.4
