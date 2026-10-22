import numpy as np
from scipy.stats import gamma
from scipy.interpolate import BSpline

try:
    from skfda.misc.operators import LinearDifferentialOperator
    from skfda.misc.regularization import L2Regularization
    from skfda.representation import basis as skfda_basis
except ModuleNotFoundError:
    LinearDifferentialOperator = None
    L2Regularization = None
    skfda_basis = None

"""
Spline utilities for the nonparametric correction model in the paper.

The paper models the unknown correction to a parametric PSD with B-splines on
the log-spectrum scale, then regularizes the spline weights with a roughness
penalty. This module builds those basis and penalty matrices and samples the
hierarchical smoothing parameters used by the MCMC.
"""


def _augmented_knots(knots: np.ndarray, degree: int) -> np.ndarray:
    """
    Add repeated boundary knots for a clamped B-spline basis.

    This mirrors standard B-spline boundary handling and gives stable basis
    behavior at the first and last Fourier frequencies.
    """
    return np.concatenate(
        [
            np.repeat(knots[0], degree),
            knots,
            np.repeat(knots[-1], degree),
        ]
    )


def _scipy_basis_matrix(
    knots: np.ndarray,
    grid_points: np.ndarray,
    degree: int,
) -> np.ndarray:
    """
    Build the B-spline design matrix with SciPy when scikit-fda is unavailable.

    Each column is one spline basis function evaluated on the frequency grid.
    Multiplying this matrix by lambda gives the log nonparametric correction
    used in the paper's log-spline expansion.
    """
    knots_aug = _augmented_knots(knots, degree)
    return BSpline.design_matrix(
        grid_points, knots_aug, degree, extrapolate=False
    ).toarray()


def _scipy_penalty_matrix(
    knots: np.ndarray,
    degree: int,
    d: int,
) -> np.ndarray:
    """
    Numerically approximate the derivative roughness penalty matrix.

    This is the SciPy fallback for the paper's P matrix: integrate products of
    the d-th derivatives of the B-spline basis functions to penalize overly
    wiggly log-spectrum corrections.
    """
    knots_aug = _augmented_knots(knots, degree)
    n_basis = len(knots_aug) - degree - 1
    n_grid = max(1000, 80 * len(knots_aug))
    grid = np.linspace(knots[0], knots[-1], n_grid)
    values = np.empty((n_basis, n_grid))

    for idx in range(n_basis):
        coef = np.zeros(n_basis)
        coef[idx] = 1.0
        spline = BSpline(knots_aug, coef, degree, extrapolate=False)
        values[idx, :] = np.nan_to_num(spline.derivative(d)(grid))

    return np.trapezoid(
        values[:, None, :] * values[None, :, :], grid, axis=2
    )


def diffMatrix(k: int, d: int = 2) -> np.ndarray:
    """
    Generate a finite-difference matrix of order d.

    The paper's primary roughness control is derivative-based, but this helper
    keeps an equivalent discrete-difference option for linear-basis checks.

    :param k: number of weights
    :param d: order of the difference matrix
    :return: difference matrix
    """
    out = np.eye(k)
    for i in range(d):
        out = np.diff(out, axis=0)
    return out


def generate_basis_matrix(
    knots: np.ndarray,
    grid_points: np.ndarray,
    degree: int,
    normalised: bool = True,
) -> np.ndarray:  # slipper pspline psd
    """
    Generate the B-spline design matrix for the PSD correction.

    In the paper's notation, this is the matrix of basis functions used in the
    log-spline expansion. The sampler forms B(f)^T lambda on the frequency grid
    and adds it to log(Spar), producing the corrected log PSD.

    :param knots: knots vector
    :param grid_points: Grid points
    :param degree: Degree of the spline
    :param normalised: condition to normalize the basis functions
    :return: basis matrix
    """
    if skfda_basis is not None:
        basis = skfda_basis.BSplineBasis(knots=knots, order=degree + 1).to_basis()
        basis_matrix = basis.to_grid(grid_points).data_matrix.squeeze().T
    else:
        basis_matrix = _scipy_basis_matrix(
            knots=knots, grid_points=grid_points, degree=degree
        )

    if normalised:
        # normalize the basis functions
        knots_with_boundary = _augmented_knots(knots, degree)
        n_knots = len(knots_with_boundary)
        mid_to_end_knots = knots_with_boundary[degree + 1 :]
        start_to_mid_knots = knots_with_boundary[: (n_knots - degree - 1)]
        bs_int = (mid_to_end_knots - start_to_mid_knots) / (degree + 1)
        bs_int[bs_int == 0] = np.inf
        basis_matrix = basis_matrix / bs_int
    return basis_matrix


def panelty_linear(k: int, d: int) -> np.ndarray:
    """
    Generate a discrete penalty matrix for the linear-basis option.

    This is not the main path used in the paper figures, but it supports tests
    and checks that the smoothing prior behaves sensibly.

    :param k: number of weights
    :param d: difference matrix order
    :return: panelty matrix
    """
    # linear
    P = diffMatrix(k, d)
    P = np.matmul(np.transpose(P), P)
    return P


def panelty_mat(
    d: int,
    knots: np.ndarray,
    degree: int = 3,
    epsi: float = 1e-6,
    linear: bool = False,
    k: int = 0,
) -> np.ndarray:
    """
    Generate the spline roughness penalty matrix.

    This matrix is the P term in the Gaussian prior on lambda from the paper.
    It controls how strongly the MCMC discourages rough log-PSD corrections; a
    small ridge term is added so the matrix remains numerically invertible.

    :param d: order of the difference matrix
    :param knots: knots vector
    :param degree: degree of the spline
    :param epsi: small value to avoid singular matrix
    :return: panelty matrix
    """
    if linear:
        p=panelty_linear(k, d)
        return p + epsi * np.eye(p.shape[1])
    if skfda_basis is not None:
        basis = skfda_basis.BSplineBasis(knots=knots, order=degree + 1)
        regularization = L2Regularization(LinearDifferentialOperator(d))
        p = regularization.penalty_matrix(basis)
    else:
        p = _scipy_penalty_matrix(knots=knots, degree=degree, d=d)
    p / np.max(p)
    return p + epsi * np.eye(p.shape[1])


def update_phi(lam, P, delta, a_phi):
    """
    Sample phi from its conditional posterior.

    This is the Gibbs update for the spline roughness precision in the paper's
    hierarchical prior. Larger phi values penalize lambda^T P lambda more
    strongly, producing smoother nonparametric PSD corrections.

    Parameters:
    lam (array-like): Lambda vector.
    P (array-like): Panelty matrix.
    delta (float): delta.
    a_phi (float): Shape parameter for the gamma distribution.

    Returns:
    float: Updated phi value.
    """
    b_phi = 0.5 * np.matmul(np.transpose(lam), np.matmul(P, lam)) + delta
    return float(gamma.rvs(a=a_phi, scale=1 / b_phi))


def update_delta(phi, a_delta):
    """
    Sample delta from its conditional posterior.

    Delta is the hyperparameter above phi in the paper's smoothing hierarchy,
    allowing the data to adapt the roughness penalty strength during MCMC.

    Parameters:
    phi (float): phi.
    a_delta (float): Shape parameter for the gamma distribution.

    Returns:
    float: Updated delta value.
    """
    b_delta = phi + 1e-4
    return float(gamma.rvs(a=a_delta, scale=1 / b_delta))

def update_phi_delta(obj,ind):
    '''
    Gibbs-update the smoothing hierarchy after a lambda update.

    The MCMC alternates between Metropolis updates for lambda and closed-form
    gamma updates for phi and delta, matching the paper's posterior sampler.

    :param obj: object containing all the parameters
    :param ind: index
    :return: phi and delta
    '''
    obj.splineobj.phi[ind] = update_phi(
        lam=obj.splineobj.lam_mat[ind, :],
        P=obj.splineobj.P,
        delta=obj.splineobj.delta[ind - 1],
        a_phi=obj.splineobj.a_phi,
    )

    # sample delta
    obj.splineobj.delta[ind] = update_delta(
        phi=obj.splineobj.phi[ind], a_delta=obj.splineobj.a_delta
    )

