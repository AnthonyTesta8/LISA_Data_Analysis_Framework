import numpy as np

from .sampler import MCMCResult, Sampler
from .input_test import input_test

"""
Public entry point for reproducing the paper's MCMC PSD estimates.

The notebooks call ``mcmc`` with a periodogram, a parametric PSD baseline, knot
settings, and MCMC controls. This function validates those inputs, builds the
sampler, runs the posterior chain, and returns the draws needed for the paper's
figures and error tables.
"""


def mcmc(
        per: np.ndarray,
        n: int,
        n_knots: int,
        burnin: int,
        Spar: np.ndarray = 1,
        degree: int = 3,
        f: np.ndarray = None,
        fs: float = None,
        blocked: bool = False,
        data_bin_edges: np.ndarray = None,
        data_bin_weights: np.ndarray = None,
        log_data: bool = False,
        equidistant: bool = False,
        thin: int = 1,
        amh: bool = False,
        cov_mat=np.nan,
        mean_w=None,
        num_iter_amh=1,
):
    """
    Run the nonparametric correction sampler.

    Workflow:
      1) Validate the periodogram, frequency grid, and spline controls.
      2) Build the fixed-knot spline correction around the parametric PSD.
      3) Run the paper's alternating MCMC updates for lambda, phi, and delta.
      4) Return burn-in/thinned posterior draws for plotting and diagnostics.
    """
    # Catch shape and option mismatches early; otherwise numerical MCMC errors
    # tend to appear much later and are harder to interpret in notebooks.
    input_test(
        per=per, n=n, n_knots=n_knots, burnin=burnin, Spar=Spar, degree=degree,
        f=f, fs=fs, blocked=blocked, data_bin_edges=data_bin_edges,
        data_bin_weights=data_bin_weights, log_data=log_data,
        equidistant=equidistant, thin=thin, amh=amh,
    )
    # The Sampler owns the periodogram averaging, spline construction, posterior
    # storage, and MCMC loop state.
    sampler = Sampler(
        per=per,
        n=n,
        n_knots=n_knots,
        burnin=burnin,
        Spar=Spar,
        degree=degree,
        f=f,
        fs=fs,
        blocked=blocked,
        data_bin_edges=data_bin_edges,
        data_bin_weights=data_bin_weights,
        log_data=log_data,
        equidistant=equidistant,
        thin=thin,
        amh=amh,
        cov_mat=cov_mat,
        mean_w=mean_w,
        num_iter_amh=num_iter_amh,
    )
    sampler.MCMCloop()
    # The result object keeps only the samples that the reproduction notebooks
    # use after burn-in and thinning.
    return MCMCResult(sampler=sampler)
