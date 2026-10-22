import numpy as np
from .core import post_calc
from scipy.stats import multivariate_normal
from npc.utils import updateCov

"""
Metropolis updates for the spline coefficient vector lambda.

Lambda controls the B-spline correction to the parametric PSD. The paper's
sampler updates these coefficients by Metropolis steps because their posterior
does not have a closed-form conditional distribution, unlike phi and delta.
"""


def sigmaupdate(accept_frac: float, sigma: float) -> float:
    """
    Adapt the scalar random-walk scale toward a reasonable acceptance range.

    This tuning is used by the coordinate-wise Metropolis path. It changes only
    the proposal width, not the posterior target from the paper.
    """
    if accept_frac < 0.30:
        sigma *= 0.90
    elif accept_frac > 0.50:
        sigma *= 1.10
    return sigma

def lambda_loop(obj,i):
    """
    Coordinate-wise Metropolis sweep over lambda.

    Each coefficient is perturbed in random order and accepted according to the
    change in the Whittle-plus-prior posterior calculated in ``post_calc``.
    """
    lam = obj.splineobj.lam_mat[i, :] #assuming the i is the previous index
    accept_count = 0
    aux = np.arange(0, obj.n_weights)
    np.random.shuffle(aux)
    for sth in range(0, len(lam)):
        logu = np.log(np.random.rand())
        pos = aux[sth]
        z = np.random.normal()
        lam_p = lam[pos]

        _, _,_,_,ftheta = post_calc(obj,lam=lam,i=i)

        lam[pos] = lam_p + obj.splineobj.sigma * z#lambda star
        _, _,_,_,ftheta_star = post_calc(obj,lam=lam,i=i)

        fac = ftheta_star - ftheta

        if np.isnan(fac):
            fac = -1e9

        if logu <= fac:
            accept_count += 1
        else:
            # Reject update
            lam[pos] = lam_p

    accept_frac = accept_count / obj.n_weights
    return lam, accept_frac

def update_lambda_mh(obj,i):
    """
    Update lambda with the scalar random-walk Metropolis proposal.
    """
    obj.splineobj.sigma = sigmaupdate(
        accept_frac=obj.splineobj.accept_frac, sigma=obj.splineobj.sigma
    )
    (
        obj.splineobj.lam_mat[i, :],
        obj.splineobj.accept_frac,
    ) = lambda_loop(obj, i=i-1)

def get_lamstar(obj,lam,i):
        """
        Draw a multivariate proposal for adaptive Metropolis-Hastings.

        Early iterations use a small diagonal covariance for stability. Later
        iterations mostly use the empirical covariance of previous lambda draws,
        which helps proposal moves follow posterior correlation among spline
        coefficients.
        """
        if obj.splineobj.usercov and (i < 50):
            return multivariate_normal.rvs(mean=lam, cov=obj.splineobj.const*obj.splineobj.covobj['cov'], size=1)

        u=np.random.rand()
        if  (i <= 50*obj.n_weights) or (u<0.05):
             return multivariate_normal.rvs(mean=lam, cov=obj.splineobj.Ik , size=1)
        return multivariate_normal.rvs(mean=lam, cov=obj.splineobj.const*obj.splineobj.covobj['cov'], size=1)

def lambda_amh_loop(obj,i):
    """
    Single adaptive Metropolis-Hastings update for the full lambda vector.

    This proposes all spline coefficients at once and accepts or rejects the
    vector using the same posterior ratio as the coordinate-wise sampler.
    """
    lam = obj.splineobj.lam_mat[i, :] #assuming the i is the previous index
    _, _, _, _, ftheta = post_calc(obj, lam=lam, i=i)
    lam_star=get_lamstar(obj,lam,i)
    _, _, _, _, ftheta_star = post_calc(obj, lam=lam_star, i=i)
    logu = np.log(np.random.rand())
    fac = ftheta_star - ftheta
    if np.isnan(fac):
        fac = -1e9
    if logu <= fac:
        return lam_star
    return lam


def update_lambda_amh(obj, i, epsilon=1e-11, adaptation_delay=100, adapt_every=10):
    """
    Update lambda and refresh the empirical covariance estimate.

    The covariance update supports the adaptive proposal used for longer paper
    runs where posterior correlation among spline weights matters.
    """
    obj.splineobj.lam_mat[i, :]=lambda_amh_loop(obj, i=i-1)
    obj.splineobj.covobj=updateCov(X=obj.splineobj.lam_mat[i, :], covObj=obj.splineobj.covobj)
    #if (i > adaptation_delay) and (i % adapt_every == 0):
    #    samples_so_far = obj.splineobj.lam_mat[:i + 1, :]
    #    cov_emp = np.cov(samples_so_far, rowvar=False)
    #    obj.splineobj.covobj = cov_emp + epsilon * np.eye(obj.n_weights)



def update_lambda(obj,i):
    """Dispatch to the lambda proposal selected by the notebook or caller."""
    if obj.amh:
        update_lambda_amh(obj,i)
    else:
        update_lambda_mh(obj, i)
