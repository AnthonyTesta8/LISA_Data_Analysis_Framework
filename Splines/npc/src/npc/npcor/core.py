import numpy as np
from scipy.stats import gamma

"""
Core posterior calculations for the nonparametric correction sampler.

This module is the direct bridge between the paper's statistical model and the
MCMC code: it builds the log-PSD correction, evaluates the Whittle likelihood,
evaluates the smoothing-prior hierarchy, and combines them into the posterior
used by the lambda Metropolis updates.
"""


#psd functions:
def dens(lam: np.ndarray, splines: np.ndarray) -> np.ndarray:
    """
    Evaluate the spline expansion B(f)^T lambda on the frequency grid.

    In the paper this term is the flexible log-scale correction applied to the
    parametric PSD. It is kept separate from Spar so the code can plot the
    correction and the full reconstructed PSD independently.

    :param lam: lambda
    :param splines: Splines
    :return: log density
    """
    return np.sum(lam[:, None] * splines, axis=0)



def psd(
    Snpar: np.ndarray, Spar: np.ndarray ) -> np.ndarray:
    """
    Combine nonparametric correction with the parametric PSD on the log scale.

    The paper's model multiplies the parametric PSD by a nonparametric
    correction. On the log scale this is addition: log(S) = log(Spar) + Snpar.
    """
    S = Snpar + np.log(Spar)
    return S

def log_noise_psd(lam, splines, Spar):
    """
    Return both the spline-only correction and the full log noise PSD.

    The sampler needs the full log PSD for the Whittle likelihood, while the
    notebooks also plot the nonparametric correction itself.
    """
    splines_psd = dens(
        lam=lam,
        splines=splines,
    )
    npsd = psd(
        Snpar=splines_psd,
        Spar=Spar,
    )
    if any(np.isnan(splines_psd)):
        raise ValueError("log spline PSD is nan")
    if any(np.isnan(npsd)):
        raise ValueError("log noise PSD is nan")

    return splines_psd, npsd



#priors:


def lamb_lprior(lam: np.ndarray, phi: float, P: np.ndarray, k: int) -> float:
    """
    Log prior for lambda under the paper's penalized Gaussian spline prior.

    The quadratic form lambda^T P lambda is the roughness penalty; phi is its
    precision. This is what keeps the spline correction smooth unless the data
    support additional structure.
    """
    res=k * np.log(phi) / 2 - phi * np.matmul(np.transpose(lam), np.matmul(P, lam)) / 2
    if np.isnan(res):
        raise ValueError("lambda log prior is nan")
    return res


def phi_lprior(phi: float, delta: float) -> float:
    """Log prior for the smoothing precision phi in the hierarchy."""
    res=gamma.logpdf(phi, a=1, scale=1 / delta)
    if np.isnan(res):
        raise ValueError("phi log prior is nan")
    return res


def delta_lprior(delta: float) -> float:
    """Log prior for the hyperparameter delta above phi."""
    res=gamma.logpdf(delta, a=1e-4, scale=1 / 1e-4)
    if np.isnan(res):
        raise ValueError("delta log prior is nan")
    return res


def prior_sum(lam, phi, delta, P, k):
    '''
    Sum the log priors in the paper's smoothing hierarchy.

    The posterior used for lambda updates contains the Whittle likelihood plus
    these lambda, phi, and delta prior terms.

    :param lam: lambda
    :param phi: phi
    :param delta: delta
    :param P: Panelty matrix
    :param k: number of weights
    :return: prior sum of splines
    '''
    return lamb_lprior(
            lam=lam,
            phi=phi,
            P=P,
            k=k,
        )+ phi_lprior(
            phi=phi,
            delta=delta,
        )+ delta_lprior(
            delta=delta
        )




#loglikelihood and logposterior
def loglike(pdgrm, logpsd):
    """
    Whittle log-likelihood for periodogram ordinates.

    The expression is the frequency-domain likelihood used in the paper. The
    blocked case is handled outside this function by averaging periodograms and
    multiplying by the number of blocks.
    """
    lnlike = -1 * np.sum(logpsd + np.exp(np.log(pdgrm) - logpsd))
    return lnlike


def llike_cal(obj, npsdT):
    """
    Evaluate the Whittle likelihood on the retained interior frequencies.

    The first and last frequencies are masked in the sampler for numerical and
    boundary-stability reasons; ``obj.J`` applies the blocked Whittle scaling.
    """
    lnlike = loglike(pdgrm=obj.per[obj.mask], logpsd=npsdT[obj.mask])
    if np.isnan(lnlike):
        raise ValueError("log likelihood is nan")
    return obj.J*lnlike

def logpost(loglike, logpri):
    """Combine log likelihood and log prior into the MCMC target."""
    return loglike + logpri


def post_calc(obj,lam,i):
    """
    Calculate spline correction, log PSD, likelihood, prior, and posterior.

    This is called for the current lambda and proposed lambda during Metropolis
    updates, so it is the central objective function for the sampler.
    """
    #sp_psd_T, npsdT = log_noise_psd(lam=lam, splines=obj.splineobj.splines.T, Spar=obj.Spar[i,:])
    sp_psd_T, npsdT = log_noise_psd(lam=lam, splines=obj.splineobj.splines.T, Spar=obj.Spar)
    loglikelihood = llike_cal(obj, npsdT=npsdT)
    logpriorsum=prior_sum(lam=lam, phi=obj.splineobj.phi[i], delta=obj.splineobj.delta[i], P=obj.splineobj.P, k=obj.n_weights)
    lposterior=logpost(loglike=loglikelihood, logpri=logpriorsum)
    return sp_psd_T,npsdT,loglikelihood,logpriorsum,lposterior

