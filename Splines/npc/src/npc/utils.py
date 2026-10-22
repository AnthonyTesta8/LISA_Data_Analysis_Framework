import numpy as np
from collections import namedtuple
from scipy.stats import median_abs_deviation

"""
Utility functions shared by the paper reproduction code.

The functions in this module are not the sampler itself. They support the
paper-level workflow by summarizing posterior draws, computing the integrated
absolute error metrics reported for the AR(4) and LISA examples, generating the
autoregressive spectra used in the simulation study, and maintaining the
adaptive Metropolis covariance estimate used by the sampler.
"""

def determinant(matrix, eps=1e-16):
    """Return a numerically protected log determinant for covariance terms."""
    det_val = np.linalg.det(matrix)
    det_val = max(det_val, eps)
    return np.log(det_val)


def inverse(matrix):
    """Use the pseudo-inverse so near-singular covariance matrices are handled."""
    return np.linalg.pinv(matrix)

def basic_summaries(parameter):
    """
    Return posterior mean, standard deviation, and a 95% credible interval.
    """
    mean_val = np.mean(parameter)
    std_val = np.std(parameter)
    ci_lower, ci_upper = np.percentile(parameter, [2.5, 97.5])
    return mean_val, std_val, ci_lower, ci_upper


def mad(x):
    """Median absolute deviation used to scale pointwise posterior PSD draws."""
    med_abs_dav = np.median(abs(x - np.median(x)))
    if med_abs_dav == 0:
        med_abs_dav = 1e-10
    return med_abs_dav


def uniformmax(sample):
    """Maximum standardized deviation used for simultaneous credible bands."""
    median = np.median(sample)
    mad1 = mad(sample)
    abs_deviation = np.abs(sample - median)

    normalized_deviation = abs_deviation / mad1
    max_deviation = np.nanmax(normalized_deviation)

    return max_deviation


def cent_series(series):
    """Center and scale a time series before periodogram-based experiments."""
    return ((series - np.mean(series)) / np.std(series))

def _const(a,b,n):
    return (a-b)/n

def _absdiff(a,b):
    return abs(a-b)

def compute_iae(psd, truepsd, upper, lower):  # note use PSD not log PSD
    """
    Integrated absolute error used in the paper's AR(4) simulation study.

    This is the numerical version of the IAE criterion in the paper: compare
    the estimated PSD to the true PSD on the frequency grid and approximate the
    integral by a grid-spacing multiplier.
    """
    return sum(_absdiff(psd,truepsd)) * _const(a=upper,b=lower,n=len(truepsd))

def compute_rel_iae(psd, truepsd, upper, lower):  # note use PSD not log PSD
    """
    Relative integrated absolute error used for LISA table comparisons.

    The LISA section reports relative error between a reconstructed PSD and a
    reference PSD; the normalizing denominator makes the value scale-free.
    """
    return sum(_absdiff(psd,truepsd))/sum(truepsd)

def compute_prop(u05, u95, truepsd):
    """Proportion of the true PSD covered by the posterior credible band."""
    v = []
    for x in range(len(u05)):
        if (truepsd[x] >= u05[x]) and (truepsd[x] <= u95[x]):
            v.append(1)
        else:
            v.append(0)
    return (np.mean(v))


def compute_ci(psds):
    """
    Build a simultaneous credible band for PSD curves.

    The plots in the paper compare the posterior median PSD with uncertainty
    bands. This helper forms a robust simultaneous band by inflating pointwise
    MAD values with a high quantile of the maximum standardized deviation.
    """
    CI = namedtuple('CI', ['u05', 'u95', 'med', 'label'])
    psd_help = np.apply_along_axis(uniformmax, 0, psds)
    psd_mad = median_abs_deviation(psds, axis=0)
    c_value = np.quantile(psd_help, 0.9)
    psd_med = np.median(psds, axis=0)
    psd_u95 = psd_med + c_value * psd_mad
    psd_u05 = psd_med - c_value * psd_mad
    return CI(u05=psd_u05, u95=psd_u95, med=psd_med, label='pypsd')


def ar1(n, a, sig):
    """Simulate an AR(1) time series for periodogram experiments."""
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = a * y[t-1] + np.random.normal(loc=0, scale=sig)
    return y

def ar2(n, a1, a2, sig):
    """Simulate an AR(2) time series for periodogram experiments."""
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = a1 * y[t-1] + a2 * y[t-2] + np.random.normal(loc=0, scale=sig)
    return y


def ar4(n, a1, a2, a3, a4, sig):
    """
    Simulate the AR(4) process used in the paper's validation example.

    The paper first demonstrates the nonparametric correction on a controlled
    autoregressive process where the true spectrum is available for IAE scoring.
    """
    y = np.zeros(n)
    for t in range(4, n):
        y[t] = a1 * y[t-1] + a2 * y[t-2] + a3 * y[t-3] + a4 * y[t-4] + np.random.normal(loc=0, scale=sig)
    return y


def s_ar1(a, sig2, f):
    """Closed-form AR(1) PSD used as a known truth in simulations."""
    return sig2 / (1 + a**2 - 2 * a * np.cos(2 * np.pi * f))


def s_ar4(a1, a2, a3, a4, sig2, f):
    """Closed-form AR(4) PSD corresponding to the simulated AR(4) series."""
    psd=sig2/(np.abs(1-a1*np.exp(1j*2*np.pi*f)-a2*np.exp(1j*4*np.pi*f)-a3*np.exp(1j*6*np.pi*f)-a4*np.exp(1j*8*np.pi*f)))**2
    return psd

def s_ar2(a1, a2, sig2, f):
    """Closed-form AR(2) PSD used for additional sampler checks."""
    return sig2 / (1 + a1**2 + a2**2 + 2 * a1 * (a2 - 1) * np.cos(2 * np.pi * f) - 2 * a2 * np.cos(4 * np.pi * f))

def updateCov(X, covObj=np.nan):
    """
    Online covariance update for the adaptive Metropolis proposal.

    The spline coefficients lambda are high-dimensional, so the adaptive
    proposal in the sampler uses the empirical covariance of previous lambda
    draws instead of a fixed one-dimensional random-walk scale.
    """
    if not isinstance(covObj, dict):  # np.isnan(covObj):
        covObj = {'mean': X, 'cov': np.nan, 'n': 1}
        return covObj

    covObj['n'] = covObj['n'] + 1

    X1 = np.asmatrix(covObj['mean'])
    X = np.asmatrix(X)

    if covObj['n'] == 2:
        covObj['mean'] = X1 / 2 + X / 2
        dX1 = X1 - covObj['mean']
        dX2 = np.subtract(X, covObj['mean'])
        dX1 = np.asmatrix(dX1)
        dX2 = np.asmatrix(dX2)
        covObj['cov'] = np.add(np.matmul(dX1.transpose(), dX1), np.matmul(dX2.transpose(), dX2))
        return covObj

    dx = X1 - X  # previous mean minus new X
    dx = np.asmatrix(dx)
    covObj['cov'] = covObj['cov'] * (covObj['n'] - 2) / (covObj['n'] - 1) + \
                    np.matmul(dx.transpose(), dx) / covObj['n']
    covObj['mean'] = X1 * (covObj['n'] - 1) / covObj['n'] + X / covObj['n']
    return covObj
