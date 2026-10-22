"""Validated, data-independent wrapper around the relocated local npc sampler."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
from threading import Lock
from typing import Any, Callable, Literal
import warnings

import numpy as np

from ..config import (
    NPC_SRC_DIR,
    PSPLINE_BURNIN,
    PSPLINE_N_ITER,
    PSPLINE_N_KNOTS,
    PSPLINE_PARAMETRIC_MODEL,
    PSPLINE_SEED,
    PSPLINE_THIN,
)
from ..noise_models import get_combined_tm_oms_model, get_oms_model, get_tm_model


# npc uses NumPy's legacy global RNG. Serializing wrapper calls preserves seed
# reproducibility; saving/restoring its state avoids consuming the caller's RNG.
_SAMPLER_LOCK = Lock()
ParametricModel = str | np.ndarray | Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class PSplineResult:
    """Posterior PSD summary, retained chains, and reproducibility information.

    ``psd_lower_5`` and ``psd_upper_95`` are the original notebook's 90% uniform
    credible band: ``npc.utils.compute_ci`` operates on log-PSD draws before
    exponentiation. They are not pointwise fifth/ninety-fifth percentiles.
    ``mcmc_chains["log_psd"]`` contains natural logarithms of PSD values.

    ``acceptance_rate`` is ``None`` because the local sampler's public result
    does not retain accepted/rejected proposal counts. Thinned coefficient
    changes cannot reconstruct that statistic reliably.
    """

    freq: np.ndarray
    psd_median: np.ndarray
    psd_lower_5: np.ndarray
    psd_upper_95: np.ndarray
    mcmc_chains: dict[str, np.ndarray]
    acceptance_rate: float | None
    parametric_psd: np.ndarray
    knots: np.ndarray
    metadata: dict[str, Any]
    reference_psd: np.ndarray | None = None
    relative_error: np.ndarray | None = None

    @property
    def log_draws(self) -> np.ndarray:
        """Retained natural-log PSD draws with shape (draws, frequencies)."""
        return self.mcmc_chains["log_psd"]

    @property
    def ci_lower(self) -> np.ndarray:
        """Lower boundary of the preserved 90% uniform credible band."""
        return self.psd_lower_5

    @property
    def ci_upper(self) -> np.ndarray:
        """Upper boundary of the preserved 90% uniform credible band."""
        return self.psd_upper_95

    @property
    def credible_interval(self) -> str:
        """Description of the interval, distinct from pointwise percentiles."""
        return self.metadata["credible_interval"]


def _load_local_sampler() -> tuple[Callable[..., Any], Callable[..., Any], Path]:
    """Import npc from this Project's relocated source tree, never a fallback."""
    src_dir = Path(NPC_SRC_DIR).resolve()
    module_file = src_dir / "npc" / "npcor" / "mcmc.py"
    if not module_file.is_file():
        raise FileNotFoundError(
            f"Local npc sampler not found at {module_file}. "
            "Keep Splines/npc/src inside the installed Project directory."
        )
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    importlib.invalidate_caches()
    try:
        module = importlib.import_module("npc.npcor.mcmc")
        utils = importlib.import_module("npc.utils")
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"Could not import the local npc sampler from {src_dir}: {exc}. "
            "Install Project/requirements.txt in this Python environment."
        ) from exc
    for imported in (module, utils):
        if not Path(imported.__file__).resolve().is_relative_to(src_dir):
            raise ImportError(
                f"An unrelated npc module is already loaded from {imported.__file__}. "
                "Restart Python and import lisa_pspline before any other npc package."
            )
    return module.mcmc, utils.compute_ci, src_dir


def _baseline(frequencies: np.ndarray, model: ParametricModel) -> tuple[np.ndarray, str]:
    """Resolve named paper curves or an explicitly supplied arbitrary PSD."""
    if isinstance(model, str):
        key = model.upper().replace(" ", "").replace("_", "").replace("-", "")
        models = {
            "OMS": (get_oms_model, "OMS"),
            "OMSONLY": (get_oms_model, "OMS"),
            "TM": (get_tm_model, "TM"),
            "TESTMASS": (get_tm_model, "TM"),
            "TESTMASSONLY": (get_tm_model, "TM"),
        }
        combined = {"BOTH", "TMOMS", "OMSTM", "TM+OMS", "COMBINED", "TOTAL"}
        if key in combined:
            evaluator, label = get_combined_tm_oms_model, "TM+OMS"
        elif key in models:
            evaluator, label = models[key]
        else:
            raise ValueError("parametric_model must be 'OMS', 'TM', 'TM+OMS', an array, or a callable.")
        values = evaluator(frequencies)
    elif callable(model):
        values, label = model(frequencies.copy()), "custom callable"
    else:
        values, label = model, "custom array"
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError("The parametric PSD must be real.")
    psd = np.asarray(raw, dtype=float)
    if psd.shape != frequencies.shape or not np.all(np.isfinite(psd)):
        raise ValueError("The parametric PSD must be finite and match the frequency vector shape.")
    if np.any(psd < 0):
        raise ValueError("The parametric PSD must be nonnegative.")
    # Exactly reproduce the notebook's protection at transfer-function zeros.
    return np.maximum(psd, np.finfo(float).tiny), label


def _resolve_initial_weights(
    initial_weights: np.ndarray | Literal["log_periodogram"] | None,
    frequencies: np.ndarray,
    periodogram_data: np.ndarray,
    parametric_psd: np.ndarray,
    n_knots: int,
) -> tuple[np.ndarray | None, str]:
    """Resolve an opt-in initial state using the unchanged local npc basis.

    The default leaves npc's original data-normalized initialization intact.
    A log-periodogram least-squares start can avoid huge initial log-PSD values
    when a few Fourier bins contain most of an injected source's power.
    """
    if initial_weights is None:
        return None, "npc_default_data_normalized"
    if isinstance(initial_weights, str):
        if initial_weights != "log_periodogram":
            raise ValueError("initial_weights must be None, an array, or 'log_periodogram'.")
        # Build the same basis, including its normalization, through the original
        # implementation. n=1 is sufficient because this object is only used to
        # evaluate the deterministic basis, not to run a preliminary chain.
        from npc.logSplines.logspline_data import LogSplineData
        from npc.logSplines.log_Psplines import logPsplines

        mean_per = np.mean(periodogram_data, axis=0) if periodogram_data.ndim == 2 else periodogram_data
        spline = logPsplines(
            LogSplineData(
                data=mean_per,
                Spar=parametric_psd,
                n=1,
                n_knots=n_knots,
                n_weights=n_knots + 2,
                degree=3,
                f=frequencies,
                data_bin_edges=None,
                data_bin_weights=None,
                log_data=False,
                equidistant=True,
            )
        )
        correction = np.log(np.maximum(mean_per, np.finfo(float).tiny)) - np.log(parametric_psd)
        # Match the original likelihood's excluded first/last frequency bins.
        weights = np.linalg.lstsq(spline.splines[1:-1], correction[1:-1], rcond=None)[0]
        label = "log_periodogram_least_squares_interior"
    else:
        if np.iscomplexobj(initial_weights):
            raise ValueError("initial_weights must be real.")
        weights = np.asarray(initial_weights, dtype=float)
        label = "supplied_spline_weights"
    if weights.shape != (n_knots + 2,) or not np.all(np.isfinite(weights)):
        raise ValueError(f"initial_weights must be a finite vector of shape ({n_knots + 2},).")
    return weights.copy(), label


def fit_pspline_psd(
    frequencies: np.ndarray,
    periodogram_data: np.ndarray,
    parametric_model: ParametricModel = PSPLINE_PARAMETRIC_MODEL,
    n_knots: int = PSPLINE_N_KNOTS,
    n_iter: int = PSPLINE_N_ITER,
    burnin: int = PSPLINE_BURNIN,
    thin: int = PSPLINE_THIN,
    seed: int = PSPLINE_SEED,
    initial_weights: np.ndarray | Literal["log_periodogram"] | None = None,
    *,
    reference_psd: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
) -> PSplineResult:
    """Fit the original npc correction to any valid 1-D or blocked periodogram.

    Parameters
    ----------
    frequencies : numpy.ndarray
        Finite, positive, strictly increasing, uniformly spaced Fourier
        frequency vector in Hz. The preserved npc basis assumes this spacing.
    periodogram_data : numpy.ndarray
        One spectrum of shape ``(n_frequencies,)`` or a block matrix of shape
        ``(n_blocks, n_frequencies)``. A 2-D input uses the blocked Whittle
        likelihood, retaining its block count; do not average blocks beforehand
        when that likelihood is intended. Values must be finite, nonnegative,
        and have positive total power.
    parametric_model : str, numpy.ndarray, or callable
        ``"OMS"``, ``"TM"``, or ``"TM+OMS"`` selects the notebook's paper-unit
        PSD. For input with a different physical scale, supply a same-length PSD
        array or a function of frequency in the input PSD's units. No input data
        or PSD units are converted by this function.
    n_knots : int
        Number of fixed logarithmically spaced knots, at least two.
    n_iter, burnin, thin : int
        Original npc iteration, discarded iteration, and thinning controls.
    seed : int
        NumPy seed from zero through ``2**32 - 1``. The caller's RNG state is
        restored after fitting. Other code using the global RNG concurrently
        should run in a separate process.
    initial_weights : numpy.ndarray, "log_periodogram", or None
        Optional cubic spline coefficient vector of length ``n_knots + 2``.
        ``None`` preserves npc's original initialization exactly.
        ``"log_periodogram"`` fits the initial log correction to the averaged
        periodogram using npc's original normalized basis and interior frequency
        bins. This can improve initialization for strong injected sources. The
        posterior, proposals, and all MCMC updates remain unchanged.
    reference_psd : numpy.ndarray, callable, or None
        Optional explicitly supplied finite, strictly positive reference on the
        same grid and in the same units as the input PSD. Enables the linear
        fractional difference ``(median - reference) / reference``. This is
        separate from the parametric component: a selected TM/OMS model is
        never implicitly treated as the true spectrum. Defaults to no error
        calculation. A supplied estimate is still an estimate, not known truth.

    Returns
    -------
    PSplineResult
        Exponentiated median and uniform 90% log-PSD band, retained parameter
        chains, fixed knots, and settings. Acceptance rate is unavailable.

    Notes
    -----
    The local sampler's MCMC updates, default cubic degree, knot placement,
    interior-bin likelihood mask, and ``compute_ci`` calculation are unchanged.
    Short chains are useful for checking execution and are not convergence
    evidence. The underlying implementation evaluates its spline basis on a
    linear grid between the supplied frequency endpoints, as in the notebook;
    nonuniform frequency grids are rejected rather than silently mislabelled.
    """
    raw_freq = np.asarray(frequencies)
    raw_per = np.asarray(periodogram_data)
    if np.iscomplexobj(raw_freq) or np.iscomplexobj(raw_per):
        raise ValueError("frequencies and periodogram_data must be real.")
    freq = np.asarray(raw_freq, dtype=float)
    per = np.asarray(raw_per, dtype=float)
    if freq.ndim != 1 or freq.size < 3:
        raise ValueError("frequencies must be a one-dimensional vector with at least three bins.")
    if not np.all(np.isfinite(freq)) or np.any(freq <= 0) or np.any(np.diff(freq) <= 0):
        raise ValueError("frequencies must be finite, positive, and strictly increasing.")
    spacing = np.diff(freq)
    rounding_tolerance = 32 * np.finfo(float).eps * np.max(np.abs(freq))
    if not np.allclose(spacing, spacing[0], rtol=1e-7, atol=rounding_tolerance):
        raise ValueError(
            "frequencies must be uniformly spaced: the preserved local npc "
            "sampler evaluates its spline basis on a linear frequency grid."
        )
    if per.ndim not in (1, 2) or per.size == 0 or per.shape[-1] != freq.size:
        raise ValueError("periodogram_data must have shape (n_freq,) or (n_blocks, n_freq).")
    if not np.all(np.isfinite(per)) or np.any(per < 0) or not np.any(per > 0):
        raise ValueError("periodogram_data must be finite, nonnegative, and have positive total power.")
    for name, value, minimum in (
        ("n_knots", n_knots, 2),
        ("n_iter", n_iter, 1),
        ("burnin", burnin, 0),
        ("thin", thin, 1),
        ("seed", seed, 0),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if burnin >= n_iter:
        raise ValueError("burnin must be smaller than n_iter.")
    if seed >= 2**32:
        raise ValueError("seed must be smaller than 2**32.")

    parametric_psd, label = _baseline(freq, parametric_model)
    reference = None
    if reference_psd is not None:
        reference_raw = np.asarray(reference_psd(freq.copy()) if callable(reference_psd) else reference_psd)
        if np.iscomplexobj(reference_raw):
            raise ValueError("reference_psd must be real.")
        reference = np.asarray(reference_raw, dtype=float)
        if reference.shape != freq.shape or not np.all(np.isfinite(reference)) or np.any(reference <= 0):
            raise ValueError("reference_psd must be finite, strictly positive, and match the frequency vector shape.")
        reference = reference.copy()
    blocked = per.ndim == 2
    with _SAMPLER_LOCK:
        mcmc, compute_ci, src_dir = _load_local_sampler()
        resolved_weights, initialization = _resolve_initial_weights(
            initial_weights, freq, per, parametric_psd, int(n_knots)
        )
        initialization_kwargs = {}
        if resolved_weights is not None:
            # npc's existing public warm-start path assigns mean_w when a
            # covariance is supplied. With amh=False, the covariance is unused
            # by the original coordinate-wise Metropolis updates.
            initialization_kwargs = {
                "mean_w": resolved_weights,
                "cov_mat": np.eye(int(n_knots) + 2),
                "amh": False,
            }
        previous_rng_state = np.random.get_state()
        try:
            np.random.seed(int(seed))
            # Rejected proposals can temporarily overflow the log likelihood.
            # Keep suppression local, matching the notebook without changing
            # the warning configuration for the rest of the process.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = mcmc(
                    n=int(n_iter),
                    f=freq,
                    per=per,
                    burnin=int(burnin),
                    Spar=parametric_psd,
                    n_knots=int(n_knots),
                    blocked=blocked,
                    thin=int(thin),
                    equidistant=True,
                    **initialization_kwargs,
                )
        finally:
            np.random.set_state(previous_rng_state)

    log_draws = np.array(result.noise_psd, copy=True)
    if log_draws.ndim != 2 or log_draws.shape[1] != freq.size or not np.all(np.isfinite(log_draws)):
        raise RuntimeError("The local npc sampler returned invalid log-PSD draws.")
    log_ci = compute_ci(log_draws)
    with np.errstate(over="ignore", invalid="ignore"):
        lower = np.exp(log_ci.u05)
        median = np.exp(log_ci.med)
        upper = np.exp(log_ci.u95)
    if not all(np.all(np.isfinite(values)) for values in (lower, median, upper)):
        raise RuntimeError("The posterior PSD summary overflowed; inspect input scale and sampler settings.")
    chains = {
        "log_psd": log_draws,
        "phi": np.array(result.phi, copy=True),
        "delta": np.array(result.delta, copy=True),
        "lambda": np.array(result.lambda_matrix, copy=True),
        "log_likelihood": np.array(result.loglikelihood, copy=True),
        "log_prior": np.array(result.logpriorsum, copy=True),
        "log_posterior": np.array(result.logpost, copy=True),
        "log_spline_correction": np.array(result.splines_psd, copy=True),
        "iteration": np.array(result.iter_ix, copy=True),
    }
    return PSplineResult(
        freq=freq.copy(),
        psd_median=median,
        psd_lower_5=lower,
        psd_upper_95=upper,
        mcmc_chains=chains,
        acceptance_rate=None,
        parametric_psd=parametric_psd,
        knots=np.array(result.knots, copy=True),
        metadata={
            "parametric_model": label,
            "n_knots": int(n_knots),
            "n_iter": int(n_iter),
            "burnin": int(burnin),
            "thin": int(thin),
            "seed": int(seed),
            "initialization": initialization,
            "initial_weights": None if resolved_weights is None else resolved_weights.tolist(),
            "blocked": blocked,
            "n_blocks": per.shape[0] if blocked else 1,
            "n_kept": int(result.n_kept),
            "credible_interval": "npc.compute_ci 90% uniform band on log PSD, exponentiated",
            "credible_interval_level": 0.9,
            "credible_interval_kind": "uniform",
            "relative_error_definition": None if reference is None else "(psd_median - reference_psd) / reference_psd",
            "relative_error_units": None if reference is None else "dimensionless fraction",
            "acceptance_rate_note": "npc.MCMCResult does not retain proposal acceptance counts",
            "npc_source": str(src_dir),
        },
        reference_psd=reference,
        relative_error=None if reference is None else (median - reference) / reference,
    )


@dataclass(frozen=True)
class PSplineEstimator:
    """Reusable fit settings delegating to the original functional estimator.

    The class introduces no new numerical algorithm. Use the entire block
    matrix in :meth:`fit` so the preserved sampler averages internally and
    retains the block count ``J`` in its Whittle likelihood. A mean periodogram
    alone is treated as one spectrum, with ``J=1``.

    ``parametric_model`` may be TM, OMS, TM+OMS, or an explicitly supplied array
    or callable in the data's own PSD units. The named models require the native
    carrier-frequency convention; no input normalization is performed here.
    """

    parametric_model: ParametricModel = PSPLINE_PARAMETRIC_MODEL
    n_knots: int = PSPLINE_N_KNOTS
    n_iter: int = PSPLINE_N_ITER
    burnin: int = PSPLINE_BURNIN
    thin: int = PSPLINE_THIN
    seed: int = PSPLINE_SEED
    initial_weights: np.ndarray | Literal["log_periodogram"] | None = None

    def fit(
        self,
        frequencies: np.ndarray,
        periodogram_data: np.ndarray,
        *,
        parametric_model: ParametricModel | None = None,
        reference_psd: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> PSplineResult:
        """Fit spectra using these settings and an optional explicit reference.

        A per-call ``parametric_model`` overrides the configured component.
        Relative error is absent unless ``reference_psd`` is explicitly passed.
        Short runs demonstrate execution only, not statistical convergence.
        """
        return fit_pspline_psd(
            frequencies,
            periodogram_data,
            parametric_model=self.parametric_model if parametric_model is None else parametric_model,
            n_knots=self.n_knots,
            n_iter=self.n_iter,
            burnin=self.burnin,
            thin=self.thin,
            seed=self.seed,
            initial_weights=self.initial_weights,
            reference_psd=reference_psd,
        )
