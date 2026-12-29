"""Choose the next hexamine run for the nucleation limit (#360).

Extends the growth ranking of ``hexamine_m6.design_experiments`` with
correlated concentration errors, the paper's metastable zone as a feasibility
limit, and a forecast of how far a run would lower the limit on nucleation.
Run with ``python -m examples.pat.hexamine_design --seed lognormal``; see
``examples/pat/hexamine/README.md``.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2

from PharmaPy.Records import CalibrationRecord
from PharmaPy.StatsModule import ParameterProfile
from PharmaPy.jac_module import numerical_jac_central

from . import hexamine_m6 as case_model

# Rise of the profile objective that defines a nominal 95 % limit on one
# parameter: half the 0.95 quantile of chi-square with one degree of freedom.
NOMINAL_95_RISE = 0.5 * float(chi2.ppf(0.95, 1))  # [-], 1.92

# Scan of sieved-seed plans with one final size sample. The paper's own runs
# cover 1 and 3 g of seed and 0.2 and 0.3 C/min (Tables 2 and S3). The other
# rates are those of hexamine_m6.CANDIDATE_PLANS, which Fig. 10 shows the vessel
# can reach. 0.5 and 2 g, and 3 g of sieved seed, are design assumptions.
SCAN_SEED_MASSES = (0.0005, 0.001, 0.002, 0.003)  # [kg]
SCAN_COOLING_RATES = (0.15, 0.20, 0.30, 0.40, 0.45)  # [C/min]
SCAN_SEEDING_C = 40.0  # [C], seeding temperature of runs A to D
SCAN_RAMP_START_MIN = 35.0  # [min], hold before cooling as in CANDIDATE_PLANS
GRAMS_PER_KILOGRAM = 1000.0  # [g/kg], exact mass conversion

# Nucleation rates at which limit_forecast evaluates the model. Design choice:
# they span every limit of the two published records (4.6 and 4.9 for
# independent errors, up to 5.1 for correlated ones) with and without a new run.
LIMIT_GRID_LOG10_J = (4.2, 4.4, 4.6, 4.8, 5.0, 5.2, 5.4)  # [log10(1/m**3/s)]

# Relative step at which refit_at_limit stops. Design choice: about 1e-4 in g,
# whose standard error is 0.14 or more. SciPy's default of 1e-8 is below the noise of
# the finite-difference derivatives: it doubles the simulations and returns the
# same growth law.
REFIT_XTOL = 1.0e-5  # [-]


def ar1_covariance(sigma: float, count: int, correlation: float) -> np.ndarray:
    """Covariance of equally spaced samples with first-order autoregressive errors.

    Parameters
    ----------
    sigma : float
        Standard deviation of one sample [observation unit], positive.
    count : int
        Number of samples [-], at least one.
    correlation : float
        Correlation of two adjacent samples [-], in ``[0, 1)``.

    Returns
    -------
    numpy.ndarray
        ``sigma**2 * correlation**|i - j|`` [observation unit squared], shape
        ``(count, count)``. A correlation of zero gives ``sigma**2`` on the
        diagonal and exact zeros elsewhere.

    Raises
    ------
    ValueError
        If ``sigma``, ``count`` or ``correlation`` is outside its range.
    """
    if not (np.isfinite(sigma) and sigma > 0.0):
        raise ValueError(f"sigma must be positive and finite; got {sigma!r}.")
    if int(count) != count or count < 1:
        raise ValueError(f"count must be a positive integer; got {count!r}.")
    if not 0.0 <= correlation < 1.0:
        raise ValueError(f"correlation must be in [0, 1); got {correlation!r}.")
    index = np.arange(int(count))
    lags = np.abs(np.subtract.outer(index, index)).astype(float)  # [-]
    return float(sigma) ** 2 * float(correlation) ** lags


def observation_covariance(
    n_concentration: int, n_size: int, correlation: float
) -> np.ndarray:
    """Covariance of one run's observations: concentration samples, then sizes.

    Parameters
    ----------
    n_concentration : int
        Number of 5-min concentration samples [-], at least one.
    n_size : int
        Number of size samples [-], zero or more.
    correlation : float
        Correlation of adjacent concentration samples [-], in ``[0, 1)``.

    Returns
    -------
    numpy.ndarray
        Block matrix of shape ``(n_concentration + n_size,) * 2``: an
        autoregressive concentration block [(kg/kg)**2] with
        ``SIGMA_CONCENTRATION``, then independent sizes [um**2] with
        ``SIGMA_SIZE``.

    Raises
    ------
    ValueError
        If a count or the correlation is outside its range.
    """
    if int(n_size) != n_size or n_size < 0:
        raise ValueError(f"n_size must be a non-negative integer; got {n_size!r}.")
    concentration = ar1_covariance(
        case_model.SIGMA_CONCENTRATION, n_concentration, correlation
    )  # [(kg/kg)**2]
    count = concentration.shape[0]
    total = count + int(n_size)
    covariance = np.zeros((total, total))
    covariance[:count, :count] = concentration
    covariance[count:, count:] = (
        np.eye(int(n_size)) * case_model.SIGMA_SIZE ** 2
    )  # [um**2]
    return covariance


def fisher_information(sensitivities: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Information of one set of observations on the parameters.

    Parameters
    ----------
    sensitivities : numpy.ndarray
        Derivatives of the observations [observation unit / parameter unit],
        shape ``(n_obs, n_par)``.
    covariance : numpy.ndarray
        Observation covariance [observation unit squared], shape
        ``(n_obs, n_obs)``.

    Returns
    -------
    numpy.ndarray
        ``J.T @ inv(C) @ J`` [1 / (p_i * p_j)], shape ``(n_par, n_par)``.

    Raises
    ------
    ValueError
        If the shapes do not agree.
    """
    rows = np.asarray(sensitivities, dtype=float)
    noise = np.asarray(covariance, dtype=float)
    if rows.ndim != 2 or noise.shape != (rows.shape[0], rows.shape[0]):
        raise ValueError(
            f"Expected sensitivities (n_obs, n_par) and covariance (n_obs, n_obs); "
            f"got {rows.shape} and {noise.shape}."
        )
    information = rows.T @ np.linalg.solve(noise, rows)
    return 0.5 * (information + information.T)


def _log_determinant(information: np.ndarray) -> float:
    """Log-determinant of a symmetric positive-definite information matrix.

    Parameters
    ----------
    information : numpy.ndarray
        Information [1 / (p_i * p_j)], shape ``(n_par, n_par)``, symmetric as
        returned by ``fisher_information``; only the lower triangle is read.

    Returns
    -------
    float
        ``log(det(information))`` [-].

    Raises
    ------
    ValueError
        If the matrix is not positive definite.
    """
    try:
        factor = np.linalg.cholesky(np.asarray(information, dtype=float))
    except np.linalg.LinAlgError as error:
        raise ValueError("The information matrices must be positive definite.") from error
    return 2.0 * float(np.sum(np.log(np.diag(factor))))


def information_gain(baseline: np.ndarray, added: np.ndarray) -> float:
    """Log-determinant gain of adding one run to the fitted runs.

    Parameters
    ----------
    baseline : numpy.ndarray
        Information of the fitted runs [1 / (p_i * p_j)], shape
        ``(n_par, n_par)``.
    added : numpy.ndarray
        Information of the candidate run, same units and shape.

    Returns
    -------
    float
        ``log(det(baseline + added) / det(baseline))`` [-], the quantity
        ``rank_experiments`` reports as ``log_information_gain``.

    Raises
    ------
    ValueError
        If ``baseline`` or ``baseline + added`` is not positive definite.
    """
    before = np.asarray(baseline, dtype=float)
    return _log_determinant(before + np.asarray(added, dtype=float)) - _log_determinant(
        before
    )


def limit_cost_rise(
    shift: np.ndarray,
    sensitivities: np.ndarray,
    covariance: np.ndarray,
    baseline_information: np.ndarray,
) -> float:
    """Forecast how much one new run adds to the profile objective at a limit.

    Parameters
    ----------
    shift : numpy.ndarray
        Predicted observations of the run with the profiled parameter at its
        limit minus those at the accepted fit [observation unit], shape
        ``(n_obs,)``.
    sensitivities : numpy.ndarray
        Derivatives of the run's observations with respect to the parameters
        that stay free [observation unit / parameter unit], shape
        ``(n_obs, n_free)``.
    covariance : numpy.ndarray
        Observation covariance of the run [observation unit squared], shape
        ``(n_obs, n_obs)``.
    baseline_information : numpy.ndarray
        Information of the fitted runs on the free parameters for the stated
        uncertainties [1 / (p_i * p_j)], shape ``(n_free, n_free)``.

    Returns
    -------
    float
        Expected rise of the objective (half the weighted sum of squares) at
        the limit [-]. The limit itself sits at a rise of ``NOMINAL_95_RISE``.

    Notes
    -----
    The new run is taken to follow the accepted fit. With the profiled
    parameter held at its limit the model misses the run by ``d = shift`` and
    may move the free parameters by ``delta``, which the fitted runs resist
    with ``delta.T @ B @ delta / 2``. Minimizing
    ``(d + J delta).T inv(C) (d + J delta) / 2 + delta.T B delta / 2`` gives
    ``(d.T inv(C) d - b.T inv(B + J.T inv(C) J) b) / 2`` with
    ``b = J.T inv(C) d``. It is a first-order forecast: the sensitivities are
    those at the accepted fit.
    """
    difference = np.asarray(shift, dtype=float)
    rows = np.asarray(sensitivities, dtype=float)
    noise = np.asarray(covariance, dtype=float)
    weighted = np.linalg.solve(noise, difference)  # [1 / observation unit]
    slope = rows.T @ weighted  # [1 / parameter unit]
    pooled = np.asarray(baseline_information, dtype=float) + fisher_information(rows, noise)
    absorbed = slope @ np.linalg.solve(pooled, slope)  # [-]
    return float(0.5 * (difference @ weighted - absorbed))


def refitted_objective(
    misses: Sequence[np.ndarray],
    sensitivities: Sequence[np.ndarray],
    covariances: Sequence[np.ndarray],
) -> tuple[float, np.ndarray]:
    """Lowest objective the free parameters can reach, to first order.

    Parameters
    ----------
    misses : sequence of numpy.ndarray
        Predicted minus observed values of each run [observation unit], shape
        ``(n_obs,)`` each.
    sensitivities : sequence of numpy.ndarray
        Derivatives of each run's predictions with respect to the free
        parameters [observation unit / parameter unit], shape
        ``(n_obs, n_free)`` each.
    covariances : sequence of numpy.ndarray
        Observation covariance of each run [observation unit squared], shape
        ``(n_obs, n_obs)`` each.

    Returns
    -------
    objective : float
        Half the weighted sum of squares after the move [-].
    move : numpy.ndarray
        Change of the free parameters that reaches it [parameter unit], shape
        ``(n_free,)``.
    """
    objective = 0.0  # [-]
    slope = 0.0  # [1 / parameter unit]
    information = 0.0  # [1 / (p_i * p_j)]
    for miss, rows, noise in zip(misses, sensitivities, covariances):
        weighted = np.linalg.solve(noise, miss)  # [1 / observation unit]
        objective += 0.5 * float(miss @ weighted)
        slope = slope + rows.T @ weighted
        information = information + fisher_information(rows, noise)
    move = -np.linalg.solve(information, slope)
    return objective + 0.5 * float(slope @ move), move


def peak_undercooling(
    ratio: np.ndarray,
    temperature_c: np.ndarray,
    solubility: case_model.SolubilityRecovery,
) -> float:
    """Largest undercooling along a run.

    Parameters
    ----------
    ratio : numpy.ndarray
        Dissolved hexamine per ethanol [kg/kg], shape ``(n_times,)``.
    temperature_c : numpy.ndarray
        Slurry temperature [C], shape ``(n_times,)``.
    solubility : hexamine_m6.SolubilityRecovery
        Working solubility curve of the case.

    Returns
    -------
    float
        Maximum of saturation temperature minus slurry temperature [K].

    Raises
    ------
    ValueError
        If a ratio is not finite or lies below the working solubility curve.
    """
    with np.errstate(invalid="ignore"):  # a ratio below the curve gives NaN
        saturation_c = solubility.saturation_temperature_c(ratio)  # [C]
    if not np.all(np.isfinite(saturation_c)):
        raise ValueError(
            "A dissolved ratio is not finite or lies below the working solubility curve."
        )
    return float(np.max(saturation_c - np.asarray(temperature_c)))


@dataclass(frozen=True)
class PublishedCalibration:
    """Values of one published hexamine record that the design starts from.

    Attributes
    ----------
    seed_model : str
        Seed description of the record (``'lognormal'`` or ``'measured'``).
    growth : tuple of float
        Accepted ``(log10_G_ref [log10(m/s)], g [-])``.
    log10_j_limit : float
        Nominal 95 % upper limit on ``log10_J_ref`` [log10(1/m**3/s)].
    correlations : dict of str to float
        Correlation of adjacent 5-min concentration residuals [-] for each
        fitted run.
    """

    seed_model: str
    growth: tuple[float, float]
    log10_j_limit: float
    correlations: dict[str, float]


def read_published_calibration(
    seed: str,
    records_dir: Path = case_model.PUBLISHED_RECORDS_DIR,
    case: Path = case_model.CASE,
) -> PublishedCalibration:
    """Read the accepted fit, nucleation limit and residual correlations.

    Parameters
    ----------
    seed : {'lognormal', 'measured'}
        Seed description.
    records_dir : pathlib.Path, optional
        Folder with ``hexamine_<seed>.json``. Defaults to the published records.
    case : pathlib.Path, optional
        Hexamine dataset directory the record must have been fitted to.

    Returns
    -------
    PublishedCalibration
        Starting values of the design.

    Raises
    ------
    ValueError
        If ``seed`` is unknown, the record belongs to another case, seed model
        or set of input files, or it has no finite nucleation limit.
    """
    if seed not in case_model.SEED_MODELS:
        raise ValueError(f"Choose a seed model from {case_model.SEED_MODELS}; got {seed!r}.")
    record = CalibrationRecord.load(Path(records_dir) / f"hexamine_{seed}.json")
    case_model.check_record_inputs(case, record, seed)
    fitted = {entry.name: entry.fitted for entry in record.parameters}
    diagnostics = record.solver.model_solver["diagnostics"]
    upper = diagnostics["nucleation_profile"]["nominal_95_interval_log10_J_ref"][1]
    if upper is None:
        raise ValueError(f"The {seed} record has no finite limit on log10_J_ref.")
    return PublishedCalibration(
        seed_model=seed,
        growth=(float(fitted["log10_G_ref"]), float(fitted["g"])),
        log10_j_limit=float(upper),
        correlations={
            name: float(
                diagnostics["residuals"][name]["concentration"][
                    "adjacent_residual_correlation"
                ]
            )
            for name in case_model.FIT_RUNS
        },
    )


def assumed_correlations(calibration: PublishedCalibration) -> tuple[float, ...]:
    """Correlations of adjacent concentration samples that the scores assume.

    Parameters
    ----------
    calibration : PublishedCalibration
        Source of the residual correlations.

    Returns
    -------
    tuple of float
        Zero (independent errors), then the value of each fitted run in the
        order of ``hexamine_m6.FIT_RUNS`` [-].
    """
    return (0.0, *(calibration.correlations[name] for name in case_model.FIT_RUNS))


@dataclass(frozen=True)
class PlanEvaluation:
    """Predictions of one candidate run at the accepted fit and at the limit.

    Attributes
    ----------
    name : str
        Plan identifier.
    plan : mapping
        Controls of the plan, as in ``hexamine_m6.CANDIDATE_PLANS``.
    n_concentration : int
        Number of 5-min concentration samples [-]; they come first in the
        observation order.
    n_size : int
        Number of size samples [-], after the concentration samples.
    duration_min : float
        Batch time [min].
    sensitivities : numpy.ndarray
        Derivatives of the observations with respect to
        ``(log10_G_ref, g)`` [kg/kg or um per parameter unit], shape
        ``(n_concentration + n_size, 2)``.
    shift : numpy.ndarray
        Observations at the nucleation limit minus those at the accepted fit
        [kg/kg, then um], shape ``(n_concentration + n_size,)``.
    peak_supersaturation : float
        Largest predicted supersaturation at the accepted fit [kg/kg].
    peak_undercooling_k : float
        Largest predicted undercooling at the accepted fit [K].
    product_um : float
        Predicted final volume mean size at the accepted fit [um].
    product_at_limit_um : float
        The same with nucleation at its limit [um].
    """

    name: str
    plan: Mapping[str, Any]
    n_concentration: int
    n_size: int
    duration_min: float
    sensitivities: np.ndarray
    shift: np.ndarray
    peak_supersaturation: float
    peak_undercooling_k: float
    product_um: float
    product_at_limit_um: float


def _plan_times(
    plan: Mapping[str, Any],
) -> tuple[np.ndarray, int, tuple[int, ...], float]:
    """Output times of a plan, always including the end of its cooling ramp.

    Parameters
    ----------
    plan : mapping
        Controls and ``size_schedule``, as in ``hexamine_m6.CANDIDATE_PLANS``.

    Returns
    -------
    times_s : numpy.ndarray
        The 5-min concentration grid of ``hexamine_m6`` and, when the ramp ends
        between two samples, its end time [s].
    n_concentration : int
        Number of leading entries of ``times_s`` with a concentration sample
        [-]. They stay equally spaced, as ``ar1_covariance`` requires.
    size_rows : tuple of int
        Rows of ``times_s`` at which the size is observed. The last one is the
        end of the ramp, where the product is filtered.
    duration_min : float
        Batch time [min].
    """
    grid_s, size_rows, duration_min = case_model._candidate_times_and_size_indices(plan)
    count = int(grid_s.size)
    end_s = duration_min * case_model.SECONDS_PER_MINUTE  # [s]
    if end_s - grid_s[-1] <= case_model.TIME_MATCH_TOLERANCE_S:
        return grid_s, count, size_rows, duration_min
    rows = tuple(count if row == count - 1 else row for row in size_rows)
    return np.append(grid_s, end_s), count, rows, duration_min


def _stacked_outputs(
    case_data: case_model.HexamineCase,
    controls: Mapping[str, Any],
    theta: np.ndarray,
    times_s: np.ndarray,
    n_concentration: int,
    size_rows: Sequence[int],
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one sieved-seed run and stack its observations.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded dataset.
    controls : mapping
        ``seeding_c`` [C], ``seed_mass`` [kg], ``ramp_start_min`` [min] and
        ``cooling_rate_c_min`` [C/min].
    theta : numpy.ndarray
        ``(log10_G_ref [log10(m/s)], g [-], log10_J_ref [log10(1/m**3/s)])``.
    times_s : numpy.ndarray
        Output times after seeding [s], shape ``(n_times,)``.
    n_concentration : int
        Number of leading times with a concentration sample [-].
    size_rows : sequence of int
        Rows of ``times_s`` at which the size is observed.
    label : str
        Identifier for error messages.

    Returns
    -------
    stacked : numpy.ndarray
        Concentration at the first ``n_concentration`` times [kg/kg], then
        size at ``size_rows`` [um].
    ratio : numpy.ndarray
        Dissolved hexamine per ethanol [kg/kg], shape ``(n_times,)``.
    size_um : numpy.ndarray
        Volume mean size [um], shape ``(n_times,)``.
    """
    ratio, size_um, _, _ = case_model.simulate_profile(
        case_data,
        seeding_c=float(controls["seeding_c"]),
        seed_mass=float(controls["seed_mass"]),
        ramp_start_min=float(controls["ramp_start_min"]),
        cooling_rate_c_min=float(controls["cooling_rate_c_min"]),
        params=theta,
        times=times_s,
        seed_kind="sieved",
        label=label,
    )
    stacked = np.concatenate((ratio[:n_concentration], size_um[list(size_rows)]))
    return stacked, ratio, size_um


def _growth_sensitivities(
    case_data: case_model.HexamineCase,
    controls: Mapping[str, Any],
    growth: Sequence[float],
    times_s: np.ndarray,
    n_concentration: int,
    size_rows: Sequence[int],
    label: str,
) -> np.ndarray:
    """Central differences of the stacked observations in the growth parameters.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded dataset.
    controls : mapping
        Run controls, as in ``_stacked_outputs``.
    growth : sequence of float
        Accepted ``(log10_G_ref [log10(m/s)], g [-])``; nucleation stays at
        ``FIXED_LOG10_J_REF``.
    times_s : numpy.ndarray
        Output times after seeding [s].
    n_concentration : int
        Number of leading times with a concentration sample [-].
    size_rows : sequence of int
        Rows of ``times_s`` at which the size is observed.
    label : str
        Identifier for error messages.

    Returns
    -------
    numpy.ndarray
        Derivatives [kg/kg or um per parameter unit], shape ``(n_obs, 2)``,
        with the step of ``hexamine_m6.design_experiments``.
    """

    def stacked(growth_params: np.ndarray) -> np.ndarray:
        """Return the stacked observations [kg/kg, then um] at growth_params."""
        theta = np.array(
            [growth_params[0], growth_params[1], case_model.FIXED_LOG10_J_REF]
        )
        return _stacked_outputs(
            case_data, controls, theta, times_s, n_concentration, size_rows, label
        )[0]

    steps = case_model.CENTRAL_RELATIVE_STEP * np.asarray(
        case_model.GROWTH_PARAM_SCALE, dtype=float
    )  # [log10(m/s)], [-]
    return numerical_jac_central(stacked, np.asarray(growth, dtype=float), dx=steps)


def _fitted_run_layout(
    run: case_model.HexamineRun,
) -> tuple[dict[str, float], np.ndarray, int, tuple[int, ...]]:
    """Controls and observation layout of one fitted run.

    Parameters
    ----------
    run : hexamine_m6.HexamineRun
        One of ``FIT_RUNS``.

    Returns
    -------
    controls : dict of str to float
        ``seeding_c`` [C], ``seed_mass`` [kg], ``ramp_start_min`` [min] and
        ``cooling_rate_c_min`` [C/min].
    times_s : numpy.ndarray
        Measured times after seeding [s].
    n_concentration : int
        Number of concentration samples [-], one per time.
    size_rows : tuple of int
        Rows of ``times_s`` at which the size was measured.
    """
    controls = {
        "seeding_c": run.seeding_c,
        "seed_mass": run.seed_mass,
        "ramp_start_min": run.ramp_start_min,
        "cooling_rate_c_min": run.cooling_rate_c_min,
    }
    times_s = np.asarray(run.concentration.x, dtype=float)  # [s]
    size_rows = tuple(int(row) for row in np.flatnonzero(np.isfinite(run.size.values)))
    return controls, times_s, int(times_s.size), size_rows


def fitted_run_sensitivities(
    case_data: case_model.HexamineCase, growth: Sequence[float]
) -> dict[str, tuple[np.ndarray, int]]:
    """Sensitivities of the fitted runs at their measured times.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded dataset.
    growth : sequence of float
        Accepted ``(log10_G_ref [log10(m/s)], g [-])``.

    Returns
    -------
    dict of str to (numpy.ndarray, int)
        For each of ``FIT_RUNS``: the derivatives [kg/kg or um per parameter
        unit], shape ``(n_concentration + n_size, 2)``, and
        ``n_concentration`` [-].
    """
    fitted = {}
    for name in case_model.FIT_RUNS:
        controls, times_s, count, size_rows = _fitted_run_layout(case_data.runs[name])
        fitted[name] = (
            _growth_sensitivities(
                case_data, controls, growth, times_s, count, size_rows, f"run {name}"
            ),
            count,
        )
    return fitted


def baseline_information(
    fitted: Mapping[str, tuple[np.ndarray, int]], correlation: float
) -> np.ndarray:
    """Information of the fitted runs on the growth parameters.

    Parameters
    ----------
    fitted : mapping
        Output of ``fitted_run_sensitivities``.
    correlation : float
        Correlation of adjacent concentration samples [-], in ``[0, 1)``.

    Returns
    -------
    numpy.ndarray
        Summed information for the stated uncertainties, without the
        residual-variance multiplier [1 / (p_i * p_j)], shape ``(2, 2)``.
    """
    total = np.zeros((2, 2))
    for rows, n_concentration in fitted.values():
        total += fisher_information(
            rows,
            observation_covariance(
                n_concentration, rows.shape[0] - n_concentration, correlation
            ),
        )
    return total


def refit_at_limit(
    case_data: case_model.HexamineCase, calibration: PublishedCalibration
) -> np.ndarray:
    """Refit the growth parameters with nucleation held at its limit.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded dataset.
    calibration : PublishedCalibration
        Accepted fit and nucleation limit.

    Returns
    -------
    numpy.ndarray
        ``(log10_G_ref [log10(m/s)], g [-], log10_J_ref [log10(1/m**3/s)])``
        with the last entry at the limit, shape ``(3,)``.

    Notes
    -----
    The refit uses the independent errors of the published fit. ``design``
    makes it once and uses it for every assumed correlation.
    """
    estimator, _ = case_model.fit_hexamine(
        case_data,
        initial_theta=(*calibration.growth, calibration.log10_j_limit),
        xtol=REFIT_XTOL,
    )
    refit = np.asarray(estimator.params_convg, dtype=float)  # [log10(m/s)], [-]
    return np.array([refit[0], refit[1], calibration.log10_j_limit])


def evaluate_plan(
    case_data: case_model.HexamineCase,
    name: str,
    plan: Mapping[str, Any],
    growth: Sequence[float],
    limit_theta: np.ndarray,
) -> PlanEvaluation:
    """Predict one candidate run at the accepted fit and at the nucleation limit.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded dataset.
    name : str
        Plan identifier.
    plan : mapping
        Controls and ``size_schedule``, as in ``hexamine_m6.CANDIDATE_PLANS``.
    growth : sequence of float
        Accepted ``(log10_G_ref [log10(m/s)], g [-])``.
    limit_theta : numpy.ndarray
        Output of ``refit_at_limit``, shape ``(3,)``.

    Returns
    -------
    PlanEvaluation
        Sensitivities, shift at the limit and feasibility measures.
    """
    times_s, count, size_rows, duration_min = _plan_times(plan)
    label = f"plan {name}"
    accepted = np.array([growth[0], growth[1], case_model.FIXED_LOG10_J_REF])
    nominal, ratio, size_um = _stacked_outputs(
        case_data, plan, accepted, times_s, count, size_rows, label
    )
    at_limit, _, size_limit_um = _stacked_outputs(
        case_data,
        plan,
        np.asarray(limit_theta, dtype=float),
        times_s,
        count,
        size_rows,
        label,
    )
    temperature_c = case_model._cooling_program_c(
        float(plan["seeding_c"]),
        times_s / case_model.SECONDS_PER_MINUTE,
        float(plan["ramp_start_min"]),
        float(plan["cooling_rate_c_min"]),
    )  # [C]
    saturation = case_data.solubility.saturated_ratio(
        temperature_c + case_model.ZERO_CELSIUS
    )  # [kg/kg]
    return PlanEvaluation(
        name=name,
        plan=plan,
        n_concentration=count,
        n_size=len(size_rows),
        duration_min=float(duration_min),
        sensitivities=_growth_sensitivities(
            case_data, plan, growth, times_s, count, size_rows, label
        ),
        shift=at_limit - nominal,
        peak_supersaturation=float(np.max(ratio - saturation)),
        peak_undercooling_k=peak_undercooling(
            ratio, temperature_c, case_data.solubility
        ),
        product_um=float(size_um[-1]),
        product_at_limit_um=float(size_limit_um[-1]),
    )


def summarize_plan(
    evaluation: PlanEvaluation,
    fitted: Mapping[str, tuple[np.ndarray, int]],
    correlations: Sequence[float],
) -> dict[str, Any]:
    """Score one evaluated plan for each assumed concentration correlation.

    Parameters
    ----------
    evaluation : PlanEvaluation
        Output of ``evaluate_plan``.
    fitted : mapping
        Output of ``fitted_run_sensitivities``.
    correlations : sequence of float
        Correlations of adjacent concentration samples to assume [-]; the
        fitted runs and the plan use the same value.

    Returns
    -------
    dict
        Controls, counts, duration [min], peak supersaturation [kg/kg] and
        whether it stays within the largest one measured in runs A to E, peak
        undercooling [K], ``feasible``, product size [um] without nucleation
        and at its limit, and three lists in the order of ``correlations``:
        ``growth_gain`` [-], ``limit_cost_rise`` [-] and
        ``limit_cost_rise_without_size`` [-].

    Notes
    -----
    A plan is ``feasible`` when its peak undercooling stays below
    ``hexamine_m6.METASTABLE_ZONE_LOWER_C``. Assumption: that limit, measured
    unseeded at 0.3 C/min, also bounds a seeded run at other cooling rates.

    The shift of ``evaluation`` belongs to the growth law refitted at the limit
    with independent errors and is the same for every correlation.
    """
    count = evaluation.n_concentration
    gains, rises, rises_without_size = [], [], []
    for correlation in correlations:
        before = baseline_information(fitted, correlation)
        noise = observation_covariance(count, evaluation.n_size, correlation)
        gains.append(
            information_gain(before, fisher_information(evaluation.sensitivities, noise))
        )
        rises.append(
            limit_cost_rise(evaluation.shift, evaluation.sensitivities, noise, before)
        )
        rises_without_size.append(
            limit_cost_rise(
                evaluation.shift[:count],
                evaluation.sensitivities[:count],
                noise[:count, :count],
                before,
            )
        )
    return {
        "name": evaluation.name,
        "seed_mass_g": float(evaluation.plan["seed_mass"]) * GRAMS_PER_KILOGRAM,  # [g]
        "cooling_rate_c_min": float(evaluation.plan["cooling_rate_c_min"]),
        "seeding_c": float(evaluation.plan["seeding_c"]),
        "n_concentration_samples": evaluation.n_concentration,
        "n_size_samples": evaluation.n_size,
        "duration_min": evaluation.duration_min,
        "peak_supersaturation_kg_per_kg": evaluation.peak_supersaturation,
        "within_observed_supersaturation_envelope": bool(
            evaluation.peak_supersaturation <= case_model.OBSERVED_MAX_SUPERSATURATION
        ),
        "peak_undercooling_k": evaluation.peak_undercooling_k,
        "feasible": bool(
            evaluation.peak_undercooling_k < case_model.METASTABLE_ZONE_LOWER_C
        ),
        "product_um": evaluation.product_um,
        "product_at_limit_um": evaluation.product_at_limit_um,
        "growth_gain": gains,
        "limit_cost_rise": rises,
        "limit_cost_rise_without_size": rises_without_size,
    }


def _rise_and_limit(
    nucleation: Sequence[float], objective: Sequence[float], published: float
) -> tuple[float, float | None]:
    """Read one nucleation profile: rise at the published limit, and its own limit.

    Parameters
    ----------
    nucleation : sequence of float
        Values of ``log10_J_ref`` [log10(1/m**3/s)]: the negligible rate of the
        accepted fit, then rising values that include ``published``.
    objective : sequence of float
        Lowest objective at each of them [-].
    published : float
        Published limit [log10(1/m**3/s)].

    Returns
    -------
    rise : float
        Objective at ``published`` above the lowest one [-].
    limit : float or None
        Nominal 95 % upper limit [log10(1/m**3/s)], read as in
        ``ParameterProfile.interval``; None when the profile never reaches it.
    """
    values = np.asarray(nucleation[1:], dtype=float)
    profile = ParameterProfile(
        parameter="log10_J_ref",
        parameter_names=("log10_J_ref",),
        values=values,
        objective=np.asarray(objective[1:], dtype=float),
        parameters=values[:, None],
        converged=np.ones(values.size, dtype=bool),
        messages=("first-order refit",) * values.size,
        estimates=np.array([nucleation[0]]),
        fit_objective=float(objective[0]),
        num_data=0,  # [-], unused: the uncertainties are absolute
    )
    upper = profile.interval(alpha=0.95, include_mse=False)[1]
    rise = float(profile.rise[int(np.flatnonzero(values == published)[0])])
    return rise, float(upper) if np.isfinite(upper) else None


def limit_forecast(
    case_data: case_model.HexamineCase,
    calibration: PublishedCalibration,
    fitted: Mapping[str, tuple[np.ndarray, int]],
    evaluation: PlanEvaluation,
    correlations: Sequence[float],
) -> list[dict[str, float | None]]:
    """Nucleation limit today and after one new run, for each correlation.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded dataset.
    calibration : PublishedCalibration
        Accepted fit and published nucleation limit.
    fitted : mapping
        Output of ``fitted_run_sensitivities``.
    evaluation : PlanEvaluation
        The new run, from ``evaluate_plan``.
    correlations : sequence of float
        Correlations of adjacent concentration samples to assume [-]; the
        fitted runs and the plan use the same value.

    Returns
    -------
    list of dict
        For each correlation: ``correlation`` [-]; ``rise_today`` and
        ``rise_with_run``, the rise of the profile objective at the published
        limit [-]; ``limit_today`` and ``limit_with_run``, the nominal 95 %
        upper limits on ``log10_J_ref`` [log10(1/m**3/s)], None when the rise
        stays below ``NOMINAL_95_RISE`` on ``LIMIT_GRID_LOG10_J``.

    Notes
    -----
    The profile is that of ``hexamine_m6.assess_nucleation_limit`` with the
    covariance of ``observation_covariance``. The model is evaluated at every
    nucleation rate; the growth law is refitted to first order around the
    accepted fit. The new run is taken to follow the fit of runs A and D
    without nucleation that belongs to the same correlation.
    """
    values = np.unique((*LIMIT_GRID_LOG10_J, calibration.log10_j_limit))
    nucleation = (case_model.FIXED_LOG10_J_REF, *values)  # [log10(1/m**3/s)]
    layouts = {name: _fitted_run_layout(case_data.runs[name]) for name in fitted}
    times_s, count, size_rows, _ = _plan_times(evaluation.plan)
    layouts[evaluation.name] = (evaluation.plan, times_s, count, size_rows)
    predictions = {
        name: [
            _stacked_outputs(
                case_data,
                controls,
                np.array([*calibration.growth, log10_j]),
                times,
                n_concentration,
                rows,
                f"limit forecast, {name}",
            )[0]
            for log10_j in nucleation
        ]
        for name, (controls, times, n_concentration, rows) in layouts.items()
    }  # [kg/kg, then um]
    observed = {
        name: np.concatenate(
            (
                np.asarray(case_data.runs[name].concentration.values, dtype=float),
                np.asarray(case_data.runs[name].size.values, dtype=float)[
                    list(layouts[name][3])
                ],
            )
        )
        for name in fitted
    }  # [kg/kg, then um]
    rows_of = {name: rows for name, (rows, _) in fitted.items()}
    rows_of[evaluation.name] = evaluation.sensitivities

    forecasts = []
    for correlation in correlations:
        noise = {
            name: observation_covariance(layout[2], len(layout[3]), correlation)
            for name, layout in layouts.items()
        }

        def refit(targets: Mapping[str, np.ndarray], k: int) -> tuple[float, np.ndarray]:
            """Refit growth to targets at ``nucleation[k]``: objective [-] and move."""
            return refitted_objective(
                [predictions[name][k] - target for name, target in targets.items()],
                [rows_of[name] for name in targets],
                [noise[name] for name in targets],
            )

        _, move = refit(observed, 0)  # [log10(m/s)], [-]
        followed = predictions[evaluation.name][0] + evaluation.sensitivities @ move
        entry = {"correlation": float(correlation)}
        for suffix, targets in (
            ("today", observed),
            ("with_run", {**observed, evaluation.name: followed}),
        ):
            objective = [refit(targets, k)[0] for k in range(len(nucleation))]  # [-]
            entry[f"rise_{suffix}"], entry[f"limit_{suffix}"] = _rise_and_limit(
                nucleation, objective, calibration.log10_j_limit
            )
        forecasts.append(entry)
    return forecasts


def scan_plans(
    seed_masses: Sequence[float] = SCAN_SEED_MASSES,
    cooling_rates: Sequence[float] = SCAN_COOLING_RATES,
) -> dict[str, dict[str, Any]]:
    """Build sieved-seed plans on a grid of seed mass and cooling rate.

    Parameters
    ----------
    seed_masses : sequence of float, optional
        Seed masses [kg].
    cooling_rates : sequence of float, optional
        Cooling rates [C/min].

    Returns
    -------
    dict of str to dict
        Plans named ``seed_<g>g_cool_<C/min>``, seed mass varying slowest,
        each seeded at ``SCAN_SEEDING_C`` with one final size sample.
    """
    return {
        f"seed_{mass * GRAMS_PER_KILOGRAM:g}g_cool_{rate:g}": {
            "seeding_c": SCAN_SEEDING_C,
            "seed_mass": float(mass),
            "ramp_start_min": SCAN_RAMP_START_MIN,
            "cooling_rate_c_min": float(rate),
            "size_schedule": "end",
        }
        for mass in seed_masses
        for rate in cooling_rates
    }


def recommend(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Pick the feasible plan that would lower the nucleation limit most.

    Parameters
    ----------
    rows : sequence of mapping
        Outputs of ``summarize_plan``.

    Returns
    -------
    mapping
        The feasible row with the largest ``limit_cost_rise`` in its least
        favorable correlation; the first such row wins a tie.

    Raises
    ------
    ValueError
        If no plan is feasible.
    """
    feasible = [row for row in rows if row["feasible"]]
    if not feasible:
        raise ValueError(
            f"No plan stays below {case_model.METASTABLE_ZONE_LOWER_C:g} K of "
            "undercooling."
        )
    return max(feasible, key=lambda row: min(row["limit_cost_rise"]))


def design(
    seed: str,
    plans: Mapping[str, Mapping[str, Any]],
    *,
    case: Path = case_model.CASE,
    records_dir: Path = case_model.PUBLISHED_RECORDS_DIR,
) -> dict[str, Any]:
    """Evaluate candidate plans against one published hexamine calibration.

    Parameters
    ----------
    seed : {'lognormal', 'measured'}
        Seed description.
    plans : mapping of str to mapping
        Candidate plans, as in ``hexamine_m6.CANDIDATE_PLANS``.
    case : pathlib.Path, optional
        Hexamine dataset directory.
    records_dir : pathlib.Path, optional
        Folder with the published record of ``seed``.

    Returns
    -------
    dict
        ``seed_model``, the accepted ``growth`` and the ``limit_theta`` of the
        refit [log10(m/s), -, log10(1/m**3/s)], the ``correlations`` of
        ``assumed_correlations`` [-], the ``rows`` of ``summarize_plan`` in the
        order of ``plans``, the ``recommended`` plan name (None when no plan is
        feasible) and its ``limits`` from ``limit_forecast`` (then empty).
    """
    calibration = read_published_calibration(seed, records_dir, case)
    case_data = case_model.load_case(case, seed)
    limit_theta = refit_at_limit(case_data, calibration)
    fitted = fitted_run_sensitivities(case_data, calibration.growth)
    correlations = assumed_correlations(calibration)
    evaluations = {
        name: evaluate_plan(case_data, name, plan, calibration.growth, limit_theta)
        for name, plan in plans.items()
    }
    rows = [
        summarize_plan(evaluation, fitted, correlations)
        for evaluation in evaluations.values()
    ]
    if any(row["feasible"] for row in rows):
        recommended = recommend(rows)["name"]
        limits = limit_forecast(
            case_data, calibration, fitted, evaluations[recommended], correlations
        )
    else:
        recommended, limits = None, []
    return {
        "seed_model": seed,
        "growth": list(calibration.growth),
        "limit_theta": [float(value) for value in limit_theta],
        "correlations": list(correlations),
        "rows": rows,
        "recommended": recommended,
        "limits": limits,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line of the design workflow.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; the process arguments when omitted.

    Returns
    -------
    argparse.Namespace
        ``seed``, ``scan`` and ``output``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", choices=case_model.SEED_MODELS, default="lognormal")
    parser.add_argument(
        "--scan",
        action="store_true",
        help="add the seed mass by cooling rate scan to the five candidates",
    )
    parser.add_argument("--output", type=Path, help="write the result as JSON")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Print the design table for one seed description.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments; see ``parse_args``.
    """
    options = parse_args(argv)
    plans = dict(case_model.CANDIDATE_PLANS)
    if options.scan:
        plans.update(scan_plans())
    result = design(options.seed, plans)
    correlations = result["correlations"]
    print(
        f"Hexamine design, {options.seed} seed. Nucleation limit: log10_J_ref = "
        f"{result['limit_theta'][2]:.3f} (rise {NOMINAL_95_RISE:.2f}, independent errors)."
    )
    print(
        "Assumed correlations of adjacent concentration samples: "
        + ", ".join(
            f"{value:.2f} ({source})"
            for value, source in zip(
                correlations,
                ("independent", *(f"run {name}" for name in case_model.FIT_RUNS)),
            )
        )
    )
    header = (
        f"{'plan':<24}{'seed g':>7}{'C/min':>7}{'undercool K':>12}{'feasible':>9}"
        f"{'product um':>12}{'at limit':>9}  growth gain / added rise at the limit"
    )
    print(header)
    for row in result["rows"]:
        scores = "  ".join(
            f"{gain:5.2f}/{rise:5.2f}"
            for gain, rise in zip(row["growth_gain"], row["limit_cost_rise"])
        )
        print(
            f"{row['name']:<24}{row['seed_mass_g']:>7.1f}{row['cooling_rate_c_min']:>7.2f}"
            f"{row['peak_undercooling_k']:>12.1f}{str(row['feasible']):>9}"
            f"{row['product_um']:>12.0f}{row['product_at_limit_um']:>9.0f}  {scores}"
        )
    if result["recommended"] is None:
        print("No plan stays inside the metastable zone.")
    else:
        print(
            f"Feasible plan that lowers the nucleation limit most: {result['recommended']}."
        )
        for entry in result["limits"]:
            today, after = (
                "none" if entry[key] is None else f"{entry[key]:.2f}"
                for key in ("limit_today", "limit_with_run")
            )
            print(
                f"  correlation {entry['correlation']:.2f}: rise at the published limit "
                f"{entry['rise_today']:.2f}, with the run {entry['rise_with_run']:.2f}; "
                f"limit on log10_J_ref {today}, with the run {after}"
            )
    if options.output is not None:
        options.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {options.output}.")


if __name__ == "__main__":
    main()
