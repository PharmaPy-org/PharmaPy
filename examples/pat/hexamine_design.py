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
from PharmaPy.jac_module import numerical_jac_central

from . import hexamine_m6 as case_model

# Lower end of the 5 to 10 C metastable zone width measured in the 500 mL
# vessel of this case (Leeming et al. 2023, Sec. 3.1: unseeded solution,
# polythermal method, cooling at 0.3 C/min). A plan is called feasible when
# its predicted undercooling stays below it. Assumption: the unseeded limit
# also bounds a seeded run and holds at other cooling rates; neither is tested.
METASTABLE_ZONE_LOWER_K = 5.0  # [K]
# Rise of the profile objective that defines a nominal 95 % limit on one
# parameter: half the 0.95 quantile of chi-square with one degree of freedom.
NOMINAL_95_RISE = 0.5 * float(chi2.ppf(0.95, 1))  # [-], 1.92

# Scan of sieved-seed plans with one final size sample. The paper's own runs
# cover 1 and 3 g of seed and 0.2 and 0.3 C/min (Tables 2 and S3); the wider
# values are those of hexamine_m6.CANDIDATE_PLANS and are design assumptions,
# not limits of the vessel.
SCAN_SEED_MASSES = (0.0005, 0.001, 0.002, 0.003)  # [kg]
SCAN_COOLING_RATES = (0.15, 0.20, 0.30, 0.40, 0.45)  # [C/min]
SCAN_SEEDING_C = 40.0  # [C], seeding temperature of runs A to D
SCAN_RAMP_START_MIN = 35.0  # [min], hold before cooling as in CANDIDATE_PLANS
GRAMS_PER_KILOGRAM = 1000.0  # [g/kg], exact mass conversion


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
    total = int(n_concentration) + int(n_size)
    covariance = np.zeros((total, total))
    covariance[:n_concentration, :n_concentration] = ar1_covariance(
        case_model.SIGMA_CONCENTRATION, n_concentration, correlation
    )  # [(kg/kg)**2]
    covariance[n_concentration:, n_concentration:] = (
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
        If either determinant is not positive.
    """
    sign_before, log_before = np.linalg.slogdet(np.asarray(baseline, dtype=float))
    sign_after, log_after = np.linalg.slogdet(
        np.asarray(baseline, dtype=float) + np.asarray(added, dtype=float)
    )
    if sign_before <= 0.0 or sign_after <= 0.0:
        raise ValueError("The information matrices must be positive definite.")
    return float(log_after - log_before)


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


def saturation_temperature_c(
    ratio: np.ndarray | float, coefficients: Sequence[float]
) -> np.ndarray:
    """Temperature at which a dissolved ratio equals the working solubility.

    Parameters
    ----------
    ratio : float or array_like
        Dissolved hexamine per ethanol [kg/kg].
    coefficients : sequence of float
        ``(a [kg/kg], b [kg/kg/C], c [kg/kg/C**2])`` of
        ``C_sat = a + b * T + c * T**2`` with positive ``b`` and ``c``.

    Returns
    -------
    numpy.ndarray
        Saturation temperature [C] on the rising branch of the curve.

    Raises
    ------
    ValueError
        If ``b`` or ``c`` is not positive, or a ratio lies below the curve.
    """
    constant, linear, quadratic = (float(value) for value in coefficients)
    if linear <= 0.0 or quadratic <= 0.0:
        raise ValueError("The working solubility must rise and curve upward.")
    discriminant = linear ** 2 - 4.0 * quadratic * (
        constant - np.asarray(ratio, dtype=float)
    )  # [(kg/kg/C)**2]
    if np.any(discriminant < 0.0):
        raise ValueError("A dissolved ratio lies below the working solubility curve.")
    return (-linear + np.sqrt(discriminant)) / (2.0 * quadratic)


def peak_undercooling(
    ratio: np.ndarray, temperature_c: np.ndarray, coefficients: Sequence[float]
) -> float:
    """Largest undercooling along a run.

    Parameters
    ----------
    ratio : numpy.ndarray
        Dissolved hexamine per ethanol [kg/kg], shape ``(n_times,)``.
    temperature_c : numpy.ndarray
        Slurry temperature [C], shape ``(n_times,)``.
    coefficients : sequence of float
        Working solubility coefficients, as in ``saturation_temperature_c``.

    Returns
    -------
    float
        Maximum of saturation temperature minus slurry temperature [K].
    """
    return float(
        np.max(saturation_temperature_c(ratio, coefficients) - np.asarray(temperature_c))
    )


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
    seed: str, records_dir: Path = case_model.PUBLISHED_RECORDS_DIR
) -> PublishedCalibration:
    """Read the accepted fit, nucleation limit and residual correlations.

    Parameters
    ----------
    seed : {'lognormal', 'measured'}
        Seed description.
    records_dir : pathlib.Path, optional
        Folder with ``hexamine_<seed>.json``. Defaults to the published records.

    Returns
    -------
    PublishedCalibration
        Starting values of the design.

    Raises
    ------
    ValueError
        If ``seed`` is unknown or the record has no finite nucleation limit.
    """
    if seed not in case_model.SEED_MODELS:
        raise ValueError(f"Choose a seed model from {case_model.SEED_MODELS}; got {seed!r}.")
    record = CalibrationRecord.load(Path(records_dir) / f"hexamine_{seed}.json")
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


def _stacked_outputs(
    case_data: case_model.HexamineCase,
    controls: Mapping[str, Any],
    theta: np.ndarray,
    times_s: np.ndarray,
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
    size_rows : sequence of int
        Rows of ``times_s`` at which the size is observed.
    label : str
        Identifier for error messages.

    Returns
    -------
    stacked : numpy.ndarray
        Concentration at every time [kg/kg], then size at ``size_rows`` [um].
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
    return np.concatenate((ratio, size_um[list(size_rows)])), ratio, size_um


def _growth_sensitivities(
    case_data: case_model.HexamineCase,
    controls: Mapping[str, Any],
    growth: Sequence[float],
    times_s: np.ndarray,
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
        return _stacked_outputs(case_data, controls, theta, times_s, size_rows, label)[0]

    steps = case_model.CENTRAL_RELATIVE_STEP * np.asarray(
        case_model.GROWTH_PARAM_SCALE, dtype=float
    )  # [log10(m/s)], [-]
    return numerical_jac_central(stacked, np.asarray(growth, dtype=float), dx=steps)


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
        run = case_data.runs[name]
        controls = {
            "seeding_c": run.seeding_c,
            "seed_mass": run.seed_mass,
            "ramp_start_min": run.ramp_start_min,
            "cooling_rate_c_min": run.cooling_rate_c_min,
        }
        times_s = np.asarray(run.concentration.x, dtype=float)  # [s]
        size_rows = tuple(int(row) for row in np.flatnonzero(np.isfinite(run.size.values)))
        fitted[name] = (
            _growth_sensitivities(
                case_data, controls, growth, times_s, size_rows, f"run {name}"
            ),
            int(times_s.size),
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
    """
    estimator, _ = case_model.fit_hexamine(
        case_data,
        initial_theta=(*calibration.growth, calibration.log10_j_limit),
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
    times_s, size_rows, duration_min = case_model._candidate_times_and_size_indices(plan)
    label = f"plan {name}"
    accepted = np.array([growth[0], growth[1], case_model.FIXED_LOG10_J_REF])
    nominal, ratio, size_um = _stacked_outputs(
        case_data, plan, accepted, times_s, size_rows, label
    )
    at_limit, _, size_limit_um = _stacked_outputs(
        case_data, plan, np.asarray(limit_theta, dtype=float), times_s, size_rows, label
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
        n_concentration=int(times_s.size),
        n_size=len(size_rows),
        duration_min=float(duration_min),
        sensitivities=_growth_sensitivities(
            case_data, plan, growth, times_s, size_rows, label
        ),
        shift=at_limit - nominal,
        peak_supersaturation=float(np.max(ratio - saturation)),
        peak_undercooling_k=peak_undercooling(
            ratio, temperature_c, case_data.solubility.coefficients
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
        Controls, counts, duration [min], peak supersaturation [kg/kg], peak
        undercooling [K], ``feasible`` (below ``METASTABLE_ZONE_LOWER_K``),
        product size [um] without nucleation and at its limit, and three lists
        in the order of ``correlations``: ``growth_gain`` [-],
        ``limit_cost_rise`` [-] and ``limit_cost_rise_without_size`` [-].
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
        "peak_undercooling_k": evaluation.peak_undercooling_k,
        "feasible": bool(evaluation.peak_undercooling_k < METASTABLE_ZONE_LOWER_K),
        "product_um": evaluation.product_um,
        "product_at_limit_um": evaluation.product_at_limit_um,
        "growth_gain": gains,
        "limit_cost_rise": rises,
        "limit_cost_rise_without_size": rises_without_size,
    }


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
            f"No plan stays below {METASTABLE_ZONE_LOWER_K:g} K of undercooling."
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
        refit [log10(m/s), -, log10(1/m**3/s)], the assumed ``correlations``
        [-] (zero, then those of the fitted runs in rising order), the
        ``rows`` of ``summarize_plan`` in the order of ``plans``, and the
        ``recommended`` plan name (None when no plan is feasible).
    """
    calibration = read_published_calibration(seed, records_dir)
    case_data = case_model.load_case(case, seed)
    limit_theta = refit_at_limit(case_data, calibration)
    fitted = fitted_run_sensitivities(case_data, calibration.growth)
    correlations = (0.0, *sorted(calibration.correlations.values()))
    rows = [
        summarize_plan(
            evaluate_plan(case_data, name, plan, calibration.growth, limit_theta),
            fitted,
            correlations,
        )
        for name, plan in plans.items()
    ]
    try:
        recommended = recommend(rows)["name"]
    except ValueError:
        recommended = None
    return {
        "seed_model": seed,
        "growth": list(calibration.growth),
        "limit_theta": [float(value) for value in limit_theta],
        "correlations": list(correlations),
        "rows": rows,
        "recommended": recommended,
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
        f"{result['limit_theta'][2]:.3f}; the profile objective rises "
        f"{NOMINAL_95_RISE:.2f} there today."
    )
    print(
        "Assumed correlations of adjacent concentration samples: "
        + ", ".join(f"{value:.2f}" for value in correlations)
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
    if options.output is not None:
        options.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {options.output}.")


if __name__ == "__main__":
    main()
