"""Hexamine design for the nucleation limit: noise model, forecast and choice.

Core tests cover the arithmetic of ``examples.pat.hexamine_design`` on small
hand-built cases and on the analytic decay fit of ``test_experiment_design``.
One Assimulo test (about 25 s locally) evaluates two of the published
candidate plans against numbers obtained independently with the model of
``examples/pat/hexamine/kinetics_from_measured_size.ipynb``.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

import test_experiment_design as shared
from examples.pat import hexamine_design, hexamine_m6
from PharmaPy.ExperimentDesign import CandidateExperiment, rank_experiments

# Growth refit of runs A and D with the lognormal seed and nucleation held at
# the published nominal 95 % limit, from ``hexamine_design.refit_at_limit``:
# (log10_G_ref [log10(m/s)], g [-], log10_J_ref [log10(1/m**3/s)]).
LIMIT_THETA = (-7.4501, 1.5949, 4.6119)


@pytest.mark.unit
def test_ar1_covariance_matches_hand_values_and_is_diagonal_without_correlation():
    sigma = 2.0  # [kg/kg], chosen so that the variance 4 is exact
    np.testing.assert_array_equal(
        hexamine_design.ar1_covariance(sigma, 3, 0.5),
        [[4.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 4.0]],
    )
    np.testing.assert_array_equal(
        hexamine_design.ar1_covariance(sigma, 3, 0.0), 4.0 * np.eye(3)
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "sigma, count, correlation, message",
    [
        (0.0, 3, 0.5, "sigma must be positive"),
        (np.nan, 3, 0.5, "sigma must be positive"),
        (1.0, 0, 0.5, "count must be a positive integer"),
        (1.0, 3, 1.0, r"correlation must be in \[0, 1\)"),
        (1.0, 3, -0.1, r"correlation must be in \[0, 1\)"),
    ],
)
def test_ar1_covariance_refuses_values_outside_their_range(
    sigma, count, correlation, message
):
    with pytest.raises(ValueError, match=message):
        hexamine_design.ar1_covariance(sigma, count, correlation)


@pytest.mark.unit
def test_observation_covariance_puts_concentration_before_independent_sizes():
    covariance = hexamine_design.observation_covariance(2, 1, 0.5)
    variance = hexamine_m6.SIGMA_CONCENTRATION ** 2  # [(kg/kg)**2]
    np.testing.assert_allclose(
        covariance,
        [
            [variance, 0.5 * variance, 0.0],
            [0.5 * variance, variance, 0.0],
            [0.0, 0.0, hexamine_m6.SIGMA_SIZE ** 2],
        ],
        rtol=shared.RTOL,
        atol=0,
    )
    assert hexamine_design.observation_covariance(3, 0, 0.0).shape == (3, 3)
    with pytest.raises(ValueError, match="n_size must be a non-negative integer"):
        hexamine_design.observation_covariance(3, -1, 0.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "noise",
    [np.diag(np.diag(shared.CORRELATED_NOISE)), shared.CORRELATED_NOISE],
    ids=["independent", "correlated"],
)
def test_gain_equals_the_shared_ranking_on_the_decay_fit(noise):
    fit = shared.deriv.fitted_estimator().get_identifiability(include_mse=False)
    columns = shared.mixed_sensitivities(dict(zip(fit.parameter_names, fit.estimates)))
    rows = np.column_stack([columns[name] for name in fit.parameter_names])
    ranked, = rank_experiments(
        fit,
        [CandidateExperiment("next", shared.mixed_sensitivities, noise)],
        parameter_units=shared.UNITS,
    ).candidates

    added = hexamine_design.fisher_information(rows, noise)
    np.testing.assert_allclose(
        added, ranked.added_information, rtol=shared.RTOL, atol=0
    )
    assert hexamine_design.information_gain(
        fit.fisher_information, added
    ) == pytest.approx(ranked.log_information_gain, rel=shared.RTOL)


@pytest.mark.unit
def test_fisher_information_and_gain_refuse_inconsistent_input():
    with pytest.raises(ValueError, match=r"got \(3, 2\) and \(2, 2\)"):
        hexamine_design.fisher_information(np.ones((3, 2)), np.eye(2))
    with pytest.raises(ValueError, match="must be positive definite"):
        hexamine_design.information_gain(np.zeros((2, 2)), np.eye(2))


@pytest.mark.unit
def test_limit_cost_rise_matches_direct_minimization_over_the_free_parameters():
    # Three correlated readings of one kind and one of another, two free
    # parameters; every entry differs so that a swapped axis changes the result.
    rows = np.array(
        [[1.0, 0.2], [0.5, -0.4], [0.3, 0.9], [40.0, -15.0]]
    )  # [observation unit / parameter unit]
    shift = np.array([0.8, -0.3, 0.5, 30.0])  # [observation unit]
    noise = np.zeros((4, 4))
    noise[:3, :3] = hexamine_design.ar1_covariance(0.5, 3, 0.6)
    noise[3, 3] = 20.0 ** 2  # [observation unit squared]
    before = np.array([[3.0, 0.4], [0.4, 1.5]])  # [1 / (p_i * p_j)]

    def objective(delta):
        """Return the objective [-] after moving the free parameters by delta."""
        miss = shift + rows @ delta
        return 0.5 * miss @ np.linalg.solve(noise, miss) + 0.5 * delta @ before @ delta

    # BFGS on a quadratic stops at a gradient norm of 1e-10, which bounds the
    # error of the minimum far below the tolerance used here.
    expected = minimize(objective, np.zeros(2), method="BFGS", options={"gtol": 1e-10}).fun
    assert 0.0 < expected < objective(np.zeros(2))
    assert hexamine_design.limit_cost_rise(shift, rows, noise, before) == pytest.approx(
        expected, rel=1e-9
    )


@pytest.mark.unit
def test_limit_cost_rise_limits_without_sensitivity_and_with_full_absorption():
    shift = np.array([1.0, -2.0])  # [observation unit]
    noise = np.diag([0.5 ** 2, 4.0 ** 2])  # [observation unit squared]
    # No free parameter can absorb the miss: half of (1/0.5)**2 + (2/4)**2.
    assert hexamine_design.limit_cost_rise(
        shift, np.zeros((2, 2)), noise, np.eye(2)
    ) == pytest.approx(2.125, rel=shared.RTOL)

    # A miss that the free parameters reproduce exactly costs nothing when the
    # fitted runs do not resist the move.
    rows = np.array([[1.0, 0.2], [0.5, -0.4], [0.3, 0.9]])  # [observation unit / p]
    absorbed = hexamine_design.limit_cost_rise(
        rows @ np.array([0.7, -1.3]), rows, np.diag([1.0, 4.0, 9.0]), np.zeros((2, 2))
    )
    assert absorbed == pytest.approx(0.0, abs=1e-12)


@pytest.fixture(scope="module")
def lognormal_case():
    """Hexamine dataset with the lognormal seed; loading needs no solver."""
    return hexamine_m6.load_case(seed="lognormal")


@pytest.mark.unit
def test_saturation_temperature_inverts_the_recovered_solubility(lognormal_case):
    coefficients = lognormal_case.solubility.coefficients
    temperature_c = np.array([7.0, 15.5, 40.0])  # [C], span of the runs
    ratio = lognormal_case.solubility.saturated_ratio(
        temperature_c + hexamine_m6.ZERO_CELSIUS
    )  # [kg/kg]
    np.testing.assert_allclose(
        hexamine_design.saturation_temperature_c(ratio, coefficients),
        temperature_c,
        rtol=shared.RTOL,
        atol=0,
    )

    # A solution saturated at 30 C and cooled to 24.5 C is undercooled by 5.5 K.
    held = np.full(3, float(lognormal_case.solubility.saturated_ratio(303.15)))  # [kg/kg]
    assert hexamine_design.peak_undercooling(
        held, np.array([30.0, 27.0, 24.5]), coefficients
    ) == pytest.approx(5.5, rel=shared.RTOL)

    constant, linear, quadratic = coefficients
    below_minimum = constant - linear ** 2 / (4.0 * quadratic) - 1.0e-6  # [kg/kg]
    with pytest.raises(ValueError, match="below the working solubility curve"):
        hexamine_design.saturation_temperature_c(below_minimum, coefficients)
    with pytest.raises(ValueError, match="must rise and curve upward"):
        hexamine_design.saturation_temperature_c(0.03, (constant, linear, 0.0))


@pytest.mark.unit
@pytest.mark.parametrize(
    "seed, growth, upper_j, correlations",
    [
        # Values printed in examples/pat/hexamine/README.md for each record.
        ("lognormal", (-7.4495, 1.540), 4.09e4, {"A": 0.68, "D": 0.91}),
        ("measured", (-7.6143, 1.668), 7.66e4, {"A": 0.73, "D": 0.92}),
    ],
)
def test_published_calibration_is_read_from_the_record(
    seed, growth, upper_j, correlations
):
    calibration = hexamine_design.read_published_calibration(seed)
    assert calibration.seed_model == seed
    # Tolerances are half a unit of the last printed digit.
    assert calibration.growth[0] == pytest.approx(growth[0], abs=5e-5)
    assert calibration.growth[1] == pytest.approx(growth[1], abs=5e-4)
    assert 10.0 ** calibration.log10_j_limit == pytest.approx(upper_j, abs=50.0)
    assert list(calibration.correlations) == ["A", "D"]
    for name, value in correlations.items():
        assert calibration.correlations[name] == pytest.approx(value, abs=5e-3)


@pytest.mark.unit
def test_published_calibration_refuses_an_unknown_seed():
    with pytest.raises(ValueError, match="Choose a seed model"):
        hexamine_design.read_published_calibration("bimodal")


def _hand_evaluation(peak_undercooling_k):
    """Two concentration samples and one size sample that only moves in size."""
    return hexamine_design.PlanEvaluation(
        name="hand",
        plan={"seed_mass": 0.002, "cooling_rate_c_min": 0.25, "seeding_c": 40.0},
        n_concentration=2,
        n_size=1,
        duration_min=10.0,
        # [kg/kg per parameter unit] twice, then [um per parameter unit]
        sensitivities=np.array([[2.0e-3, 1.0e-3], [1.0e-3, 3.0e-3], [0.0, 0.0]]),
        shift=np.array([0.0, 0.0, 70.0]),  # [kg/kg, kg/kg, um]
        peak_supersaturation=0.004,
        peak_undercooling_k=peak_undercooling_k,
        product_um=400.0,
        product_at_limit_um=330.0,
    )


@pytest.mark.unit
def test_summary_scores_each_correlation_in_order_and_separates_the_size_sample():
    # One fitted run with three concentration samples and one size sample.
    fitted = {
        "A": (
            np.array([[1.0e-3, 2.0e-3], [3.0e-3, 1.0e-3], [2.0e-3, 2.0e-3], [5.0, -8.0]]),
            3,
        )
    }  # [kg/kg per parameter unit] three times, then [um per parameter unit]
    correlation = 0.6  # [-], between the two fitted-run values of the case
    row = hexamine_design.summarize_plan(
        _hand_evaluation(4.9), fitted, (0.0, correlation)
    )

    assert row["seed_mass_g"] == pytest.approx(2.0, rel=shared.RTOL)
    assert (row["n_concentration_samples"], row["n_size_samples"]) == (2, 1)
    assert row["feasible"] is True
    # The size shifts by two of its standard deviations (70 um against 35 um)
    # and no parameter moves it: half of 2**2 in every case, none without it.
    np.testing.assert_allclose(row["limit_cost_rise"], [2.0, 2.0], rtol=shared.RTOL)
    np.testing.assert_allclose(row["limit_cost_rise_without_size"], [0.0, 0.0], atol=1e-12)

    sigma = hexamine_m6.SIGMA_CONCENTRATION  # [kg/kg]
    fitted_rows = fitted["A"][0][:3]  # [kg/kg per parameter unit]
    plan_rows = _hand_evaluation(4.9).sensitivities[:2]  # [kg/kg per parameter unit]
    size_information = (
        np.outer(fitted["A"][0][3], fitted["A"][0][3]) / hexamine_m6.SIGMA_SIZE ** 2
    )  # [1 / (p_i * p_j)]

    def precision(count, rho):
        """Closed-form inverse of an autoregressive covariance [1 / (kg/kg)**2].

        It is tridiagonal: 1 at both ends of the diagonal, ``1 + rho**2``
        inside and ``-rho`` beside it, over ``sigma**2 * (1 - rho**2)``.
        """
        diagonal = np.full(count, 1.0 + rho ** 2)
        diagonal[[0, -1]] = 1.0
        beside = -rho * (np.eye(count, k=1) + np.eye(count, k=-1))
        return (np.diag(diagonal) + beside) / (sigma ** 2 * (1.0 - rho ** 2))

    for position, rho in enumerate((0.0, correlation)):
        before = fitted_rows.T @ precision(3, rho) @ fitted_rows + size_information
        added = plan_rows.T @ precision(2, rho) @ plan_rows
        # Two 2x2 determinants of well-conditioned matrices: round-off only.
        assert row["growth_gain"][position] == pytest.approx(
            np.log(np.linalg.det(before + added) / np.linalg.det(before)), rel=1e-10
        )
    assert row["growth_gain"][1] != pytest.approx(row["growth_gain"][0], rel=1e-3)


@pytest.mark.unit
def test_a_plan_at_the_metastable_limit_is_not_feasible():
    fitted = {"A": (np.array([[1.0e-3, 2.0e-3], [3.0e-3, 1.0e-3], [5.0, -8.0]]), 2)}
    row = hexamine_design.summarize_plan(
        _hand_evaluation(hexamine_design.METASTABLE_ZONE_LOWER_K), fitted, (0.0,)
    )
    assert row["feasible"] is False


@pytest.mark.unit
def test_recommendation_takes_the_feasible_plan_with_the_best_worst_case():
    rows = [
        {"name": "too deep", "feasible": False, "limit_cost_rise": [9.0, 8.0]},
        {"name": "good once", "feasible": True, "limit_cost_rise": [1.0, 0.2]},
        {"name": "steady", "feasible": True, "limit_cost_rise": [0.5, 0.4]},
    ]
    assert hexamine_design.recommend(rows)["name"] == "steady"
    assert hexamine_design.recommend(rows[::-1])["name"] == "steady"
    with pytest.raises(ValueError, match="No plan stays below 5 K"):
        hexamine_design.recommend(rows[:1])


@pytest.mark.unit
def test_scan_plans_cross_seed_mass_and_cooling_rate_with_seed_mass_slowest():
    plans = hexamine_design.scan_plans((0.0005, 0.002), (0.2, 0.3, 0.45))
    assert list(plans) == [
        "seed_0.5g_cool_0.2",
        "seed_0.5g_cool_0.3",
        "seed_0.5g_cool_0.45",
        "seed_2g_cool_0.2",
        "seed_2g_cool_0.3",
        "seed_2g_cool_0.45",
    ]
    assert plans["seed_2g_cool_0.45"] == {
        "seeding_c": 40.0,
        "seed_mass": 0.002,
        "ramp_start_min": 35.0,
        "cooling_rate_c_min": 0.45,
        "size_schedule": "end",
    }


@pytest.mark.assimulo
@pytest.mark.integration
def test_only_the_low_seed_fast_cooling_candidate_moves_the_nucleation_limit(
    lognormal_case,
):
    pytest.importorskip("assimulo")
    calibration = hexamine_design.read_published_calibration("lognormal")
    fitted = hexamine_design.fitted_run_sensitivities(lognormal_case, calibration.growth)
    correlations = (0.0, 0.91)  # [-], independent and the larger fitted value
    rows = {
        name: hexamine_design.summarize_plan(
            hexamine_design.evaluate_plan(
                lognormal_case,
                name,
                hexamine_m6.CANDIDATE_PLANS[name],
                calibration.growth,
                np.array(LIMIT_THETA),
            ),
            fitted,
            correlations,
        )
        for name in ("low_seed_fast_cool", "baseline_repeat_a")
    }

    # Expected values come from a separate implementation, the crystallizer
    # of the hexamine notebook with its own finite differences and refit,
    # printed to the digits given. Tolerances are one unit of the last digit
    # for temperatures and sizes and 0.05 for the dimensionless scores.
    expected = {
        # undercooling [K], product [um], at the limit [um], gains [-], rises [-]
        "low_seed_fast_cool": (6.7, 524.0, 470.0, (1.96, 2.15), (2.42, 1.64)),
        "baseline_repeat_a": (3.3, 435.0, 426.0, (0.75, 0.66), (0.05, 0.04)),
    }
    for name, (undercooling, product, at_limit, gains, rises) in expected.items():
        row = rows[name]
        assert row["peak_undercooling_k"] == pytest.approx(undercooling, abs=0.1)
        assert row["product_um"] == pytest.approx(product, abs=1.0)
        assert row["product_at_limit_um"] == pytest.approx(at_limit, abs=1.0)
        np.testing.assert_allclose(row["growth_gain"], gains, atol=0.05, rtol=0)
        np.testing.assert_allclose(row["limit_cost_rise"], rises, atol=0.05, rtol=0)

    assert rows["low_seed_fast_cool"]["feasible"] is False
    assert rows["baseline_repeat_a"]["feasible"] is True
    # The final size carries the larger part of the forecast once the
    # concentration errors are correlated.
    low = rows["low_seed_fast_cool"]
    assert low["limit_cost_rise_without_size"][1] < 0.5 * low["limit_cost_rise"][1]
