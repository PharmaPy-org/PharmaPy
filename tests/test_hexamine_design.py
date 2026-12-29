"""Hexamine design for the nucleation limit: noise model, forecast and choice.

Core tests cover the arithmetic of ``examples.pat.hexamine_design`` on small
hand-built cases and on the analytic decay fit of ``test_experiment_design``.
One Assimulo test (79 simulations, about 2 min locally) runs ``design`` on two
plans. Its expected scores come from the model of
``examples/pat/hexamine/kinetics_from_measured_size.ipynb`` and its expected
limits from refits of the growth law at each nucleation rate.
"""
from __future__ import annotations

from shutil import copyfile, copytree

import numpy as np
import pytest
from scipy.optimize import minimize

import test_experiment_design as shared
from examples.pat import hexamine_design, hexamine_m6
from PharmaPy.ExperimentDesign import CandidateExperiment, rank_experiments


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
    # A whole number stored as a float is a valid count.
    np.testing.assert_array_equal(
        hexamine_design.observation_covariance(2.0, 1.0, 0.5), covariance
    )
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
    # The determinant of a negative definite 2x2 matrix is positive.
    for baseline in (np.zeros((2, 2)), -np.eye(2)):
        with pytest.raises(ValueError, match="must be positive definite"):
            hexamine_design.information_gain(baseline, 0.5 * np.eye(2))
    with pytest.raises(ValueError, match="must be positive definite"):
        hexamine_design.information_gain(np.eye(2), -3.0 * np.eye(2))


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


@pytest.mark.unit
def test_refitted_objective_matches_direct_minimization_over_two_runs():
    # Runs of unequal length, one with correlated errors, two free parameters.
    misses = [np.array([0.8, -0.3, 0.5]), np.array([-1.2, 0.4])]  # [observation unit]
    rows = [
        np.array([[1.0, 0.2], [0.5, -0.4], [0.3, 0.9]]),
        np.array([[0.7, 1.1], [-0.6, 0.3]]),
    ]  # [observation unit / parameter unit]
    noise = [hexamine_design.ar1_covariance(0.5, 3, 0.6), np.diag([0.04, 0.25])]

    def objective(delta):
        """Return half the weighted sum of squares [-] after moving by delta."""
        moved = [miss + row @ delta for miss, row in zip(misses, rows)]
        return sum(0.5 * m @ np.linalg.solve(c, m) for m, c in zip(moved, noise))

    direct = minimize(objective, np.zeros(2), method="BFGS", options={"gtol": 1e-10})
    lowest, move = hexamine_design.refitted_objective(misses, rows, noise)
    assert 0.0 < direct.fun < objective(np.zeros(2))
    assert lowest == pytest.approx(direct.fun, rel=1e-9)
    # A gradient of 1e-10 over a curvature above 1 bounds the error of the move.
    np.testing.assert_allclose(move, direct.x, rtol=0, atol=1e-7)


@pytest.mark.unit
def test_rise_and_limit_are_read_above_the_lowest_objective():
    # The square root of the rise is a straight line, so reading it is exact:
    # rise = (slope * log10_J)**2 reaches 1.92 at sqrt(1.92) / slope.
    nucleation = (0.0, 2.0, 4.0, 6.0)  # [log10(1/m**3/s)]
    slope = 0.3  # [-] per decade, crosses between the last two values
    objective = [7.0 + (slope * value) ** 2 for value in nucleation]  # [-]
    rise, limit = hexamine_design._rise_and_limit(nucleation, objective, 4.0)
    assert rise == pytest.approx((slope * 4.0) ** 2, rel=1e-12)
    assert limit == pytest.approx(
        np.sqrt(hexamine_design.NOMINAL_95_RISE) / slope, rel=1e-12
    )

    flat = [7.0, 7.1, 7.2, 7.3]  # [-], never 1.92 above the lowest
    assert hexamine_design._rise_and_limit(nucleation, flat, 2.0) == (
        pytest.approx(0.1, rel=1e-12),
        None,
    )


@pytest.mark.unit
def test_plan_times_end_at_the_end_of_the_ramp():
    # 35 min hold and 33 C at 0.45 C/min end at 108.33 min, between samples.
    off_grid = hexamine_m6.CANDIDATE_PLANS["low_seed_fast_cool"]
    times_s, count, size_rows, duration_min = hexamine_design._plan_times(off_grid)
    assert duration_min == pytest.approx(35.0 + 33.0 / 0.45, rel=shared.RTOL)
    np.testing.assert_allclose(times_s[:count], 300.0 * np.arange(1, 22), rtol=shared.RTOL)
    assert times_s[count:] == pytest.approx([6500.0], rel=shared.RTOL)  # [s]
    assert size_rows == (21,)
    end_c = hexamine_m6._cooling_program_c(40.0, times_s[-1:] / 60.0, 35.0, 0.45)
    assert end_c == pytest.approx([hexamine_m6.END_TEMPERATURE_C], rel=shared.RTOL)

    # Only the final size sample moves to the end of the ramp.
    mid_and_end = {**off_grid, "size_schedule": "mid_and_end"}
    assert hexamine_design._plan_times(mid_and_end)[2] == (10, 21)

    # A ramp that ends on a sample adds no time: 35 + 33 / 0.2 = 200 min.
    on_grid = hexamine_m6.CANDIDATE_PLANS["baseline_repeat_a"]
    times_s, count, size_rows, _ = hexamine_design._plan_times(on_grid)
    assert (times_s.size, count, size_rows) == (40, 40, (39,))
    assert times_s[-1] == pytest.approx(12000.0, rel=shared.RTOL)  # [s]


@pytest.fixture(scope="module")
def lognormal_case():
    """Hexamine dataset with the lognormal seed; loading needs no solver."""
    return hexamine_m6.load_case(seed="lognormal")


@pytest.mark.unit
def test_peak_undercooling_of_a_held_solution_and_below_the_curve(lognormal_case):
    solubility = lognormal_case.solubility
    # A solution saturated at 30 C and cooled to 24.5 C is undercooled by 5.5 K.
    held = np.full(3, float(solubility.saturated_ratio(303.15)))  # [kg/kg]
    temperature_c = np.array([30.0, 24.5, 27.0])  # [C]
    assert hexamine_design.peak_undercooling(
        held, temperature_c, solubility
    ) == pytest.approx(5.5, rel=shared.RTOL)

    constant, linear, quadratic = solubility.coefficients
    below_minimum = constant - linear ** 2 / (4.0 * quadratic) - 1.0e-6  # [kg/kg]
    for bad in (below_minimum, np.nan):
        with pytest.raises(ValueError, match="below the working solubility curve"):
            hexamine_design.peak_undercooling(
                np.array([held[0], bad, held[2]]), temperature_c, solubility
            )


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


@pytest.mark.unit
def test_published_calibration_refuses_a_record_of_another_seed_or_input(tmp_path):
    copyfile(
        hexamine_m6.PUBLISHED_RECORDS_DIR / "hexamine_measured.json",
        tmp_path / "hexamine_lognormal.json",
    )
    with pytest.raises(ValueError, match="'lognormal' conflicts with record seed_model"):
        hexamine_design.read_published_calibration("lognormal", tmp_path)

    case = copytree(hexamine_m6.CASE, tmp_path / "hexamine")
    with (case / "digitized" / "run_d_concentration.csv").open("a") as altered:
        altered.write("999.0,0.05\n")  # one more digitized point
    with pytest.raises(ValueError, match="run_d_concentration.csv: the bytes differ"):
        hexamine_design.read_published_calibration("lognormal", case=case)


@pytest.mark.unit
def test_assumed_correlations_keep_the_order_of_the_fitted_runs():
    calibration = hexamine_design.PublishedCalibration(
        seed_model="lognormal",
        growth=(-7.4, 1.5),
        log10_j_limit=4.6,
        correlations={"D": 0.4, "A": 0.9},  # [-], run A above run D
    )
    assert hexamine_design.assumed_correlations(calibration) == (0.0, 0.9, 0.4)


def _hand_evaluation(peak_undercooling_k, peak_supersaturation=0.004):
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
        peak_supersaturation=peak_supersaturation,  # [kg/kg]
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
        _hand_evaluation(hexamine_m6.METASTABLE_ZONE_LOWER_C), fitted, (0.0,)
    )
    assert row["feasible"] is False


@pytest.mark.unit
@pytest.mark.parametrize("factor, within", [(1.0, True), (1.01, False)])
def test_summary_flags_supersaturation_beyond_the_measured_runs(factor, within):
    fitted = {"A": (np.array([[1.0e-3, 2.0e-3], [3.0e-3, 1.0e-3], [5.0, -8.0]]), 2)}
    peak = factor * hexamine_m6.OBSERVED_MAX_SUPERSATURATION  # [kg/kg]
    row = hexamine_design.summarize_plan(_hand_evaluation(4.0, peak), fitted, (0.0,))
    assert row["within_observed_supersaturation_envelope"] is within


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
def test_design_recommends_the_half_seed_run_and_forecasts_its_limits():
    pytest.importorskip("assimulo")
    recommended = "seed_0.5g_cool_0.2"
    plans = {
        # First in the growth ranking; its ramp ends between two samples.
        "low_seed_fast_cool": hexamine_m6.CANDIDATE_PLANS["low_seed_fast_cool"],
        **hexamine_design.scan_plans((0.0005,), (0.20,)),
    }
    result = hexamine_design.design("lognormal", plans)

    # Refit of the notebook's model at the published limit: log10_G_ref
    # [log10(m/s)], g [-], log10_J_ref [log10(1/m**3/s)]. The two models agree
    # to 0.002 in g; without the refit g would stay at 1.540.
    for value, expected, tolerance in zip(
        result["limit_theta"], (-7.4500, 1.5965, 4.6119), (5e-4, 5e-3, 5e-4)
    ):
        assert value == pytest.approx(expected, abs=tolerance)

    # Scores of the notebook's model with its own finite differences, for
    # independent errors and correlations of 0.68 and 0.91. Tolerances are one
    # unit of the last printed digit for temperatures and sizes and 0.05 for the
    # dimensionless scores.
    expected = {
        # undercooling [K], product [um], at the limit [um], gains [-], rises [-]
        "low_seed_fast_cool": (6.7, 529.0, 473.0, (1.96, 1.99, 2.15), (2.52, 1.69, 1.74)),
        recommended: (4.3, 537.0, 489.0, (1.16, 1.09, 0.95), (1.67, 1.10, 1.03)),
    }
    rows = {row["name"]: row for row in result["rows"]}
    assert list(rows) == list(plans)
    for name, (undercooling, product, at_limit, gains, rises) in expected.items():
        row = rows[name]
        assert row["peak_undercooling_k"] == pytest.approx(undercooling, abs=0.1)
        assert row["product_um"] == pytest.approx(product, abs=1.0)
        assert row["product_at_limit_um"] == pytest.approx(at_limit, abs=1.0)
        np.testing.assert_allclose(row["growth_gain"], gains, atol=0.05, rtol=0)
        np.testing.assert_allclose(row["limit_cost_rise"], rises, atol=0.05, rtol=0)
        # Both are predicted beyond the largest supersaturation of runs A to E.
        assert row["within_observed_supersaturation_envelope"] is False
        # The size carries most of the forecast once the errors are correlated.
        assert row["limit_cost_rise_without_size"][2] < 0.5 * row["limit_cost_rise"][2]
    assert rows["low_seed_fast_cool"]["feasible"] is False
    assert rows[recommended]["feasible"] is True
    assert result["recommended"] == recommended

    # Growth refitted with the model at each nucleation rate and correlation.
    # The module refits to first order: 0.05 covers the difference of 0.03.
    refitted = [
        # rise at the published limit today and with the run [-], limits
        # today and with the run [log10(1/m**3/s)]
        (1.92, 3.53, 4.61, 4.39),
        (0.61, 1.70, 5.04, 4.62),
        (0.57, 1.60, 5.06, 4.65),
    ]
    keys = ("rise_today", "rise_with_run", "limit_today", "limit_with_run")
    assert [entry["correlation"] for entry in result["limits"]] == result["correlations"]
    for entry, values in zip(result["limits"], refitted):
        assert [entry[key] for key in keys] == pytest.approx(values, abs=0.05)
