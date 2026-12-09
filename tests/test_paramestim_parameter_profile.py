"""Objective profile of one parameter with the others refitted (#352).

Scope: ``ParameterEstimation.profile_parameter`` and
``StatsModule.ParameterProfile``. Fixture: a straight line through four
points, whose profiles are parabolas worked out by hand below, and
hand-built profiles for the limits. Core lane; every fit takes
milliseconds.
"""
import pickle

import numpy as np
import pytest
from scipy.optimize import Bounds

import test_paramestim_mcr_observation_masks as mcr_case
from PharmaPy.ParamEstim import Experiment, Measurement, ParameterEstimation
from PharmaPy.StatsModule import ParameterProfile

pytestmark = pytest.mark.unit

# A concentration rising with time, y = intercept + offset + slope * t.
TIMES = np.array([0.0, 1.0, 2.0, 3.0])  # [s]
OBSERVED = np.array([1.0, 3.0, 2.0, 5.0])  # [mol/L]
SIGMA = 0.5  # [mol/L] declared standard deviation of every observation
OFFSET = 0.25  # [mol/L] held fixed, in the middle of the parameter vector
# Least squares by hand: the times average 1.5 and the observations 2.75;
# sum (t - 1.5)**2 = 5 and sum (t - 1.5)(y - 2.75) = 5.5, so the slope is
# 1.1 and the line passes through 1.1 at t = 0. The residuals are
# -0.1, 0.8, -1.3, 0.6, their squares add to 2.7, and the objective is
# 2.7 / (2 * 0.5**2) = 5.4.
SLOPE = 1.1  # [mol/L/s]
INTERCEPT = 1.1 - OFFSET  # [mol/L]
FIT_OBJECTIVE = 5.4  # [-]
# Refits stop at the default tolerances of SciPy (gtol, xtol 1e-8) and of
# Levenberg-Marquardt (eps_1, eps_2 1e-8) on a problem linear in its
# parameters, which leaves errors far below this.
FIT_RTOL = 1e-6  # [-]
# 95 % quantiles from statistical tables: chi-square with one degree of
# freedom (3.841), F with 1 and 2 degrees of freedom (18.51) and F with 1
# and 30 degrees of freedom (4.171), to the digits SciPy gives.
CHI_SQUARE_95 = 3.841458820694124  # [-]
F_95_1_2 = 18.512820512820493  # [-]
F_95_1_30 = 4.1708767857666915  # [-]


def line(params, time_s):
    """Return intercept + offset + slope * t [mol/L] at the times [s]."""
    intercept, offset, slope = params
    return intercept + offset + slope * time_s


def slope_profile(slope):
    """Objective [-] and refitted intercept [mol/L] with the slope fixed.

    The best intercept puts the line through the averages,
    2.75 - 1.5 * slope, and the objective rises by
    (slope - 1.1)**2 * 5 / (2 * 0.5**2).
    """
    return FIT_OBJECTIVE + 10.0 * (slope - SLOPE) ** 2, 2.75 - OFFSET - 1.5 * slope


def intercept_profile(intercept):
    """Objective [-] and refitted slope [mol/L/s] with the intercept fixed.

    The best slope is sum t (y - level) / sum t**2 = (22 - 6 level) / 14
    with level = intercept + offset. The variance of the level is
    0.5**2 * (1/4 + 1.5**2 / 5) = 0.175, so the objective rises by
    (level - 1.1)**2 / 0.35.
    """
    level = intercept + OFFSET
    return FIT_OBJECTIVE + (level - 1.1) ** 2 / 0.35, (22.0 - 6.0 * level) / 14.0


def fitted(model=line, method="scipy", seed=(1.0, OFFSET, 0.0), **options):
    """Fit the intercept and the slope of the line; the offset stays fixed."""
    experiment = Experiment({"y": Measurement(0, TIMES, OBSERVED, uncertainty=SIGMA, units="mol/L")})
    estimator = ParameterEstimation(model, list(seed), experiments=experiment, optimize_flags=[True, False, True],
                                    name_params=["intercept", "offset", "slope"])
    estimator.optimize_fn(method=method, verbose=False, **options)
    return estimator


class RecordingLine:
    """The line as a model that keeps its state, like a unit operation."""

    def __init__(self, fails_at_slope=None):
        self.calls = []  # every parameter vector it was evaluated at
        self.fails_at_slope = fails_at_slope  # [mol/L/s]

    def __call__(self, params, time_s):
        self.calls.append(np.array(params, dtype=float))
        if params[2] == self.fails_at_slope:
            raise FloatingPointError("the model has no solution at slope %s" % params[2])
        return line(params, time_s)

    def first_call_at(self, slope):
        """Return the first parameter vector evaluated with this slope."""
        return next(call for call in self.calls if call[2] == slope)


@pytest.mark.parametrize("method, options", [
    ("scipy", {}), ("least_squares", {}), ("LM", {}),
    ("scipy", {"optim_options": {"x_scale": np.array([1.0, 0.5])}}),
    ("LM", {"optim_options": {"d_diag": np.array([1.0, 2.0])}})])
def test_profiles_of_a_line_are_the_hand_worked_parabolas(method, options):
    estimator = fitted(method=method, **options)
    slopes = np.array([2.1, 0.6, 1.6, -0.9])  # [mol/L/s] in no order, both sides

    profile = estimator.profile_parameter("slope", slopes)

    assert profile.parameter == "slope"
    assert profile.parameter_names == ("intercept", "slope")
    np.testing.assert_array_equal(profile.values, slopes)
    np.testing.assert_allclose(profile.objective, [15.4, 7.9, 7.9, 45.4], rtol=FIT_RTOL)
    np.testing.assert_allclose(profile.objective, slope_profile(slopes)[0], rtol=FIT_RTOL)
    np.testing.assert_allclose(profile.parameters[:, 0], [-0.65, 1.6, 0.1, 3.85], rtol=FIT_RTOL)
    np.testing.assert_array_equal(profile.parameters[:, 1], slopes)
    assert profile.converged.all()
    np.testing.assert_allclose(profile.estimates, [INTERCEPT, SLOPE], rtol=FIT_RTOL)
    assert profile.estimate == pytest.approx(SLOPE, rel=FIT_RTOL)
    assert profile.fit_objective == pytest.approx(FIT_OBJECTIVE, rel=FIT_RTOL)
    assert profile.num_data == 4

    # The other parameter: the offset sits between the two in the full vector.
    intercepts = np.array([1.55, 0.15])  # [mol/L]
    other = estimator.profile_parameter("intercept", intercepts)
    np.testing.assert_allclose(other.objective, [6.8, 6.8], rtol=FIT_RTOL)
    np.testing.assert_allclose(other.parameters, np.column_stack((intercepts, [0.8, 1.4])), rtol=FIT_RTOL)
    np.testing.assert_allclose(other.parameters[:, 1], intercept_profile(intercepts)[1], rtol=FIT_RTOL)


def test_limits_of_a_line_are_those_of_linear_regression():
    profile = fitted().profile_parameter("slope", [-1.9, 0.6, 1.6, 4.1])

    # Standard error of the slope: 0.5 / sqrt(5). With known errors the limits are 1.1 -+ 1.96 standard errors.
    half_width = np.sqrt(CHI_SQUARE_95) * SIGMA / np.sqrt(5.0)  # [mol/L/s]
    assert half_width == pytest.approx(0.43826, rel=1e-4)
    assert profile.interval(include_mse=False) == pytest.approx((SLOPE - half_width, SLOPE + half_width), rel=FIT_RTOL)
    # With the error scale from the residuals: mean square 10.8 / 2 and Student's t with 2 degrees of freedom.
    half_width = np.sqrt(F_95_1_2 * 5.4) * SIGMA / np.sqrt(5.0)  # [mol/L/s]
    assert half_width == pytest.approx(2.23572, rel=1e-5)
    assert profile.interval() == pytest.approx((SLOPE - half_width, SLOPE + half_width), rel=FIT_RTOL)
    # A scan that stops short of a limit reports none on that side.
    short = fitted().profile_parameter("slope", [0.9, 1.3, 1.6])
    assert short.interval(include_mse=False) == (-np.inf, pytest.approx(SLOPE + 0.43826, rel=1e-4))


def test_sensitivities_from_a_jacobian_function_follow_the_remaining_parameter():
    def two_parameter_line(params, time_s):
        return params[0] + params[1] * time_s

    def jacobian(params, time_s):
        return np.column_stack((np.ones_like(time_s), time_s))  # d/d intercept [-], d/d slope [s]

    experiment = Experiment({"y": Measurement(0, TIMES, OBSERVED, uncertainty=SIGMA)})
    estimator = ParameterEstimation(two_parameter_line, [1.0, 0.0], experiments=experiment, jac_fun=jacobian,
                                    name_params=["level", "slope"])
    estimator.optimize_fn(method="scipy", verbose=False)

    by_slope = estimator.profile_parameter("slope", [1.6, 0.6])
    by_level = estimator.profile_parameter("level", [1.8, 0.4])

    np.testing.assert_allclose(by_slope.objective, [7.9, 7.9], rtol=FIT_RTOL)
    np.testing.assert_allclose(by_slope.parameters[:, 0], [0.35, 1.85], rtol=FIT_RTOL)  # 2.75 - 1.5 slope
    np.testing.assert_allclose(by_level.objective, [6.8, 6.8], rtol=FIT_RTOL)
    np.testing.assert_allclose(by_level.parameters[:, 1], [0.8, 1.4], rtol=FIT_RTOL)


@pytest.mark.parametrize("bounds", [([0.5, -10.0], [2.0, 10.0]), Bounds([0.5, -10.0], [2.0, 10.0])],
                         ids=["pair of arrays", "Bounds"])
def test_refits_keep_the_bounds_of_the_remaining_parameters(bounds):
    estimator = fitted(bounds=bounds)

    profile = estimator.profile_parameter("slope", [2.1, 1.6])

    # Free, the intercept would go to -0.65 and 0.1; its lower bound 0.5 holds it. The residuals of
    # 0.75 + 2.1 t are 0.25, 0.15, -2.95, -2.05 (squares add to 12.99) and of 0.75 + 1.6 t
    # 0.25, 0.65, -1.95, -0.55 (4.59); the objective is twice those sums.
    np.testing.assert_allclose(profile.parameters[:, 0], [0.5, 0.5], rtol=FIT_RTOL)
    np.testing.assert_allclose(profile.objective, [25.98, 9.18], rtol=FIT_RTOL)
    # A value outside the bounds the scanned parameter had in the fit is still visited.
    outside = estimator.profile_parameter("intercept", [2.5])
    np.testing.assert_allclose(outside.objective, intercept_profile(2.5)[0], rtol=FIT_RTOL)


def test_a_fit_with_one_parameter_is_only_evaluated():
    def proportional(params, time_s):
        return params[0] * time_s

    experiment = Experiment({"y": Measurement(0, TIMES, OBSERVED, uncertainty=SIGMA)})
    estimator = ParameterEstimation(proportional, [1.0], experiments=experiment, name_params=["rate"])
    estimator.optimize_fn(method="scipy", verbose=False)

    profile = estimator.profile_parameter("rate", [1.0, 2.0])

    # Residuals of y = t are 1, 2, 0, 2 (squares add to 9) and of y = 2 t are 1, 1, -2, -1 (7).
    np.testing.assert_allclose(profile.objective, [18.0, 14.0], rtol=1e-12)
    np.testing.assert_array_equal(profile.parameters, [[1.0], [2.0]])
    assert profile.converged.all()
    assert profile.messages == ("No other parameter to refit",) * 2
    assert profile.estimate == pytest.approx(22.0 / 14.0, rel=FIT_RTOL)  # sum t y / sum t**2


def test_refits_go_outwards_from_the_estimate_and_start_from_their_neighbour():
    model = RecordingLine()
    estimator = fitted(model=model)
    model.calls.clear()

    estimator.profile_parameter("slope", [-0.4, 2.1, 0.6, 1.6])

    visited = [call[2] for call in model.calls if call[2] in (-0.4, 0.6, 1.6, 2.1)]
    first_visits = [visited.index(slope) for slope in (1.6, 2.1, 0.6, -0.4)]
    assert first_visits == sorted(first_visits)
    # 1.6 starts from the fit and 2.1 from the refit at 1.6 (intercept 0.1). On the other side 0.6 starts
    # from the fit again and -0.4 from the refit at 0.6 (intercept 1.6).
    assert model.first_call_at(1.6)[0] == pytest.approx(INTERCEPT, rel=FIT_RTOL)
    assert model.first_call_at(2.1)[0] == pytest.approx(0.1, rel=FIT_RTOL)
    assert model.first_call_at(0.6)[0] == pytest.approx(INTERCEPT, rel=FIT_RTOL)
    assert model.first_call_at(-0.4)[0] == pytest.approx(1.6, rel=FIT_RTOL)
    # A model that keeps its state is left at the accepted parameters.
    np.testing.assert_allclose(model.calls[-1], [INTERCEPT, OFFSET, SLOPE], rtol=FIT_RTOL)


def test_the_estimator_keeps_its_fit():
    estimator = fitted()
    kept = ("params_convg", "info_opt", "covar_params", "param_seed", "map_variable", "map_fixed", "name_params",
            "name_params_plot", "optim_options", "y_model", "resid_runs", "paramest_df")
    before = {name: getattr(estimator, name) for name in kept}
    values = {name: np.array(getattr(estimator, name), dtype=float)
              for name in ("params_convg", "covar_params", "param_seed")}
    residuals = estimator.info_opt["fun"].copy()

    estimator.profile_parameter("slope", [0.6, 1.6])

    for name, value in before.items():
        assert getattr(estimator, name) is value, name
    for name, value in values.items():
        np.testing.assert_array_equal(getattr(estimator, name), value)
    np.testing.assert_array_equal(estimator.info_opt["fun"], residuals)
    assert estimator.num_params == 2
    np.testing.assert_array_equal(estimator.map_variable, [True, False, True])


def test_a_failing_refit_propagates_and_leaves_the_fit_and_the_model_in_place():
    model = RecordingLine(fails_at_slope=1.6)
    estimator = fitted(model=model)
    accepted = estimator.params_convg

    with pytest.raises(FloatingPointError, match="no solution at slope 1.6"):
        estimator.profile_parameter("slope", [0.6, 1.6])

    assert estimator.params_convg is accepted
    np.testing.assert_allclose(model.calls[-1], [INTERCEPT, OFFSET, SLOPE], rtol=FIT_RTOL)


def test_refits_that_stop_early_are_flagged():
    # Seeded at the minimum, the fit meets its gradient test at once; one evaluation is not enough for a refit.
    estimator = fitted(seed=(INTERCEPT, OFFSET, SLOPE), optim_options={"max_nfev": 1})
    assert estimator.info_opt["success"]

    with pytest.warns(RuntimeWarning, match="max_nfev"):
        profile = estimator.profile_parameter("slope", [1.6, 3.0])

    assert not profile.converged.any()
    assert all("maximum number of function evaluations" in message for message in profile.messages)
    with pytest.warns(RuntimeWarning, match=r"refits at slope = \[1.6, 3.0\] did not converge"):
        profile.interval(include_mse=False)


def hand_built(values, objective, converged=None, num_data=31):
    """Return a profile of one parameter whose fit sits at 2.0 with objective 10."""
    return ParameterProfile(
        parameter="rate", parameter_names=("rate",), values=np.array(values, dtype=float),
        objective=np.array(objective, dtype=float), parameters=np.array(values, dtype=float)[:, None],
        converged=np.ones(len(values), dtype=bool) if converged is None else converged,
        messages=("",) * len(values), estimates=np.array([2.0]), fit_objective=10.0, num_data=num_data)


def test_limits_are_read_where_the_rise_crosses_the_threshold():
    profile = hand_built([4.0, 0.0, 3.0, 1.0], [12.5, 13.0, 10.5, 11.0])  # rises 2.5, 3, 0.5, 1
    np.testing.assert_allclose(profile.rise, [2.5, 3.0, 0.5, 1.0], rtol=1e-14)

    # Known errors: the rise may reach half the chi-square quantile, 1.9207. Below the fit that lies between
    # 1 (rise 1) and 0 (rise 3), above it between 3 (rise 0.5) and 4 (rise 2.5), on the square-root scale.
    root = np.sqrt(CHI_SQUARE_95 / 2)  # [-] 1.3859
    lower = 1.0 - (root - 1.0) / (np.sqrt(3.0) - 1.0)
    upper = 3.0 + (root - np.sqrt(0.5)) / (np.sqrt(2.5) - np.sqrt(0.5))
    assert (lower, upper) == pytest.approx((0.47284, 3.77663), rel=1e-4)
    assert profile.interval(include_mse=False) == pytest.approx((lower, upper), rel=1e-12)
    # Error scale from the residuals, 31 observations and one parameter: the rise may reach
    # 10 * 4.1709 / 30 = 1.3903.
    root = np.sqrt(10.0 * F_95_1_30 / 30.0)  # [-] 1.1791
    lower = 1.0 - (root - 1.0) / (np.sqrt(3.0) - 1.0)
    upper = 3.0 + (root - np.sqrt(0.5)) / (np.sqrt(2.5) - np.sqrt(0.5))
    assert (lower, upper) == pytest.approx((0.75534, 3.54003), rel=1e-4)
    assert profile.interval() == pytest.approx((lower, upper), rel=1e-12)
    # A higher confidence level moves the limits outwards.
    wider = profile.interval(alpha=0.99)
    assert wider[0] < lower and wider[1] > upper
    # At 99 % with known errors the rise may reach 6.635 / 2 = 3.32 (tables), more than any rise here.
    assert profile.interval(alpha=0.99, include_mse=False) == (-np.inf, np.inf)


def test_a_side_the_data_do_not_limit_is_reported_as_open():
    flat = hand_built([0.0, 1.0, 3.0], [10.0, 10.2, 10.1])
    assert flat.interval(include_mse=False) == (-np.inf, np.inf)

    one_sided = hand_built([0.0, 1.0, 3.0, 4.0], [10.0, 10.2, 10.1, 14.0])
    lower, upper = one_sided.interval(include_mse=False)
    assert lower == -np.inf
    # Between 3 (rise 0.1) and 4 (rise 4).
    root = np.sqrt(CHI_SQUARE_95 / 2)  # [-]
    assert upper == pytest.approx(3.0 + (root - np.sqrt(0.1)) / (2.0 - np.sqrt(0.1)), rel=1e-12)


def test_limits_are_measured_from_the_lowest_objective_found():
    # The refit at 1 is better than the fit at 2: the rises are 0 at 1, 1 at 2 and 3 at 3.
    profile = hand_built([1.0, 3.0], [9.0, 12.0])
    assert profile.minimum_objective == 9.0
    np.testing.assert_array_equal(profile.rise, [0.0, 3.0])
    root = np.sqrt(CHI_SQUARE_95 / 2)  # [-]
    assert profile.interval(include_mse=False) == (-np.inf, pytest.approx(2.0 + (root - 1.0) / (np.sqrt(3.0) - 1.0), rel=1e-12))

    # A value fixed at the estimate with a worse refit: the fit itself is the profile there.
    repeated = hand_built([2.0, 3.0], [10.4, 13.0])
    assert repeated.interval(include_mse=False)[1] == pytest.approx(2.0 + root / np.sqrt(3.0), rel=1e-12)


def test_the_profile_is_a_frozen_table():
    profile = fitted().profile_parameter("slope", [1.6, 0.6])

    frame = profile.to_frame()
    assert list(frame.columns) == ["objective", "rise", "converged", "intercept", "slope"]
    np.testing.assert_allclose(frame["objective"], [7.9, 7.9], rtol=FIT_RTOL)
    np.testing.assert_allclose(frame["rise"], [2.5, 2.5], rtol=FIT_RTOL)
    np.testing.assert_allclose(frame["intercept"], [0.1, 1.6], rtol=FIT_RTOL)
    np.testing.assert_array_equal(frame["slope"], [1.6, 0.6])
    assert frame["converged"].tolist() == [True, True]
    assert frame.attrs["parameter"] == "slope"
    assert frame.attrs["estimate"] == pytest.approx(SLOPE, rel=FIT_RTOL)
    assert frame.attrs["fit_objective"] == pytest.approx(FIT_OBJECTIVE, rel=FIT_RTOL)

    with pytest.raises(ValueError, match="read-only"):
        profile.objective[0] = 0.0
    copied = pickle.loads(pickle.dumps(profile))
    np.testing.assert_array_equal(copied.objective, profile.objective)
    np.testing.assert_array_equal(copied.parameters, profile.parameters)
    assert copied.messages == profile.messages and copied.parameter_names == profile.parameter_names
    assert not copied.parameters.flags.writeable


def test_limits_that_cannot_be_read_are_refused():
    profile = hand_built([1.0, 3.0], [11.0, 12.0])
    with pytest.raises(ValueError, match="alpha must be strictly between 0 and 1"):
        profile.interval(alpha=1.0)
    with pytest.raises(TypeError, match="alpha must be a real number"):
        profile.interval(alpha="0.95")
    with pytest.raises(ValueError, match="error scale cannot be estimated .*1 observed entries, 1 optimized"):
        hand_built([1.0, 3.0], [11.0, 12.0], num_data=1).interval()
    exact = ParameterProfile("rate", ("rate",), np.array([1.0]), np.array([2.0]), np.array([[1.0]]), np.array([True]),
                             ("",), np.array([2.0]), 0.0, 31)
    with pytest.raises(ValueError, match="error scale cannot be estimated .*lowest objective 0.0"):
        exact.interval()
    assert exact.interval(include_mse=False)[0] == pytest.approx(2.0 - np.sqrt(CHI_SQUARE_95 / 4), rel=1e-12)
    with pytest.raises(ValueError, match=r"objective is not finite at rate = \[3.0\]"):
        hand_built([1.0, 3.0], [11.0, np.nan]).interval(include_mse=False)
    # A fit whose own objective is lost has no rise to measure from: with refits at 4, 0 and 4 around it, both
    # sides would otherwise come back open.
    for lost in (np.nan, np.inf):
        unknown = ParameterProfile("rate", ("rate",), np.array([1.0, 2.5, 4.0]), np.array([4.0, 0.0, 4.0]),
                                   np.array([[1.0], [2.5], [4.0]]), np.ones(3, dtype=bool), ("",) * 3, np.array([2.0]),
                                   lost, 31)
        for include_mse in (False, True):
            with pytest.raises(ValueError, match=r"objective of the accepted fit is not finite \((nan|inf)\)"):
                unknown.interval(include_mse=include_mse)


def test_scans_that_cannot_be_run_are_refused():
    estimator = fitted()
    with pytest.raises(ValueError, match="exactly one optimized parameter of \\['intercept', 'slope'\\]; got 'offset'"):
        estimator.profile_parameter("offset", [0.1])
    with pytest.raises(ValueError, match="exactly one optimized parameter"):
        estimator.profile_parameter(1, [0.1])
    for values in ([], [[1.0, 2.0]], [1.0, np.nan], [1.0, np.inf], [1.5, 1.5]):
        with pytest.raises(ValueError, match="non-empty one-dimensional sequence of distinct finite numbers"):
            estimator.profile_parameter("slope", values)
    with pytest.raises(TypeError, match="values must hold real numbers"):
        estimator.profile_parameter("slope", ["high"])

    experiment = Experiment({"y": Measurement(0, TIMES, OBSERVED, uncertainty=SIGMA)})
    unfitted = ParameterEstimation(line, [1.0, OFFSET, 0.0], experiments=experiment)
    with pytest.raises(RuntimeError, match="needs a fitted estimator"):
        unfitted.profile_parameter("theta_1", [1.0])


def test_fits_the_scan_cannot_shorten_are_refused():
    def descent(seed, objective, gradient):
        """A custom optimizer: the least-squares solution of this linear problem in one step."""
        jacobian = gradient(seed, True)
        return seed - np.linalg.solve(jacobian @ jacobian.T, jacobian @ objective(seed, True))

    custom = fitted(method=descent)
    np.testing.assert_allclose(custom.params_convg, [INTERCEPT, SLOPE], rtol=FIT_RTOL)
    with pytest.raises(ValueError, match="supports fits made with .*this one used 'custom'"):
        custom.profile_parameter("slope", [1.6])

    def jacobian(params, time_s):
        return np.column_stack((np.ones_like(time_s), np.ones_like(time_s), time_s))

    experiment = Experiment({"y": Measurement(0, TIMES, OBSERVED, uncertainty=SIGMA)})
    analytic = ParameterEstimation(line, [1.0, OFFSET, 0.0], experiments=experiment, jac_fun=jacobian,
                                   optimize_flags=[True, False, True], name_params=["intercept", "offset", "slope"])
    analytic.optimize_fn(method="scipy", verbose=False)
    np.testing.assert_allclose(analytic.params_convg, [INTERCEPT, SLOPE], rtol=FIT_RTOL)
    with pytest.raises(ValueError, match="fixed parameters and sensitivities from the model or jac_fun"):
        analytic.profile_parameter("slope", [1.6])

    spectra = mcr_case._estimator(mcr_case.model_states_only, None)
    spectra.optimize_fn(verbose=False)
    with pytest.raises(ValueError, match="does not support MultipleCurveResolution"):
        spectra.profile_parameter(spectra.name_params[0], [1.0])
