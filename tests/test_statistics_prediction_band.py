"""Bands of model predictions over sets of parameter vectors (#359).

Scope: ``StatsModule.prediction_band`` and
``StatisticsClass.draw_parameters``. Fixtures: hand-written parameter sets
with a prediction linear in them, and the straight-line fit of
``test_paramestim_parameter_profile``, whose covariance is known by hand.
Core lane.
"""
import numpy as np
import pytest

import test_paramestim_parameter_profile as line_case
import test_paramestim_rank_deficient_covariance as deficient
from PharmaPy.StatsModule import StatisticsClass, prediction_band

pytestmark = pytest.mark.unit

# Covariance of the intercept [mol/L] and the slope [mol/L/s] of the line
# fitted in ``line_case`` when its declared standard deviation 0.5 mol/L is
# absolute: 0.5**2 * (1/4 + 1.5**2 / 5) = 0.175 for the intercept,
# 0.5**2 / 5 = 0.05 for the slope and -0.5**2 * 1.5 / 5 = -0.075 between
# them (times average 1.5 s, sum of squared deviations 5 s**2).
LINE_COVARIANCE = np.array([[0.175, -0.075], [-0.075, 0.05]])
# Residual mean square of that fit: 10.8 over 2 degrees of freedom. The
# covariance the estimator stores by default is scaled by it.
MEAN_SQUARE = 5.4  # [-]
NORMAL_975 = 1.959964  # [-] 97.5 % quantile of the standard normal (tables: 1.96)
DRAW_SEED = 20261130  # [-] arbitrary fixed NumPy seed


def test_band_is_the_pointwise_quantile_of_the_predictions():
    # Five parameter vectors [level, slope]; the prediction is level + slope * x at x = 0 and x = 2,
    # so the predictions are 1, 2, 3, 4, 5 at x = 0 and 3, 2, 11, 6, 5 at x = 2.
    sets = np.array([[1.0, 1.0], [2.0, 0.0], [3.0, 4.0], [4.0, 1.0], [5.0, 0.0]])
    points = np.array([0.0, 2.0])

    band = prediction_band(lambda theta: theta[0] + theta[1] * points, sets, alpha=0.5)

    np.testing.assert_array_equal(band.predictions, [[1, 3], [2, 2], [3, 11], [4, 6], [5, 5]])
    # Sorted: 1 2 3 4 5 and 2 3 5 6 11. The quartiles are the second and fourth values.
    np.testing.assert_allclose(band.lower, [2.0, 3.0], rtol=1e-14)
    np.testing.assert_allclose(band.median, [3.0, 5.0], rtol=1e-14)
    np.testing.assert_allclose(band.upper, [4.0, 6.0], rtol=1e-14)
    assert band.alpha == 0.5
    # At 90 % the quantiles 0.05 and 0.95 sit 0.2 of a step inside the extremes.
    wide = prediction_band(lambda theta: theta[0] + theta[1] * points, sets, alpha=0.9)
    np.testing.assert_allclose(wide.lower, [1.2, 2.2], rtol=1e-14)
    np.testing.assert_allclose(wide.upper, [4.8, 10.0], rtol=1e-14)
    # The whole set gives the envelope, and the order of the vectors does not matter.
    envelope = prediction_band(lambda theta: theta[0] + theta[1] * points, sets[[3, 0, 4, 2, 1]], alpha=1)
    np.testing.assert_array_equal(envelope.lower, [1.0, 2.0])
    np.testing.assert_array_equal(envelope.upper, [5.0, 11.0])
    np.testing.assert_allclose(envelope.median, band.median, rtol=1e-14)
    np.testing.assert_array_equal(envelope.predictions[0], [4.0, 6.0])


def test_band_keeps_the_shape_of_a_prediction():
    sets = np.array([[1.0], [3.0], [2.0]])
    grid = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])  # two outputs at three points

    band = prediction_band(lambda theta: theta[0] * grid, sets, alpha=1.0)

    assert band.predictions.shape == (3, 2, 3)
    np.testing.assert_array_equal(band.lower, grid)
    np.testing.assert_array_equal(band.median, 2.0 * grid)
    np.testing.assert_array_equal(band.upper, 3.0 * grid)
    # A single number is a prediction too, and one vector gives a band of no width.
    single = prediction_band(lambda theta: 4.0 * theta[0], [[2.5]])
    assert (single.lower, single.median, single.upper) == (10.0, 10.0, 10.0)


def test_a_model_that_reuses_its_output_array_keeps_every_prediction():
    points = np.array([1.0, 2.0])
    work = np.empty(2)  # written anew by every call, as a solver that reuses its output buffer does

    def reusing(theta):
        np.multiply(theta[0], points, out=work)
        return work

    band = prediction_band(reusing, [[1.0], [3.0], [2.0]], alpha=1)

    np.testing.assert_array_equal(band.predictions, [[1.0, 2.0], [3.0, 6.0], [2.0, 4.0]])
    np.testing.assert_array_equal(band.lower, [1.0, 2.0])
    np.testing.assert_array_equal(band.median, [2.0, 4.0])
    np.testing.assert_array_equal(band.upper, [3.0, 6.0])


def test_draws_follow_the_given_covariance():
    statistics = StatisticsClass(line_case.fitted())
    # [[4, 2], [2, 5]] is L @ L.T with L = [[2, 0], [1, 2]].
    np.random.seed(DRAW_SEED)
    normal = np.random.standard_normal((3, 2))
    np.random.seed(DRAW_SEED)
    draws = statistics.draw_parameters(3, covar_params=[[4.0, 2.0], [2.0, 5.0]])

    expected = np.column_stack((line_case.INTERCEPT + 2.0 * normal[:, 0],
                                line_case.SLOPE + normal[:, 0] + 2.0 * normal[:, 1]))
    np.testing.assert_allclose(draws, expected, rtol=line_case.FIT_RTOL)

    # Without a covariance the estimator's own is used: the hand-worked one times the mean square.
    np.random.seed(DRAW_SEED)
    own = statistics.draw_parameters(3)
    factor = np.linalg.cholesky(MEAN_SQUARE * LINE_COVARIANCE)
    np.testing.assert_allclose(own, [line_case.INTERCEPT, line_case.SLOPE] + normal @ factor.T, rtol=line_case.FIT_RTOL)
    # They are the draws bootstrap_confid evaluates.
    np.random.seed(DRAW_SEED)
    np.testing.assert_array_equal(statistics.bootstrap_confid(3, plot=False)[0], own)


def test_band_of_a_fitted_line_is_that_of_linear_regression():
    statistics = StatisticsClass(line_case.fitted())
    times = np.array([0.0, 1.5, 10.0])  # [s] the last one far outside the data
    np.random.seed(DRAW_SEED)
    draws = statistics.draw_parameters(4000, covar_params=LINE_COVARIANCE)

    band = prediction_band(lambda theta: theta[0] + line_case.OFFSET + theta[1] * times, draws)

    # Variance of the line at t: 0.175 - 0.15 t + 0.05 t**2, that is 0.175, 0.0625 and 3.675.
    deviation = np.sqrt([0.175, 0.0625, 3.675])  # [mol/L]
    centre = 1.1 + 1.1 * times  # [mol/L]
    # A quantile at level p from m draws has a standard error of sqrt(p (1 - p) / m) / density: for
    # p = 0.025, m = 4000 and the normal density 0.0584 at 1.96, 0.042 standard deviations. Three of
    # them bound the limits; the median (density 0.399) is ten times tighter.
    assert np.all(np.abs(band.lower - (centre - NORMAL_975 * deviation)) < 0.13 * deviation)
    assert np.all(np.abs(band.upper - (centre + NORMAL_975 * deviation)) < 0.13 * deviation)
    assert np.all(np.abs(band.median - centre) < 0.06 * deviation)


def test_predictions_that_cannot_form_a_band_are_refused():
    sets = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match=r"prediction of parameter set 1 \(\[3.0, 4.0\]\) is not finite"):
        prediction_band(lambda theta: np.array([1.0, np.inf if theta[0] > 2 else 0.0]), sets)
    with pytest.raises(ValueError, match=r"parameter set 1 has shape \(3,\); the first one has \(1,\)"):
        prediction_band(lambda theta: np.ones(int(theta[0])), sets)
    for bad in ([1.0, 2.0], np.empty((0, 2)), np.empty((2, 0)), np.ones((2, 2, 2))):
        with pytest.raises(ValueError, match="one parameter vector per row"):
            prediction_band(lambda theta: theta, bad)
    with pytest.raises(TypeError, match="parameter_sets must hold real numbers"):
        prediction_band(lambda theta: theta, [["a", "b"]])
    for bad in (0.0, 1.5, -0.2, float("nan")):
        with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\]"):
            prediction_band(lambda theta: theta, sets, alpha=bad)
    for bad in ("0.9", True):
        with pytest.raises(TypeError, match="alpha must be a real number"):
            prediction_band(lambda theta: theta, sets, alpha=bad)
    with pytest.raises(ZeroDivisionError):
        prediction_band(lambda theta: 1 / 0, sets)


def test_draws_that_cannot_be_made_are_refused():
    statistics = StatisticsClass(line_case.fitted())
    with pytest.raises(ValueError, match="num_samples"):
        statistics.draw_parameters(0)
    with pytest.raises(ValueError, match="covar_params has shape"):
        statistics.draw_parameters(2, covar_params=np.eye(3))

    unidentified, _, _, _, _ = deficient.fit("no_effect", "LM")
    with pytest.raises(ValueError, match="StatisticsClass.draw_parameters needs the linearized parameter covariance"):
        StatisticsClass(unidentified).draw_parameters(2)
    with pytest.raises(ValueError, match="StatisticsClass.bootstrap_confid needs the linearized parameter covariance"):
        StatisticsClass(unidentified).bootstrap_confid(2, plot=False)
