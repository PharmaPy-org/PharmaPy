"""Real constant-response fits qualify failed bootstrap draws and covariance.

The mean of [1, 2, 3, 4, 5] g/L is exactly 3 g/L. One evaluation fits
that seed but cannot fit bootstrap datasets with different means.
"""

import json
import warnings
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.optimize import Bounds, least_squares
from scipy.stats import t

from PharmaPy.ParamEstim import Experiment, Measurement, ParameterEstimation
from PharmaPy.StatsModule import StatisticsClass, _interval_bounds, _linearized_covariance
from test_statistics_bootstrap_state import _seeded

pytestmark = pytest.mark.unit


# Real fixture construction and independent qualification helpers.
def mean_model(parameters, times):
    """Evaluate a constant concentration.

    Parameters
    ----------
    parameters : array_like
        Mean concentration [g/L], shape (1,).
    times : array_like
        Sampling coordinates [-].

    Returns
    -------
    numpy.ndarray
        Concentrations [g/L], shape (n_times, 1).
    """
    return np.full((len(times), 1), parameters[0])


def scipy_optimizer(seed, objective_fun, gradient_fun, **options):
    """Use real SciPy through the native custom-optimizer interface.

    Parameters
    ----------
    seed : array_like
        Initial parameters [model parameter units], shape (n_parameters,).
    objective_fun : callable
        Native objective; ``out_array=True`` returns weighted residuals [-].
    gradient_fun : callable
        Native gradient callback [1 / parameter unit]. SciPy's forward differences
        are used here, so this callback is not required by the adapter.
    **options : dict
        Native solver options, including evaluation budget [-] and parameter bounds.

    Returns
    -------
    scipy.optimize.OptimizeResult
        Real solver status and fitted values [model parameter units].
    """
    return least_squares(partial(objective_fun, out_array=True), seed, **options)


def shared_optimizer(seed, objective_fun, gradient_fun, *, bounds):
    """Apply one shared numerical range through real SciPy least squares.

    Parameters
    ----------
    seed : ndarray
        Initial values in fitted parameter order and units.
    objective_fun, gradient_fun : callable
        Native residual and derivative callbacks. SciPy differences residuals.
    bounds : None
        Required keyword delegating constraints to the adapter. Reported
        limits are output metadata and must never be replayed as input.

    Returns
    -------
    scipy.optimize.OptimizeResult
        Fit with the applied limits in the adapter's single-pair layout.
    """
    assert bounds is None, 'Expected explicit bounds=None on every fit'
    limits = [(0., np.inf)]  # [parameter units] nonnegative concentrations and rates
    result = scipy_optimizer(seed, objective_fun, gradient_fun, bounds=limits[0])
    result['bounds'] = limits  # [parameter units]
    return result


def scipy_parameters(seed, objective_fun, gradient_fun, **options):
    """Expose a real SciPy solution through the metadata-optional custom API.

    Parameters
    ----------
    seed : array_like
        Initial concentration [g/L], shape (1,).
    objective_fun, gradient_fun : callable
        Native residual and gradient callbacks.
    **options : dict
        Real SciPy options, in their documented units.

    Returns
    -------
    tuple
        Fitted concentrations [g/L] and explicitly unknown success metadata.
    """
    result = scipy_optimizer(seed, objective_fun, gradient_fun, **options)
    return result.x, {'success': None}


def mean_estimator(values, budget=64, bounds=(0., 6.), *, custom=False):
    """Fit a mean with known unit measurement standard deviation.

    Parameters
    ----------
    values : array_like
        Observations [g/L].
    budget : int, optional
        Evaluation budget [-]; 64 permits convergence for this linear case.
    bounds : tuple, optional
        Lower and upper mean concentration [g/L].
    custom : bool, optional
        Exercise the native custom-optimizer entry point with real SciPy.
        Otherwise use the native built-in least-squares entry point.

    Returns
    -------
    ParameterEstimation
        Real fitted estimator seeded at 3 g/L.
    """
    experiment = Experiment({'mean': Measurement('mean', np.arange(len(values)),
        values, uncertainty=1., units='g/L', x_units=None)})
    estimator = ParameterEstimation(mean_model, [3.], {'mean': experiment},
        output_names=('mean',), name_params=['mean'], dx_finitediff=1e-6)
    method = scipy_optimizer if custom else 'least_squares'
    estimator.optimize_fn(method=method, bounds=bounds,
        optim_options={'max_nfev': budget}, verbose=False)
    return estimator


def affine_model(parameters, times):
    """Evaluate concentration with a constant production rate.

    Parameters
    ----------
    parameters : array_like
        Initial concentration [g/L] and production rate [g/(L s)].
    times : array_like
        Sampling times [s].

    Returns
    -------
    numpy.ndarray
        Concentrations [g/L], shape (n_times, 1).
    """
    return (parameters[0] + parameters[1]*times)[:, None]


# Public-path regressions, independent balances, and failure qualification.
@pytest.mark.parametrize('custom', [False, True])
def test_bootstrap_marks_unsuccessful_refits_without_changing_fit(custom):
    """Retain failure status through both native optimizer entry points.

    Parameters
    ----------
    custom : bool
        Use the real custom SciPy adapter instead of the built-in entry point.
    """
    values = np.arange(1., 6.)  # [g/L], symmetric observations about 3
    estimator = mean_estimator(values, budget=1, custom=custom)
    statistics = StatisticsClass(estimator)
    samples = _seeded(statistics.get_bootsamples, 32)[0]  # [g/L]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        draws = _seeded(statistics.bootstrap_params, 32)  # [g/L]
    failed = np.isnan(draws[:, 0])
    assert failed.any()
    diagnostics = [item for item in caught
                   if 'Bootstrap optimization failed' in str(item.message)]
    assert len(diagnostics) == failed.sum()
    assert all('sample' in str(item.message) for item in diagnostics)
    assert len(statistics.bootstrap_failures) == failed.sum()
    expected = np.mean(samples, axis=1)[:, 0]  # [g/L], exact sample optima
    np.testing.assert_array_equal(failed, np.abs(expected-3.) > 1e-8)
    assert [entry['sample_index'] for entry in statistics.bootstrap_failures] == np.flatnonzero(failed).tolist()
    np.testing.assert_allclose(estimator.params_convg, [3.])
    np.testing.assert_array_equal(estimator.y_data[0][:, 0], values)


@pytest.mark.parametrize('custom', [False, True])
def test_bootstrap_adequate_budget_recovers_sample_means(custom):
    """Recover independently calculated sample means through both entry points.

    Parameters
    ----------
    custom : bool
        Use the real custom SciPy adapter instead of the built-in entry point.
    """
    estimator = mean_estimator(np.arange(1., 6.), custom=custom)
    statistics = StatisticsClass(estimator)
    samples = _seeded(statistics.get_bootsamples, 32)[0]  # [g/L]
    draws = _seeded(statistics.bootstrap_params, 32)  # [g/L]
    np.testing.assert_allclose(draws, np.mean(samples, axis=1), atol=1e-7, rtol=0.)
    assert statistics.bootstrap_failures == []


def test_single_observation_absolute_information_is_defined():
    with pytest.warns(RuntimeWarning, match='degrees of freedom'):
        estimator = mean_estimator([3.])
    assert np.isnan(estimator.covar_params).all()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        covariance = estimator.get_covariance(include_mse=False)
    assert not caught
    np.testing.assert_allclose(covariance, [[1.]], rtol=1e-8)


@pytest.mark.parametrize('bounds', [(0., 4.), Bounds(0., 4.)])
@pytest.mark.parametrize('custom', [False, True])
def test_intervals_warn_when_crossing_parameter_bounds(bounds, custom):
    """Preserve untruncated intervals for both native optimization routes.

    Parameters
    ----------
    bounds : tuple or scipy.optimize.Bounds
        Mean concentration limits [g/L].
    custom : bool
        Use the real custom SciPy adapter instead of the built-in entry point.
    """
    estimator = mean_estimator([1., 2., 3., 4., 5.], bounds=bounds, custom=custom)
    np.testing.assert_array_equal(estimator.info_opt['active_mask'], [0])
    np.testing.assert_allclose(estimator.params_convg, [3.])
    with pytest.warns(RuntimeWarning, match='bound'):
        intervals = estimator.get_confidence_intervals(verbose=False)
    assert intervals['mean'][1] > 4.  # [g/L], diagnostic preserved, never clipped


def test_custom_ambiguous_bounds_warn_without_losing_intervals():
    """A two-parameter custom layout cannot be inferred from the fitted values."""
    times = np.arange(5.)  # [s]; five observations for two independent parameters
    offsets = np.array([.1, -.2, .2, -.2, .1])  # [g/L]; orthogonal to constant and time columns
    initial = 3.  # [g/L]; synthetic intercept
    rate = 1.  # [g/(L s)]; synthetic constant production rate
    values = initial + rate * times + offsets  # [g/L]; orthogonal noise preserves both exact coefficients
    bounds = ([0., 0.], [2 * initial, 2 * rate])  # [g/L; g/(L s)] per side; positive ranges twice the true coefficients
    experiment = Experiment({'concentration': Measurement('concentration', times,
        values, uncertainty=1., units='g/L', x_units='s')})
    intervals = []
    for method in ('least_squares', scipy_optimizer, shared_optimizer):
        estimator = ParameterEstimation(affine_model, [initial, rate], {'run': experiment},
            output_names=('concentration',), name_params=['initial', 'rate'])
        if method is shared_optimizer:
            estimator.optimize_fn(method=method, optim_options={'bounds': None}, verbose=False)
        else:
            estimator.optimize_fn(method=method, bounds=bounds, verbose=False)
        np.testing.assert_allclose(estimator.params_convg, [initial, rate], rtol=1e-7, atol=0.)  # [g/L; g/(L s)]; independently known linear-fit coefficients
        if callable(method):
            with pytest.warns(RuntimeWarning, match='Custom optimizer bounds cannot be interpreted'):
                result = estimator.get_confidence_intervals(verbose=False)
        else:
            result = estimator.get_confidence_intervals(verbose=False)
        intervals.append(np.array([result['initial'], result['rate']]))  # [g/L; g/(L s)]
        assert intervals[-1].shape == (2, 2)
        assert np.isfinite(intervals[-1]).all()
    for custom in intervals[1:]:
        np.testing.assert_allclose(custom, intervals[0], rtol=1e-7, atol=0.)  # [-] finite-difference roundoff


def test_custom_bootstrap_preserves_explicit_none_and_reported_limits():
    """The adapter requires the keyword even when choosing its own limits."""
    estimator = mean_estimator(np.arange(1., 6.))
    estimator.optimize_fn(method='custom', verbose=False,
                          optim_options={'optimizer': shared_optimizer, 'bounds': None})
    statistics = StatisticsClass(estimator)
    samples = _seeded(statistics.get_bootsamples, 32)[0]  # [g/L] same draws as the mean test
    draws = _seeded(statistics.bootstrap_params, 32)  # [g/L]
    np.testing.assert_allclose(draws, np.mean(samples, axis=1), atol=1e-7, rtol=0.)
    np.testing.assert_array_equal(estimator.info_opt['bounds'], [(0., np.inf)])
    assert estimator.optim_options['bounds'] is None


def test_pairwise_accepts_finite_draws_and_rejects_failed_refits():
    """Plot both draw sources before and after computing intervals, then fail one refit."""
    times = np.arange(5.)  # [s] overdetermined straight line
    values = np.array([3., 4., 5., 6., 7.1])  # [g/L] unit slope with one perturbed endpoint
    seed = [3., 1.]  # [g/L, g/(L s)] unperturbed intercept and slope
    estimator = ParameterEstimation(affine_model, seed, times, values)
    estimator.optimize_fn(verbose=False)
    statistics = StatisticsClass(estimator)
    draws = _seeded(statistics.bootstrap_params, 32)  # [g/L, g/(L s)] as in the mean fit
    assert np.isfinite(draws).all()
    # Intercept limits use the fit variance for stored draws and the
    # sample variance for explicitly supplied draws, both with n - 2 DOF.
    fit_sd = np.sqrt(estimator.covar_params[0, 0])  # [g/L]
    draw_sd = np.std(draws[:, 0], ddof=1)  # [g/L]
    critical = t.ppf((1 + statistics.alpha) / 2, len(times) - 2)  # [-] two-sided
    for source, deviation in ((None, fit_sd), (draws, draw_sd)):
        axes = statistics.plot_pairwise(boots=source)
        try:
            limits = [line.get_xdata()[0] for line in axes[1, 0].lines
                      if np.isclose(*line.get_xdata(), rtol=0., atol=0.)]  # [g/L] vertical lines
            expected = estimator.params_convg[0] + np.array([-1, 1]) * critical * deviation  # [g/L]
            np.testing.assert_allclose(sorted(limits), expected, rtol=1e-12)  # [-] covariance roundoff
        finally:
            plt.close(axes[0, 0].figure)
    draws[0] = np.nan  # [g/L, g/(L s)] one failed refit
    for source in (draws, None):
        with pytest.raises(ValueError, match='nonfinite'):
            statistics.plot_pairwise(boots=source)


def test_interval_bounds_preserve_ipopt_parameter_pairs():
    """Qualify the solver-independent IPOPT layout without substituting a solver."""
    lower, upper = _interval_bounds([(0., 4.), (None, 7.)], ['first', 'second'], 'IPOPT')  # [g/L]; second parameter is unbounded below
    np.testing.assert_array_equal(lower, [0., -np.inf])
    np.testing.assert_array_equal(upper, [4., 7.])


def test_information_assessment_uses_exact_mean_derivative():
    """Separate a verified mean derivative from an unchecked JSON report."""
    estimator = mean_estimator([1., 2., 3., 4., 5.])
    # Unit standard deviations make d(weighted residual)/d(mean) exactly one.
    exact = np.ones((1, 5))  # [L/g]
    report = estimator.assess_information([1.], 1e-5, exact)
    assert report['full_rank']
    assert report['derivative_refinement_checked']
    np.testing.assert_allclose(report['scaled_singular_values'], [np.sqrt(5.)], rtol=1e-8)
    assert report['relative_derivative_discrepancy'] < 1e-8
    unchecked = estimator.assess_information([1.], 1e-5)
    assert json.loads(json.dumps(unchecked, allow_nan=False))['full_rank'] is True
    assert unchecked['relative_derivative_discrepancy'] is None
    assert not unchecked['derivative_refinement_checked']


def test_information_rejects_unrepresentable_spectrum():
    """Five unit derivatives have norm sqrt(5), exceeding two."""
    estimator = mean_estimator(np.arange(1., 6.))
    scale = np.finfo(float).max / 2  # [g/L] finite entries but overflowing norm
    reference = np.full((1, 5), np.finfo(float).max / 2)  # [L/g] same limit for the error norm
    tolerance = 1e-5  # [-] same derivative resolution as the mean fit above
    safe = estimator.assess_information([scale / 2], tolerance)
    assert safe['full_rank']
    with pytest.raises(ValueError, match='rescale'):
        estimator.assess_information([scale], tolerance)
    with pytest.raises(ValueError, match='rescale'):
        estimator.assess_information([1.], tolerance, reference)


@pytest.mark.parametrize('invalid', [True, 1 + 1j])
def test_information_rejects_nonreal_inputs(invalid):
    """Reject Boolean and complex data before casting to floats.

    Parameters
    ----------
    invalid : bool or complex
        Invalid entry in a scale [g/L], relative tolerance [-] or derivative [L/g].
    """
    estimator = mean_estimator(np.arange(1., 6.))
    tolerance = 1e-5  # [-] same derivative resolution as the mean fit
    with pytest.raises(TypeError, match='parameter_scales'):
        estimator.assess_information([invalid], tolerance)
    with pytest.raises(TypeError, match='relative_tolerance'):
        estimator.assess_information([1.], invalid)
    with pytest.raises(TypeError, match='reference_jacobian'):
        estimator.assess_information([1.], tolerance, np.full((1, 5), invalid))
    with pytest.raises(TypeError, match='reference_jacobian'):
        estimator.assess_information([1.], tolerance, [[invalid, 1., 1., 1., 1.]])


@pytest.mark.parametrize('scales,tolerance', [([0.], 1e-5), ([1.], 0.), ([1.], np.nan)])
def test_information_assessment_rejects_invalid_resolution(scales, tolerance):
    estimator = mean_estimator([1., 2., 3., 4., 5.])
    with pytest.raises(ValueError, match='parameter_scales|relative_tolerance'):
        estimator.assess_information(scales, tolerance)


@pytest.mark.parametrize('duration_s,scales,expected_rank',
                         [(4., [1., 1.], 2), (4e-6, [1., 1.], 1),
                          (4., [1., 1e-6], 1)])
def test_information_resolves_only_measured_parameter_directions(duration_s, scales, expected_rank):
    """Separate observation-window and declared-parameter-scale resolution.

    Parameters
    ----------
    duration_s : float
        Observation duration [s]; six decades separate the two cases.
    scales : list of float
        Initial concentration [g/L] and rate [g/(L s)] scales.
    expected_rank : int
        Independently resolved direction count [-].
    """
    times = np.linspace(0., duration_s, 5)  # [s], resolved vs extremely short observation window
    values = 3. + times  # [g/L], c0=3 g/L and rate=1 g/(L s)
    experiment = Experiment({'concentration': Measurement('concentration', times,
        values, uncertainty=1., units='g/L', x_units='s')})
    estimator = ParameterEstimation(affine_model, [3., 1.], {'run': experiment},
        output_names=('concentration',), dx_finitediff=1e-6)
    estimator.optimize_fn(method='least_squares', verbose=False)
    exact = np.vstack((np.ones(5), times))  # [L/g; L s/g], known SD=1 g/L
    # A 1e-5 resolved fraction separates the deliberately six-decade windows.
    report = estimator.assess_information(scales, 1e-5, exact)
    assert report['resolved_rank'] == expected_rank
    assert report['full_rank'] == (expected_rank == 2)


def test_intervals_warn_after_unsuccessful_optimization():
    estimator = mean_estimator([4., 5., 6., 7., 8.], budget=1)
    assert not estimator.info_opt['success']
    with pytest.warns(RuntimeWarning, match='unsuccessful fit'):
        estimator.get_confidence_intervals(verbose=False)


def test_information_reference_discrepancy_sets_resolution_floor():
    """A declared derivative error larger than the weak direction hides it."""
    times = np.arange(5.)  # [s], affine design with Gram matrix [[5, 10], [10, 30]]
    values = 3. + times  # [g/L], initial concentration 3 g/L and rate 1 g/(L s)
    experiment = Experiment({'concentration': Measurement('concentration', times,
        values, uncertainty=1., units='g/L', x_units='s')})
    estimator = ParameterEstimation(affine_model, [3., 1.], {'run': experiment},
        output_names=('concentration',), dx_finitediff=1e-6)
    estimator.optimize_fn(method='least_squares', verbose=False)
    exact = np.vstack((np.ones(5), times))  # [L/g; L s/g], unit concentration SD
    # Eigenvalues of the independently derived 2-by-2 Gram matrix solve
    # lambda**2 - 35*lambda + 50 = 0. The gap allows a perturbation floor
    # above the weaker singular value but below the stronger one.
    weak = np.sqrt((35. - np.sqrt(1025.)) / 2.)  # [-], unit physical scales
    error = 1.5 * weak  # [-], deliberately exceeds the weak singular value
    reference = exact.copy()  # [L/g; L s/g]
    reference[1, 0] += error  # [L s/g], one-entry perturbation has spectral norm error
    resolved = estimator.assess_information([1., 1.], 1e-5, exact)
    unresolved = estimator.assess_information([1., 1.], 1e-5, reference)
    assert resolved['resolved_rank'] == 2
    assert unresolved['resolved_rank'] == 1
    np.testing.assert_allclose(unresolved['relative_derivative_discrepancy'],
        error / np.sqrt((35. + np.sqrt(1025.)) / 2.), rtol=1e-7)


def test_zero_local_variance_warns_without_manufacturing_noise():
    """Exactly constant observations give zero SSE, not proven certainty."""
    estimator = mean_estimator([3., 3., 3., 3., 3.])
    np.testing.assert_array_equal(estimator.covar_params, [[0.]])
    with pytest.warns(RuntimeWarning, match='Zero local variance'):
        intervals = estimator.get_confidence_intervals(verbose=False)
    np.testing.assert_array_equal(intervals['mean'], [3., 3.])


@pytest.mark.parametrize('custom', [False, True])
def test_bounded_bootstrap_retains_constraints_and_stored_layout(custom):
    """Compare every constrained draw with its exact scalar convex optimum.

    Parameters
    ----------
    custom : bool
        Exercise either the native SciPy route or its real custom adapter.
    """
    bounds = ([0.], [3.1])  # [g/L], original mean 3 is interior, some draws exceed 3.1
    estimator = mean_estimator([1., 2., 3., 4., 5.], bounds=bounds, custom=custom)
    stored = estimator.info_opt['bounds']  # [g/L]
    np.testing.assert_array_equal(stored, bounds)
    bounds[1][0] = 6.  # [g/L], caller mutation must not relax the accepted fit
    statistics = StatisticsClass(estimator)
    samples = _seeded(statistics.get_bootsamples, 32)[0]  # [g/L]
    means = np.mean(samples, axis=1)  # [g/L], exact unconstrained scalar optima
    assert np.any(means > 3.1)
    expected = np.minimum(means, 3.1)  # [g/L], analytic constrained quadratic minimum
    draws = _seeded(statistics.bootstrap_params, 32)  # [g/L]
    np.testing.assert_allclose(draws, expected, atol=1e-6, rtol=0.)
    np.testing.assert_array_equal(estimator.info_opt['bounds'], ([0.], [3.1]))
    accepted_info = estimator.info_opt
    with pytest.raises(ValueError, match='outside of provided bounds|`x0` is infeasible'):
        estimator.optimize_fn(method='least_squares', bounds=(0., 2.), verbose=False)
    assert estimator.info_opt is accepted_info
    np.testing.assert_array_equal(estimator.info_opt['bounds'], ([0.], [3.1]))
    estimator.optimize_fn(method='least_squares', verbose=False)
    assert estimator.info_opt['bounds'] is None


def test_unknown_custom_status_is_not_reported_as_failure():
    """Unknown status stays unknown; actual SciPy fits still yield valid draws."""
    estimator = mean_estimator([1., 2., 3., 4., 5.])
    estimator.optimize_fn(method=scipy_parameters, verbose=False)
    assert estimator.info_opt['success'] is None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        estimator.get_confidence_intervals(verbose=False)
        draws = _seeded(StatisticsClass(estimator).bootstrap_params, 8)  # [g/L]
    assert not [item for item in caught if 'unsuccessful' in str(item.message)]
    assert np.isfinite(draws).all()


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_native_nonfinite_custom_results_raise_specific_validation_error(value):
    """Pin the native boundary used before bootstrap can inspect solver status.

    This deterministic result contract needs no substitute optimizer. The
    public custom-fit rejection and rollback path is exercised separately in
    test_paramestim_custom_optimizer_and_scipy_records.

    Parameters
    ----------
    value : float
        Invalid fitted concentration [g/L].
    """
    with pytest.raises(ValueError,
                       match='^Custom optimizer returned non-finite parameter values$'):
        ParameterEstimation._unpack_custom_optimizer_result([value], 1)


def test_covariance_preserves_positive_dof_rounding_contract():
    """Pin legacy IEEE rounding separately from the exact scientific variance."""
    jacobian = np.ones((1, 4))  # [L/g], unit noise for four mean observations
    residuals = np.array([1., -1., 2., -2.])  # [-], zero mean and squared norm 10
    covariance, _, _, diagnostic = _linearized_covariance(
        jacobian, residuals, 3, ['mean'], include_mse=True)  # [(g/L)**2], four observations minus one parameter
    assert diagnostic is None
    # Legacy multiplication rounds (1/3)*10 downward before the exact /4.
    # This is a deliberate bitwise compatibility contract, not a scientific
    # tolerance: the exact independent variance is (10/3)/4 = 5/6.
    legacy_variance = float.fromhex('0x1.aaaaaaaaaaaaap-1')  # [(g/L)**2], IEEE-754 legacy result
    assert covariance[0, 0].hex() == legacy_variance.hex()
    assert covariance[0, 0] == pytest.approx(5. / 6., rel=np.finfo(float).eps)  # [-], one relative rounding unit


@pytest.mark.parametrize('bounds', [([-10., .5], [10., 2.]),
                                   [(None, 10.), (.5, 2.)],
                                   Bounds([-10., .5], [10., 2.])])
def test_native_bounds_keep_parameter_order_and_supported_layouts(bounds):
    """Distinct parameter ranges expose a transposed or swapped bound layout.

    Parameters
    ----------
    bounds : tuple, list or scipy.optimize.Bounds
        Initial concentration limits [g/L] and rate limits [g/(L s)],
        in each supported native SciPy representation. The legacy pair
        layout uses None to disambiguate its two-by-two shape.
    """
    times = np.arange(5.)  # [s], affine design with five observations
    offsets = np.array([1., -2., 2., -2., 1.])  # [g/L], orthogonal to both design columns
    values = 3. + times + offsets  # [g/L], independently known intercept 3 and slope 1
    experiment = Experiment({'concentration': Measurement('concentration', times,
        values, uncertainty=1., units='g/L', x_units='s')})
    estimator = ParameterEstimation(affine_model, [3., 1.], {'run': experiment},
        output_names=('concentration',), name_params=['initial', 'rate'])
    estimator.optimize_fn(method='least_squares', bounds=bounds, verbose=False)
    np.testing.assert_allclose(estimator.params_convg, [3., 1.], rtol=1e-7)
    np.testing.assert_array_equal(estimator.info_opt['active_mask'], [0, 0])
    with pytest.warns(RuntimeWarning, match='touch or cross a parameter bound'):
        intervals = estimator.get_confidence_intervals(verbose=False)
    # SSE=14 and inverse design Gram [[.6,-.2],[-.2,.1]] give a
    # wide intercept interval still inside [-10,10] and a rate interval
    # crossing [.5,2]. Neither interval may be clipped to those bounds.
    assert -10. < intervals['initial'][0] < intervals['initial'][1] < 10.
    assert intervals['rate'][0] < .5 < 2. < intervals['rate'][1]


def test_bounds_follow_optimized_subset_with_fixed_initial_concentration():
    """The single retained range belongs to rate, not the fixed intercept."""
    times = np.arange(5.)  # [s], five observations identify one variable slope
    values = 10. + times + np.array([1., -2., 2., -2., 1.])  # [g/L], slope-orthogonal residuals
    experiment = Experiment({'concentration': Measurement('concentration', times,
        values, uncertainty=1., units='g/L', x_units='s')})
    estimator = ParameterEstimation(affine_model, [10., 1.], {'run': experiment},
        optimize_flags=[False, True], output_names=('concentration',),
        name_params=['initial', 'rate'])
    estimator.optimize_fn(method='least_squares', bounds=([.5], [2.]), verbose=False)
    np.testing.assert_array_equal(estimator.info_opt['bounds'], ([.5], [2.]))
    np.testing.assert_allclose(estimator.params_convg, [1.], rtol=1e-7)
    with pytest.warns(RuntimeWarning, match='touch or cross a parameter bound'):
        intervals = estimator.get_confidence_intervals(verbose=False)
    assert list(intervals) == ['rate']
    assert intervals['rate'][0] < .5
    np.testing.assert_array_equal(estimator.param_seed, [10., 1.])
