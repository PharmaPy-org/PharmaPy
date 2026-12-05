"""Rank and explain next experiments on the analytic calibration stand-in.

The synthetic hot/cold decay fit has an asymmetric two-parameter Jacobian,
mixed measurement units, and known independent or correlated prospective
errors. Small numerical boundary cases use the public report constructor.
All tests run in the core lane without an external design or ODE solver.
"""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

import test_paramestim_derivative_check as deriv
import test_paramestim_rank_deficient_covariance as deficient
import test_records_calibration as case
from PharmaPy.ExperimentDesign import (
    CandidateExperiment, pydex_prior, rank_experiments)
from PharmaPy.ParamEstim import Experiment, ParameterEstimation
from PharmaPy.StatsModule import IdentifiabilityReport

pytestmark = pytest.mark.unit

# Reverse calibration order in the input mapping to exercise keyed units.
UNITS = {'k': '1/s', 'rise': 'K*L/mol'}
INITIAL = case.CALLBACK['hot'][0]  # [mol/L], documented hot decay condition
TIMES = np.array([1.0, 2.0, 4.0])  # [s], three nonzero hot-run times
CONC_STD = case.HOT_CA_STD  # [mol/L]
TEMP_STD = case.HOT_T_STD  # [K]
# A shared concentration readout error correlates the two concentration
# samples. Use 1/2 to keep the determinant away from zero.
CORRELATION = 0.5  # [-]
CORRELATED_NOISE = np.array([
    [CONC_STD**2, CORRELATION * CONC_STD**2, 0],
    [CORRELATION * CONC_STD**2, CONC_STD**2, 0],
    [0, 0, TEMP_STD**2],
])  # [observation_i * observation_j], (c_A, c_A, T)
# Stability of the small full-rank Gram matrices: the reference and
# whitening/SVD methods incur several float64 operations per entry and
# the matrices are well conditioned in their Jacobi-scaled coordinates.
RTOL = case.ROUNDOFF_RTOL  # [-]


def mixed_sensitivities(point):
    """Evaluate exact sensitivities on the three-observation plan.

    Parameters
    ----------
    point : mapping
        Named fitted rise [K*L/mol] and rate k [1/s].

    Returns
    -------
    dict
        Three entries per parameter for c_A at 1 and 2 s and T at 4 s.
        Columns are in [observation unit / parameter unit].
    """
    derivatives = deriv.ident.rise_first_jacobian(
        [point['rise'], point['k']], TIMES, INITIAL)  # [observation unit / p]
    # Jacobian blocks are c_A then T. Pick the first two c_A and last T.
    selected = derivatives[[0, 1, -1]]  # [observation unit / p]
    return {'k': selected[:, 1], 'rise': selected[:, 0]}


def independent_information(fit):
    """Derive baseline, candidate and scale using closed-form decay.

    Parameters
    ----------
    fit : IdentifiabilityReport
        Accepted two-parameter decay fit in (rise [K*L/mol], k [1/s]) order.

    Returns
    -------
    baseline, increment : numpy.ndarray
        Two by two information matrices before variance scaling,
        with entries [1 / (p_i * p_j)].
    mse : float
        Residual mean square [-] from the documented calibration samples.
    """
    residuals, rows = deriv.closed_form(fit.estimates)  # [-], [1 / p_i]
    mse = np.mean(residuals**2) * len(residuals) / (len(residuals) - len(UNITS))  # [-]
    # Closed form for the inverse of the correlated 2x2 concentration block.
    # Only k affects concentration. Temperature contributes an independent
    # outer product of the rise and k derivatives.
    rise, rate = fit.estimates  # [K*L/mol], [1/s]
    remaining = INITIAL * np.exp(-rate * TIMES)  # [mol/L]
    early, later, temp_rate_term = TIMES * remaining  # [mol/L*s]
    concentration_info = (
        (early**2 + later**2 - 2 * CORRELATION * early * later)
        / (CONC_STD**2 * (1 - CORRELATION**2)))  # [s**2]
    temp_rise = (INITIAL - remaining[-1]) / TEMP_STD  # [mol/(K*L)]
    temp_rate = rise * temp_rate_term / TEMP_STD  # [s]
    increment = np.array([
        [temp_rise**2, temp_rise * temp_rate],
        [temp_rise * temp_rate, temp_rate**2 + concentration_info],
    ])  # [1 / (p_i * p_j)]
    return rows @ rows.T, increment, mse


@pytest.mark.parametrize('include_mse', [False, True])
def test_ranking_uses_pooled_information_and_preserves_parameter_coordinates(
        include_mse):
    fit = deriv.fitted_estimator().get_identifiability(include_mse=include_mse)
    baseline, increment, mse = independent_information(fit)  # [1/(p_i*p_j)], same, [-]
    baseline /= mse if include_mse else 1  # [1 / (p_i * p_j)]
    # Doubling each measurement's standard deviation quarters its Fisher
    # contribution, with no change to the candidate's raw sensitivities.
    lower_precision = 4 * CORRELATED_NOISE  # [observation_i * observation_j]
    candidates = [
        CandidateExperiment('z-tied', mixed_sensitivities, CORRELATED_NOISE),
        CandidateExperiment('less precise', mixed_sensitivities, lower_precision),
        CandidateExperiment('a-tied', mixed_sensitivities, CORRELATED_NOISE),
    ]
    # Reorder both observations and covariance axes, and swap returned keys.
    order = [2, 0, 1]

    def permuted(point):
        """Return the same derivatives [observation unit / p] reordered."""
        original = mixed_sensitivities(point)  # [observation unit / p]
        return {name: original[name][order] for name in ('rise', 'k')}

    reordered = CandidateExperiment('permuted', permuted,
                                    CORRELATED_NOISE[np.ix_(order, order)])
    design = rank_experiments(fit, candidates, parameter_units=UNITS)
    replay = rank_experiments(fit, candidates[::-1], parameter_units=UNITS)
    reordered_design = rank_experiments(fit, [reordered], parameter_units=UNITS)
    assert design.fit.parameter_names == ('rise', 'k')
    assert design.parameter_units == ('K*L/mol', '1/s')
    assert [result.name for result in design.candidates] == [
        'a-tied', 'z-tied', 'less precise']
    assert [result.name for result in replay.candidates] == [
        result.name for result in design.candidates]
    np.testing.assert_array_equal([r.score for r in replay.candidates],
                                  [r.score for r in design.candidates])

    for result, expected in zip(
            (*design.candidates, reordered_design.candidates[0]),
            (increment, increment, increment / 4, increment)):
        assert result.status == 'ranked'
        assert result.candidate_rank == result.combined_rank == 2
        assert not result.added_information.flags.writeable
        np.testing.assert_allclose(result.added_information, expected,
                                   rtol=RTOL, atol=0)
        # The determinant of a 2x2 matrix is the product of its diagonal
        # minus the squared off-diagonal. NumPy's determinant here uses LU.
        pooled_det = np.linalg.det(baseline + expected)  # [1 / (rise * k)**2]
        assert result.score == pytest.approx(np.log(pooled_det), rel=RTOL)
        assert result.log_information_gain == pytest.approx(
            np.log(pooled_det / np.linalg.det(baseline)), rel=RTOL)


def test_relative_candidate_uses_calibration_scale_without_rescaling_absolute():
    estimator = deriv.fitted_estimator()
    fit = estimator.get_identifiability(include_mse=True)
    _, increment, mse = independent_information(fit)  # [1/(p_i*p_j)], [-]
    assert 0 < mse < 1  # Measured spread of the synthetic calibration.
    candidates = [
        CandidateExperiment('absolute', mixed_sensitivities, CORRELATED_NOISE),
        CandidateExperiment('relative', mixed_sensitivities, CORRELATED_NOISE,
                            relative_noise=np.bool_(True)),
    ]
    design = rank_experiments(fit, candidates, parameter_units=UNITS)
    relative, absolute = design.candidates
    assert (relative.name, absolute.name) == ('relative', 'absolute')
    np.testing.assert_allclose(relative.added_information, increment / mse,
                               rtol=RTOL, atol=0)
    np.testing.assert_allclose(absolute.added_information, increment,
                               rtol=RTOL, atol=0)
    absolute_fit = estimator.get_identifiability(include_mse=False)
    invalid = rank_experiments(absolute_fit, candidates, parameter_units=UNITS)
    assert invalid.candidates[-1].status == 'failed'
    assert 'requires an estimated calibration variance scale' in (
        invalid.candidates[-1].diagnostic)


def test_candidate_rank_one_can_complete_a_rank_one_calibration():
    # Omit temperature from the calibration. Concentration depends on k
    # alone, so a new T observation at t > 0 resolves the unfitted direction.
    experiments = {
        name: Experiment({'c_A': exp.measurements['c_A']},
                         args=exp.args, kwargs=exp.kwargs)
        for name, exp in case.experiments_without_rise().items()
    }
    estimator = ParameterEstimation(
        case.decay_rise_first, list(deriv.SEED), experiments,
        name_params=list(deriv.NAMES), jac_fun=deriv.ident.rise_first_jacobian)
    with pytest.warns(RuntimeWarning, match=deficient.UNDEFINED):
        estimator.estimate_parameters(method='LM', verbose=False)
    fit = estimator.get_identifiability(include_mse=False)

    def concentration(point):
        """Return one c_A derivative row [mol/L / p] from the mixed plan."""
        return {name: values[:1]
                for name, values in mixed_sensitivities(point).items()}

    def temperature(point):
        """Return one T derivative row [K / p] from the mixed plan."""
        return {name: values[-1:]
                for name, values in mixed_sensitivities(point).items()}

    candidates = [
        CandidateExperiment('concentration', concentration, [[CONC_STD**2]]),
        CandidateExperiment('temperature', temperature, [[TEMP_STD**2]]),
    ]
    design = rank_experiments(fit, candidates, parameter_units=UNITS)
    temperature_result, concentration_result = design.candidates
    assert design.baseline_rank == 1
    assert temperature_result.name == 'temperature'
    assert temperature_result.status == 'ranked'
    assert temperature_result.candidate_rank == 1
    assert temperature_result.combined_rank == 2
    assert temperature_result.log_information_gain is None
    # For diag(0,B) plus h h^T, det = B*h_rise^2 (all mixed terms cancel).
    _, rate = fit.estimates  # [K*L/mol], [1/s]
    baseline_k = sum(
        (case.CALLBACK[run][0] * time * np.exp(-rate * time) / sigma)**2
        for run, column, time, _, sigma in case.OBSERVED_ENTRIES if column == 0
    )  # [s**2]
    h_rise = INITIAL * (1 - np.exp(-rate * TIMES[-1])) / TEMP_STD  # [mol/(K*L)]
    assert temperature_result.score == pytest.approx(
        np.log(baseline_k * h_rise**2), rel=RTOL)
    assert concentration_result.status == 'rank_deficient'
    assert concentration_result.combined_rank == 1
    assert concentration_result.score is None


def test_failed_candidates_have_context_and_do_not_interrupt_ranking():
    fit = deriv.fitted_estimator().get_identifiability(include_mse=False)

    def outside_domain(point):
        """Signal a failed plan at the named fit [1/s], [K*L/mol]."""
        raise RuntimeError(f"no feasible trajectory at k={point['k']:.3f} 1/s")

    def incomplete(point):
        """Return only the rate column [observation unit * s]."""
        return {'k': mixed_sensitivities(point)['k']}

    bad_covariance = CORRELATED_NOISE.copy()  # [observation_i * observation_j]
    # Negative temperature variance violates positive definiteness at construction.
    bad_covariance[-1, -1] *= -1
    with pytest.raises(ValueError, match='Noise covariance must be positive definite'):
        CandidateExperiment('bad-pd', mixed_sensitivities, bad_covariance)

    # Valid SPD covariance with four observations mismatches the three-row callback.
    wrong_shape_noise = np.eye(len(TIMES) + 1)  # [observation_i * observation_j]
    candidates = [
        CandidateExperiment('domain', outside_domain, CORRELATED_NOISE),
        CandidateExperiment('missing', incomplete, CORRELATED_NOISE),
        CandidateExperiment('noise', mixed_sensitivities, wrong_shape_noise),
        CandidateExperiment('valid', mixed_sensitivities, CORRELATED_NOISE),
    ]
    design = rank_experiments(fit, candidates, parameter_units=UNITS)
    assert [result.name for result in design.candidates] == [
        'valid', 'domain', 'missing', 'noise']
    domain, missing, noise = design.candidates[1:]
    assert domain.diagnostic == (
        f"Sensitivity evaluation: RuntimeError: no feasible trajectory "
        f"at k={fit.estimates[1]:.3f} 1/s")
    assert 'keyed by exactly the fitted parameters' in missing.diagnostic
    assert 'Noise covariance must have shape (3, 3)' in noise.diagnostic
    for failure in (domain, missing, noise):
        assert failure.status == 'failed'
        assert failure.added_information is failure.combined_rank is failure.score is None
    assert design.candidates[0].log_information_gain > 0


def orthogonal_fit(sensitivity=1.0, *, estimate=1.0, include_mse=False,
                   success=True):
    """Build a two-direction report for isolated numerical edge cases.

    Parameters
    ----------
    sensitivity : float or array_like
        Weighted derivative [1 / p_i], common or one per independent direction.
    estimate : float
        Nominal value [p_i] in each coordinate.
    include_mse : bool
        Request variance scaling on the exact, zero-residual case.
    success : bool or numpy.bool_
        Fit convergence flag.

    Returns
    -------
    IdentifiabilityReport
        Report on three weighted observations, one for each parameter and
        one at a point insensitive to both. The Fisher diagonal is the
        squared sensitivity in the absolute noise case [1 / p_i**2].
    """
    jacobian = np.asarray(sensitivity).reshape(-1, 1) * np.eye(2, 3)  # [1 / p_i]
    return IdentifiabilityReport.from_fit(
        jacobian, np.zeros(3), [estimate, estimate], ('rise', 'k'), 3,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=np.finfo(float).eps,
        include_mse=include_mse, convergence={'success': success})


@pytest.mark.parametrize('baseline_sensitivity, added_sensitivity', [
    # The tiny increment resolves positive gain even if log det rounds
    # to the baseline score. The large increment must retain both ranks
    # even if entries of the explicitly added Gram matrix lose F0.
    (1e75, 1e68), (1.0, 1e9),  # [1 / p_i], [1 / p_i]
])
def test_gain_survives_rounded_determinants(baseline_sensitivity,
                                            added_sensitivity):
    fit = orthogonal_fit(baseline_sensitivity, success=np.bool_(True))

    def collinear(point):
        """Return a one-observation sensitivity [1 / p_i] in both directions."""
        return {name: [added_sensitivity] for name in point}

    def no_information(point):
        """Return a zero derivative [1 / p_i] for each calibrated direction."""
        return {name: [0.0] for name in point}

    candidates = [
        CandidateExperiment('alphabetically first', no_information, [[1.0]]),
        CandidateExperiment('informative', collinear, [[1.0]]),
    ]  # Unit variance for one standardized observation [-].
    best, no_gain = rank_experiments(fit, candidates, parameter_units=UNITS).candidates
    assert best.name == 'informative' and best.status == 'ranked'
    assert best.candidate_rank == 1 and best.combined_rank == 2
    assert best.log_information_gain == pytest.approx(
        np.log1p(2 * (added_sensitivity / baseline_sensitivity)**2),
        rel=RTOL, abs=0)
    assert no_gain.log_information_gain == pytest.approx(0, abs=0)


def test_rank_repair_retains_directions_resolved_by_a_weaker_full_rank_plan():
    """Pool the same two sources in either order without losing a direction."""
    large = 1e8  # [1 / p_i], large enough to hide I under the pooled rank cutoff
    repeated = [[large, large]]  # [1 / p_i], one observed linear combination
    independent = np.eye(2)  # [1 / p_i], one observation per coordinate
    expected = np.log1p(2 * large**2)  # [-], log determinant of I + h h.T
    for baseline, prospective in ((repeated, independent),
                                  (independent, repeated)):
        # Pad to three observed rows with zero sensitivities at insensitive
        # sample points, giving a positive residual degrees of freedom.
        rows = np.asarray(baseline)  # [1 / p_i]
        jacobian = np.pad(rows.T, ((0, 0), (0, 3 - len(rows))))  # [1 / p_i]
        fit = IdentifiabilityReport.from_fit(
            jacobian, np.zeros(3), [1.0, 1.0], ('rise', 'k'), 3,
            noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
            jacobian_source='jac_fun', jacobian_rtol=np.finfo(float).eps,
            include_mse=False, convergence={'success': True})
        prospective_rows = np.asarray(prospective)  # [1 / p_i]

        def sensitivities(point):
            """Return the standardized sensitivity columns [1 / p_i]."""
            return dict(zip(point, prospective_rows.T))

        candidate = CandidateExperiment('next', sensitivities,
                                        np.eye(len(prospective_rows)))  # noise [-]
        result, = rank_experiments(fit, [candidate],
                                   parameter_units=UNITS).candidates
        assert result.status == 'ranked'
        assert result.combined_rank == 2
        assert result.score == pytest.approx(expected, rel=RTOL)

        if len(rows) == 1:
            # More samples in the already informed direction do not repair
            # rank. Use a large value to reveal spurious projection leakage.
            same_direction = 1e16  # [1 / p_i]

            def collinear(point):
                """Return another derivative [1 / p_i] along the prior row."""
                return {name: [same_direction] for name in point}

            redundant = CandidateExperiment('redundant', collinear, [[1.0]])
            unresolved, = rank_experiments(
                fit, [redundant], parameter_units=UNITS).candidates
            assert unresolved.status == 'rank_deficient'
            assert unresolved.combined_rank == 1


@pytest.mark.parametrize('derivatives', [(1e9, 1e9), (1e16, 1.0)])
def test_rank_one_plan_can_complete_rank_with_a_large_calibrated_component(derivatives):
    """Check det(diag(1, 0) + h h.T) = h_k**2 for disparate strengths."""
    fit = orthogonal_fit([1.0, 0.0])  # [1 / p_i], no baseline response to k

    def off_axis(point):
        """Return one sensitivity [1 / p_i] combining both directions."""
        return {name: [value] for name, value in zip(point, derivatives)}

    candidate = CandidateExperiment('next', off_axis, [[1.0]])  # noise [-]
    result, = rank_experiments(fit, [candidate], parameter_units=UNITS).candidates
    assert result.status == 'ranked' and result.combined_rank == 2
    assert result.score == pytest.approx(2 * np.log(derivatives[1]), abs=RTOL)


def test_roundoff_in_repeated_observations_does_not_inflate_gain():
    """Use the exact rank-one determinants to disambiguate two forecasts."""
    fit = orthogonal_fit()
    large = 1e16  # [1 / p_i], null singular-value roundoff is comparable to I
    competing_norm_squared = 5  # [-], between two repeats' factor 4 and a false gain

    def repeated(point):
        """Return identical sensitivity rows [1 / p_i] for both observations."""
        return {name: [large, large] for name in point}

    def single(point):
        """Return one larger sensitivity [1 / p_i] on the rise coordinate."""
        return {'rise': [np.sqrt(competing_norm_squared) * large], 'k': [0.0]}

    candidates = [
        CandidateExperiment('repeated', repeated, np.eye(2)),
        CandidateExperiment('single', single, [[1.0]]),
    ]  # Unit noise variances [-]
    best, other = rank_experiments(fit, candidates, parameter_units=UNITS).candidates
    assert (best.name, other.name) == ('single', 'repeated')
    assert best.candidate_rank == other.candidate_rank == 1
    assert best.log_information_gain == pytest.approx(
        np.log1p(competing_norm_squared * large**2), rel=RTOL)
    # Two independent repeats along (1, 1) give an eigenvalue 4*large**2.
    assert other.log_information_gain == pytest.approx(
        np.log1p(4 * large**2), rel=RTOL)


def test_baseline_subspace_roundoff_does_not_make_a_repeat_rank_repair():
    """Repeat an existing row beside a genuinely orthogonal new direction."""
    names = ('a', 'b', 'c')
    # The two rows annihilate (1,-2,1). The second is weaker so the
    # Gram eigensolve's null direction is sensitive to rounding.
    weak = 0.1  # [1 / p_i], one tenth of the first standardized derivative
    repeat_row = [0.0, weak, 2 * weak]  # [1 / p_i]
    rows = np.array([[1.0, 1.0, 1.0], repeat_row,
                     [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # [1 / p_i]
    fit = IdentifiabilityReport.from_fit(
        rows.T, np.zeros(len(rows)), np.ones(len(names)), names, len(rows),
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=np.finfo(float).eps,
        include_mse=False, convergence={'success': True})

    def repeated(point):
        """Return a calibration row [1 / p_i] as a prospective observation."""
        return {name: [entry] for name, entry in zip(point, repeat_row)}

    def orthogonal(point):
        """Return the missing direction [1 / p_i] as one observation."""
        return {name: [entry] for name, entry in zip(point, (1., -2., 1.))}

    def weaker(point):
        """Return half the sensitivity [1 / p_i] in the missing direction."""
        return {name: [entries[0] / 2] for name, entries in orthogonal(point).items()}

    def missing(_point):
        """Return no derivative columns."""
        return {}

    candidates = [CandidateExperiment('redundant', repeated, [[1.0]]),
                  CandidateExperiment('orthogonal', orthogonal, [[1.0]]),
                  CandidateExperiment('missing', missing, [[1.0]]),
                  CandidateExperiment('weaker', weaker, [[1.0]])]
    result = rank_experiments(fit, candidates, parameter_units=dict.fromkeys(names, '[-]'))
    assert result.baseline_rank == 2
    repair, weaker_repair, repeat, failed = result.candidates
    assert [plan.name for plan in result.candidates] == [
        'orthogonal', 'weaker', 'redundant', 'missing']
    assert repair.combined_rank == 3 and repair.status == 'ranked'
    # The three-row sensitivity determinant is 6*weak, so the Gram
    # determinant is its square. Added rows of zeros contribute nothing.
    assert repair.score == pytest.approx(2 * np.log(6 * weak), rel=RTOL)
    assert weaker_repair.score == pytest.approx(2 * np.log(3 * weak), rel=RTOL)
    assert repeat.status == 'rank_deficient'
    assert repeat.combined_rank == 2 and repeat.score is None
    assert failed.status == 'failed'


def test_zero_baseline_reports_rank_repair_and_no_determinant_ratio():
    """A fit with no sensitivity obtains all its information from the plan."""
    fit = orthogonal_fit(sensitivity=0.0)

    def sensitivities(point):
        """Return independent sensitivity rows [1 / p_i] of norms 1 and 2."""
        return {'rise': [1.0, 0.0], 'k': [0.0, 2.0]}

    candidate = CandidateExperiment('next', sensitivities, np.eye(2))  # noise [-]
    design = rank_experiments(fit, [candidate], parameter_units=UNITS)
    result, = design.candidates
    assert design.baseline_rank == 0
    assert result.candidate_rank == result.combined_rank == 2
    assert result.status == 'ranked'
    assert result.log_information_gain is None
    assert result.score == pytest.approx(np.log(4), rel=RTOL)  # det diag(1,4)


def test_structural_and_correlated_null_directions_survive_reordering():
    """Resolve two different null directions under every parameter order."""
    names = ('a', 'b', 'c', 'd')
    weak = 1e-4  # [1 / p_i], weaker calibration row coupled to a, b, c
    new_direction = 1e-7  # [1 / p_d], sole response to d in the pooled rows
    rows = np.array([
        [1, 1, 1, 0], [0, weak, 2 * weak, 0],
        [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
    ])  # [1 / p_i]
    next_rows = np.array([[1, -2, 1, 0], [1, 1, 1, new_direction]])  # [1 / p_i]
    expected = 2 * np.log(6 * weak * new_direction)  # log det in fitted units
    # Computing the pooled determinant from the baseline Gram matrix
    # amplifies roundoff by the inverse weak eigenvalue (of order weak**2).
    score_atol = np.finfo(float).eps * len(rows) / weak**2  # [-], log rounding
    for order in permutations(range(len(names))):
        ordered_names = tuple(names[index] for index in order)
        fit = IdentifiabilityReport.from_fit(
            rows[:, order].T, np.zeros(len(rows)), np.ones(len(names)),
            ordered_names, len(rows), noise_model='declared_uncertainty',
            measurement_units={'y': '[-]'}, jacobian_source='jac_fun',
            jacobian_rtol=np.finfo(float).eps, include_mse=False,
            convergence={'success': True})

        def sensitivities(_point):
            """Return the same two sensitivity rows [1 / p_i] by name."""
            return dict(zip(names, next_rows.T))

        candidate = CandidateExperiment('next', sensitivities, np.eye(2))  # noise [-]
        design = rank_experiments(fit, [candidate],
                                  parameter_units=dict.fromkeys(names, '[-]'))
        result, = design.candidates
        assert design.baseline_rank == 2
        assert result.combined_rank == len(names), order
        assert result.score == pytest.approx(expected, rel=0, abs=score_atol)


def test_projected_singular_value_requires_resolution_above_baseline_roundoff():
    """Reject a roundoff-only mode within a two-dimensional null space."""
    names = ('a', 'b', 'c', 'd')
    # Two independent calibration rows and three observations insensitive
    # to these coordinates. Their exact null direction has a vector
    # (2, -1, -4, 3), which the partial candidate also annihilates.
    weak = 0.01  # [1 / p_i], a smaller but resolved calibration direction
    baseline_rows = np.array([
        [1, 1, 1, 1], [0, weak, 2 * weak, 3 * weak],
        [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
    ])  # [1 / p_i]
    first_new = np.array([1, -2, 1, 0])  # [1 / p_i], first of two new directions
    second_new = [2, -1, -4, 3]  # [1 / p_i], orthogonal to all prior rows
    # The large retained-direction component leaks through the computed
    # null basis enough to upset the SVD test on normalized columns.
    multiple = 1e4  # [-], amplifies the calibrated component alone
    partial = np.array([first_new + multiple * baseline_rows[1], first_new])  # [1 / p_i]
    all_directions = np.vstack((partial, second_new))  # [1 / p_i]
    fit = IdentifiabilityReport.from_fit(
        baseline_rows.T, np.zeros(len(baseline_rows)), np.ones(len(names)),
        names, len(baseline_rows), noise_model='declared_uncertainty',
        measurement_units={'y': '[-]'}, jacobian_source='jac_fun',
        jacobian_rtol=np.finfo(float).eps, include_mse=False,
        convergence={'success': True})

    def partially_informative(_point):
        """Return prospective sensitivities [1 / p_i] for two samples."""
        return dict(zip(names, partial.T))

    def fully_informative(_point):
        """Return prospective sensitivities [1 / p_i] for three samples."""
        return dict(zip(names, all_directions.T))

    candidates = [
        CandidateExperiment('one new direction', partially_informative, np.eye(2)),
        CandidateExperiment('both new directions', fully_informative, np.eye(3)),
    ]  # Unit noise variances [-]
    design = rank_experiments(fit, candidates, parameter_units=dict.fromkeys(names, '[-]'))
    complete_result, partial_result = design.candidates
    assert design.baseline_rank == 2
    assert complete_result.name == 'both new directions'
    assert complete_result.combined_rank == 4 and complete_result.status == 'ranked'
    assert partial_result.combined_rank == 3 and partial_result.status == 'rank_deficient'
    assert partial_result.score is None


def test_covariance_symmetry_accepts_roundoff_and_detects_actual_asymmetry():
    """Compose an error covariance from unequal measurement deviations."""
    fit = orthogonal_fit()
    # These deviations and a correlation of 0.3 expose rounding
    # differences when scaling the elements in opposite orders.
    deviation = np.array([0.1, 0.7])  # [-], standardized observation deviations
    correlation = 0.3  # [-], nonzero coupling with a well-conditioned correlation
    rounded = (deviation[:, None] * [[1, correlation], [correlation, 1]]
               ) * deviation  # [observation_i * observation_j]
    assert rounded[0, 1] != rounded[1, 0]
    asymmetric = rounded.copy()  # [observation_i * observation_j]
    asymmetric[0, 1] = 0  # Dropping one off-diagonal loses a physical coupling.

    def sensitivities(point):
        """Return one independent sensitivity [1 / p_i] per observation."""
        return dict(zip(point, np.eye(2)))

    with pytest.raises(ValueError, match='must be symmetric on the correlation scale'):
        CandidateExperiment('asymmetric', sensitivities, asymmetric)

    ranked, = rank_experiments(
        fit, [CandidateExperiment('roundoff', sensitivities, rounded)],
        parameter_units=UNITS,
    ).candidates
    assert ranked.status == 'ranked'
    # Analytic inverse of the two-variable correlation matrix with unit
    # derivative rows, rescaled by the two observation deviations.
    inverse_correlation = np.array([[1, -correlation], [-correlation, 1]]
                                   ) / (1 - correlation**2)  # [-]
    np.testing.assert_allclose(
        ranked.added_information,
        inverse_correlation / np.outer(deviation, deviation), rtol=RTOL, atol=0)


def test_pooled_ranking_prefers_the_weaker_direction_independently_of_units():
    # Information diag(16, 1). A larger candidate sensitivity in the
    # better-known direction has smaller gain than the weaker direction.
    baseline = np.array([4.0, 1.0])  # [1 / p_i]
    prospective = {'rise only': np.array([3.0, 0.0]),
                   'rate only': np.array([0.0, 2.0])}  # [1 / p_i]
    # Rescale k from reciprocal seconds to reciprocal minutes. The
    # derivative per 1/min is 1/60 of the derivative per 1/s.
    seconds_per_minute = 60  # [s/min]
    converted_units = dict(UNITS, k='1/min')
    for rate_factor, units in ((1.0, UNITS),
                               (1 / seconds_per_minute, converted_units)):
        coordinate_factor = np.array([1.0, rate_factor])  # [old p_i / new p_i]
        fit = orthogonal_fit(baseline * coordinate_factor)

        def evaluate_direction(direction):
            """Bind a standardized sensitivity vector [1 / p_i]."""
            def evaluate(point):
                """Return one derivative per named fitted coordinate [1 / p_i]."""
                return {name: [value] for name, value in zip(point, direction)}

            return evaluate

        candidates = [
            CandidateExperiment(name, evaluate_direction(values * coordinate_factor),
                                [[1.0]])  # Standardized observation variance [-].
            for name, values in prospective.items()
        ]
        best, other = rank_experiments(fit, candidates, parameter_units=units).candidates
        assert (best.name, other.name) == ('rate only', 'rise only')
        assert best.candidate_rank == other.candidate_rank == 1
        assert best.combined_rank == other.combined_rank == 2
        assert best.log_information_gain == pytest.approx(np.log(5), rel=RTOL)
        assert other.log_information_gain == pytest.approx(np.log(25 / 16), rel=RTOL)


def test_complex_object_values_do_not_silently_become_real():
    fit = orthogonal_fit()

    def invalid(point):
        """Construct a complex derivative [1 / p_i] in an object array."""
        value = np.array([np.complex128(1 + 1j)], dtype=object)  # [1 / p_i]
        return dict.fromkeys(point, value)

    candidate = CandidateExperiment('complex', invalid, [[1.0]])  # variance [-]
    result, = rank_experiments(fit, [candidate], parameter_units=UNITS).candidates
    assert result.status == 'failed'
    assert 'must be a real observation vector' in result.diagnostic


@pytest.mark.parametrize('rise_sign', [1, -1])
def test_pydex_prior_preserves_parameter_order_and_absolute_fisher_basis(rise_sign):
    fit = deriv.fitted_estimator().get_identifiability(include_mse=True)
    baseline, _, mse = independent_information(fit)  # [1/(p_i*p_j)], [-]
    # Give the coordinate normalization an off-diagonal entry and a
    # signed nominal value. The same unscaled information provides the
    # reference for either sign.
    estimates = fit.estimates * [rise_sign, 1]  # [K*L/mol], [1/s]
    fit = replace(fit, estimates=estimates)
    normalized, theta = pydex_prior(fit)  # [-], [K*L/mol], [1/s]
    rise, rate = fit.estimates  # [K*L/mol], [1/s]
    expected = np.array([
        [baseline[0, 0] * rise**2, baseline[0, 1] * rise * rate],
        [baseline[1, 0] * rate * rise, baseline[1, 1] * rate**2],
    ]) / mse  # [-]
    np.testing.assert_allclose(normalized, expected, rtol=RTOL, atol=0)
    np.testing.assert_array_equal(normalized, normalized.T)
    np.testing.assert_array_equal(theta, fit.estimates)
    assert not np.shares_memory(theta, fit.estimates)


def test_missing_fisher_information_and_nonconvergence_are_distinct():
    candidate = CandidateExperiment('valid', mixed_sensitivities, CORRELATED_NOISE)
    with pytest.raises(ValueError, match='Fisher information is unavailable'):
        rank_experiments(orthogonal_fit(include_mse=True), [candidate],
                         parameter_units=UNITS)
    with pytest.raises(ValueError, match='requires a fit with reported convergence'):
        rank_experiments(orthogonal_fit(success=False), [candidate],
                         parameter_units=UNITS)
    with pytest.raises(ValueError, match='requires a fit with reported convergence'):
        rank_experiments(replace(orthogonal_fit(), convergence={}), [candidate],
                         parameter_units=UNITS)
    with pytest.raises(ValueError, match='more observed entries than fitted parameters'):
        rank_experiments(replace(orthogonal_fit(), degrees_of_freedom=0),
                         [candidate], parameter_units=UNITS)
    with pytest.raises(ValueError, match='requires nonzero estimates'):
        pydex_prior(orthogonal_fit(estimate=0.0))
    # The squared nominal value reaches the float64 range and the
    # baseline information in each direction is 4, so their product
    # cannot be represented.
    large_estimate = np.sqrt(np.finfo(float).max)  # [p_i]
    with pytest.raises(ValueError, match='normalized Fisher information must be finite'):
        pydex_prior(orthogonal_fit(sensitivity=2.0, estimate=large_estimate))


def test_resolution_floor_marks_weak_direction_unresolved_and_blocks_repeat_repair():
    """Align baseline rank and subspace-angle rejection with fit.resolution_floor."""
    names = ('a', 'b')
    units = dict.fromkeys(names, '[-]')
    # Weak perturbation (1e-5) gives singular value ~3.5e-6: well above
    # roundoff (~1e-7) yet far below resolution_floor (~1.4e-3 at rtol=1e-3).
    perturbation = 1e-5  # [1 / p_b]
    jacobian = np.array([
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0 + perturbation, 0.0, 0.0],
    ])  # [1 / p_i], shape (2, 4)
    fit = IdentifiabilityReport.from_fit(
        jacobian, np.zeros(4), [1.0, 1.0], names, 4,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=1e-3,
        include_mse=False, convergence={'success': True})
    assert not fit.identifiable
    assert len(fit.unresolved_directions) == 1

    def along(vec):
        """Build a one-observation sensitivity callback for a fixed vector.

        Parameters
        ----------
        vec : sequence of float
            Sensitivity values [1 / p_i] ordered as ``names``.

        Returns
        -------
        callable
            Callback accepting a parameter mapping and returning a mapping from
            parameter name to a 1-element list [1 / p_i].
        """
        def evaluate(_point):
            """Return one-observation sensitivities keyed by parameter name.

            Parameters
            ----------
            _point : mapping of str to float
                Accepted parameter estimates [p_i], unused by this linear case.

            Returns
            -------
            dict of str to list of float
                Length-1 sensitivity vector [1 / p_i] per parameter.
            """
            return {name: [val] for name, val in zip(names, vec)}
        return evaluate

    # near_repeat perturbs (1, 1) by 1e-4, still inside the ~1e-3 angle bound.
    candidates = [
        CandidateExperiment('repeat', along((1.0, 1.0)), [[1.0]]),
        CandidateExperiment('near_repeat', along((1.0, 1.0 + 1e-4)), [[1.0]]),
        CandidateExperiment('orthogonal', along((1.0, -1.0)), [[1.0]]),
    ]  # Unit variance [-]
    design = rank_experiments(fit, candidates, parameter_units=units)
    assert design.baseline_rank == 1
    ortho, near, repeat = design.candidates
    assert [c.name for c in design.candidates] == ['orthogonal', 'near_repeat', 'repeat']
    assert ortho.status == 'ranked' and ortho.combined_rank == 2
    assert ortho.log_information_gain is None
    assert near.status == 'rank_deficient' and near.combined_rank == 1
    assert near.score is None and near.log_information_gain is None
    assert repeat.status == 'rank_deficient' and repeat.combined_rank == 1
    assert repeat.score is None and repeat.log_information_gain is None

    # Same contract on the finite-difference sensitivity path.
    fd_fit = IdentifiabilityReport.from_fit(
        jacobian, np.zeros(4), [1.0, 1.0], names, 4,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='finite_difference', jacobian_rtol=1e-3,
        output_rtol=1e-6, output_error_scale=1.0,
        finite_difference_steps=[1e-3, 1e-3],
        include_mse=False, convergence={'success': True})
    assert not fd_fit.identifiable
    fd_design = rank_experiments(fd_fit, candidates, parameter_units=units)
    assert fd_design.baseline_rank == 1
    assert [c.status for c in fd_design.candidates] == [
        'ranked', 'rank_deficient', 'rank_deficient']
    assert fd_design.candidates[0].log_information_gain is None


def test_unresolved_parameter_is_treated_as_exact_null_direction():
    """Discard a swamped parameter row as an exact null coordinate across orders."""
    names = ('rise', 'k')
    # First row (norm 10) has FD rounding bound 2*1e-2/(1e-2*10) = 0.2 < 1;
    # second row is nonzero (diagonal > 0) yet swamped: 2*1e-2/(1e-2*sqrt(2)*1e-3) > 1.
    strong_row = np.array([10.0, 0.0, 0.0, 0.0])  # [1 / p_rise]
    swamped_row = np.array([1e-3, 1e-3, 0.0, 0.0])  # [1 / p_k]
    base_jac = np.vstack([strong_row, swamped_row])  # [1 / p_i]
    h_k = 3.0  # [1 / p_k], prospective sensitivity on the swamped coordinate
    expected_score = np.log((strong_row @ strong_row) * h_k**2)  # log det

    for order in ((0, 1), (1, 0)):
        ordered = tuple(names[idx] for idx in order)
        fit = IdentifiabilityReport.from_fit(
            base_jac[list(order)], np.zeros(4), [1.0, 1.0], ordered, 4,
            noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
            jacobian_source='finite_difference', jacobian_rtol=1e-4,
            output_rtol=1e-2, output_error_scale=1.0,
            finite_difference_steps=[1e-2, 1e-2],
            include_mse=False, convergence={'success': True})
        assert fit.unresolved_parameters == ('k',)
        assert fit.fisher_information[order.index(1), order.index(1)] > 0

        def repeat_rise(_point):
            """Return sensitivities along the already resolved parameter.

            Parameters
            ----------
            _point : mapping of str to float
                Accepted parameter estimates [p_i], unused by this linear case.

            Returns
            -------
            dict of str to list of float
                Length-1 sensitivity vectors [1 / p_i] for ``rise`` and ``k``.
            """
            return {'rise': [1.0], 'k': [0.0]}

        def observe_k(_point):
            """Return sensitivities probing only the swamped parameter ``k``.

            Parameters
            ----------
            _point : mapping of str to float
                Accepted parameter estimates [p_i], unused by this linear case.

            Returns
            -------
            dict of str to list of float
                Length-1 sensitivity vectors [1 / p_i] for ``rise`` and ``k``.
            """
            return {'rise': [0.0], 'k': [h_k]}

        candidates = [
            CandidateExperiment('repeat_rise', repeat_rise, [[1.0]]),
            CandidateExperiment('observe_k', observe_k, [[1.0]]),
        ]  # Unit variance [-]
        design = rank_experiments(fit, candidates, parameter_units=UNITS)
        assert design.baseline_rank == 1
        repaired, redundant = design.candidates
        assert repaired.name == 'observe_k' and repaired.status == 'ranked'
        assert repaired.combined_rank == 2
        assert repaired.log_information_gain is None
        assert repaired.score == pytest.approx(expected_score, rel=RTOL)
        assert redundant.name == 'repeat_rise' and redundant.status == 'rank_deficient'
        assert redundant.combined_rank == 1 and redundant.score is None


def test_stronger_subspace_roundoff_repeat_requires_angular_bound():
    """Ensure Gram-eigenvector rotation rejects repeats well above dot roundoff."""
    names = ('a', 'b', 'c')
    # At weak=1e-3, Gram eigenvector rotation produces repeat projection ~1.6e-13,
    # five orders of magnitude above dot-product roundoff (~1.1e-18), while
    # staying well above the eps-scale resolution floor so baseline_rank == 2.
    weak = 1e-3  # [1 / p_i]
    repeat_row = [0.0, weak, 2 * weak]  # [1 / p_i]
    rows = np.array([[1.0, 1.0, 1.0], repeat_row,
                     [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # [1 / p_i]
    fit = IdentifiabilityReport.from_fit(
        rows.T, np.zeros(len(rows)), np.ones(len(names)), names, len(rows),
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=np.finfo(float).eps,
        include_mse=False, convergence={'success': True})

    def repeated(point):
        """Return the weak baseline row as a prospective observation.

        Parameters
        ----------
        point : mapping of str to float
            Accepted parameter estimates [p_i] supplying parameter order.

        Returns
        -------
        dict of str to list of float
            Length-1 sensitivity vectors [1 / p_i] repeating ``repeat_row``.
        """
        return {name: [entry] for name, entry in zip(point, repeat_row)}

    def orthogonal(point):
        """Return sensitivities along the exact baseline null direction.

        Parameters
        ----------
        point : mapping of str to float
            Accepted parameter estimates [p_i] supplying parameter order.

        Returns
        -------
        dict of str to list of float
            Length-1 sensitivity vectors [1 / p_i] along ``(1, -2, 1)``.
        """
        return {name: [entry] for name, entry in zip(point, (1.0, -2.0, 1.0))}

    # Precondition: verify that Gram-eigenvector rotation produces a nonzero
    # repeat projection strictly above candidate SVD roundoff so the test
    # cannot pass vacuously if the subspace-angle bound is removed.
    fisher = fit.fisher_information  # [1 / (p_i * p_j)]
    scale = np.sqrt(np.diag(fisher))  # [1 / p_i]
    scaled_gram = fisher / scale[:, None] / scale  # [-]
    _, vecs = np.linalg.eigh((scaled_gram + scaled_gram.T) / 2)  # [-], [-]
    null_vec = vecs[:, 0]  # [-], smallest-eigenvalue eigenvector
    repeat_scaled = np.asarray(repeat_row, dtype=float) / scale  # [-]
    repeat_unit = repeat_scaled / np.linalg.norm(repeat_scaled)  # [-]
    candidate_rtol = np.finfo(float).eps * len(names)  # [-]
    assert abs(float(repeat_unit @ null_vec)) > 10 * candidate_rtol

    candidates = [
        CandidateExperiment('redundant', repeated, [[1.0]]),
        CandidateExperiment('orthogonal', orthogonal, [[1.0]]),
    ]  # Unit variance [-]
    design = rank_experiments(fit, candidates, parameter_units=dict.fromkeys(names, '[-]'))
    assert design.baseline_rank == 2
    repair, repeat = design.candidates
    assert repair.name == 'orthogonal' and repair.status == 'ranked'
    assert repair.combined_rank == 3 and repair.log_information_gain is None
    assert repeat.name == 'redundant' and repeat.status == 'rank_deficient'
    assert repeat.combined_rank == 2 and repeat.score is None


def test_pure_null_candidate_repairs_rank_below_saturation_and_blocks_at_saturation():
    """Certify a pure computed-null repair when s < 1 and withhold repair at s = 1."""
    names = ('a', 'b')
    units = dict.fromkeys(names, '[-]')
    # Identical rows give Jacobi-scaled singular values [sqrt(2), 0].
    jacobian = np.array([
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
    ])  # [1 / p_i]

    def along(vec):
        """Build a one-observation sensitivity callback for a fixed vector.

        Parameters
        ----------
        vec : sequence of float
            Sensitivity values [1 / p_i] ordered as ``names``.

        Returns
        -------
        callable
            Callback accepting a parameter mapping and returning a mapping from
            parameter name to a 1-element list [1 / p_i].
        """
        def evaluate(_point):
            """Return one-observation sensitivities keyed by parameter name.

            Parameters
            ----------
            _point : mapping of str to float
                Accepted parameter estimates [p_i], unused by this linear case.

            Returns
            -------
            dict of str to list of float
                Length-1 sensitivity vector [1 / p_i] per parameter.
            """
            return {name: [val] for name, val in zip(names, vec)}
        return evaluate

    candidates = [
        CandidateExperiment('repeat', along((1.0, 1.0)), [[1.0]]),
        CandidateExperiment('orthogonal', along((1.0, -1.0)), [[1.0]]),
    ]  # Unit variance [-]

    # At jacobian_rtol=0.42, delta=sqrt(2)*0.42, so Wedin s = 0.42/(1-0.42) = 0.724 < 1.
    # A naive l1 bound (s * sqrt(2) > 1) would reject the pure null candidate,
    # whereas the two-term bound (1 - c = 0.310 < 1) certifies it while blocking repeats.
    fit_below = IdentifiabilityReport.from_fit(
        jacobian, np.zeros(4), [1.0, 1.0], names, 4,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=0.42,
        include_mse=False, convergence={'success': True})
    design_below = rank_experiments(fit_below, candidates, parameter_units=units)
    assert design_below.baseline_rank == 1
    ortho_below, repeat_below = design_below.candidates
    assert ortho_below.name == 'orthogonal' and ortho_below.status == 'ranked'
    assert ortho_below.combined_rank == 2 and ortho_below.log_information_gain is None
    assert repeat_below.name == 'repeat' and repeat_below.status == 'rank_deficient'

    # At jacobian_rtol=0.55, a - b - delta < delta so Wedin s saturates at 1.0:
    # baseline orientation is completely uncertain and single-direction repair is not certified.
    fit_saturated = IdentifiabilityReport.from_fit(
        jacobian, np.zeros(4), [1.0, 1.0], names, 4,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=0.55,
        include_mse=False, convergence={'success': True})
    design_sat = rank_experiments(fit_saturated, candidates, parameter_units=units)
    assert design_sat.baseline_rank == 1
    assert all(result.status == 'rank_deficient' for result in design_sat.candidates)
    assert all(result.score is None for result in design_sat.candidates)


def test_finite_fisher_nonidentifiable_fit_withholds_gain():
    """Withhold log_information_gain when fit.identifiable is False despite full scaled rank."""
    # Sensitivity 1e-160 gives finite Fisher 1e-320 whose inverse overflows,
    # leaving unresolved_directions empty while fit.identifiable is False.
    tiny = 1e-160  # [1 / p]
    jacobian = np.array([[tiny, 0.0]])  # [1 / p], shape (1, 2), dof = 1
    fit = IdentifiabilityReport.from_fit(
        jacobian, np.zeros(2), [1.0], ('k',), 2,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=np.finfo(float).eps,
        include_mse=False, convergence={'success': True})
    assert np.isfinite(fit.fisher_information).all()
    assert fit.unresolved_directions == ()
    assert not fit.identifiable

    def candidate_sens(_point):
        """Return a unit one-observation sensitivity for ``k``.

        Parameters
        ----------
        _point : mapping of str to float
            Accepted parameter estimate [p], unused by this linear case.

        Returns
        -------
        dict of str to list of float
            Length-1 sensitivity vector [1 / p] for ``k``.
        """
        return {'k': [1.0]}

    candidate = CandidateExperiment('next', candidate_sens, [[1.0]])  # variance [-]
    design = rank_experiments(fit, [candidate], parameter_units={'k': '1/s'})
    result, = design.candidates
    assert design.baseline_rank == 1
    assert result.status == 'ranked'
    assert result.log_information_gain is None
    assert np.isfinite(result.score)


def test_all_set_aside_parameters_and_resolution_floor_boundaries():
    """Handle all-unresolved fits, floor equality, and nonfinite resolution floors."""
    names = ('rise', 'k')
    # Both rows nonzero yet swamped by FD rounding error -> empty informed block.
    swamped = np.array([[1e-3, 0.0, 0.0, 0.0], [0.0, 1e-3, 0.0, 0.0]])  # [1 / p_i]
    fit_all_swamped = IdentifiabilityReport.from_fit(
        swamped, np.zeros(4), [1.0, 1.0], names, 4,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='finite_difference', jacobian_rtol=1e-4,
        output_rtol=1e-2, output_error_scale=1.0,
        finite_difference_steps=[1e-2, 1e-2],
        include_mse=False, convergence={'success': True})
    assert fit_all_swamped.unresolved_parameters == names

    def full_rank_plan(_point):
        """Return independent sensitivity rows of norms 1 and 2.

        Parameters
        ----------
        _point : mapping of str to float
            Accepted parameter estimates [p_i], unused by this linear case.

        Returns
        -------
        dict of str to list of float
            Length-2 sensitivity vectors [1 / p_i] for ``rise`` and ``k``.
        """
        return {'rise': [1.0, 0.0], 'k': [0.0, 2.0]}

    candidate = CandidateExperiment('full', full_rank_plan, np.eye(2))  # variance [-]
    design = rank_experiments(fit_all_swamped, [candidate], parameter_units=UNITS)
    result, = design.candidates
    assert design.baseline_rank == 0
    assert result.status == 'ranked' and result.combined_rank == 2
    assert result.log_information_gain is None
    assert result.score == pytest.approx(np.log(4.0), rel=RTOL)

    # Exact equality sigma == resolution_floor must NOT be retained (strict >).
    equal_fit = replace(orthogonal_fit(), resolution_floor=1.0)
    design_eq = rank_experiments(equal_fit, [candidate], parameter_units=UNITS)
    assert design_eq.baseline_rank == 0
    assert design_eq.candidates[0].log_information_gain is None

    # Nonfinite resolution_floor must fail explicitly.
    bad_floor_fit = replace(orthogonal_fit(), resolution_floor=np.nan)
    with pytest.raises(ValueError, match='resolution_floor must be finite'):
        rank_experiments(bad_floor_fit, [candidate], parameter_units=UNITS)


def test_full_rank_candidate_is_certified_under_large_and_saturated_subspace_angles():
    """Preserve independently full-rank candidates and observation rotation invariance."""
    names = ('a', 'b')
    units = dict.fromkeys(names, '[-]')
    # Identical rows yield baseline Fisher [[2, 2], [2, 2]] (rank 1).
    # Adding a full-rank candidate with C^T C = I_2 produces pooled Fisher
    # [[3, 2], [2, 3]] with exact determinant 5 and score log(5) regardless of
    # subspace_rtol or orthogonal rotations Q @ C of the observation coordinates.
    jacobian = np.array([
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
    ])  # [1 / p_i]
    expected_score = float(np.log(5.0))  # log det in fitted units
    theta_asym = np.deg2rad(37.0)  # [rad], asymmetric observation rotation
    rotations = [
        ('identity', np.eye(2)),
        ('hadamard', np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)),
        ('rotated_37deg', np.array([
            [np.cos(theta_asym), -np.sin(theta_asym)],
            [np.sin(theta_asym), np.cos(theta_asym)],
        ])),
    ]  # [-]

    def matrix_callback(mat):
        """Build a sensitivity callback returning columns of ``mat``.

        Parameters
        ----------
        mat : numpy.ndarray
            Prospective sensitivity matrix [1 / p_i] of shape ``(m, 2)``.

        Returns
        -------
        callable
            Callback accepting a parameter mapping and returning sensitivity
            arrays [1 / p_i] keyed by ``names``.
        """
        def evaluate(_point):
            """Return sensitivity arrays [1 / p_i] keyed by parameter name.

            Parameters
            ----------
            _point : mapping of str to float
                Accepted parameter estimates [p_i], unused by this linear case.

            Returns
            -------
            dict of str to numpy.ndarray
                Length-``m`` sensitivity vectors [1 / p_i] per parameter.
            """
            return {name: mat[:, idx] for idx, name in enumerate(names)}
        return evaluate

    for rtol in (0.42, 0.55):
        fit = IdentifiabilityReport.from_fit(
            jacobian, np.zeros(4), [1.0, 1.0], names, 4,
            noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
            jacobian_source='jac_fun', jacobian_rtol=rtol,
            include_mse=False, convergence={'success': True})
        candidates = [
            CandidateExperiment(label, matrix_callback(rot), np.eye(2))
            for label, rot in rotations
        ]  # Unit variance [-]
        design = rank_experiments(fit, candidates, parameter_units=units)
        assert design.baseline_rank == 1
        for result in design.candidates:
            assert result.status == 'ranked', (rtol, result.name)
            assert result.candidate_rank == 2
            assert result.combined_rank == 2
            assert result.log_information_gain is None
            assert result.score == pytest.approx(expected_score, rel=RTOL)


def test_rank_repair_is_invariant_to_orthogonal_observation_rotations():
    """Verify 3D principal-angle threshold and rotated partial/full repair invariance."""
    names = ('a', 'b', 'c')
    units = dict.fromkeys(names, '[-]')
    # Identical rows yield F_base = 2 * ones((3, 3)), singular values
    # [sqrt(3), 0, 0], retained V_hat = [1, 1, 1]/sqrt(3), and 2D correlated
    # null space N_hat. Candidate A = [[1, -1, 0], [1, 0, 1]] has
    # ker(A) = span([1, 1, -1]/sqrt(3)), whose projection onto V_hat is 1/3.
    # Thus W_A^T N_hat has singular values [1, 1/3]: A certifies full rank 3
    # strictly below subspace_rtol = 1/3 and drops to combined rank 2 above 1/3,
    # identically under orthogonal observation rotation Q @ A.
    baseline_jac = np.array([
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
    ])  # [1 / p_i]
    candidate_mat = np.array([
        [1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
    ])  # [1 / p_i], shape (2, 3), rank 2
    rot_angle = np.deg2rad(29.0)  # [rad], arbitrary orthogonal observation rotation
    rot = np.array([
        [np.cos(rot_angle), -np.sin(rot_angle)],
        [np.sin(rot_angle), np.cos(rot_angle)],
    ])  # [-]
    # Pooled Fisher F = 2*ones((3,3)) + A^T A = [[4, 1, 3], [1, 3, 2], [3, 2, 3]],
    # determinant = 4*(9 - 4) - 1*(3 - 6) + 3*(2 - 9) = 2.
    expected_score = float(np.log(2.0))  # log det in fitted units

    def build_cb(mat):
        """Build a sensitivity callback returning columns of ``mat``.

        Parameters
        ----------
        mat : numpy.ndarray
            Prospective sensitivity matrix [1 / p_i] of shape ``(m, 3)``.

        Returns
        -------
        callable
            Callback returning sensitivity arrays [1 / p_i] keyed by ``names``.
        """
        def evaluate(_point):
            """Return sensitivity arrays [1 / p_i] keyed by parameter name.

            Parameters
            ----------
            _point : mapping of str to float
                Accepted parameter estimates [p_i], unused by this linear case.

            Returns
            -------
            dict of str to numpy.ndarray
                Length-``m`` sensitivity vectors [1 / p_i] per parameter.
            """
            return {name: mat[:, idx] for idx, name in enumerate(names)}
        return evaluate

    candidates = [
        CandidateExperiment('unrotated', build_cb(candidate_mat), np.eye(2)),
        CandidateExperiment('rotated', build_cb(rot @ candidate_mat), np.eye(2)),
    ]  # Unit variance [-]

    # For singular values [sqrt(3), 0, 0], resolution_floor = sqrt(3)*rtol so
    # Wedin s = rtol / (1 - rtol): rtol=0.1 -> s = 1/9 < 1/3 (full rank 3);
    # rtol=0.35 -> s = 7/13 > 1/3 (rank deficient, combined rank 2).
    fit_tight = IdentifiabilityReport.from_fit(
        baseline_jac, np.zeros(5), [1.0, 1.0, 1.0], names, 5,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=0.1,
        include_mse=False, convergence={'success': True})
    design_tight = rank_experiments(fit_tight, candidates, parameter_units=units)
    assert design_tight.baseline_rank == 1
    for res in design_tight.candidates:
        assert res.status == 'ranked' and res.combined_rank == 3
        assert res.score == pytest.approx(expected_score, rel=RTOL)

    fit_wide = IdentifiabilityReport.from_fit(
        baseline_jac, np.zeros(5), [1.0, 1.0, 1.0], names, 5,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=0.35,
        include_mse=False, convergence={'success': True})
    design_wide = rank_experiments(fit_wide, candidates, parameter_units=units)
    assert design_wide.baseline_rank == 1
    for res in design_wide.candidates:
        assert res.status == 'rank_deficient' and res.combined_rank == 2
        assert res.score is None


def test_disparate_scale_rank_repair_preserves_rank_and_observation_invariance():
    """Preserve certified rank and exact pooled score across 1e20 scale ratios and rotations."""
    large_scale = 1e20  # [1 / p_a], disparate candidate sensitivity scale

    def make_matrix_cb(param_names, mat):
        """Build a sensitivity callback returning columns of ``mat``.

        Parameters
        ----------
        param_names : tuple of str
            Ordered parameter names corresponding to columns of ``mat``.
        mat : numpy.ndarray
            Prospective sensitivity matrix [1 / p_i] of shape ``(m, p)``.

        Returns
        -------
        callable
            Callback returning sensitivity arrays [1 / p_i] keyed by parameter name.
        """
        def evaluate(_point):
            """Return sensitivity arrays [1 / p_i] keyed by parameter name.

            Parameters
            ----------
            _point : mapping of str to float
                Accepted parameter estimates [p_i], unused by this linear case.

            Returns
            -------
            dict of str to numpy.ndarray
                Length-``m`` sensitivity vectors [1 / p_i] per parameter.
            """
            return {name: mat[:, idx] for idx, name in enumerate(param_names)}
        return evaluate

    # Case 1 (3-parameter rank-1 baseline + full-rank disparate scales across
    # all column orderings, including Astra's diag(1e10, 1e10, 1e40) probe):
    # F_pool = 2*ones((3,3)) + diag(d0^2, d1^2, d2^2).
    names3 = ('a', 'b', 'c')
    units3 = dict.fromkeys(names3, '[-]')
    jac3 = np.array([
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
    ])  # [1 / p_i]
    fit3 = IdentifiabilityReport.from_fit(
        jac3, np.zeros(5), [1.0, 1.0, 1.0], names3, 5,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=0.42,
        include_mse=False, convergence={'success': True})
    # Exact 3x3 orthogonal Householder reflection (I - 2 u u^T, u = [1, 2, -2]/3).
    u3 = np.array([1.0, 2.0, -2.0]) / 3.0  # [-]
    q3 = np.eye(3) - 2.0 * np.outer(u3, u3)  # [-]
    expected3 = float(np.log(5.0) + 2.0 * np.log(large_scale))  # log(5e40 + 2)
    for idx, diag_vals in enumerate((
        (large_scale, 1.0, 1.0),
        (1.0, large_scale, 1.0),
        (1.0, 1.0, large_scale),
    )):
        c3 = np.diag(diag_vals)  # [1 / p_i]
        cands3 = [
            CandidateExperiment(f'diag3_{idx}', make_matrix_cb(names3, c3), np.eye(3)),
            CandidateExperiment(f'rotated3_{idx}', make_matrix_cb(names3, q3 @ c3), np.eye(3)),
        ]  # Unit variance [-]
        design3 = rank_experiments(fit3, cands3, parameter_units=units3)
        assert design3.baseline_rank == 1
        for res in design3.candidates:
            assert res.status == 'ranked', res
            assert res.candidate_rank == 3 and res.combined_rank == 3
            assert res.log_information_gain is None
            assert res.score == pytest.approx(expected3, rel=RTOL)

    # Disproportionate large-last scales (1e10, 1e10, 1e40) where un-equilibrated
    # SVD loses accuracy in weaker columns: exact log det = 2*log(1e10*1e10*1e40).
    mid_scale, huge_scale = 1e10, 1e40  # [1 / p_i]
    c3_asym = np.diag([mid_scale, mid_scale, huge_scale])  # [1 / p_i]
    expected3_asym = float(
        2.0 * (2.0 * np.log(mid_scale) + np.log(huge_scale))
    )  # log det in fitted units
    design3_asym = rank_experiments(
        fit3,
        [
            CandidateExperiment('asym_diag', make_matrix_cb(names3, c3_asym), np.eye(3)),
            CandidateExperiment('asym_rot', make_matrix_cb(names3, q3 @ c3_asym), np.eye(3)),
        ],
        parameter_units=units3,
    )
    for res in design3_asym.candidates:
        assert res.status == 'ranked' and res.combined_rank == 3
        assert res.score == pytest.approx(expected3_asym, rel=RTOL)

    # Truncation path (m=3, p=3, candidate_rank=2 < min(m, p)): column-equilibrated
    # SVD preserves log(2e40) across parameter orderings and Q3 rotations.
    fit3_tight = IdentifiabilityReport.from_fit(
        jac3, np.zeros(5), [1.0, 1.0, 1.0], names3, 5,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=0.1,
        include_mse=False, convergence={'success': True})
    expected3_trunc = float(np.log(2.0) + 2.0 * np.log(large_scale))  # log(2e40)
    for idx, diag_vals in enumerate((
        (large_scale, 1.0, 0.0),
        (1.0, large_scale, 0.0),
        (0.0, 1.0, large_scale),
    )):
        c3_r2 = np.diag(diag_vals)  # [1 / p_i], rank 2 in 3 observations
        design3_trunc = rank_experiments(
            fit3_tight,
            [
                CandidateExperiment(f'r2_{idx}', make_matrix_cb(names3, c3_r2), np.eye(3)),
                CandidateExperiment(f'r2_rot_{idx}', make_matrix_cb(names3, q3 @ c3_r2), np.eye(3)),
            ],
            parameter_units=units3,
        )
        for res in design3_trunc.candidates:
            assert res.status == 'ranked' and res.candidate_rank == 2
            assert res.combined_rank == 3
            assert res.score == pytest.approx(expected3_trunc, rel=RTOL)

    # Case 2 (2-parameter rank-1 baseline + diag(1e20, 1), reversed rows, and Q @ C):
    # F_pool = [[2,2],[2,2]] + diag(1e40, 1) -> exact det = 3e40 + 2.
    names2 = ('a', 'b')
    units2 = dict.fromkeys(names2, '[-]')
    jac2 = np.array([
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
    ])  # [1 / p_i]
    fit2 = IdentifiabilityReport.from_fit(
        jac2, np.zeros(4), [1.0, 1.0], names2, 4,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=0.42,
        include_mse=False, convergence={'success': True})
    c2 = np.diag([large_scale, 1.0])  # [1 / p_i]
    q2 = np.array([[0.6, -0.8], [0.8, 0.6]])  # [-], exact Pythagorean rotation
    expected2 = float(np.log(3.0) + 2.0 * np.log(large_scale))  # log(3e40 + 2)
    cands2 = [
        CandidateExperiment('diag2', make_matrix_cb(names2, c2), np.eye(2)),
        CandidateExperiment('reversed2', make_matrix_cb(names2, c2[::-1]), np.eye(2)),
        CandidateExperiment('rotated2', make_matrix_cb(names2, q2 @ c2), np.eye(2)),
    ]  # Unit variance [-]
    design2 = rank_experiments(fit2, cands2, parameter_units=units2)
    assert design2.baseline_rank == 1
    for res in design2.candidates:
        assert res.status == 'ranked', res
        assert res.candidate_rank == 2 and res.combined_rank == 2
        assert res.log_information_gain is None
        assert res.score == pytest.approx(expected2, rel=RTOL)

    # Case 3 (exact set-aside parameter: F_0 = diag(1, 1, 0)):
    # (a) Exact-null projection cancellation probe: C = [[2**66, 0, 1], [0, 1, 0]],
    # where Q @ C keeps col 0 strictly parallel to col 2; exact det = 2 -> log(2).
    # (b) Disparate 1e20 sensitivity on the set-aside parameter itself: exact det = 2e40.
    jac_exact = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ])  # [1 / p_i], parameter 'c' is zero_information
    fit_exact = IdentifiabilityReport.from_fit(
        jac_exact, np.zeros(5), [1.0, 1.0, 1.0], names3, 5,
        noise_model='declared_uncertainty', measurement_units={'y': '[-]'},
        jacobian_source='jac_fun', jacobian_rtol=np.finfo(float).eps,
        include_mse=False, convergence={'success': True})
    assert fit_exact.zero_information == ('c',)
    pow2_scale = 2.0**66  # [1 / p_a], power of two keeps Q @ C cols exactly parallel
    c_cancel = np.array([[pow2_scale, 0.0, 1.0], [0.0, 1.0, 0.0]])  # [1 / p_i]
    design_cancel = rank_experiments(
        fit_exact,
        [
            CandidateExperiment('cancel_base', make_matrix_cb(names3, c_cancel), np.eye(2)),
            CandidateExperiment('cancel_rev', make_matrix_cb(names3, c_cancel[::-1]), np.eye(2)),
            CandidateExperiment('cancel_rot', make_matrix_cb(names3, q2 @ c_cancel), np.eye(2)),
        ],
        parameter_units=units3,
    )
    assert design_cancel.baseline_rank == 2
    for res in design_cancel.candidates:
        assert res.status == 'ranked' and res.combined_rank == 3
        assert res.score == pytest.approx(np.log(2.0), rel=RTOL)

    c_set_aside = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, large_scale]])  # [1 / p_i]
    expected_sa = float(np.log(2.0) + 2.0 * np.log(large_scale))  # log(2e40)
    design_sa = rank_experiments(
        fit_exact,
        [
            CandidateExperiment('sa_base', make_matrix_cb(names3, c_set_aside), np.eye(2)),
            CandidateExperiment('sa_rot', make_matrix_cb(names3, q2 @ c_set_aside), np.eye(2)),
        ],
        parameter_units=units3,
    )
    for res in design_sa.candidates:
        assert res.status == 'ranked' and res.combined_rank == 3
        assert res.score == pytest.approx(expected_sa, rel=RTOL)


def test_propagated_covariance_cancellation_roundoff_is_accepted_and_ranked():
    """Accept J C J^T covariance with off-diagonal cancellation roundoff."""
    fit = orthogonal_fit()
    # Deterministic error-propagation fixture from review: off-diagonal entry
    # (0, 2) cancels near zero so entrywise relative asymmetry exceeds 4*eps,
    # whereas correlation-scale asymmetry is O(eps) (~8.5e-17).
    prop_jac = np.array([
        [0.91, -0.58, 0.66],
        [-0.7, 0.03, -0.73],
        [0.38, 0.68, -0.15],
    ])  # [observation / latent source]
    latent_var = np.array([0.096, 0.084, 0.04])  # [latent source**2]
    # Explicit elementwise accumulation avoids BLAS platform dependence.
    propagated = np.array([
        [
            sum((prop_jac[i, k] * latent_var[k]) * prop_jac[j, k] for k in range(3))
            for j in range(3)
        ]
        for i in range(3)
    ])  # [observation_i * observation_j]
    assert not np.array_equal(propagated, propagated.T)
    asymmetry = np.abs(propagated - propagated.T)  # [observation_i * observation_j]
    entry_scale = np.maximum(
        np.abs(propagated), np.abs(propagated.T)
    )  # [observation_i * observation_j]
    # Confirm the legacy 4*eps entrywise check would have rejected this matrix.
    assert np.max(asymmetry / entry_scale) > 4 * np.finfo(float).eps

    # Well-conditioned 3-observation plan vs weak competing plan.
    plan_jac = np.array([
        [1.0, 0.2],
        [0.1, 1.0],
        [0.5, -0.4],
    ])  # [observation / p_i]
    weak_scale = 0.05  # [1 / p_i], yields small gain well below propagated plan

    def strong_cb(_point):
        """Return three-observation sensitivities for the propagated-noise plan.

        Parameters
        ----------
        _point : mapping of str to float
            Accepted parameter estimates [p_i], unused by this linear plan.

        Returns
        -------
        dict of str to numpy.ndarray
            Sensitivities [observation / p_i] keyed by fitted parameter name.
        """
        return {'rise': plan_jac[:, 0], 'k': plan_jac[:, 1]}

    def weak_cb(_point):
        """Return weak one-observation sensitivities for the competing plan.

        Parameters
        ----------
        _point : mapping of str to float
            Accepted parameter estimates [p_i], unused by this linear plan.

        Returns
        -------
        dict of str to list of float
            Length-1 sensitivity vectors [observation / p_i] per parameter.
        """
        return {'rise': [weak_scale], 'k': [weak_scale]}

    candidates = [
        CandidateExperiment('weak', weak_cb, [[1.0]]),
        CandidateExperiment('propagated', strong_cb, propagated),
    ]
    design = rank_experiments(fit, candidates, parameter_units=UNITS)
    best, second = design.candidates
    assert (best.name, second.name) == ('propagated', 'weak')
    assert best.status == 'ranked'
    # Independent Fisher check using symmetrized matrix (roundoff difference).
    sym_cov = (propagated + propagated.T) / 2  # [observation_i * observation_j]
    expected_added = plan_jac.T @ np.linalg.solve(sym_cov, plan_jac)  # [1/(p_i*p_j)]
    np.testing.assert_allclose(best.added_information, expected_added,
                               rtol=RTOL, atol=0)
    expected_gain = float(np.linalg.slogdet(np.eye(2) + expected_added)[1])  # [-]
    assert best.log_information_gain == pytest.approx(expected_gain, rel=RTOL)


def test_covariance_symmetry_is_invariant_to_channel_units_and_extreme_scales():
    """Keep accept/reject verdicts invariant to channel scaling and extreme magnitudes."""
    def unit_cb(point):
        """Return two-observation identity sensitivities for each parameter.

        Parameters
        ----------
        point : mapping of str to float
            Accepted parameter estimates [p_i] supplying the parameter keys.

        Returns
        -------
        dict of str to numpy.ndarray
            Length-2 unit sensitivity vectors [observation / p_i] per parameter.
        """
        return dict(zip(point, np.eye(2)))

    # 1. Heterogeneous channel scaling (1e6 factor) leaves correlation-scale
    # symmetry verdicts unchanged for both roundoff-valid and asymmetric cases.
    channel_scale = np.array([1e6, 1.0])  # [scaled unit / base unit]
    scale_matrix = np.outer(
        channel_scale, channel_scale
    )  # [(scaled unit / base unit)**2]
    roundoff_pert = 1e-15  # [-], far below sqrt(eps)
    gross_pert = 1e-5  # [-], far above sqrt(eps) (~1.49e-8)
    valid_base = np.array([[1.0, 0.2], [0.2 + roundoff_pert, 1.0]])  # [-]
    invalid_base = np.array([[1.0, 0.2], [0.2 + gross_pert, 1.0]])  # [-]
    for factor in (1.0, scale_matrix):
        accepted = CandidateExperiment('ok', unit_cb, valid_base * factor)
        assert accepted.noise_covariance.shape == (2, 2)
        with pytest.raises(ValueError, match='must be symmetric on the correlation scale'):
            CandidateExperiment('bad', unit_cb, invalid_base * factor)

    # 2. Extreme tiny (1e-305) and huge (1e290) scales avoid underflow/overflow
    # in the correlation-scale symmetry check.
    tiny_var = 1e-305  # [observation**2]
    tiny_cov = np.array([
        [tiny_var, 0.1 * tiny_var],
        [0.1 * tiny_var + 1e-318, tiny_var],
    ])  # [observation_i * observation_j]
    assert CandidateExperiment('tiny', unit_cb, tiny_cov).noise_covariance.shape == (2, 2)

    huge_var = 1e290  # [observation**2]
    huge_cov = np.array([
        [huge_var, 0.1 * huge_var],
        [0.1 * huge_var + 1e275, huge_var],
    ])  # [observation_i * observation_j]
    assert CandidateExperiment('huge', unit_cb, huge_cov).noise_covariance.shape == (2, 2)

    # Asymmetric huge matrix must still be rejected cleanly without overflow error.
    huge_bad = np.array([
        [huge_var, 0.1 * huge_var],
        [0.2 * huge_var, huge_var],
    ])  # [observation_i * observation_j]
    with pytest.raises(ValueError, match='must be symmetric on the correlation scale'):
        CandidateExperiment('huge-bad', unit_cb, huge_bad)


def test_candidate_experiment_construction_validation_and_identity_semantics():
    """Validate static fields eagerly, freeze covariance copy, and use eq=False."""
    def cb(point):
        """Return one-observation unit sensitivities per parameter.

        Parameters
        ----------
        point : mapping of str to float
            Accepted parameter estimates [p_i] supplying the parameter keys.

        Returns
        -------
        dict of str to list of float
            Length-1 unit sensitivity vectors [1 / p_i] keyed by parameter name.
        """
        return {name: [1.0] for name in point}

    source_cov = np.array([[1.0, 0.2], [0.2, 2.0]])  # [observation_i * observation_j]
    first = CandidateExperiment('plan-a', cb, source_cov)
    second = CandidateExperiment('plan-a', cb, source_cov)
    # Mutating caller's array does not alter stored read-only covariance.
    source_cov[0, 0] = -99.0
    assert first.noise_covariance[0, 0] == 1.0
    assert not first.noise_covariance.flags.writeable
    # Identity equality and hashing work with array covariances (eq=False).
    assert first == first
    assert first != second
    assert len({first, second}) == 2

    invalid_cases = [
        (('   ', cb, [[1.0]], False), 'Candidate name must be a nonempty string'),
        ((123, cb, [[1.0]], False), 'Candidate name must be a nonempty string'),
        (('bad-cb', {'k': [1.0]}, [[1.0]], False), 'sensitivities must be callable'),
        (('bad-flag', cb, [[1.0]], 'yes'), 'relative_noise must be a bool'),
        (('bad-flag-int', cb, [[1.0]], 1), 'relative_noise must be a bool'),
        (('masked', cb, np.ma.array([[1.0]], mask=[[True]]), False), 'masked values'),
        (('non-square', cb, [[1.0, 0.0]], False), 'nonempty real square matrix'),
        (('empty', cb, np.empty((0, 0)), False), 'nonempty real square matrix'),
        (('complex', cb, [[1.0 + 0j]], False), 'nonempty real square matrix'),
        (('nan-cov', cb, [[np.nan]], False), 'Noise covariance must be finite'),
        (('zero-diag', cb, [[0.0, 0.0], [0.0, 1.0]], False), 'must be positive definite'),
        (('non-pd', cb, [[1.0, 2.0], [2.0, 1.0]], False), 'must be positive definite'),
    ]
    for args, message in invalid_cases:
        with pytest.raises(ValueError, match=message):
            CandidateExperiment(*args)


def test_rank_experiments_public_validation_and_nonfinite_sensitivities():
    """Protect rank_experiments public guards and nonfinite callback rejection."""
    fit = orthogonal_fit()

    def valid_cb(point):
        """Return one-observation unit sensitivities per parameter.

        Parameters
        ----------
        point : mapping of str to float
            Accepted parameter estimates [p_i] supplying the parameter keys.

        Returns
        -------
        dict of str to list of float
            Length-1 unit sensitivity vectors [1 / p_i] keyed by parameter name.
        """
        return {name: [1.0] for name in point}

    valid = CandidateExperiment('valid', valid_cb, [[1.0]])

    with pytest.raises(ValueError, match="criterion must be 'D-optimal'"):
        rank_experiments(fit, [valid], parameter_units=UNITS, criterion='A-optimal')

    for bad_units in (
        {'rise': 'K*L/mol'},  # missing k
        {**UNITS, 'extra': '[-]'},  # extra key
        {'rise': '  ', 'k': '1/s'},  # blank unit
        ['K*L/mol', '1/s'],  # non-mapping
    ):
        with pytest.raises(ValueError, match='Provide a unit for each fitted parameter'):
            rank_experiments(fit, [valid], parameter_units=bad_units)

    for bad_candidates in ([], {valid}, ['not-a-candidate']):
        with pytest.raises(ValueError, match='nonempty sequence of candidate experiments'):
            rank_experiments(fit, bad_candidates, parameter_units=UNITS)

    duplicate = CandidateExperiment('valid', valid_cb, [[1.0]])
    with pytest.raises(ValueError, match='unique, nonempty names'):
        rank_experiments(fit, [valid, duplicate], parameter_units=UNITS)

    def nan_cb(_point):
        """Return a NaN sensitivity to exercise nonfinite callback rejection.

        Parameters
        ----------
        _point : mapping of str to float
            Accepted parameter estimates [p_i], unused by this error fixture.

        Returns
        -------
        dict of str to list of float
            Length-1 sensitivity vectors [1 / p_i] containing a NaN entry.
        """
        return {'rise': [np.nan], 'k': [1.0]}

    def inf_cb(_point):
        """Return an infinite sensitivity to exercise nonfinite callback rejection.

        Parameters
        ----------
        _point : mapping of str to float
            Accepted parameter estimates [p_i], unused by this error fixture.

        Returns
        -------
        dict of str to list of float
            Length-1 sensitivity vectors [1 / p_i] containing an infinite entry.
        """
        return {'rise': [1.0], 'k': [np.inf]}

    design = rank_experiments(
        fit,
        [
            CandidateExperiment('nan-plan', nan_cb, [[1.0]]),
            CandidateExperiment('inf-plan', inf_cb, [[1.0]]),
        ],
        parameter_units=UNITS,
    )
    for res in design.candidates:
        assert res.status == 'failed'
        assert 'Sensitivities must be nonempty and finite' in res.diagnostic
