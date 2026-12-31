"""Real HiGHS unit-covariance and primary-face identifiability regressions.

Synthetic resource allocations have algebraic optima; no biological calibration
or solver-generated expected values enter these checks.
"""
from dataclasses import replace

import numpy as np
import pytest
from PharmaPy.Metabolic.pathways import ConfiguredPathwayModel, LP_SOLVER_TOLERANCE, PathwayModelDefinition
pytestmark = pytest.mark.unit


def resource_model(scale=1., names=('first', 'second'), ambiguous=False):
    """Construct a two-resource allocation with explicitly scaled capacities.

    Parameters
    ----------
    scale : float
        Flux-coordinate conversion [-].
    names : tuple of str
        Names in physical pathway order.
    ambiguous : bool
        Give both pathways the same resource/growth efficiency.

    Returns
    -------
    ConfiguredPathwayModel
        Synthetic LP in declared flux units.
    """
    exchange = np.array([[-1., -1.], [-1., -2.], [1., 0.], [0., 1.]])  # [source/flux]
    if ambiguous:
        exchange[1] = exchange[0]
    definition = PathwayModelDefinition(
        ('A', 'B', 'P', 'Q'), names, exchange, [1., 1.], [1., 1.],
        parameters={'capA': scale, 'capB': scale},  # [source/time]
        uptake_constraints=tuple({'identifier': name, 'type': 'constant',
            'species': name, 'maximum_parameter': 'cap'+name} for name in ('A', 'B')))
    return ConfiguredPathwayModel(definition)


@pytest.mark.parametrize('scale', [1e-12, 1e-9, 1e-8, 1., 1e7, 1e12])
def test_public_pathway_solution_preserves_capacity_units(scale):
    result = resource_model(scale).solve_fluxes([1.]*4, biomass=1., source_ranges=True)
    assert result.active_lower == ('second',)
    # A=v1+v2<=q, B=v1+2v2<=q: unique optimum is (q,0).
    np.testing.assert_allclose(result.fluxes/scale, [1., 0.], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(result.extracellular_rates/scale, [-1., -1., 1., 0.],
                               rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(np.array(list(result.source_intervals.values()))/scale,
                               [[-1., -1.], [-1., -1.], [1., 1.], [0., 0.], [1., 1.]],
                               rtol=1e-8, atol=1e-8)


def test_default_reports_biological_output_ambiguity_under_renaming():
    outputs = []
    for names in [('first', 'second'), ('second', 'first')]:
        with pytest.warns(UserWarning, match='primary.*ambig'):
            result = resource_model(names=names, ambiguous=True).solve_fluxes([1.]*4, biomass=1.)
        np.testing.assert_allclose(result.source_intervals['exchange:P'], [0., 1.], atol=1e-8)
        np.testing.assert_allclose(result.source_intervals['exchange:Q'], [0., 1.], atol=1e-8)
        outputs.append(result.extracellular_rates[-2:])
    # Selection remains deterministic, but its biological non-identifiability is explicit.
    np.testing.assert_allclose(outputs, [[0., 1.], [1., 0.]], atol=1e-8)


@pytest.mark.parametrize('scale', [1e-12, 1e-8, 1., 1e8, 1e12])
@pytest.mark.parametrize('row_scale', [1e-12, 1., 1e12])
def test_reconciliation_respects_flux_and_balance_row_units(scale, row_scale):
    from PharmaPy.Metabolic.network import MetabolicNetworkDefinition, ReactionDefinition
    from PharmaPy.Metabolic.closures.reconciled import RateReconciledMFAClosure, ReconciliationTarget
    from PharmaPy.Metabolic.closures.base import MetabolicEnvironment
    network = MetabolicNetworkDefinition('unit-chain', '1', ('S',), (
        ReactionDefinition('up', {'S': row_scale}, 0., 10.*scale),
        ReactionDefinition('use', {'S': -row_scale}, 0., 10.*scale)), {'use': 1.})
    closure = RateReconciledMFAClosure(network, ())
    targets = (ReconciliationTarget('up', 2.*scale, scale),
               ReconciliationTarget('use', 3.*scale, scale))
    result = closure.solve(MetabolicEnvironment({}, {}), targets=targets, internal_scale=scale)
    assert not result.active_lower and not result.active_upper
    # Minimize (v/q-2)^2+(v/q-3)^2: v=2.5q.
    np.testing.assert_allclose(result.fluxes/scale, [2.5, 2.5], rtol=1e-8, atol=0.)
    lower, upper = network.bounds({})
    # A 10% imbalance is materially wrong at every flux/stoichiometric unit.
    assert not closure._acceptable(np.array([2.5, 2.75])*scale, lower, upper, None)


@pytest.mark.parametrize('scale', [1e-12, 1e-9, 1e-8, 1., 1e7, 1e12])
@pytest.mark.parametrize('source_ranges', [False, True])
def test_asymmetric_six_path_lp_has_the_same_unique_vertex(scale, source_ranges):
    resources = np.array([[1.,1.,2.,3.,4.,2.], [1.,2.,1.,4.,2.,5.]])  # [resource/flux]
    growth = np.array([1.,1.5,.5,.3,.4,.2])  # [growth/flux]
    exchange = np.vstack((-resources, np.eye(6)))  # [source/flux]
    states = ('A','B','P1','P2','P3','P4','P5','P6')
    model = ConfiguredPathwayModel(PathwayModelDefinition(
        states, tuple('p'+str(i) for i in range(6)), exchange, growth, growth,
        parameters={'capA': scale, 'capB': 1.5*scale},  # [resource/time]
        uptake_constraints=tuple({'identifier': name, 'type': 'constant',
            'species': name, 'maximum_parameter': 'cap'+name} for name in ('A','B'))))
    result = model.solve_fluxes(np.ones(8), biomass=1., source_ranges=source_ranges)
    # Dual certificate y=(1/2,1/2) dominates all growth coefficients, strictly
    # for paths 3..6. Both resources bind, so v1+v2=q, v1+2v2=1.5q.
    expected = np.array([.5,.5,0.,0.,0.,0.])  # [-], flux normalized by q
    np.testing.assert_allclose(result.fluxes/scale, expected, rtol=1e-8, atol=1e-8)
    assert result.primary_objective/scale == pytest.approx(1.25, rel=1e-8)
    assert np.max(resources @ result.fluxes / scale - [1.,1.5]) <= 1e-8


def test_solution_replay_copies_arrays_and_readonly_mappings():
    from copy import deepcopy
    original = resource_model().solve_fluxes([1.]*4, biomass=1.)
    replay = deepcopy(original)
    np.testing.assert_array_equal(replay.fluxes, original.fluxes)
    assert not np.shares_memory(replay.fluxes, original.fluxes)
    assert replay.constraint_limits == original.constraint_limits
    assert replay.constraint_limits is not original.constraint_limits
    assert replay.source_intervals == original.source_intervals
    assert replay.source_intervals is not original.source_intervals
    with pytest.raises(TypeError):
        replay.constraint_limits['A'] = 0.


@pytest.mark.parametrize('first,second', [(1e-12,1e12), (1e12,1e-12), (1.,1.)])
def test_reconciliation_independent_coordinate_units_and_zero_row_guard(first, second):
    from PharmaPy.Metabolic.network import MetabolicNetworkDefinition, ReactionDefinition
    from PharmaPy.Metabolic.closures.reconciled import RateReconciledMFAClosure, ReconciliationTarget
    from PharmaPy.Metabolic.closures.base import MetabolicEnvironment
    network = MetabolicNetworkDefinition('mixed-units', '1', ('S',), (
        ReactionDefinition('up', {'S': 1./first}, 0., 10.*first),
        ReactionDefinition('use', {'S': -1./second}, 0., 10.*second)), {'use': 1.})
    closure = RateReconciledMFAClosure(network, ())
    result = closure.solve(MetabolicEnvironment({}), targets=(
        ReconciliationTarget('up', 2.*first, first),
        ReconciliationTarget('use', 3.*second, second)), internal_scale=1.)
    np.testing.assert_allclose(result.fluxes/[first,second], [2.5,2.5], rtol=1e-8)
    lower, upper = network.bounds({})
    # This zero-pool defect exceeds gamma_3*(10+10) (~1.3e-14) by >70x,
    # while remaining far below the old one-unit absolute tolerance floor.
    assert not closure._acceptable(np.array([1e-12*first,0.]), lower, upper, None)


@pytest.mark.parametrize('scale', [1e-12, 1e-8, 1., 1e12])
def test_explicit_secondary_policy_keeps_primary_ambiguity_visible(scale):
    from dataclasses import replace
    definition = resource_model(scale, ambiguous=True).definition
    definition = replace(definition, secondary_optimization={
        'policy': 'scaled-minimum-norm',
        'reference_scales': dict.fromkeys(definition.pathway_ids, scale)})
    result = ConfiguredPathwayModel(definition).solve_fluxes([1.]*4, biomass=1.)
    np.testing.assert_allclose(result.fluxes/scale, [.5,.5], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(np.array(result.source_intervals['exchange:P'])/scale,
                               [0.,1.], rtol=1e-8, atol=1e-8)


def test_pathway_audits_reject_overflowed_absolute_scales():
    from PharmaPy.Metabolic.pathways import _check_flux_constraints
    from PharmaPy.Metabolic.closures.base import MetabolicNumericalError
    candidate = np.full(2,1e308)  # [flux coordinate], finite cancelling terms
    with pytest.raises(MetabolicNumericalError, match='original-unit constraints'):
        _check_flux_constraints(candidate,np.zeros(2),candidate,np.array([[1.,-1.]]),np.array([-1.]))
    with pytest.raises(MetabolicNumericalError, match='primary optimum'):
        ConfiguredPathwayModel._check_primary_face(candidate,np.array([1.,-1.]),1.)


# Closed-uptake diagnostics must depend on feasibility, not reporting units.
@pytest.mark.parametrize('scale', [1e-12, 1., 1e12])
def test_closed_screen_preserves_sign_under_row_rescaling(scale):
    # A negative row forces zero activity, a zero row leaves the unit cap.
    for coefficient, status in [(-scale, 'PASS'), (0., 'FAIL')]:
        definition = PathwayModelDefinition(('A',), ('p',), [[coefficient]], [scale], [1.])
        report = ConfiguredPathwayModel(definition).audit_closed_uptake()
        assert report['status'] == status
        expected = scale if coefficient == 0. else 0.  # [growth per unit activity]
        assert report['maximum_exports']['growth'] == pytest.approx(expected, rel=1e-8, abs=0.)


def test_closed_screen_separates_growth_and_species():
    definition = PathwayModelDefinition(('growth', 'exchange:growth'), ('p',),
                                        [[0.], [0.]], [1.], [1.])
    report = ConfiguredPathwayModel(definition).audit_closed_uptake()
    assert report['status'] == 'FAIL'
    assert report['maximum_exports'] == pytest.approx(
        {'growth': 1., 'exchange:growth': 0., 'exchange:exchange:growth': 0.})


@pytest.mark.parametrize('state,mass', [([1., True, 0., 0.], 1.), (dict(A=True, B=1., P=0., Q=0.), 1.),
                                        ([1.]*4, np.bool_(True))])
def test_solve_checks_state_before_conversion(state, mass):
    with pytest.raises(ValueError, match='concentrations|biomass'):
        resource_model().solve_fluxes(state, mass)


def test_constant_capacity_domain_includes_zero():
    with pytest.raises(ValueError, match='nonnegative'):
        resource_model(-1.)
    np.testing.assert_array_equal(resource_model(0.).solve_fluxes([1.]*4, 1.).fluxes, [0., 0.])


def test_near_tie_is_qualified_by_solver_accuracy():
    # A sub-tolerance objective gap need not resolve the winning column.
    gap = LP_SOLVER_TOLERANCE / 10.  # [-], one order below dual feasibility
    definition = replace(resource_model(ambiguous=True).definition, objective_coefficients=[1.+gap, 1.])
    with pytest.warns(UserWarning, match='within solver tolerances'):
        result = ConfiguredPathwayModel(definition).solve_fluxes([1.]*4, 1.)
    assert result.primary_objective == pytest.approx(1.+gap, rel=LP_SOLVER_TOLERANCE)


def test_closed_screen_keeps_small_consumption_in_mixed_row():
    # Neither column can offset the other, even across 18 decades of units.
    definition = PathwayModelDefinition(('A',), ('p', 'q'), [[-1e9, -1e-9]], [1., 1.], [1., 1.])
    report = ConfiguredPathwayModel(definition).audit_closed_uptake()
    assert report['status'] == 'PASS'
    assert report['maximum_exports'] == pytest.approx({'A': 0., 'growth': 0.}, abs=0.)


# An independent primal/dual certificate establishes uniqueness.
@pytest.mark.parametrize('scale', [1e-12, 1., 1e12])
@pytest.mark.parametrize('reverse', [False, True])
def test_unique_face_needs_no_numerical_tie_break(scale, reverse):
    """Two limiting resources and positive reduced costs determine one vertex.

    Parameters
    ----------
    scale : float
        Common capacity and flux unit conversion [-].
    reverse : bool
        Reverse pathway declaration and preserve physical identities.

    Notes
    -----
    Numeric coefficients reproduce the finite LP snapshot from the maintained
    E. coli example at glucose 2e-8 mmol/L, corrected uptake
    1.3333303233001269e-5 mmol/(gDW h). This is a numerical regression,
    not independent validation of biological coefficients.
    """
    matrix = np.array([[0., 9.46, 9.84, 19.23], [35., 12.92, 12.73, 0.]])  # [source/flux]
    capacity = scale * np.array([1.3333303233001269e-5, 15.])  # [source/time]
    order = np.arange(4)[::-1] if reverse else np.arange(4)
    definition = PathwayModelDefinition(
        ('A', 'B'), tuple(f'v{i+1}' for i in order), -matrix[:, order],
        np.ones(4), np.ones(4),
        parameters={'a': capacity[0], 'b': capacity[1]},  # [source/time]
        uptake_constraints=tuple({'identifier': name, 'type': 'constant',
            'species': name, 'maximum_parameter': name.lower()} for name in ('A', 'B')))
    result = ConfiguredPathwayModel(definition).solve_fluxes([1., 1.], biomass=1.)
    # v3/v4 vanish because their dual reduced costs are strictly positive;
    # both resource rows bind, uniquely determining v1/v2.
    second = capacity[0] / 9.46  # [flux/time]
    first = (capacity[1] - 12.92 * second) / 35.  # [flux/time]
    expected = np.array([first, second, 0., 0.])  # [flux/time]
    dual = np.array([(1. - 12.92/35.)/9.46, 1./35.])  # [objective/source]
    reduced = matrix.T @ dual - np.ones(4)  # [objective/flux]
    np.testing.assert_allclose(reduced[:2], 0., atol=np.finfo(float).eps)
    assert np.all(dual > 0.) and np.all(reduced[2:] > 0.)
    # The existing original-unit LP feasibility audit is relative 1e-8;
    # a tiny component is not promised 1e-12 relative optimizer accuracy.
    np.testing.assert_allclose(result.fluxes, expected[order], rtol=1e-8, atol=0.)
    np.testing.assert_allclose(result.extracellular_rates, -capacity, rtol=1e-8, atol=0.)
    assert result.primary_objective == pytest.approx(dual @ capacity, rel=1e-12, abs=0.)
