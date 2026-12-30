"""Coupled resource accounting across both biological optimization methods."""

from .input_helpers import canonical_input, read_input_json


from copy import deepcopy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import PathwayMetabolism, build_bioreactor
from PharmaPy.Bioreactors.mechanisms import WorkingVolume
from PharmaPy.Bioreactors.inventory import LinearInventoryAvailability
from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef
from PharmaPy.IntegratorBackends import FixedStepBackend, ScipyBackend
from PharmaPy.Metabolic import MetabolicNetworkDefinition, ReactionDefinition
from PharmaPy.Metabolic.closures.base import FluxSolution, MetabolicEnvironment, MetabolicInfeasibleError, MetabolicNumericalError
from PharmaPy.Metabolic.closures.reconciled import RateReconciledMFAClosure, ReconciliationTarget
from PharmaPy.Metabolic.pathways import ConfiguredPathwayModel, PathwayModelDefinition
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import LiquidPhase


EXAMPLES = Path(__file__).parents[2] / 'examples/bioreactors'




# Real fixture construction and independent qualification helpers.
def _model(matrix=((-1.,), (-1.,), (0.,))):
    """Construct the real synthetic resource-constrained pathway model.

    Parameters
    ----------
    matrix : ndarray
        Declared stoichiometric/constraint coefficients; row units divided by their corresponding coordinate units.

    Returns
    -------
    PathwayModelDefinition
        Pathway declaration with the supplied exchange coefficients and explicit flux basis.
    """
    return PathwayModelDefinition(
        state_ids=('glucose', 'acetate', 'oxygen'), pathway_ids=('growth',),
        exchange_matrix=matrix, growth_coefficients=[1.], objective_coefficients=[1.],
        parameters={'maximum': 1.}, uptake_constraints=(
            dict(identifier='glucose', type='constant', species='glucose',
                 maximum_parameter='maximum'),))
# Public-path regressions, independent balances, and failure qualification.
@pytest.mark.parametrize('coordinate_scale', [1., 1e10])
def test_pathway_tie_break_preserves_small_physical_flux(coordinate_scale):
    """Rescaling a pathway coordinate must preserve its physical optimum.

    Parameters
    ----------
    coordinate_scale : float
        Pathway-coordinate conversion factor [-].
    """
    definition = PathwayModelDefinition(
        ('A', 'B'), ('a', 'b'),
        np.diag([-coordinate_scale, -1.]),
        np.array([coordinate_scale, 1.]), np.array([coordinate_scale, 1.]),
        parameters={'capA': .5, 'capB': 1.},  # [mol/(kgDW h)]
        uptake_constraints=tuple(
            {'identifier': name, 'type': 'constant', 'species': name,
             'maximum_parameter': 'cap' + name} for name in ('A', 'B')))
    result = ConfiguredPathwayModel(definition).solve_fluxes([1., 1.], biomass=1.)
    # Independent capacities uniquely imply these physical exchange rates.
    np.testing.assert_allclose(result.extracellular_rates, [-.5, -1.], atol=1e-8)
    assert result.primary_objective == pytest.approx(1.5, abs=1e-8)



@pytest.mark.parametrize('backend', ['scipy', 'fixed-step'])
@pytest.mark.parametrize('acetate', [0., 1e-5])
def test_missing_uptake_rule_cannot_create_growth_from_empty_resource(backend, acetate):
    thermo = EXAMPLES / 'batch_ecoli_dfba/inputs/thermo.json'
    solute = np.array([.001, acetate, 0.]) * np.array([180.156, 60.052, 31.998]) / 1000.
    phase = LiquidPhase(thermo, mass=1., mass_frac=np.r_[solute, 1.-solute.sum()], verbose=False)
    mechanism = PathwayMetabolism(_model(), 1e-4, flux_time_unit='1/s')
    volume = WorkingVolume(phase, phase.vol)  # [m3], explicitly fixed broth volume
    phase.mechanisms = [mechanism, volume]
    integrator = (FixedStepBackend() if backend == 'fixed-step' else
                  ScipyBackend({'rtol': 1e-9, 'atol': 1e-13, 'max_step': .02},
                               inventory_boundaries=True))
    unit = MultiPhaseVessel(integrator=integrator, isothermal=True)
    unit.Phases = phase
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), item) for item in (mechanism, volume)]
    unit.solve_unit(time_grid=np.linspace(0., 1., 6), verbose=False)
    amounts = unit.result.mass_j_liquid0[:, :3] / np.asarray(phase.mw[:3]) * 1000.
    growth = unit.result.biomass_kg_liquid0 - 1e-4
    np.testing.assert_allclose(growth, acetate - amounts[:, 1], atol=2e-12, rtol=1e-7)
    np.testing.assert_allclose(growth, .001 - amounts[:, 0], atol=2e-12, rtol=1e-7)
    assert growth[-1] == pytest.approx(acetate, abs=2e-12)
    assert np.min(unit.result.mass_j_liquid0) >= 0.


def test_pathway_roundoff_uses_actual_transfer_and_leaves_unrelated_pools_exact():
    """An empty pool supplied at half capacity balances uptake at the boundary."""
    from PharmaPy.DataClasses import StateCollection, StateKey

    thermo = EXAMPLES / 'batch_ecoli_dfba/inputs/thermo.json'
    phase = LiquidPhase(thermo, mass=1., mass_frac=[0., 0., 0., 1.], verbose=False)  # [kg], [-]
    biomass = 1.e-4  # [kgDW], unit uptake capacity gives 1.e-4 mol/s
    supply = .5 * biomass  # [mol/s], half the unit specific capacity
    transfer = dict(species='glucose', kla_per_s=1., saturation_mol_m3=supply / phase.vol)  # [1/s, mol/m3]
    pathway = PathwayMetabolism(_model(((-1.,), (0.,), (0.,))), biomass,
                                flux_time_unit='1/s', mass_transfer=[transfer])
    phase.mechanisms = [pathway, WorkingVolume(phase, phase.vol)]
    owner = PhaseRef('liquid', 0)
    pathway.add_solver_state_variables(StateCollection(), phase_ref=owner)
    result = pathway.get_solver_state_rates(
        phase=phase, completed_state={StateKey('biomass_kg', owner): biomass})
    key = StateKey('mass_j', owner)
    budget = result.aux['material_rate_error_budget'][key]  # [kg/s]
    # Two opposite terms, each with one product and one addition. Allow a
    # factor of two for conversion roundoff in this independent upper limit.
    limit = 8 * np.finfo(float).eps * supply * phase.mw[0] / 1000.  # [kg/s], g/mol to kg/mol
    assert abs(result.state_rates[key][0]) <= budget[0]
    assert 0. < budget[0] <= limit
    np.testing.assert_array_equal(budget[1:], np.zeros(3))
    assert result.aux['pathway_solution'].growth_rate == pytest.approx(.5)


def test_standalone_pathway_closes_all_exhausted_pools():
    result = ConfiguredPathwayModel(_model()).solve_fluxes([1., 0., 0.], 1.)
    assert result.growth_rate == 0.
    assert isinstance(result, FluxSolution)
    assert result.status == result.solver_status
    assert result.message == result.solver_message


def test_scheduled_feed_restarts_growth_after_depletion():
    p = EXAMPLES / 'generic_fed_batch/inputs'
    case, definition = [read_input_json(p / name) for name in ('case.json', 'mechanism.json')]
    definition['state']['species']['amounts']['nutrient'] = 0.
    assembly = build_bioreactor(canonical_input(case, definition), thermo_path=p / 'thermo.json')
    before, after = assembly.solve(verbose=False)
    np.testing.assert_allclose(before.biomass_kg_liquid0, 1e-4, atol=1e-12)
    assert after.biomass_kg_liquid0[-1] == pytest.approx(1e-4 * np.exp(.2 * 3.), rel=1e-6)
    nutrient = assembly.phase.name_species.index('nutrient')
    consumed = (after.mass_j_liquid0[0, nutrient] - after.mass_j_liquid0[-1, nutrient])
    consumed *= 1000. / assembly.phase.mw[nutrient]
    assert after.biomass_kg_liquid0[-1] - 1e-4 == pytest.approx(consumed / 10., rel=1e-6)


@pytest.mark.parametrize('scale', [1., 1e-12, 1e12])
def test_both_closures_use_actual_supply_and_same_inventory_interface(scale):
    available = LinearInventoryAvailability.boundary(
        [0.], [[-scale]], [scale * .25])
    pathway = ConfiguredPathwayModel(_model())
    p = pathway.solve_fluxes([1., 1., 1.], 1., availability=available)
    assert p.growth_rate == pytest.approx(.25)
    network = MetabolicNetworkDefinition('test', '1', ('A',),
        [ReactionDefinition('uptake', {'A': 1.}, 0., 10.),
         ReactionDefinition('growth', {'A': -1.}, 0., 10.)], {'growth': 1.}, ('uptake', 'growth'))
    closure = RateReconciledMFAClosure(network, ())
    available = LinearInventoryAvailability.boundary([0.], [[-scale, 0.]], [scale * .25])
    r = closure.solve(MetabolicEnvironment({}),
        targets=[ReconciliationTarget('uptake', 1., 1.)], internal_scale=1., availability=available)
    np.testing.assert_allclose(r.fluxes, [.25, .25], atol=1e-7)
    assert p.diagnostics().keys() - {'source_intervals'} == r.diagnostics().keys()
    np.testing.assert_allclose(p.diagnostics()['source_intervals']['growth'], [.25, .25], atol=1e-8)
    assert p.mass_balance_residual_inf is None
    assert r.mass_balance_residual_inf < 1e-7
    assert r.inventory_violation_inf < 1e-7

@pytest.mark.parametrize('amounts, matrix, rates', [
    ([np.nan], [[1.]], [0.]), ([np.inf], [[1.]], [0.]), ([True], [[1.]], [0.]),
    ([1.], [[1.]], []), ([1.], [[1j]], [0.]),
    ([0., 1.], [[1.], [np.inf]], [0., 0.]), ([0., 1.], [[1.], [1.]], [0., False])])
def test_inventory_validates_even_inactive_rows(amounts, matrix, rates):
    with pytest.raises(ValueError, match='inventory'):
        LinearInventoryAvailability.boundary(amounts, matrix, rates)


def test_impossible_external_drain_is_reported_as_infeasible():
    availability = LinearInventoryAvailability([0.], [[-1.]], [-1.])
    with pytest.raises(MetabolicInfeasibleError):
        ConfiguredPathwayModel(_model()).solve_fluxes([1., 1., 1.], 1., availability=availability)


def test_transport_capacity_cannot_disagree_with_actual_supply():
    p = EXAMPLES / 'batch_ecoli_dfba/inputs'
    case, definition = [read_input_json(p / name) for name in ('case.json', 'mechanism.json')]
    definition['transport']['kla_per_s'] = 0.
    with pytest.raises(ValueError, match='actual transport'):
        build_bioreactor(canonical_input(case, definition), thermo_path=p / 'thermo.json')


def test_culture_adaptive_boundary_constrains_growth_and_product_together():
    p = Path(__file__).parent / 'fixtures/synthetic_culture/inputs'
    case, definition = [read_input_json((p / name)) for name in ('case.json', 'mechanism.json')]
    definition['state']['species']['amounts']['nutrient'] = 0.
    assembly = build_bioreactor(canonical_input(case, definition), thermo_path=p / 'thermo.json')
    unit = assembly.unit
    unit.compile_structure()
    unit.unit_model(0., unit.create_solver_init_states(), limiter_dt=0.)
    mechanism = assembly.mechanism
    solution = mechanism.last_solution
    growth = mechanism.definition.kinetic_outputs['growth_reaction']
    product = mechanism.definition.product_mapping['reaction']
    for name in (growth, product):
        assert abs(solution.fluxes[solution.reaction_ids.index(name)]) < 1e-7
    assert solution.inventory_violation_inf < 1e-7


def test_lexicographic_selection_is_invariant_to_pathway_column_order():
    rates = []
    for ids, matrix in [(('a', 'b'), [[-1., -1.], [1., 2.]]),
                        (('b', 'a'), [[-1., -1.], [2., 1.]])]:
        model = ConfiguredPathwayModel(PathwayModelDefinition(
            state_ids=('substrate', 'product'), pathway_ids=ids, exchange_matrix=matrix,
            growth_coefficients=[1., 1.], objective_coefficients=[1., 1.], parameters={'maximum': 1.},
            uptake_constraints=(dict(identifier='cap', type='constant', species='substrate',
                                     maximum_parameter='maximum'),)))
        rates.append(model.solve_fluxes([1., 0.], 1.).extracellular_rates)
    np.testing.assert_array_equal(*rates)


@pytest.mark.parametrize('ids', [('a', 'b'), ('z', 'a')])
@pytest.mark.parametrize('unit_factor', [1e-6, 1., 1e6])
@pytest.mark.parametrize('weights', [(1., 1.), (1., 2.)])
def test_pathway_minimum_norm_is_explicit_and_coordinate_invariant(ids, unit_factor, weights):
    definition = PathwayModelDefinition(
        state_ids=('substrate', 'product_a', 'product_b'), pathway_ids=ids,
        exchange_matrix=np.array([[-1., -1.], [1., 0.], [0., 1.]]) / unit_factor,
        growth_coefficients=np.ones(2) / unit_factor,
        objective_coefficients=np.ones(2) / unit_factor,
        parameters={'capacity': 1.}, uptake_constraints=(dict(
            identifier='uptake', type='constant', species='substrate',
            maximum_parameter='capacity'),),
        secondary_optimization={'policy': 'scaled-minimum-norm',
                                'reference_scales': dict(zip(ids, np.array(weights) * unit_factor))})
    expected = np.square(weights) / np.sum(np.square(weights))
    for model in (definition, replace(definition,
            pathway_ids=ids[::-1], exchange_matrix=definition.exchange_matrix[:, ::-1])):
        result = ConfiguredPathwayModel(model).solve_fluxes([1., 0., 0.], 1.)
        np.testing.assert_allclose(result.extracellular_rates, [-1., *expected], atol=1e-7)
        assert result.primary_objective == pytest.approx(1., abs=1e-9)
        assert result.secondary_objective == pytest.approx(-np.sum((expected / weights) ** 2))
        assert result.closure_policy_id.endswith('scaled-minimum-norm')


@pytest.mark.parametrize('value', [0., -1., float('inf'), float('nan'), True, '1', None])
def test_pathway_minimum_norm_rejects_invalid_scales(value):
    with pytest.raises(ValueError, match='reference_scales'):
        replace(_model(), secondary_optimization={
            'policy': 'scaled-minimum-norm', 'reference_scales': {'growth': value}})


@pytest.mark.parametrize('secondary', [
    {}, {'policy': 'unknown', 'reference_scales': {'growth': 1.}},
    {'policy': 'scaled-minimum-norm', 'reference_scales': {}},
    {'policy': 'scaled-minimum-norm', 'reference_scales': {'growth': 1., 'extra': 1.}},
])
def test_pathway_minimum_norm_rejects_incomplete_or_unknown_configuration(secondary):
    with pytest.raises(ValueError):
        replace(_model(), secondary_optimization=secondary)


def test_pathway_minimum_norm_respects_inventory_and_zero_objective():
    definition = replace(_model(), secondary_optimization={
        'policy': 'scaled-minimum-norm', 'reference_scales': {'growth': 1.}})
    availability = LinearInventoryAvailability([.25], [[-1.]], [0.])
    result = ConfiguredPathwayModel(definition).solve_fluxes([1., 1., 1.], 1., availability=availability)
    assert result.growth_rate == pytest.approx(.25)
    assert result.inventory_violation_inf < 1e-9
    zero = replace(definition, objective_coefficients=[0.])
    np.testing.assert_allclose(ConfiguredPathwayModel(zero).solve_fluxes([1., 1., 1.], 1.).fluxes, 0.)
    with pytest.raises(MetabolicInfeasibleError):
        ConfiguredPathwayModel(definition).solve_fluxes([1., 1., 1.], 1.,
            availability=LinearInventoryAvailability([0.], [[-1.]], [-1.]))


def test_pathway_minimum_norm_configuration_reaches_native_builder():
    folder = EXAMPLES / 'generic_batch/inputs'
    case = read_input_json((folder / 'case.json'))
    definition = read_input_json((folder / 'mechanism.json'))
    baseline = build_bioreactor(canonical_input(case, definition), thermo_path=folder / 'thermo.json')
    assert baseline.mechanism.model.definition.secondary_optimization is None
    definition['model']['pathways']['secondary_optimization'] = {
        'policy': 'scaled-minimum-norm', 'reference_scales': {'assimilation': 1.}}
    configured = build_bioreactor(canonical_input(case, definition), thermo_path=folder / 'thermo.json')
    assert configured.mechanism.model.definition.secondary_optimization['policy'] == 'scaled-minimum-norm'


def test_pathway_minimum_norm_does_not_accept_false_solver_success():
    """Reject a success-labelled infeasible candidate and run the real solver."""
    from scipy.optimize import OptimizeResult
    definition = replace(_model(), secondary_optimization={
        'policy': 'scaled-minimum-norm', 'reference_scales': {'growth': 1.}})
    model = ConfiguredPathwayModel(definition)
    # A claimed successful point violates the fixed primary objective v = 1.
    candidate = OptimizeResult(x=np.array([0.]), success=True, message='false success')
    with pytest.raises(MetabolicNumericalError, match='minimum-norm selection failed'):
        model._check_minimum_norm(candidate, None, None, np.ones((1, 1)),
                                 np.ones(1), np.zeros(1), np.ones(1))
    solved = model.solve_fluxes([1., 1., 1.], 1.)
    assert np.isfinite(solved.fluxes).all()


def test_closed_uptake_screen_flags_free_growth_without_claiming_elemental_balance():
    assert ConfiguredPathwayModel(_model()).audit_closed_uptake()['status'] == 'PASS'
    mechanism = PathwayMetabolism(_model(((0.,), (0.,), (0.,))), 1.)
    report = mechanism.audit_conservation()
    assert report['closed_uptake']['status'] == 'FAIL'
    assert report['elemental_balance'] == 'NOT_ASSESSED'


@pytest.mark.parametrize('capacity, expected', [(10., 5.), (3., 3.)])
def test_unweighted_culture_matches_analytic_projection(capacity, expected):
    p = Path(__file__).parent / 'fixtures/synthetic_culture/inputs'
    case = read_input_json((p / 'case.json'))
    definition = read_input_json((p / 'mechanism.json'))
    mechanism = build_bioreactor(canonical_input(case, definition), thermo_path=p / 'thermo.json').mechanism
    assert mechanism.closure.internal_reaction_ids == ()
    network = MetabolicNetworkDefinition('projection', '1', ('A',),
        [ReactionDefinition('uptake', {'A': 1.}, 0., 10.),
         ReactionDefinition('growth', {'A': -1.}, 0., 10.)],
        {'growth': 1.}, ('uptake', 'growth'))
    mechanism.closure = RateReconciledMFAClosure(network, ())
    availability = LinearInventoryAvailability.boundary([0.], [[-1., 0.]], [capacity])
    # min (x-1)^2 + (x-9)^2 has x=5, or the physical capacity if smaller.
    # Relative target bounds would incorrectly exclude this optimum.
    result = mechanism._solve({'uptake': 1., 'growth': 9.}, availability)
    np.testing.assert_allclose(result.fluxes, expected, atol=1e-7)
    assert result.mass_balance_residual_inf < 1e-8
    assert result.inventory_violation_inf < 1e-8
    assert mechanism.last_reconciliation_relative_bound is None


@pytest.mark.parametrize('policy, bound', [('unknown', None), ('unweighted', 2.5)])
def test_culture_rejects_ambiguous_reconciliation_policy(policy, bound):
    p = Path(__file__).parent / 'fixtures/synthetic_culture/inputs'
    case = read_input_json(p / 'case.json')
    definition = read_input_json(p / 'mechanism.json')
    definition['model']['reconciliation'].update(
        reconciliation_policy=policy, reconciliation_relative_bound=bound)
    with pytest.raises(ValueError, match='reconciliation|relative target bounds'):
        build_bioreactor(canonical_input(case, definition), thermo_path=p / 'thermo.json')


@pytest.mark.parametrize('magnitude', [0., .01, 1., 100., 10000.])
def test_unweighted_small_feasible_targets_retain_exchange_accuracy(magnitude):
    p = Path(__file__).parent / 'fixtures/synthetic_culture/inputs'
    mechanism = build_bioreactor(canonical_input(read_input_json((p / 'case.json')), read_input_json((p / 'mechanism.json'))), thermo_path=p / 'thermo.json').mechanism
    network = MetabolicNetworkDefinition('small-targets', '1', ('A', 'B', 'C'), [
        ReactionDefinition('uptake', {'A': 1.}, 0., 1.),
        ReactionDefinition('conversion', {'A': -1., 'B': 2.}, 0., 1.),
        ReactionDefinition('sink_a', {'A': -1.}, 0., 1.),
        ReactionDefinition('sink_b', {'B': -1.}, 0., 1.),
        ReactionDefinition('exchange', {'B': -1.}, -1., 1.),
        ReactionDefinition('source', {'C': 1.}, 0., 1.),
        ReactionDefinition('product', {'C': -1.}, 0., 1.)],
        {'product': 1.}, ('uptake', 'exchange', 'product'))
    mechanism.closure = RateReconciledMFAClosure(network, ())
    targets = dict(zip(('uptake', 'exchange', 'product'), magnitude * np.array([1e-7, -1e-8, 1e-5])))
    solution = mechanism._solve(targets)
    actual = [solution.fluxes[solution.reaction_ids.index(name)] for name in targets]
    # Bound error in the objective's common coordinate, including zero targets.
    scale = max(max(abs(value) for value in targets.values()), mechanism.target_floor)
    # SLSQP stops on a squared, scaled residual objective (ftol=1e-15).
    # A rate error is therefore bounded in square-root objective coordinates;
    # demanding 1e-8 here exceeded that accuracy contract across SciPy builds.
    np.testing.assert_allclose(actual, list(targets.values()), rtol=0.,
                               atol=np.sqrt(1e-15) * scale)
    assert solution.mass_balance_residual_inf < 1e-10


# Public schema and native results must preserve field identity across replay.
@pytest.mark.parametrize('field', ['unexpected', 'kla_per_s', 'saturation_mol_m3'])
def test_pathway_transport_rejects_extra_fields_and_booleans(field):
    inputs = EXAMPLES / 'generic_batch/inputs'
    case = json.loads((inputs / 'mechanism.json').read_text())
    transport = dict(species='nutrient', kla_per_s=0., saturation_mol_m3=0.)  # [1/s, mol/m3], no transfer
    transport[field] = True
    case['transport'] = transport
    with pytest.raises(ValueError, match='transport'):
        build_bioreactor(case, thermo_path=inputs / 'thermo.json')


def test_pathway_copy_owns_transport_and_conditions():
    transfer = dict(species='glucose', kla_per_s=0., saturation_mol_m3=0.)  # [1/s, mol/m3], inactive
    original = PathwayMetabolism(_model(), 1., mass_transfer=[transfer],
                                 conditions={'enabled': False})  # [kgDW], unit biomass
    copied = deepcopy(original)
    copied.conditions['enabled'] = True
    copied.mass_transfer[0]['kla_per_s'] = 1.  # [1/s], distinguish copies
    assert original.conditions == {'enabled': False}
    assert original.mass_transfer == (transfer,)
    assert copied.model.definition is original.model.definition
    assert copied.model.source_matrix is copied.model.definition.exchange_matrix
    assert copied.model.growth_coefficients is copied.model.definition.growth_coefficients


def test_pathway_json_rejects_boolean_coefficient():
    inputs = EXAMPLES / 'generic_batch/inputs'
    case = json.loads((inputs / 'mechanism.json').read_text())
    case['model']['pathways']['growth_coefficients'] = [True]
    with pytest.raises(ValueError, match='growth_coefficients'):
        build_bioreactor(case, thermo_path=inputs / 'thermo.json')


@pytest.mark.parametrize('species', ['growth', 'growth_rate'])
def test_pathway_species_cannot_replace_growth_outputs(tmp_path, species):
    inputs = EXAMPLES / 'generic_batch/inputs'
    thermo = tmp_path / 'thermo.json'
    thermo.write_text((inputs / 'thermo.json').read_text().replace('nutrient', species))
    case = json.loads((inputs / 'mechanism.json').read_text().replace('nutrient', species))
    assembly = build_bioreactor(case, thermo_path=thermo)
    report = assembly.mechanism.audit_conservation()['closed_uptake']
    assert report['status'] == 'PASS'
    assert set(report['maximum_exports']) == {'growth', 'exchange:growth' if species == 'growth' else species}
    assembly.solve()
    provider = assembly.mechanism.last_provider_result
    key = 'exchange:growth_rate' if species == 'growth_rate' else species
    # Fixture uptake is 2 mol/(kgDW h) and 10 mol are required per kgDW.
    assert provider.rates == pytest.approx({key: -2., 'growth_rate': .2}, rel=1e-8)
    assert provider.units == {key: 'mol/(kgDW h)', 'growth_rate': '1/h'}


def test_pathway_reset_clears_both_results_and_replays():
    inputs = EXAMPLES / 'generic_batch/inputs'
    case = json.loads((inputs / 'mechanism.json').read_text())
    assembly = build_bioreactor(case, thermo_path=inputs / 'thermo.json')
    initial = assembly.solve()[-1].biomass_kg_liquid0.copy()  # [kgDW]
    assert assembly.mechanism.last_provider_result is not None
    assert assembly.mechanism.last_solution is not None
    assembly.reset()
    assert assembly.mechanism.last_provider_result is None
    assert assembly.mechanism.last_solution is None
    np.testing.assert_array_equal(assembly.solve()[-1].biomass_kg_liquid0, initial)


def test_boolean_initial_biomass_is_rejected():
    inputs = EXAMPLES / 'generic_batch/inputs'
    case = json.loads((inputs / 'mechanism.json').read_text())
    case['state']['biomass_kg'] = True
    with pytest.raises(ValueError, match='biomass_kg'):
        build_bioreactor(case, thermo_path=inputs / 'thermo.json')
