"""Independent tests for the capabilities introduced at this stack head."""

from .input_helpers import canonical_input, read_input_json
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pytest
from PharmaPy.Bioreactors import PathwayMetabolism, build_bioreactor
from PharmaPy.Bioreactors.mechanisms import WorkingVolume
from PharmaPy.Bioreactors.inventory import LinearInventoryAvailability
from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef
from PharmaPy.IntegratorBackends import FixedStepBackend, ScipyBackend
from PharmaPy.Metabolic.closures.base import FluxSolution, MetabolicInfeasibleError, MetabolicNumericalError
from PharmaPy.Metabolic.pathways import ConfiguredPathwayModel, PathwayModelDefinition
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import LiquidPhase
EXAMPLES = Path(__file__).parents[2] / 'examples/bioreactors'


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


@pytest.mark.parametrize('backend', ['scipy', 'fixed-step'])
@pytest.mark.parametrize('acetate', [0., 1e-5])
def test_missing_uptake_rule_cannot_create_growth_from_empty_resource(backend, acetate):
    thermo = Path(__file__).parents[2] / 'tests/fixtures/native_four_species.json'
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


def test_standalone_pathway_closes_all_exhausted_pools():
    result = ConfiguredPathwayModel(_model()).solve_fluxes([1., 0., 0.], 1.)
    assert result.growth_rate == 0.
    assert isinstance(result, FluxSolution)
    assert result.status == result.solver_status
    assert result.message == result.solver_message


def test_scheduled_feed_restarts_growth_after_depletion():
    p = EXAMPLES / 'generic_fed_batch/inputs'
    case, definition = [read_input_json((p / name)) for name in ('case.json', 'mechanism.json')]
    definition['state']['species']['amounts']['nutrient'] = 0.
    assembly = build_bioreactor(canonical_input(case, definition), thermo_path=p / 'thermo.json')
    before, after = assembly.solve(verbose=False)
    np.testing.assert_allclose(before.biomass_kg_liquid0, 1e-4, atol=1e-12)
    assert after.biomass_kg_liquid0[-1] == pytest.approx(1e-4 * np.exp(.2 * 3.), rel=1e-6)
    nutrient = assembly.phase.name_species.index('nutrient')
    consumed = (after.mass_j_liquid0[0, nutrient] - after.mass_j_liquid0[-1, nutrient])
    consumed *= 1000. / assembly.phase.mw[nutrient]
    assert after.biomass_kg_liquid0[-1] - 1e-4 == pytest.approx(consumed / 10., rel=1e-6)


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
