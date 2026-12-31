"""Pathway declarations and exact LP scaling regressions; real HiGHS/SLSQP, no reactor fixtures.

Positive objective rescaling cannot change the optimum. Flux coordinate changes
must preserve physical sources under both existing secondary-selection policies.
"""

import numpy as np
import pytest

from PharmaPy.Metabolic.closures.base import MetabolicNumericalError
from PharmaPy.Metabolic.pathways import ConfiguredPathwayModel, PathwayModelDefinition

# Unequal species/pathway dimensions and asymmetric coefficients expose ordering.
def test_pathway_declaration_preserves_order_and_owns_coefficients():
    matrix = np.array([[-1., -2.], [3., 4.], [5., 6.]])  # [source/flux], arbitrary explicit synthetic stoichiometry
    model = PathwayModelDefinition(('A', 'B', 'C'), ('second', 'first'), matrix,
                                    [1., 2.], [3., 4.])  # [growth/flux], [objective/flux]
    assert model.state_ids == ('A', 'B', 'C')
    assert model.pathway_ids == ('second', 'first')
    np.testing.assert_array_equal(model.exchange_matrix, [[-1., -2.], [3., 4.], [5., 6.]])
    matrix[0, 0] = -9.  # [source/flux], mutate caller storage without changing the declaration
    assert model.exchange_matrix[0, 0] == -1.
    assert not model.exchange_matrix.flags.writeable


def test_pathway_declaration_rejects_transposed_physical_mapping():
    matrix = np.ones((2, 3))  # [source/flux], incorrect orientation for three species and two pathways
    with pytest.raises(ValueError, match='shape'):
        PathwayModelDefinition(('A', 'B', 'C'), ('first', 'second'), matrix,
                               [1., 2.], [3., 4.])  # [growth/flux], [objective/flux]


def test_pathway_declaration_rejects_duplicate_pathway_identities():
    matrix = np.array([[-1., -2.]])  # [source/flux], one resource and two distinct coefficient columns
    with pytest.raises(ValueError, match='unique'):
        PathwayModelDefinition(('A',), ('same', 'same'), matrix,
                               [1., 2.], [3., 4.])  # [growth/flux], [objective/flux]


def test_depletion_targets_are_owned_by_definition():
    targets = ['p']
    rule = dict(type='disable-at-depletion', species='A', pathways=targets)
    model = PathwayModelDefinition(('A',), ('p',), [[-1.]], [1.], [1.],
                                   pathway_bound_rules=[rule])
    targets.clear()
    assert model.pathway_bound_rules[0]['pathways'] == ('p',)


@pytest.mark.parametrize('field,value', [
    ('exchange_matrix', [[-1., True]]), ('growth_coefficients', [1., False]),
    ('objective_coefficients', [np.bool_(True), 1.]), ('parameters', {'cap': True}),
    ('depletion_tolerance', False), ('parameters', {1: 2., '1': 1.}),
    ('parameters', {' ': 1.}), ('parameters', []), ('problem_name', ' '),
    ('exchange_matrix', np.array([[-1., 1j]]))])
def test_declaration_rejects_invalid_fields(field, value):
    # Unit coefficients for two identical columns expose mixed numeric coercion.
    fields = dict(exchange_matrix=[[-1., -1.]], growth_coefficients=[1., 1.],
                  objective_coefficients=[1., 1.])
    fields[field] = value
    with pytest.raises(ValueError, match=field):
        PathwayModelDefinition(('A',), ('p', 'q'), **fields)


@pytest.mark.parametrize('field', ['state_ids', 'pathway_ids', 'pathways'])
@pytest.mark.parametrize('invalid', ['xy', [None, 'y'], [True, 'y'], [1, 'y'], [' ', 'y']])
def test_identifier_collection_rejects_invalid_names(field, invalid):
    # The identity matrix makes splitting either two-character string dimensionally valid.
    rule = dict(type='disable-at-depletion', species='A', pathways=['x', 'y'])
    fields = dict(state_ids=['A', 'B'], pathway_ids=['x', 'y'])
    if field == 'pathways':
        fields['pathway_bound_rules'] = [rule]
    container = rule if field == 'pathways' else fields
    container[field] = invalid
    with pytest.raises(ValueError, match=field):
        PathwayModelDefinition(**fields, exchange_matrix=np.eye(2),
                               growth_coefficients=[1., 1.], objective_coefficients=[1., 1.])


@pytest.mark.parametrize('kind, parameter, value', [
    ('monod', 'maximum', -1.), ('monod', 'half', 0.),
    ('transfer-cap', 'maximum', 0.), ('transfer-cap', 'transfer', -1.),
    ('transfer-cap', 'saturation', -1.),
])
def test_invalid_capacity_is_rejected_at_declaration(kind, parameter, value):
    """Change one unit-valued parameter to violate its sign constraint."""
    parameters = dict(maximum=1., half=1., transfer=1., saturation=1.)  # [flux, mol/m3, 1/h, mol/m3]
    parameters[parameter] = value  # [same basis as the selected parameter]
    rule = dict(identifier='capacity', type=kind, species='A', maximum_parameter='maximum')
    if kind == 'monod':
        rule.update(half_saturation_parameter='half')
    else:
        rule.update(mass_transfer_parameter='transfer', saturation_parameter='saturation')
    with pytest.raises(ValueError, match='positive|invalid signs'):
        PathwayModelDefinition(('A',), ('p',), [[-1.]], [1.], [1.],
                               parameters=parameters, uptake_constraints=(rule,))


def test_half_saturation_is_invariant_to_concentration_scale():
    # At the largest finite concentration, adding two equal terms would overflow.
    half = np.finfo(float).max  # [mol/m3]
    rule = dict(identifier='cap', type='monod', species='A',
                maximum_parameter='maximum', half_saturation_parameter='half')
    definition = PathwayModelDefinition(
        ('A',), ('p',), [[-1.]], [1.], [1.], parameters=dict(maximum=1., half=half),
        uptake_constraints=(rule,))
    result = ConfiguredPathwayModel(definition).solve_fluxes([half], biomass=1.)
    np.testing.assert_allclose(result.fluxes, [.5], rtol=np.finfo(float).eps, atol=0.)


@pytest.mark.parametrize('field', ['growth_coefficients', 'objective_coefficients'])
def test_finite_inputs_cannot_report_overflow_as_an_optimum(field):
    """Twice the largest finite coefficient overflows at the unique optimum."""
    coefficients = dict(growth_coefficients=[1.], objective_coefficients=[1.])  # [growth/flux, objective/flux]
    coefficients[field] = [np.finfo(float).max]  # [selected output/flux]
    rule = dict(identifier='cap', type='constant', species='A', maximum_parameter='limit')
    definition = PathwayModelDefinition(
        ('A',), ('p',), [[-1.]], **coefficients,
        parameters={'limit': 2.}, uptake_constraints=(rule,))  # [flux], forcing overflow
    with pytest.raises(MetabolicNumericalError, match='nonfinite'):
        ConfiguredPathwayModel(definition).solve_fluxes([1.], biomass=1.)


# Exercise the numerical solver under changes of units and objective scale.


@pytest.mark.parametrize('coefficient', [1e-12, 1e-10, 1., 1e12])
@pytest.mark.parametrize('coordinate_scale', [1e-3, 1., 1e3])
@pytest.mark.parametrize('minimum_norm', [False, True])
@pytest.mark.unit
def test_primary_optimum_survives_secondary_scaling(coefficient, coordinate_scale, minimum_norm):
    """Maximize c*v/s subject to 0 <= v/s <= 1; the physical optimum is one.

    Parameters
    ----------
    coefficient, coordinate_scale : float
        Dimensionless objective and coordinate conversions [-], spanning
        absolute solver tolerance and large-coefficient regimes.
    minimum_norm : bool
        Select the existing scaled minimum-norm policy instead of lexicographic.
    """
    definition = PathwayModelDefinition(
        state_ids=('substrate',), pathway_ids=('path',),
        exchange_matrix=[[-1./coordinate_scale]],  # [source/flux]
        growth_coefficients=[1./coordinate_scale],  # [growth/flux]
        objective_coefficients=[coefficient/coordinate_scale],  # [objective/flux]
        parameters={'capacity': 1.},  # [source/time]; exact unit-capacity fixture
        uptake_constraints=({'identifier': 'uptake', 'type': 'constant',
            'species': 'substrate', 'maximum_parameter': 'capacity'},),
        secondary_optimization=({'policy': 'scaled-minimum-norm',
            'reference_scales': {'path': coordinate_scale}} if minimum_norm else None))
    result = ConfiguredPathwayModel(definition).solve_fluxes([1.], biomass=1.)
    # Match the existing 1e-8 audit budget, without an absolute objective floor.
    np.testing.assert_allclose(result.fluxes/coordinate_scale, [1.], rtol=1e-8, atol=0.)
    assert result.primary_objective/coefficient == pytest.approx(1., abs=1e-8)


@pytest.mark.parametrize('coefficient', [0., -1.])
@pytest.mark.unit
def test_zero_and_negative_objectives_keep_their_meaning(coefficient):
    """The existing lexicographic policy selects zero for these objectives.

    Parameters
    ----------
    coefficient : float
        Objective coefficient [-]; zero or negative on a nonnegative pathway.
    """
    definition = PathwayModelDefinition(
        ('substrate',), ('path',), [[-1.]], [1.], [coefficient],
        parameters={'capacity': 1.},  # [source/time]
        uptake_constraints=({'identifier': 'uptake', 'type': 'constant',
            'species': 'substrate', 'maximum_parameter': 'capacity'},))
    result = ConfiguredPathwayModel(definition).solve_fluxes([1.], biomass=1.)
    np.testing.assert_allclose(result.fluxes, [0.], atol=1e-10)


@pytest.mark.parametrize('conversion, multiplier, ranges', [
    (1., 1., False),  # [-], unchanged reference coordinates
    *[(1e10, factor, ranges) for factor in (1e-12, 1., 1e12) for ranges in (False, True)],
])
@pytest.mark.unit
def test_unequal_coordinates_preserve_all_physical_objective_terms(conversion, multiplier, ranges):
    """Independent capacities imply fluxes 0.5/conversion and 1, with growth 1.5.

    Parameters
    ----------
    conversion : float
        First flux coordinate scaling [-], up to ten orders below the second.
    multiplier : float
        Positive objective rescaling [-], spanning small and large weights.
    ranges : bool
        Explicitly solve for output ranges instead of using the unique vertex.
    """
    definition = PathwayModelDefinition(
        ('A', 'B'), ('one', 'two'), np.diag([-conversion, -1.]),
        np.array([conversion, 1.]), multiplier*np.array([conversion, 1.]),
        parameters={'capA': .5, 'capB': 1.},  # [source/time]
        uptake_constraints=tuple({'identifier': name, 'type': 'constant', 'species': name,
            'maximum_parameter': 'cap'+name} for name in ('A', 'B')))
    result = ConfiguredPathwayModel(definition).solve_fluxes(
        [1., 1.], biomass=1., source_ranges=ranges)
    np.testing.assert_allclose(result.extracellular_rates, [-.5, -1.], atol=1e-8)
    assert result.primary_objective/multiplier == pytest.approx(1.5, abs=1e-8)
    assert result.source_intervals['growth'] == pytest.approx((1.5, 1.5), abs=1e-8)
