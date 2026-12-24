"""Pathway declarations and exact LP scaling regressions; real HiGHS/SLSQP, no reactor fixtures.

Positive objective rescaling cannot change the optimum. Flux coordinate changes
must preserve physical sources under both existing secondary-selection policies.
"""

import numpy as np
import pytest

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
    ('depletion_tolerance', False)])
def test_declaration_rejects_boolean_quantities(field, value):
    # Unit coefficients for two identical columns expose mixed numeric coercion.
    fields = dict(exchange_matrix=[[-1., -1.]], growth_coefficients=[1., 1.],
                  objective_coefficients=[1., 1.])
    fields[field] = value
    with pytest.raises(ValueError, match=field):
        PathwayModelDefinition(('A',), ('p', 'q'), **fields)


@pytest.mark.parametrize('field', ['state_ids', 'pathway_ids', 'pathways'])
def test_identifier_collection_rejects_scalar_text(field):
    # The identity matrix makes splitting either two-character string dimensionally valid.
    rule = dict(type='disable-at-depletion', species='A', pathways=['x', 'y'])
    fields = dict(state_ids=['A', 'B'], pathway_ids=['x', 'y'], pathway_bound_rules=[rule])
    container = rule if field == 'pathways' else fields
    container[field] = ''.join(container[field])
    with pytest.raises(ValueError, match=field):
        PathwayModelDefinition(**fields, exchange_matrix=np.eye(2),
                               growth_coefficients=[1., 1.], objective_coefficients=[1., 1.])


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


@pytest.mark.parametrize('multiplier', [1e-12, 1., 1e12])
@pytest.mark.unit
def test_unequal_coordinates_preserve_all_physical_objective_terms(multiplier):
    """Independent capacities imply fluxes 0.5/1e10 and 1, with growth 1.5.

    Parameters
    ----------
    multiplier : float
        Common positive objective conversion [-]; not a biological adjustment.
    """
    conversion = 1e10  # [-]; coordinate change with unequal pathway scales
    definition = PathwayModelDefinition(
        ('A', 'B'), ('one', 'two'), np.diag([-conversion, -1.]),
        np.array([conversion, 1.]), multiplier*np.array([conversion, 1.]),
        parameters={'capA': .5, 'capB': 1.},  # [source/time]
        uptake_constraints=tuple({'identifier': name, 'type': 'constant', 'species': name,
            'maximum_parameter': 'cap'+name} for name in ('A', 'B')))
    result = ConfiguredPathwayModel(definition).solve_fluxes([1., 1.], biomass=1.)
    np.testing.assert_allclose(result.extracellular_rates, [-.5, -1.], atol=1e-8)
    assert result.primary_objective/multiplier == pytest.approx(1.5, abs=1e-8)
