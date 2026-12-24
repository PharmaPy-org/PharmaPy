"""Pathway declaration contracts independent of optimizer or reactor execution."""
import numpy as np
import pytest
from PharmaPy.Metabolic.pathways import PathwayModelDefinition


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
