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
