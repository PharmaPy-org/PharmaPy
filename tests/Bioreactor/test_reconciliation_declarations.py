"""Ordered network and target contracts with independently specified matrices."""
import numpy as np
import pytest
from PharmaPy.Metabolic.network import MetabolicNetworkDefinition, ReactionDefinition
from PharmaPy.Metabolic.closures.reconciled import ReconciliationTarget


# One internal pool links two fluxes; its steady-state equation is inlet=outlet.
def chain_network():
    """Construct the declared two-flux chain.

    Returns
    -------
    MetabolicNetworkDefinition
        One internal pool and two fluxes bounded between 0 and 4 [mmol/h].
    """
    reactions = [ReactionDefinition('inlet', {'pool': 1.}, 0., 4.),
                 ReactionDefinition('outlet', {'pool': -1.}, 0., 4.)]  # [-] stoichiometry; [mmol/h] bounds
    return MetabolicNetworkDefinition('synthetic-chain', '1', ['pool'], reactions, {'outlet': 1.})


def test_network_retains_reaction_order_bounds_and_balance():
    network = chain_network()
    assert network.reaction_ids == ('inlet', 'outlet')
    np.testing.assert_array_equal(network.stoichiometric_matrix, [[1., -1.]])  # [-], one pool balance
    np.testing.assert_array_equal(network.lower_bounds, [0., 0.])  # [mmol/h]
    np.testing.assert_array_equal(network.upper_bounds, [4., 4.])  # [mmol/h]
    assert not network.stoichiometric_matrix.flags.writeable


@pytest.mark.parametrize('scale', [0., -1., float('nan'), float('inf')])
def test_target_rejects_invalid_physical_residual_scale(scale):
    with pytest.raises(ValueError, match='finite and scales positive'):
        ReconciliationTarget('inlet', 2., scale)  # [mmol/h], target and matching residual scale
