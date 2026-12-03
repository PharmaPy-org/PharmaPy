"""Complete closure solve against a completed-square independent optimum."""
import numpy as np
import pytest
from PharmaPy.Metabolic.closures.base import MetabolicEnvironment
from PharmaPy.Metabolic.closures.reconciled import RateReconciledMFAClosure, ReconciliationTarget
from .test_reconciliation_declarations import chain_network


# The quadratic optimum is v=1; an upper bound below one moves it to that bound.
@pytest.mark.parametrize('upper, expected', [(4., 1.), (.5, .5)])
def test_complete_closure_preserves_independent_constrained_optimum(upper, expected):
    network = chain_network()
    closure = RateReconciledMFAClosure(network, ('outlet',))
    environment = MetabolicEnvironment({'inlet': (0., upper)})  # [mmol/h], explicit inlet bounds
    solution = closure.solve(environment, targets=[ReconciliationTarget('inlet', 2., 1.)],
                             internal_scale=1.)  # [mmol/h], target and residual scales
    allowance = 1.e-7  # [mmol/h], ten times the declared 1e-8 relative closure tolerance at this unit scale
    np.testing.assert_allclose(solution.fluxes, [expected, expected], rtol=0., atol=allowance)
    np.testing.assert_allclose(network.stoichiometric_matrix @ solution.fluxes, [0.],
                               rtol=0., atol=allowance)  # [mmol/h], independent pool balance
