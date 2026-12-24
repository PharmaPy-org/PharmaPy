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


# A common residual scale changes the objective magnitude, never its minimizer.
@pytest.mark.parametrize("scale", [1.e-8, 1., 1.e8])
def test_objective_scale_preserves_unique_optimum(scale):
    closure = RateReconciledMFAClosure(chain_network(), ('outlet',))
    env = MetabolicEnvironment({})
    # A target of four puts the warm start at two, opposite the cold zero start.
    warm = closure.solve(env, targets=[ReconciliationTarget('inlet', 4., 1.)],
                         internal_scale=1.)  # [mmol/h]
    for start in (None, warm):
        result = closure.solve(env, start, targets=[ReconciliationTarget('inlet', 2., scale)],
                               internal_scale=scale, fva_reactions=('inlet',), fva_fraction=.1)
        # A 10% increase from the minimum permits |x-1| <= sqrt(0.1).
        np.testing.assert_allclose(result.fva_intervals['inlet'], 1. + np.array([-1., 1.])*np.sqrt(.1),
                                   rtol=closure.tolerance, atol=0.)
        # Completing the square gives (2 + 2*(x-1)^2)/scale^2.
        np.testing.assert_allclose(result.fluxes, [1., 1.], rtol=closure.tolerance, atol=0.)
        assert -result.primary_objective == pytest.approx(2. / scale**2, rel=closure.tolerance, abs=0.)


def test_duplicate_regularization_is_rejected():
    with pytest.raises(ValueError, match="internal reaction IDs must be unique"):
        RateReconciledMFAClosure(chain_network(), ('outlet', 'outlet'))
