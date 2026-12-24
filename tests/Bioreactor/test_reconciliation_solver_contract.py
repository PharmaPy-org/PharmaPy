"""Complete closure solve against a completed-square independent optimum."""
import numpy as np
import pytest
from PharmaPy.Metabolic.closures.base import MetabolicEnvironment
from PharmaPy.Metabolic.closures.reconciled import RateReconciledMFAClosure, ReconciliationTarget
from PharmaPy.Metabolic.network import MetabolicNetworkDefinition, ReactionDefinition
from .test_reconciliation_declarations import chain_network


# Two independent balances expose numerical coupling between unrelated targets.
def paired_closure(low, high):
    """Build a second balanced pair alongside the regularized chain.

    Parameters
    ----------
    low, high : float
        Bounds for both independent fluxes [mmol/h].

    Returns
    -------
    RateReconciledMFAClosure
        Chain and independent pair in that order.
    """
    reactions = list(chain_network().reactions) + [
        ReactionDefinition('y', {'independent': 1.}, low, high),
        ReactionDefinition('z', {'independent': -1.}, low, high)]
    network = MetabolicNetworkDefinition('pairs', '1', ['pool', 'independent'],
                                          reactions, {'outlet': 1.})
    return RateReconciledMFAClosure(network, ('outlet',))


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


# Equivalent representations of one quadratic, with an independent pair y=z.
@pytest.mark.parametrize("fixed, weight", [(True, 1.), (False, 1.e4), (False, 1.e8), (True, 1.e8)])
def test_independent_pair_preserves_optimum_and_variability(fixed, weight):
    """An exactly attainable independent target leaves the x interval unchanged.

    Parameters
    ----------
    fixed : bool
        Remove the second balance by fixing both coordinates.
    weight : float
        Reciprocal target scale relative to the chain [-].
    """
    # Weights [-] span unity, the reciprocal square root of closure tolerance,
    # and its reciprocal. The fixed pair also removes an entire balance row.
    low, high = (1., 1.) if fixed else (0., 2.)  # [mmol/h] contain y=z=1
    closure = paired_closure(low, high)
    env = MetabolicEnvironment({})
    warm = closure.solve(env, targets=[ReconciliationTarget('inlet', 4., 1.),
                                       ReconciliationTarget('y', 1., 1.)], internal_scale=1.)
    targets = [ReconciliationTarget('inlet', 2., 1.),
               ReconciliationTarget('y', 1., 1. / weight)]  # [mmol/h] values and scales
    # J = 2 + 2(x-1)^2 + weight^2 (y-1)^2 has a unique minimum.
    for start, fraction in ((None, .1), (warm, 0.)):  # [-] finite width and exact minimum face
        result = closure.solve(env, start, targets=targets, internal_scale=1.,
                               fva_reactions=('inlet',), fva_fraction=fraction)
        np.testing.assert_allclose(result.fluxes, np.ones(4), rtol=closure.tolerance, atol=0.)
        assert -result.primary_objective == pytest.approx(2., rel=closure.tolerance)
        expected = 1. + np.array([-1., 1.]) * np.sqrt(fraction)  # [mmol/h]
        np.testing.assert_allclose(result.fva_intervals['inlet'], expected,
                                   rtol=closure.tolerance, atol=0.)


    # An active bound shifts the same convex optimum to the nearest endpoint.
    bounded = MetabolicEnvironment({'inlet': (0., .5)})  # [mmol/h] half the unconstrained rate
    result = closure.solve(bounded, targets=targets, internal_scale=1.,
                           fva_reactions=('inlet',), fva_fraction=.1)
    np.testing.assert_allclose(result.fluxes, [.5, .5, 1., 1.], rtol=closure.tolerance, atol=0.)
    # A 10% increase from J(.5)=2.5 permits (x-1)^2 <= .375.
    np.testing.assert_allclose(result.fva_intervals['inlet'], [1. - np.sqrt(.375), .5],
                               rtol=closure.tolerance, atol=0.)


@pytest.mark.parametrize('unit, row', [(1., 1.), (1.e-15, 1.), (1., 1.e-15)])
def test_balance_is_independent_of_units_and_unused_capacity(unit, row):
    """A loose bound cannot turn incompatible targets into a feasible solution.

    Parameters
    ----------
    unit, row : float
        Common flux conversion and balance multiplier [-], respectively.
    """
    # Scale either coordinate or balance near floating-point resolution [-].
    cap = 1.e16 * unit  # [flux] capacity near reciprocal machine precision times the target
    network = MetabolicNetworkDefinition('balance', '1', ['pool'], [
        ReactionDefinition('x', {'pool': row}, 0., cap),
        ReactionDefinition('y', {'pool': -row}, 0., cap)], {'x': 1.})
    closure = RateReconciledMFAClosure(network, ())
    targets = [ReconciliationTarget('x', unit, unit), ReconciliationTarget('y', 0., unit)]
    result = closure.solve(MetabolicEnvironment({}), targets=targets, internal_scale=unit)
    # For x=y the minimum lies halfway between the two targets.
    np.testing.assert_allclose(result.fluxes / unit, [.5, .5], rtol=closure.tolerance, atol=0.)
    assert -result.primary_objective == pytest.approx(.5, rel=closure.tolerance)


@pytest.mark.parametrize('cap', [0., .5])
def test_blocked_pair_preserves_chain_optimum(cap):
    """A fixed or half-attainable target adds an unavoidable cost.

    Parameters
    ----------
    cap : float
        Upper bound for the independent unit target [mmol/h].
    """
    closure = paired_closure(0., 1.)  # [mmol/h] y can reach its target until z restricts it
    env = MetabolicEnvironment({'z': (0., cap)})  # [mmol/h] y=z
    scale = closure.tolerance  # [mmol/h] unit target times relative solver tolerance
    warm = closure.solve(env, targets=[ReconciliationTarget('inlet', 4., 1.)],
                         internal_scale=1.)  # [mmol/h] chain optimum at two
    targets = [ReconciliationTarget('inlet', 2., 1.), ReconciliationTarget('y', 1., scale)]
    for start in (None, warm):
        result = closure.solve(env, start, targets=targets, internal_scale=1.)
        # Completing the square gives 2 + 2(x-1)^2 plus the independent penalty.
        np.testing.assert_allclose(result.fluxes, [1., 1., cap, cap], rtol=closure.tolerance, atol=0.)
        expected = 2. + ((1. - cap) / scale)**2  # [-]
        assert -result.primary_objective == pytest.approx(expected, rel=closure.tolerance)


def test_zero_target_face_is_independent_of_capacity():
    closure = paired_closure(0., 1.e8)  # [mmol/h] reciprocal tolerance at unit scale
    env = MetabolicEnvironment({})
    warm = closure.solve(env, targets=[ReconciliationTarget('inlet', 2., 1.),
                                       ReconciliationTarget('y', 1., 1.)], internal_scale=1.)
    targets = [ReconciliationTarget(name, 0., 1.) for name in ('inlet', 'y')]
    for start in (None, warm):
        result = closure.solve(env, start, targets=targets, internal_scale=1.,
                               fva_reactions=('inlet',), fva_fraction=.1)  # [-] 10% of zero remains zero
        np.testing.assert_allclose(result.fva_intervals['inlet'], [0., 0.], rtol=0., atol=0.)
