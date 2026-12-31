"""Network declarations, certified quadratic optima and real SLSQP inventory recovery."""
import numpy as np
import pytest
from scipy.optimize import brentq

from PharmaPy.Bioreactors.inventory import InventoryAvailability
from PharmaPy.Metabolic.closures._recovery import _objective_gap
from PharmaPy.Metabolic.closures.base import MetabolicEnvironment, MetabolicInfeasibleError
from PharmaPy.Metabolic.closures.reconciled import RateReconciledMFAClosure, ReconciliationTarget, _make_terms
from PharmaPy.Metabolic.network import MetabolicNetworkDefinition, ReactionDefinition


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


# The independently reduced one-dimensional physical inventory equation.
def remaining_inventory(flux: float) -> float:
    """Return the manufactured pool remaining after one day.

    Parameters
    ----------
    flux : float
        Common inlet/outlet flux [mmol/(population day)]; its numerical value
        also sets growth [1/day] in this explicitly constructed model.

    Returns
    -------
    float
        Initial 0.5 mmol less uptake over trapezoidal population exposure [mmol].
    """
    initial_amount = 0.5  # [mmol], manufactured stock defining the active cap
    start_population = 1.0  # [population], exact initial condition
    step = 1.0  # [day], exact duration of the manufactured constraint
    growth_conversion = 1.0  # [population/mmol], declared synthetic yield conversion
    growth_rate = flux * growth_conversion  # [1/day]
    end_population = start_population * np.exp(growth_rate * step)  # [population]
    exposure = step * (start_population + end_population) / 2.0  # [population day]
    return initial_amount - flux * exposure


# Validate the chain and distinguish feasibility from optimality.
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


@pytest.mark.parametrize('invalid', [True, np.bool_(False), np.complex128(1+1j)])
def test_nonreal_quantities_cannot_change_the_declared_problem(invalid):
    with pytest.raises(ValueError, match='stoichiometry'):
        ReactionDefinition('input', {'pool': invalid}, 0., 1.)
    with pytest.raises(ValueError, match='bound'):
        chain_network().bounds({'inlet': (0., invalid)})
    with pytest.raises(ValueError, match='target'):
        ReconciliationTarget('inlet', invalid, 1.)
    with pytest.raises(ValueError, match='tolerance'):
        RateReconciledMFAClosure(chain_network(), ('outlet',), tolerance=invalid)
    closure = RateReconciledMFAClosure(chain_network(), ('outlet',))
    with pytest.raises(ValueError, match='internal_scale'):
        closure.solve(MetabolicEnvironment({}), targets=[ReconciliationTarget('inlet', 1., 1.)],
                      internal_scale=invalid)


# With inlet=outlet=v, the objective is (v-2)^2+v^2=2(v-1)^2+2.
def test_certificate_distinguishes_exact_optimum_from_feasible_wrong_answer():
    network = chain_network()
    targets = [ReconciliationTarget('inlet', 2., 1.)]  # [mmol/h], target and residual scale
    terms = _make_terms(network, ('outlet',), targets, 1.)  # [mmol/h], internal residual scale
    inequality = np.empty((0, 2))  # [-], no additional linear inventory constraints
    capacity = np.empty(0)  # [mmol/h], no capacities
    allowance = 1.e-12  # [-], roundoff-scale qualification for exact small-integer case
    gap, defect, objective = _objective_gap(network.stoichiometric_matrix,
        network.lower_bounds, network.upper_bounds, terms, inequality, capacity,
        np.array([1., 1.]))  # [mmol/h], independently derived minimizer
    assert objective == pytest.approx(2., rel=0., abs=allowance)  # [-], completed-square minimum
    assert abs(gap) <= allowance
    assert abs(defect) <= allowance
    gap, defect, objective = _objective_gap(network.stoichiometric_matrix,
        network.lower_bounds, network.upper_bounds, terms, inequality, capacity,
        np.array([0., 0.]))  # [mmol/h], feasible but suboptimal point
    assert objective == pytest.approx(4., rel=0., abs=allowance)  # [-], objective at zero
    assert gap >= 2. - allowance  # [-], objective exceeds the known minimum by two
    assert abs(defect) <= allowance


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


def test_fixed_balance_distinguishes_roundoff_from_infeasibility():
    """An independent pair remains solvable when frozen fluxes differ by one float."""
    closure = paired_closure(0., 1.)  # [mmol/h] independent unit-capacity pair
    inlet = 2.  # [mmol/h] chain optimum for the warm start above
    outlet = np.nextafter(inlet, 0.)  # [mmol/h] adjacent representable flux
    bounds = {'inlet': (inlet, inlet), 'outlet': (outlet, outlet)}
    targets = [ReconciliationTarget('y', 1., 1.)]  # [mmol/h] attainable unit target and scale
    result = closure.solve(MetabolicEnvironment(bounds), targets=targets, internal_scale=1.)
    np.testing.assert_array_equal(result.fluxes[:2], [inlet, outlet])
    np.testing.assert_allclose(result.fluxes[2:], [1., 1.], rtol=closure.tolerance, atol=0.)

    # A blocked outlet with positive fixed inflow cannot satisfy the balance.
    bounds['outlet'] = (0., 0.)  # [mmol/h]
    with pytest.raises(MetabolicInfeasibleError, match='infeasible'):
        closure.solve(MetabolicEnvironment(bounds), targets=targets, internal_scale=1.)


def test_small_balance_retains_relative_accuracy():
    """An independent unit-scale optimum must not mask a small balance."""
    closure = paired_closure(0., 2.)  # [mmol/h] twice the chain optimum
    small = np.finfo(float).eps  # [mmol/h] one spacing at the unit optimum
    env = MetabolicEnvironment({'y': (small, small)})
    targets = [ReconciliationTarget('inlet', 2., 1.),
               ReconciliationTarget('y', small, 1.)]  # [mmol/h] targets and scales
    result = closure.solve(env, targets=targets, internal_scale=1.)
    # The regularized chain minimizes (x-2)^2+x^2. Independently, z=y.
    np.testing.assert_allclose(result.fluxes, [1., 1., small, small],
                               rtol=closure.tolerance, atol=0.)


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


# Compare inventory recovery with the independent scalar root.
@pytest.mark.unit
def test_unreduced_inventory_retry_preserves_scalar_optimum():
    """Recover the physical optimum after presolved-coordinate recovery fails.

    Balance forces inlet = outlet = v. The target objective is
    (v - 0.2)^2 + (v - 1)^2, strictly decreasing for v < 0.6. The inventory
    constraint is strictly decreasing for v >= 0 and has its unique root
    below 0.5, so that root is the global constrained minimum. This is an
    abstract manufactured model. Real SciPy is used.

    Notes
    -----
    Both reaction coefficients and objective coefficients are dimensionless.
    Targets and their scales are in mmol/(population day). Inventory arguments
    specify 0.5 mmol, a dimensionless uptake map, and zero external mmol. The
    initial viable population is 1 population, the step is 1 day, the flux-unit
    conversion is dimensionless unity, and fixed growth/death are 0/day. The
    outlet flux controls growth through the explicit 1 population/mmol
    conversion. These are synthetic defining assumptions, not fitted constants.
    """
    upper_bound = 20.0  # [mmol/(population day)], finite nonbinding declared bound
    network = MetabolicNetworkDefinition('unreduced-retry', '1', ['pool'], [
        ReactionDefinition('in', {'pool': 1.0}, 0.0, upper_bound),
        ReactionDefinition('out', {'pool': -1.0}, 0.0, upper_bound),
    ], {'in': 1.0, 'out': 1.0})  # [-], dimensionless balance/objective coefficients
    targets = [ReconciliationTarget('in', 0.2, 1.0),
               ReconciliationTarget('out', 1.0, 1.0)]  # [flux], unit target scales
    availability = InventoryAvailability(
        [0.5], [[-1.0, 0.0]], [0.0],  # [mmol], mapped uptake, zero external amount
        viable=1.0, step_day=1.0, cell_flux_scale=1.0, growth=0.0,
        death=0.0, growth_index=1, growth_conversion=1.0)
    closure = RateReconciledMFAClosure(network, [])
    solution = closure.solve(MetabolicEnvironment({}), targets=targets,
                             internal_scale=1.0, availability=availability)
    root_tolerance = 8.0 * np.finfo(float).eps  # [flux], scalar root arithmetic allowance
    optimum = brentq(remaining_inventory, 0.0, 0.5, xtol=root_tolerance)  # [flux]
    expected_objective = (optimum - 0.2)**2 + (optimum - 1.0)**2  # [-]
    comparison_tolerance = 1e-10  # [-], 1% of native 1e-8 feasibility budget
    np.testing.assert_allclose(solution.fluxes, [optimum, optimum],
                               rtol=comparison_tolerance, atol=0.0)
    assert -solution.primary_objective == pytest.approx(
        expected_objective, rel=comparison_tolerance, abs=0.0)
    assert abs(solution.fluxes[0] - solution.fluxes[1]) <= root_tolerance
    assert abs(remaining_inventory(solution.fluxes[0])) <= comparison_tolerance * 0.5
    assert np.all(solution.fluxes >= 0.0)
    assert np.all(solution.fluxes <= upper_bound)
