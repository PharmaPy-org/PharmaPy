"""Original-unit nonlinear inventory qualification with real reconciliation.

A single uptake/growth chain has a monotone analytical boundary. Inventory and
flux-unit conversions must not change its accepted physical optimum or Jacobian.
"""
import numpy as np
import pytest
from scipy.optimize import brentq

from PharmaPy.Bioreactors.inventory import InventoryAvailability
from PharmaPy.Metabolic.network import MetabolicNetworkDefinition, ReactionDefinition
from PharmaPy.Metabolic.closures.base import MetabolicEnvironment
from PharmaPy.Metabolic.closures.reconciled import RateReconciledMFAClosure, ReconciliationTarget

pytestmark = pytest.mark.unit


def exposure_equation(value):
    """Evaluate the independent unit-step trapezoidal capacity equation.

    Parameters
    ----------
    value : float
        Normalized common uptake/growth flux [-].

    Returns
    -------
    float
        Amount consumed minus the synthetic 0.1-unit inventory [-].
    """
    return value * (1. + np.exp(value)) / 2. - .1


@pytest.mark.parametrize('amount_unit', [1e-12,1.,1e12])
@pytest.mark.parametrize('uptake_unit,growth_unit', [(1.,1.),(1e-6,1e6),(1e6,1e-6)])
def test_inventory_optimum_and_jacobian_are_unit_invariant(amount_unit,uptake_unit,growth_unit):
    network = MetabolicNetworkDefinition('inventory-chain','1',('S',),(
        ReactionDefinition('up',{'S':1./uptake_unit},0.,2.*uptake_unit),
        ReactionDefinition('growth',{'S':-1./growth_unit},0.,2.*growth_unit)),{'growth':1.})
    availability = InventoryAvailability([.1*amount_unit], [[-amount_unit/uptake_unit,0.]], [0.],
        viable=1.,step_day=1.,cell_flux_scale=1.,growth=0.,death=0.,
        growth_index=1,growth_conversion=1./growth_unit)
    closure = RateReconciledMFAClosure(network, ())
    result = closure.solve(MetabolicEnvironment({}), targets=(
        ReconciliationTarget('up',uptake_unit,uptake_unit),
        ReconciliationTarget('growth',growth_unit,growth_unit)),internal_scale=1.,availability=availability)
    expected = brentq(exposure_equation,0.,.1,xtol=1e-14)  # [-], scalar monotone capacity root
    np.testing.assert_allclose(result.fluxes/[uptake_unit,growth_unit], expected, rtol=1e-7,atol=0.)
    margin, scale = availability.physical_terms(result.fluxes)  # [amount unit]
    assert margin[0]/amount_unit >= -closure.tolerance*scale[0]/amount_unit
    reference = np.array([uptake_unit,growth_unit])  # [flux units]
    candidate = .05*reference  # [flux units], interior point away from capacity
    # Fixed references are one unit normalized flux with zero growth. Their
    # exposure is one, so inventory+reference consumption gives scale 0.1+1.
    expected_margin = (.1-.025*(1.+np.exp(.05)))/1.1  # [-]
    np.testing.assert_allclose(availability.residual(candidate), [expected_margin], rtol=1e-12, atol=0.)
    step = np.cbrt(np.finfo(float).eps)  # [-], central-difference roundoff/truncation balance
    numerical = np.empty(2)  # [-], derivative with respect to normalized fluxes
    for index in range(2):
        plus, minus = candidate.copy(), candidate.copy()
        plus[index] += step*reference[index]
        minus[index] -= step*reference[index]
        numerical[index] = (availability.residual(plus)[0]-availability.residual(minus)[0])/(2.*step)
    np.testing.assert_allclose(availability.jacobian(candidate)[0]*reference,numerical,
                               rtol=1e-7,atol=1e-10)


@pytest.mark.parametrize('amount_unit', [1e-12,1.,1e12])
def test_empty_inventory_cannot_gain_a_unit_sized_feasibility_floor(amount_unit):
    network = MetabolicNetworkDefinition('empty-pool','1',('S',),(
        ReactionDefinition('up',{'S':1.},0.,2.),
        ReactionDefinition('growth',{'S':-1.},0.,2.)),{'growth':1.})
    closure = RateReconciledMFAClosure(network, ())
    availability = InventoryAvailability([0.],[[-amount_unit,0.]],[0.],viable=1.,
        step_day=1.,cell_flux_scale=1.,growth=0.,death=0.,growth_index=1)
    lower,upper=network.bounds({})
    # A 1e-10 normalized consumption is above arithmetic reconstruction budget
    # at every amount unit; a fixed 1 mmol denominator previously concealed it.
    assert not closure._acceptable(np.array([1e-10,1e-10]),lower,upper,availability)
    assert closure._acceptable(np.zeros(2),lower,upper,availability)


def test_public_closure_rejects_overflowed_inventory_conditioning():
    from PharmaPy.Bioreactors.inventory import LinearInventoryAvailability
    network = MetabolicNetworkDefinition('finite-overflow','1',('S',),(
        ReactionDefinition('up',{'S':1.},0.,2e108),
        ReactionDefinition('use',{'S':-1.},0.,2e108)),{'use':1.})
    closure = RateReconciledMFAClosure(network, ())
    # Each coefficient is finite, but the absolute contribution sum overflows.
    # Exact source cancellation leaves an infeasible one-unit external drain.
    availability = LinearInventoryAvailability([0.], [[1e200,-1e200]], [-1.])
    with pytest.raises(ValueError, match='finite.*inventory|inventory.*finite'):
        closure.solve(MetabolicEnvironment({}), targets=(
            ReconciliationTarget('up',1e108,1e108), ReconciliationTarget('use',1e108,1e108)),
            internal_scale=1.,availability=availability)


@pytest.mark.parametrize('candidate', [0., 1e308])
def test_inventory_audit_rejects_infinite_budget_from_finite_coordinates(candidate):
    from PharmaPy.Bioreactors.inventory import LinearInventoryAvailability
    availability = LinearInventoryAvailability([0.], [[1.,-1.]], [-1.])
    fluxes = np.full(2,candidate)  # [flux coordinate], finite cancelling sources
    reference = np.full(2,1e308)  # [flux coordinate], absolute sum exceeds binary64 range
    with pytest.raises(ValueError, match='finite.*inventory|inventory.*finite'):
        availability.error_budget(fluxes,1e-8,reference)
