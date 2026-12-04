"""Real SLSQP inventory-presolve recovery against an independent scalar optimum."""

import numpy as np
import pytest
from scipy.optimize import brentq

from PharmaPy.Bioreactors.inventory import InventoryAvailability
from PharmaPy.Metabolic.closures.base import MetabolicEnvironment
from PharmaPy.Metabolic.closures.reconciled import (
    RateReconciledMFAClosure, ReconciliationTarget,
)
from PharmaPy.Metabolic.network import MetabolicNetworkDefinition, ReactionDefinition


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
