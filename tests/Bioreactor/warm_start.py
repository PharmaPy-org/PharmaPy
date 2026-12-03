"""Construct real accepted flux solutions for starting-guess sensitivity checks."""

import numpy as np

from PharmaPy.Metabolic.closures.base import MetabolicEnvironment
from PharmaPy.Metabolic.closures.reconciled import RateReconciledMFAClosure, ReconciliationTarget


def fixed_flux_solution(network, fluxes):
    """Solve a fully specified feasible network state for use as a warm start.

    Parameters
    ----------
    network : MetabolicNetworkDefinition
        Actual network defining stoichiometry, reaction order and flux units.
    fluxes : array_like
        Requested fluxes in network reaction order and declared flux units.

    Returns
    -------
    FluxSolution
        Real accepted solution, with solver metadata for the fixed-bound solve.

    Notes
    -----
    This auxiliary solve fixes every coordinate to its intended starting value.
    It does not claim that the seed solves the later reconciliation problem.
    Bounds assertions ensure the overrides only restrict the original network;
    exact output equality prevents silently altering the starting-guess coverage.
    """
    assert np.all(fluxes >= network.lower_bounds), "Seed violates original lower bounds"
    assert np.all(fluxes <= network.upper_bounds), "Seed violates original upper bounds"
    bounds = {name: (value, value)
              for name, value in zip(network.reaction_ids, fluxes)}  # [network flux units]
    # One exact target makes the fixed feasible point a zero-residual optimum;
    # its unit scale cannot affect a problem with no free coordinates.
    target = ReconciliationTarget(network.reaction_ids[0], fluxes[0], 1.)
    solution = RateReconciledMFAClosure(network, ()).solve(
        MetabolicEnvironment(bounds), targets=(target,), internal_scale=1.)
    np.testing.assert_array_equal(solution.fluxes, fluxes)
    return solution
