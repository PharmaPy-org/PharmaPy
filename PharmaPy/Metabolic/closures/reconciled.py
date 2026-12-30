"""Rate-reconciled metabolic closure with optional inventory feasibility.

The closure regularizes intracellular flux and reconciles predicted exchange
rates subject to ``S v = 0`` and declared bounds. Results retain feasibility,
residual, active-bound, and flux-variability information. The base problem is
convex; growth-dependent inventory constraints can make it nonlinear, so a
successful constrained solve is not a certificate of global optimality.
"""

from functools import partial
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Tuple

import numpy as np
from scipy.linalg import qr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, linprog, minimize, nnls

from .base import (FluxSolution, MetabolicEnvironment, MetabolicInfeasibleError,
                   MetabolicNumericalError)
from ..network import MetabolicNetworkDefinition
from ..pathways import _check_real_values, _identifier_tuple


# SLSQP uses an absolute stopping criterion in normalized coordinates.
_SLSQP_FTOL = 1.e-15  # [-] existing primary precision, just above double roundoff


# Declare optimizer results, objective terms, and public reconciliation records.
@dataclass(frozen=True)
class _QPResult:
    """Store the subset of optimizer output used by the closure."""

    x: np.ndarray
    fun: float
    success: bool
    status: int
    message: str
    stage: str = 'SLSQP'


@dataclass(frozen=True)
class _QuadraticTerms:
    """Store the precomputed terms of the reconciliation objective."""

    diagonal: np.ndarray
    target_positions: np.ndarray
    target_values: np.ndarray
    target_scales: np.ndarray
    internal_positions: np.ndarray
    internal_scale: np.ndarray


@dataclass(frozen=True)
class ReconciliationTarget:
    """One observed or predicted flux with an explicit residual scale.

    Attributes
    ----------
    reaction_id : str
        Targeted reaction.
    value : float
        Target flux in network coordinates.
    scale : float
        Positive residual scale in network coordinates.
    """

    reaction_id: str
    value: float
    scale: float

    def __post_init__(self):
        """Validate the target.

        Raises
        ------
        ValueError
            The reaction is empty, a value is nonfinite, or the scale is not
            positive.
        """
        _check_real_values((self.value, self.scale), 'target value and scale')
        if not isinstance(self.reaction_id, str) or not self.reaction_id.strip():
            raise ValueError("reconciliation targets require a reaction ID.")
        if not np.isfinite([self.value, self.scale]).all() or self.scale <= 0.0:
            raise ValueError("target values must be finite and scales positive.")


@dataclass(frozen=True)
class ReconciliationDiagnostics:
    """Auditable target residuals and objective-level flux intervals."""

    target_residuals: Mapping[str, float]
    objective_value: float
    fva_intervals: Mapping[str, Tuple[float, float]]

    def __post_init__(self):
        """Freeze the residual and interval mappings."""
        object.__setattr__(
            self,
            "target_residuals",
            MappingProxyType(dict(self.target_residuals)),
        )
        object.__setattr__(
            self,
            "fva_intervals",
            MappingProxyType(dict(self.fva_intervals)),
        )
# Evaluate original objectives, coordinate maps, and inventory constraints.
def _reconciliation_objective(
        flux, terms):
    """Evaluate the reconciliation objective.

    Parameters
    ----------
    flux : ndarray
        Fluxes.
    terms : _QuadraticTerms
        Precomputed objective terms.

    Returns
    -------
    float
        Sum of squared scaled internal fluxes and target residuals [-].
    """
    internal = np.sum((flux[terms.internal_positions] / terms.internal_scale) ** 2)  # [-]
    reconciled = np.sum(  # [-]
        ((flux[terms.target_positions] - terms.target_values) / terms.target_scales) ** 2
    )
    return float(internal + reconciled)


def _inventory_residual(z: np.ndarray, *, availability, expand) -> np.ndarray:
    """Evaluate the real inventory contract in free coordinates.

    Parameters
    ----------
    z : ndarray
        Normalized optimizer coordinates [-], in the unchanged free/tangent-coordinate order.
    availability : LinearInventoryAvailability
        Real inventory contract; residuals are scaled dimensionless margins.
    expand : callable
        Existing map from normalized free coordinates [-] to full model fluxes.

    Returns
    -------
    ndarray
        Scaled inventory margins [-].
    """
    return availability.residual(expand(z))


def _inventory_jacobian(z: np.ndarray, *, availability, expand, free, variable_scale) -> np.ndarray:
    """Restrict and scale the real inventory Jacobian.

    Parameters
    ----------
    z : ndarray
        Normalized optimizer coordinates [-], in the unchanged free/tangent-coordinate order.
    availability : LinearInventoryAvailability
        Real inventory contract; residuals are scaled dimensionless margins.
    expand : callable
        Existing map from normalized free coordinates [-] to full model fluxes.
    free : ndarray of bool
        Mask selecting free full-flux coordinates, shape (n_fluxes,).
    variable_scale : ndarray
        Physical flux per normalized coordinate [model flux unit], shape (n_fluxes,).

    Returns
    -------
    ndarray
        Scaled residual derivatives with respect to free coordinates [-].
    """
    return availability.jacobian(expand(z))[:, free] * variable_scale[free]


# Qualify candidates against original feasibility and optimality contracts.
def _reconciliation_certified(
        flux, *, availability, lower, upper, matrix, terms, closure):
    """Certify a candidate against the uncollapsed problem's dual bound.

    Parameters
    ----------
    flux : ndarray
        Candidate fluxes [network flux units].

    availability : LinearInventoryAvailability or None
        Original inventory feasibility constraints; None omits them.
    lower, upper : ndarray
        Original flux bounds [network flux units].
    matrix : ndarray
        Stoichiometric balance matrix [network stoichiometric units].
    terms : _QuadraticTerms
        Scaled quadratic objective coefficients [dimensionless objective].
    closure : RateReconciledMFAClosure
        Closure providing original-constraint checks and tolerance [-].

    Returns
    -------
    bool
        True when the exact objective gap is within ``tolerance``.
    """
    from ._recovery import _objective_gap
    a, b = (None, None) if availability is None else availability.linear_relaxation(lower, upper)
    if a is None:
        a, b = np.empty((0, len(lower))), np.empty(0)
    try:
        gap, error, value = _objective_gap(matrix, lower, upper, terms, a, b, flux)  # [-]
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return False
    return gap >= -error and gap + error <= closure.tolerance * max(1., abs(value))


def _reconciliation_expand(
        z, *, offset, free, variable_scale):
    """Map scaled free variables to full fluxes.

    Parameters
    ----------
    z : ndarray
        Scaled free-flux coordinates [-].

    offset : ndarray
        Origin including fixed fluxes [network flux units].
    free : ndarray of bool
        Mask selecting the free flux coordinates.
    variable_scale : ndarray
        Positive flux coordinate scales [network flux units].

    Returns
    -------
    ndarray
        Full flux vector with fixed entries at their offsets.
    """
    flux = offset.copy()  # [network flux units]
    flux[free] += z * variable_scale[free]  # [declared network flux units]
    return flux


def _reconciliation_feasible_flux(
        flux, *, free, variable_scale, closure, lower, upper, availability, equality, rhs,
        low, high):
    """Check all original constraints and scaled bounds.

    Parameters
    ----------
    flux : ndarray
        Candidate fluxes [network flux units].

    free : ndarray of bool
        Mask selecting the free flux coordinates.
    variable_scale : ndarray
        Positive flux coordinate scales [network flux units].
    closure : RateReconciledMFAClosure
        Closure providing original-constraint checks and tolerance [-].
    lower, upper : ndarray
        Original flux bounds [network flux units].
    availability : LinearInventoryAvailability or None
        Original inventory feasibility constraints; None omits them.
    equality : ndarray
        Scaled balance matrix [-].
    rhs : ndarray
        Scaled balance right-hand side [-].
    low, high : ndarray
        Bounds on scaled free coordinates [-].

    Returns
    -------
    bool
        True when balances, bounds and inventories hold within ``tolerance``.
    """
    z = flux[free] / variable_scale[free]  # [-]
    return (closure._acceptable(flux, lower, upper, availability, coordinates=variable_scale)
            and np.max(abs(equality @ z - rhs), initial=0.) <= closure.tolerance
            and np.max(low - z, initial=0.) <= closure.tolerance
            and np.max(z - high, initial=0.) <= closure.tolerance)


def _reconciliation_gradient(
        flux, terms):
    """Evaluate the reconciliation objective gradient.

    Parameters
    ----------
    flux : ndarray
        Fluxes.
    terms : _QuadraticTerms
        Precomputed objective terms.

    Returns
    -------
    ndarray
        ``2 (diagonal * flux + linear)`` [1/flux unit].
    """
    # Subtract before weighting to retain precision near a tight target.
    gradient = np.zeros_like(flux, dtype=float)  # [1/flux unit]
    positions = terms.target_positions
    gradient[positions] = (flux[positions] - terms.target_values) / terms.target_scales**2
    gradient[terms.internal_positions] += flux[terms.internal_positions] / terms.internal_scale**2
    return 2. * gradient


# Qualify reduced-coordinate candidates without weakening original constraints.
def _reconciliation_qualified(
        flux, *, feasible_flux, free, variable_scale, terms, low, closure, high, availability,
        tangent, equality, narrow, certified):
    """Accept a feasible candidate that satisfies first-order optimality.

    Parameters
    ----------
    flux : ndarray
        Candidate fluxes [network flux units].

    feasible_flux : callable
        Original and scaled constraint check for a flux candidate.
    free : ndarray of bool
        Mask selecting the free flux coordinates.
    variable_scale : ndarray
        Positive flux coordinate scales [network flux units].
    terms : _QuadraticTerms
        Scaled quadratic objective coefficients [dimensionless objective].
    low, high : ndarray
        Bounds on scaled free coordinates [-].
    closure : RateReconciledMFAClosure
        Closure providing original-constraint checks and tolerance [-].
    availability : LinearInventoryAvailability or None
        Original inventory feasibility constraints; None omits them.
    tangent : ndarray
        Orthonormal basis for the scaled balance null space [-].
    equality : ndarray
        Scaled balance matrix [-].
    narrow : ndarray of bool
        Mask of intervals collapsed for the candidate solve.
    certified : callable
        Objective-gap certificate against the uncollapsed problem.

    Returns
    -------
    bool
        True when the projected gradient is a nonnegative combination of active
        constraint normals within 1e-5 relative to the gradient norm.
    """
    if not feasible_flux(flux):
        return False
    z = flux[free] / variable_scale[free]  # [-]
    gradient = _reconciliation_gradient(flux, terms)[free] * variable_scale[free]  # [-]
    active = np.eye(len(z))[z - low <= closure.tolerance]
    active = np.vstack((active, -np.eye(len(z))[high - z <= closure.tolerance]))
    if availability is not None:
        residual = availability.residual(flux)  # [-]
        jacobian = availability.jacobian(flux)[:, free] * variable_scale[free]  # [-]
        active = np.vstack((active, jacobian[residual <= closure.tolerance]))
    projected = tangent.T @ gradient  # [-]
    if active.size and projected.size:
        try:
            directions = tangent.T @ active.T  # [-]
            norms = np.linalg.norm(directions, axis=0)
            # Constant directions can leave roundoff after projection.
            # Compare against the original row before normalizing it.
            keep = norms > (32 * np.finfo(float).eps * max(equality.shape)
                            * np.linalg.norm(active, axis=1))
            if keep.any():
                _, defect = nnls(directions[:, keep] / norms[keep], projected,
                                 maxiter=10 * (len(active) + 1))
            else:
                defect = np.linalg.norm(projected)
        except RuntimeError:
            return False
    else:
        defect = np.linalg.norm(projected)
    if defect > 1e-5 * max(1., np.linalg.norm(gradient)):
        return False
    if narrow.any():
        # Collapsing a numerically unresolved interval only proposes a
        # candidate. Certify it against the uncollapsed problem.
        return certified(flux)
    return True
def _projected_objective(w: np.ndarray, *, expand, origin, transform, terms) -> float:
    """Evaluate the original objective on the equality tangent space.

    Parameters
    ----------
    w : ndarray
        Normalized optimizer coordinates [-], in the unchanged free/tangent-coordinate order.
    expand : callable
        Existing map from normalized free coordinates [-] to full model fluxes.
    origin : ndarray
        Affine origin: full physical fluxes in the boundary recovery, normalized free coordinates [-] in reconciliation.
    transform : ndarray
        Affine basis from optimizer coordinates to the origin's coordinate basis; row/column order is unchanged.
    terms : _QuadraticTerms
        Dimensionless quadratic objective with coefficients on the declared flux basis.

    Returns
    -------
    float
        Original dimensionless objective [-].
    """
    return _reconciliation_objective(expand(origin + transform @ w), terms)


def _projected_gradient(
    w: np.ndarray, *, transform, expand, origin, terms, free, variable_scale,
) -> np.ndarray:
    """Project the scaled full-flux gradient onto the equality tangent.

    Parameters
    ----------
    w : ndarray
        Normalized optimizer coordinates [-], in the unchanged free/tangent-coordinate order.
    transform : ndarray
        Affine basis from optimizer coordinates to the origin's coordinate basis; row/column order is unchanged.
    expand : callable
        Existing map from normalized free coordinates [-] to full model fluxes.
    origin : ndarray
        Affine origin: full physical fluxes in the boundary recovery, normalized free coordinates [-] in reconciliation.
    terms : _QuadraticTerms
        Dimensionless quadratic objective with coefficients on the declared flux basis.
    free : ndarray of bool
        Mask selecting free full-flux coordinates, shape (n_fluxes,).
    variable_scale : ndarray
        Physical flux per normalized coordinate [model flux unit], shape (n_fluxes,).

    Returns
    -------
    ndarray
        Gradient in the optimizer's normalized coordinates [-].
    """
    return transform.T @ (_reconciliation_gradient(expand(origin + transform @ w), terms)[free] * variable_scale[free])


def _projected_inventory_residual(w: np.ndarray, *, availability, expand, origin, transform) -> np.ndarray:
    """Evaluate inventory margins on the equality tangent space.

    Parameters
    ----------
    w : ndarray
        Normalized optimizer coordinates [-], in the unchanged free/tangent-coordinate order.
    availability : LinearInventoryAvailability
        Real inventory contract; residuals are scaled dimensionless margins.
    expand : callable
        Existing map from normalized free coordinates [-] to full model fluxes.
    origin : ndarray
        Affine origin: full physical fluxes in the boundary recovery, normalized free coordinates [-] in reconciliation.
    transform : ndarray
        Affine basis from optimizer coordinates to the origin's coordinate basis; row/column order is unchanged.

    Returns
    -------
    ndarray
        Scaled inventory residuals [-], one per availability constraint.
    """
    return availability.residual(expand(origin + transform @ w))


def _projected_inventory_jacobian(
    w: np.ndarray, *, availability, expand, origin, transform, free, variable_scale,
) -> np.ndarray:
    """Apply both coordinate maps to the real inventory Jacobian.

    Parameters
    ----------
    w : ndarray
        Normalized optimizer coordinates [-], in the unchanged free/tangent-coordinate order.
    availability : LinearInventoryAvailability
        Real inventory contract; residuals are scaled dimensionless margins.
    expand : callable
        Existing map from normalized free coordinates [-] to full model fluxes.
    origin : ndarray
        Affine origin: full physical fluxes in the boundary recovery, normalized free coordinates [-] in reconciliation.
    transform : ndarray
        Affine basis from optimizer coordinates to the origin's coordinate basis; row/column order is unchanged.
    free : ndarray of bool
        Mask selecting free full-flux coordinates, shape (n_fluxes,).
    variable_scale : ndarray
        Physical flux per normalized coordinate [model flux unit], shape (n_fluxes,).

    Returns
    -------
    ndarray
        Scaled residual derivatives in tangent-coordinate order [-].
    """
    return availability.jacobian(expand(origin + transform @ w))[:, free] * variable_scale[free] @ transform


def _restore_flux_bounds(z, low, high, tolerance):
    """Restore only tolerance-sized bound excursions after reconstruction.

    Parameters
    ----------
    z : ndarray
        Reconstructed scaled flux coordinates [-].
    low, high : ndarray
        Declared scaled bounds [-].
    tolerance : float
        Maximum permitted numerical excursion [-].

    Returns
    -------
    ndarray
        Bound-restored coordinates, or unchanged coordinates for a larger
        excursion. The caller must still audit all original constraints.
    """
    if max(np.max(low - z), np.max(z - high)) <= tolerance:
        return np.clip(z, low, high)
    return z


# Run the unchanged constrained numerical optimization.
def _reconciliation_optimize(
        seed, eliminate=False, *, constraints, low, high, tangent, reduced, reduced_rhs,
        expand, terms, qualified, equality, availability, closure, free, variable_scale):
    """Run SLSQP in scaled or null-space coordinates.

    Parameters
    ----------
    seed : ndarray
        Starting scaled free-flux coordinates.
    eliminate : bool, optional
        Solve in the balance null space. Default False.

    constraints : list
        Scaled balance and inventory constraints supplied to SLSQP.
    low, high : ndarray
        Bounds on scaled free coordinates [-].
    tangent : ndarray
        Orthonormal basis for the scaled balance null space [-].
    reduced : ndarray
        Independent scaled balance rows [-].
    reduced_rhs : ndarray
        Independent scaled balance right-hand side [-].
    expand : callable
        Map scaled free coordinates to full network flux coordinates.
    terms : _QuadraticTerms
        Scaled quadratic objective coefficients [dimensionless objective].
    qualified : callable
        Feasibility and projected stationarity check.
    equality : ndarray
        Scaled balance matrix [-].
    availability : LinearInventoryAvailability or None
        Original inventory feasibility constraints; None omits them.
    closure : RateReconciledMFAClosure
        Closure providing original-constraint checks and tolerance [-].
    free : ndarray of bool
        Mask selecting the free flux coordinates.
    variable_scale : ndarray
        Positive flux coordinate scales [network flux units].

    Returns
    -------
    _QPResult
        Candidate fluxes, objective and SLSQP status.
    """
    transform, origin = np.eye(len(seed)), np.zeros(len(seed))
    local_constraints, bounds = constraints, Bounds(low, high)
    if eliminate:
        transform = tangent
        origin = np.linalg.lstsq(reduced, reduced_rhs, rcond=None)[0]
        if not transform.shape[1]:
            flux = expand(origin)  # [declared network flux units]
            return _QPResult(flux, _reconciliation_objective(flux, terms),
                             qualified(flux), 0, 'balance-determined fluxes')
        norms = np.linalg.norm(transform, axis=1)
        keep = norms > 32 * np.finfo(float).eps * max(equality.shape)
        local_constraints = [LinearConstraint(
            transform[keep] / norms[keep, None],
            (low - origin)[keep] / norms[keep],
            (high - origin)[keep] / norms[keep])]
        if availability is not None:
            local_constraints.append(NonlinearConstraint(
                partial(_projected_inventory_residual, availability=availability, expand=expand, origin=origin, transform=transform), 0., np.inf,
                jac=partial(_projected_inventory_jacobian, availability=availability, expand=expand, origin=origin, transform=transform, free=free, variable_scale=variable_scale)))
        bounds = Bounds(-np.inf, np.inf)
    result = minimize(
        partial(_projected_objective, expand=expand, origin=origin, transform=transform, terms=terms),
        transform.T @ (seed - origin),
        jac=partial(_projected_gradient, transform=transform, expand=expand, origin=origin, terms=terms, free=free, variable_scale=variable_scale),
        bounds=bounds, constraints=local_constraints,
        method="SLSQP", options={"ftol": _SLSQP_FTOL, "maxiter": 1000},
    )
    z = origin + transform @ result.x  # [-]
    # Linear-bound solvers can reconstruct just outside an active bound.
    # Restore declared bounds only within tolerance, then audit all balances.
    z = _restore_flux_bounds(z, low, high, closure.tolerance)
    flux = expand(z)  # [declared network flux units]
    # A small balance can lose relative accuracy beside much larger fluxes.
    # Refine only those rows in scaled coordinates before full qualification.
    matrix = closure.network.stoichiometric_matrix  # [balance unit/flux]
    residual = matrix @ flux  # [balance unit]
    inaccurate = abs(residual) > closure.tolerance * (abs(matrix) @ abs(flux))
    if result.success and inaccurate.any() and qualified(flux):
        rows = matrix[inaccurate][:, free] * variable_scale[free]  # [balance unit]
        correction = np.linalg.lstsq(rows, -residual[inaccurate], rcond=None)[0]  # [-]
        refined = z + correction  # [-]
        candidate = expand(refined)  # [declared network flux units]
        if (np.max(abs(correction)) <= closure.tolerance * np.max(abs(z))
                and np.all((low <= refined) & (refined <= high)) and qualified(candidate)):
            flux = candidate
    return _QPResult(flux, _reconciliation_objective(flux, terms), result.success,
                     result.status, result.message)


def _selected_flux(flux, position, direction):
    """Return the signed coordinate displacement and its derivative.

    Parameters
    ----------
    flux : ndarray
        Normalized free displacements [-].
    position : int
        Reaction index.
    direction : float
        ``1`` to minimize or ``-1`` to maximize.

    Returns
    -------
    tuple
        Signed normalized coordinate and its exact gradient [-].
    """
    gradient = np.zeros_like(flux)  # [-] derivative of the signed coordinate
    gradient[position] = direction
    return float(direction * flux[position]), gradient


def _objective_reference(targets, network, lower, upper, *, smallest=False):
    """Choose a common residual magnitude without changing relative weights.

    Parameters
    ----------
    targets : sequence of ReconciliationTarget
        Values and scales in each target's network flux units.
    network : MetabolicNetworkDefinition
        Reaction ordering used for all-zero targets.
    lower, upper : ndarray
        Effective bounds in each reaction's network flux units.
    smallest : bool, optional
        Use the smallest nonzero standardized magnitude for resolution checks.

    Returns
    -------
    float
        Selected standardized magnitude [-], largest by default. For zero targets use
        their feasible coordinate scales, or identity for fixed zeros.
    """
    magnitudes = [abs(t.value) / t.scale for t in targets if t.value]  # [-]
    if magnitudes:
        return min(magnitudes) if smallest else max(magnitudes)
    capacity = np.maximum(abs(lower), abs(upper))  # [network flux units]
    return max(capacity[network.reaction_ids.index(t.reaction_id)] / t.scale
               for t in targets) or 1.


def _objective_factors(matrix, availability, terms):
    """Normalize each independent sum of squares without reweighting coupled fluxes.

    Parameters
    ----------
    matrix : ndarray
        Balance coefficients, one column per reaction [balance unit/flux unit].
    availability : LinearInventoryAvailability or None
        Inventory rows and any shared growth coordinate.
    terms : _QuadraticTerms
        Original targets and penalties in network flux units.

    Returns
    -------
    ndarray
        Common residual divisor per connected component, in reaction order [-].
    """
    # A shared constraint links its columns regardless of coefficient signs.
    incidence = matrix != 0.
    if availability is not None:
        inventory = availability.matrix != 0.
        if availability.growth_index is not None:
            inventory[:, availability.growth_index] = True
        incidence = np.vstack((incidence, inventory))
    graph = csr_matrix(incidence)
    count, labels = connected_components(graph.T @ graph, directed=False)
    factors = np.zeros(count)  # [-] largest standardized target per component
    magnitudes = abs(terms.target_values) / terms.target_scales  # [-]
    np.maximum.at(factors, labels[terms.target_positions], magnitudes)
    factors[factors == 0.] = 1.  # [-] identity for blocks without nonzero targets
    return factors[labels]


def _objective_slack(z, *, linear, quadratic):
    """Evaluate the exact quadratic increment about the nominal solution.

    Parameters
    ----------
    z : ndarray
        Scaled free displacements [-].
    linear, quadratic : ndarray
        First and second degree coefficients divided by the allowance [-].

    Returns
    -------
    float
        Fraction of the objective allowance remaining [-].
    """
    return float(1. - z @ (linear + quadratic * z))


def _slack_gradient(z, *, linear, quadratic):
    """Differentiate the relative slack without subtracting large targets.

    Parameters
    ----------
    z : ndarray
        Scaled free displacements [-].
    linear, quadratic : ndarray
        Normalized coefficients of the objective increment [-].

    Returns
    -------
    ndarray
        Slack derivative for each free displacement [-].
    """
    return -linear - 2. * quadratic * z


def _balance_basis(matrix):
    """Select independent balance rows after eliminating fixed coordinates.

    Parameters
    ----------
    matrix : ndarray
        Scaled balances by free coordinate [-].

    Returns
    -------
    tuple
        Row indices, orthonormal null space [-] and descending singular
        values [-]. The rank cutoff is NumPy's default for double precision.
    """
    singular = np.linalg.svd(matrix, compute_uv=False)  # [-]
    cutoff = singular[0] * max(matrix.shape) * np.finfo(float).eps  # [-]
    rank = np.count_nonzero(singular > cutoff)
    orthogonal, _, pivots = qr(matrix.T, mode="full", pivoting=True)  # [-]
    return np.sort(pivots[:rank]), orthogonal[:, rank:], singular


# Build objective weights only from the explicitly supplied target scales.
def _make_terms(network, internal_reaction_ids, targets, internal_scale):
    """Precompute the diagonal quadratic reconciliation objective.

    Parameters
    ----------
    network : MetabolicNetworkDefinition
        Network supplying reaction order.
    internal_reaction_ids : Sequence[str]
        Regularized reactions.
    targets : Sequence[ReconciliationTarget]
        Targets.
    internal_scale : float or ndarray
        Common or per-internal-reaction regularization scales [network flux units].

    Returns
    -------
    _QuadraticTerms
        Diagonal and linear coefficients with target metadata.

    Raises
    ------
    ValueError
        An internal reaction or target is unknown, or a target is repeated.
    """
    index = {name: position for position, name in enumerate(network.reaction_ids)}
    unknown = set(internal_reaction_ids) - set(index)
    if unknown:
        raise ValueError(
            "internal regularization references unknown reactions "
            f"{sorted(unknown)}."
        )
    diagonal = np.zeros(len(network.reaction_ids), dtype=float)  # [1/(declared flux unit)^2]
    internal_positions = np.asarray([index[name] for name in internal_reaction_ids], dtype=int)
    internal_scale = np.broadcast_to(internal_scale, internal_positions.shape)  # [network flux units]
    diagonal[internal_positions] += 1.0 / internal_scale ** 2

    if len({target.reaction_id for target in targets}) != len(targets):
        raise ValueError("reconciliation target reaction IDs must be unique.")
    unknown = sorted(target.reaction_id for target in targets if target.reaction_id not in index)
    if unknown:
        raise ValueError(f"reconciliation targets reference unknown reactions {unknown}.")
    positions = np.asarray([index[target.reaction_id] for target in targets], dtype=int)
    values = np.asarray([target.value for target in targets], dtype=float)  # [declared target flux units]
    scales = np.asarray([target.scale for target in targets], dtype=float)  # [declared target flux units]
    diagonal[positions] += 1. / scales**2  # [1/flux unit squared] unique targets
    return _QuadraticTerms(
        diagonal, positions, values, scales, internal_positions, internal_scale
    )


def _flux_scales(terms):
    """Scale penalized coordinates to unit quadratic coefficients.

    Parameters
    ----------
    terms : _QuadraticTerms
        Diagonal weights [1/flux unit squared].

    Returns
    -------
    ndarray
        Physical flux per normalized coordinate [network flux units].
    """
    variable_scale = np.zeros_like(terms.diagonal)  # [network flux units]
    positive = terms.diagonal > 0.
    variable_scale[positive] = 1. / np.sqrt(terms.diagonal[positive])  # [per-reaction flux coordinate]
    # At least one target has a positive weight. Unpenalized coordinates
    # inherit the largest such scale to preserve common changes of units.
    variable_scale[~positive] = variable_scale.max() if positive.any() else 1.
    return variable_scale


# Expose the real closure solve and its original flux-variability diagnostics.
class RateReconciledMFAClosure:
    """Solve rate reconciliation, optionally constrained by end inventories."""

    def __init__(self, network: MetabolicNetworkDefinition,
                 internal_reaction_ids: Sequence[str], *, tolerance: float = 1e-8) -> None:
        """Configure the closure for one network.

        Parameters
        ----------
        network : MetabolicNetworkDefinition
            Steady-state network.
        internal_reaction_ids : Sequence[str]
            Reactions regularized by the internal term of the objective.
        tolerance : float, optional
            Relative feasibility and optimality tolerance [-]. Default 1e-8.

        Raises
        ------
        ValueError
            The tolerance is invalid or a regularized reaction is repeated.
        """
        self.network = network
        self.internal_reaction_ids = _identifier_tuple(internal_reaction_ids, 'internal reaction IDs')
        if len(set(self.internal_reaction_ids)) != len(self.internal_reaction_ids):
            raise ValueError("internal reaction IDs must be unique.")
        _check_real_values(tolerance, 'tolerance')
        self.tolerance = float(tolerance)  # [-]
        if not np.isfinite(self.tolerance) or self.tolerance <= 0.0:
            raise ValueError("tolerance must be finite and positive.")
        self.closure_id = "scipy-slsqp:rate-reconciled-mfa"
        self.last_diagnostics = None

    # Construct and solve the original constrained quadratic problem.
    def _solve_problem(self, lower, upper, targets, internal_scale, initial=None,
                       availability=None, _reduce_intervals=True, _presolve=True):
        """Solve the reconciliation QP, optionally with inventory constraints.

        Minimizes ``sum((v_t - target_t)/scale_t)^2 + sum((v_i/internal_scale)^2)``
        subject to ``S v = 0``, bounds and ``availability.residual(v) >= 0``.
        Strategies, in order: an exact solve for uniquely determined compatible
        targets; SLSQP from a feasible HiGHS point; SLSQP from the warm start; a
        null-space solve; and a certified boundary candidate.

        Parameters
        ----------
        lower, upper : ndarray
            Flux bounds in network coordinates.
        targets : tuple of ReconciliationTarget
            Kinetic targets.
        internal_scale : float or ndarray
            Common or per-internal-reaction regularization scales [network flux units].
        initial : ndarray, optional
            Warm-start fluxes.
        availability : LinearInventoryAvailability, optional
            Inventory constraint.
        _reduce_intervals : bool, optional
            Collapse intervals narrower than 32 ulps of the variable scale.
        _presolve : bool, optional
            Tighten bounds from single-variable inventory rows.

        Returns
        -------
        tuple
            ``(_QPResult, _QuadraticTerms)``. ``success`` is False when no strategy
            qualified; HiGHS status 2 marks infeasibility.

        Notes
        -----
        Module-level callbacks bind the bounds and coordinate transforms for
        this solve explicitly. Candidate qualification always uses the original
        constraints, including after a reduced-coordinate optimization.
        """
        terms = _make_terms(self.network, self.internal_reaction_ids, targets, internal_scale)
        variable_scale = _flux_scales(terms)
        if availability is not None:
            availability.condition(variable_scale)
        matrix = self.network.stoichiometric_matrix
        # A feasible origin attains the global lower bound even with internal
        # penalties. A large capacity must not preserve a nonzero warm start.
        if not np.any(terms.target_values) and np.all(lower <= 0.) and np.all(upper >= 0.):
            origin = np.zeros_like(lower)  # [network flux units]
            if availability is None or np.all(availability.residual(origin) >= 0.):
                return _QPResult(origin, 0., True, 0, 'feasible zero targets'), terms
        # Compatible targets have a zero-error optimum. Recover it directly
        # when balances uniquely determine the remaining fluxes.
        if not len(terms.internal_positions):
            candidate = np.zeros(len(lower))  # [declared flux units]
            candidate[terms.target_positions] = terms.target_values
            unknown = np.ones(len(lower), dtype=bool)
            unknown[terms.target_positions] = False
            rank = 0
            if unknown.any():
                row_scale = np.sum(abs(matrix[:, unknown]), axis=1)  # [stoichiometric row units per flux unit]
                row_scale[row_scale == 0.] = 1.  # [same row scale; zero row uses a unit denominator]
                reduced = matrix[:, unknown] / row_scale[:, None]  # [-]
                rank = np.linalg.matrix_rank(reduced)
                if rank == np.count_nonzero(unknown):
                    _, _, pivots = qr(reduced.T, mode='economic', pivoting=True)
                    rows = pivots[:rank]
                    try:
                        candidate[unknown] = np.linalg.solve(
                            reduced[rows], -(matrix @ candidate)[rows] / row_scale[rows])
                    except np.linalg.LinAlgError:
                        rank = 0
            if (rank == np.count_nonzero(unknown)
                    and np.all(candidate >= lower) and np.all(candidate <= upper)
                    and self._acceptable(candidate, lower, upper, availability)):
                return _QPResult(candidate, 0., True, 0, 'unique compatible targets'), terms
        original_bounds = lower, upper  # [declared network flux units]
        if availability is not None and _presolve:
            inequality, capacity = availability.linear_relaxation(lower, upper)
            lower, upper = lower.copy(), upper.copy()
            if inequality is not None:
                for row, limit in zip(inequality, capacity):
                    positions = np.flatnonzero(row)
                    if len(positions) == 1:
                        i = positions[0]
                        if row[i] > 0.:
                            upper[i] = min(upper[i], limit / row[i])  # [declared flux units]
                        else:
                            lower[i] = max(lower[i], limit / row[i])  # [declared flux units]
            if np.any(lower > upper):
                return _QPResult(lower, np.inf, False, 2,
                                 'inventory limits conflict with flux bounds', 'HiGHS'), terms
        narrow = (_reduce_intervals & (upper > lower) &
                  (upper - lower <= 32 * np.finfo(float).eps * variable_scale))
        free = (lower != upper) & ~narrow
        offset = np.where(free, 0., lower)  # [declared flux units]

        certified = partial(_reconciliation_certified,
            availability=availability, lower=lower, upper=upper, matrix=matrix, terms=terms,
            closure=self)

        expand = partial(_reconciliation_expand,
            offset=offset, free=free, variable_scale=variable_scale)

        if not np.any(free):
            acceptable = self._acceptable(offset, lower, upper, availability)
            acceptable = acceptable and (not narrow.any() or certified(offset))
            if not acceptable and narrow.any():
                return self._solve_problem(*original_bounds, targets, internal_scale,
                                           initial, availability, False, _presolve)
            return _QPResult(offset, _reconciliation_objective(offset, terms),
                             acceptable, 0 if acceptable else 2,
                             'all fluxes fixed', 'SLSQP' if narrow.any() else 'HiGHS'), terms
        equality = matrix[:, free] * variable_scale[free]  # [stoichiometric balance units]
        rhs = -matrix @ offset  # [stoichiometric balance units]
        row_scale = np.maximum(np.max(abs(equality), axis=1), abs(rhs))  # [stoichiometric balance units]
        # Dividing a fixed row by its own cancellation residual turns even
        # roundoff into 0 = 1. Use the original balance magnitude instead.
        fixed_rows = ~np.any(matrix[:, free], axis=1)
        if fixed_rows.any():
            row_scale[fixed_rows] = abs(matrix[fixed_rows]) @ abs(offset)
        row_scale[row_scale == 0.] = 1.  # [same row scale; zero row uses a unit denominator]
        equality = equality / row_scale[:, None]  # [-]
        rhs = rhs / row_scale  # [-]
        inequality, capacity = (None, None) if availability is None else (
            availability.linear_relaxation(lower, upper))
        if inequality is not None:
            capacity = capacity - inequality @ offset  # [inventory-relaxation row units]
            inequality = inequality[:, free] * variable_scale[free]  # [inventory-relaxation row units]
            norms = np.maximum(np.max(abs(inequality), axis=1), abs(capacity))  # [inventory-relaxation row units]
            norms[norms == 0.] = 1.  # [same row scale; zero row uses a unit denominator]
            inequality, capacity = inequality / norms[:, None], capacity / norms  # [-]
        low, high = lower[free] / variable_scale[free], upper[free] / variable_scale[free]  # [-]
        # Keep every row for feasibility; only the optimizer needs a full-rank subset.
        feasible = linprog(
            np.zeros(sum(free)), A_eq=equality, b_eq=rhs,
            A_ub=inequality, b_ub=capacity,
            bounds=list(zip(low, high)), method="highs",
        )
        if not feasible.success:
            if narrow.any():
                return self._solve_problem(*original_bounds, targets, internal_scale,
                                           initial, availability, False, _presolve)
            return _QPResult(offset, np.inf, False, int(feasible.status),
                             str(feasible.message), 'HiGHS'), terms
        rows, tangent, singular = _balance_basis(equality)
        rank = len(rows)
        reduced, reduced_rhs = equality[rows], rhs[rows]
        if rank and singular[rank - 1] < singular[0] * np.sqrt(np.finfo(float).eps):
            from ._recovery import _affine_basis
            origin, basis = _affine_basis(matrix[:, free], -matrix @ offset)
            origin = np.asarray(origin, dtype=float) / variable_scale[free]  # [-]
            basis = np.asarray(basis, dtype=float).reshape(sum(free), -1)
            orthogonal, _ = qr(basis / variable_scale[free, None], mode="full")
            tangent = orthogonal[:, :basis.shape[1]]
            reduced = orthogonal[:, basis.shape[1]:].T
            reduced_rhs = reduced @ origin  # [-]
        constraints = [LinearConstraint(reduced, reduced_rhs, reduced_rhs)] if rank else []
        if availability is not None:
            constraints.append(NonlinearConstraint(
                partial(_inventory_residual, availability=availability, expand=expand), 0.0, np.inf,
                jac=partial(_inventory_jacobian, availability=availability, expand=expand, free=free, variable_scale=variable_scale)))
        start = feasible.x
        if initial is not None:
            proposed = np.clip(initial[free] / variable_scale[free], low, high)
            if (np.max(abs(equality @ proposed - rhs), initial=0.) <= self.tolerance
                    and self._acceptable(expand(proposed), lower, upper, availability)):
                start = proposed

        feasible_flux = partial(_reconciliation_feasible_flux,
            free=free, variable_scale=variable_scale, closure=self, lower=lower, upper=upper,
            availability=availability, equality=equality, rhs=rhs, low=low, high=high)

        qualified = partial(_reconciliation_qualified,
            feasible_flux=feasible_flux, free=free, variable_scale=variable_scale, terms=terms,
            low=low, closure=self, high=high, availability=availability, tangent=tangent,
            equality=equality, narrow=narrow, certified=certified)

        optimize = partial(_reconciliation_optimize,
            constraints=constraints, low=low, high=high, tangent=tangent, reduced=reduced,
            reduced_rhs=reduced_rhs, expand=expand, terms=terms, qualified=qualified,
            equality=equality, availability=availability, closure=self, free=free,
            variable_scale=variable_scale)

        result = optimize(start)
        if result.success and np.isfinite(result.fun) and qualified(result.x):
            return result, terms
        if start is not feasible.x:
            retry = optimize(feasible.x)
            if retry.success and np.isfinite(retry.fun) and qualified(retry.x):
                return retry, terms
        # Solve in the balance null space if constrained coordinates stagnate.
        seed = feasible.x
        for _ in range(2):
            retry = optimize(seed, eliminate=True)
            if retry.success and np.isfinite(retry.fun) and qualified(retry.x):
                return retry, terms
            if not retry.success or not feasible_flux(retry.x):
                break
            seed = retry.x[free] / variable_scale[free]  # [-]
        from ._recovery import boundary_candidate
        candidate = boundary_candidate(self.network.stoichiometric_matrix,
                                       lower, upper, terms, availability, self.tolerance)
        if candidate is not None:
            flux, value, gap, defect = candidate  # [flux: declared network flux units; value, gap, defect: -]
            if feasible_flux(flux):
                return _QPResult(flux, value, True, 0,
                    f'original-problem objective gap={gap}; reconstruction allowance={defect}',
                    'bounded reconciliation'), terms
        if narrow.any():
            return self._solve_problem(*original_bounds, targets, internal_scale,
                                       initial, availability, False, _presolve)
        if _presolve and availability is not None:
            return self._solve_problem(*original_bounds, targets, internal_scale,
                                       initial, availability, False, False)
        return _QPResult(result.x, result.fun, False, result.status,
                         f'{result.message}; stationarity/feasibility or boundary recovery not qualified'), terms

    # Audit physical bounds and declared inventory feasibility.
    def _acceptable(self, flux, lower, upper, availability, *, coordinates=None):
        """Check the full original constraints, including dependent balance rows.

        Parameters
        ----------
        flux : ndarray
            Candidate fluxes [network flux units].
        lower, upper : ndarray
            Flux bounds.
        availability : LinearInventoryAvailability or None
            Inventory constraint.
        coordinates : ndarray, optional
            Flux per scaled coordinate [network flux units] for a reconstructed
            candidate. Direct substitutions have no reconstruction allowance.

        Returns
        -------
        bool
            True when ``S v``, bounds and inventories hold within ``tolerance``
            relative to each original balance row and bound coordinate. No
            unit-sized flux or inventory floor is applied. Original inventory
            margins use the same reconstruction reference as balance rows.
        """
        if not np.isfinite(flux).all():
            return False
        matrix = self.network.stoichiometric_matrix  # [balance unit/flux]
        balance_scale = abs(matrix) @ abs(flux)  # [balance unit]
        # Only reconstructed coordinates can inherit roundoff from other
        # components. Bound their scale by the actual normalized solution.
        reference = abs(flux)  # [flux units]
        if coordinates is not None:
            magnitude = np.max(reference / coordinates)  # [-]
            reference = np.minimum(coordinates * magnitude, np.maximum(abs(lower), abs(upper)))  # [flux units]
        fraction = (len(flux) + 1) * np.finfo(float).eps  # [-] dot product and reconstruction
        roundoff = fraction / (1. - fraction)  # [-] standard gamma bound
        balance_budget = self.tolerance * balance_scale + roundoff * (abs(matrix) @ reference)  # [balance unit]
        lower_scale = np.maximum(abs(flux), abs(lower))  # [flux unit]
        upper_scale = np.maximum(abs(flux), abs(upper))  # [flux unit]
        if (not np.isfinite(balance_scale).all()
                or not np.isfinite(balance_budget).all()
                or np.any(abs(matrix @ flux) > balance_budget)
                or np.any(lower - flux > self.tolerance * lower_scale)
                or np.any(flux - upper > self.tolerance * upper_scale)):
            return False
        if availability is None:
            return True
        residual, _ = availability.physical_terms(flux)  # [inventory amount]
        budget = availability.error_budget(flux, self.tolerance, reference)  # [inventory amount]
        return np.isfinite(residual).all() and np.all(residual >= -budget)

    # Preserve the primary objective when selecting an explicit secondary policy.
    def _tie_break(self, flux, terms, lower, upper, availability):
        """Select minimum capacity-normalized flux on the primary optimal face.

        Parameters
        ----------
        flux : ndarray
            Primary optimal fluxes.
        terms : _QuadraticTerms
            Primary objective terms.
        lower, upper : ndarray
            Flux bounds.
        availability : LinearInventoryAvailability or None
            Inventory constraint.

        Returns
        -------
        tuple
            ``(fluxes, secondary_value, diagnostics)``; the last two are None when
            the primary optimum is already unique.

        Raises
        ------
        MetabolicNumericalError
            The tie-break solve fails or changes a fixed flux.
        """
        free = (terms.diagonal == 0.) & (lower < upper)
        if not free.any():
            return flux, None, None
        scales = np.maximum(abs(self.network.lower_bounds), abs(self.network.upper_bounds))  # [declared network flux units]
        matrix = self.network.stoichiometric_matrix[:, free] * scales[free]  # [stoichiometric balance units]
        norms = np.max(abs(matrix), axis=1)  # [stoichiometric balance units]
        matrix = matrix / np.where(norms > 0., norms, 1.)[:, None]  # [-]
        if np.linalg.matrix_rank(matrix) == free.sum():
            return flux, None, None
        fixed = ~free
        low, high = lower.copy(), upper.copy()
        low[fixed] = high[fixed] = flux[fixed]
        # Common conditioning changes neither the norm's minimizer nor its units.
        magnitude = np.max(abs(flux[free]) / scales[free]) or 1.
        targets = [ReconciliationTarget(name, 0., scale * magnitude)
                   for name, scale in zip(np.asarray(self.network.reaction_ids)[free], scales[free])]
        selector = RateReconciledMFAClosure(self.network, (), tolerance=self.tolerance)
        result, _ = selector._solve_problem(low, high, targets, 1., availability=availability)
        if (not result.success
                or not self._acceptable(result.x, lower, upper, availability, coordinates=_flux_scales(terms))
                or not np.array_equal(result.x[fixed], flux[fixed])):
            raise MetabolicNumericalError(f'automatic reconciliation tie-break failed: {result.message}')
        nonlinear = (getattr(availability, 'growth_index', None) is not None
                     and hasattr(availability, 'step_day'))
        value = float(np.sum((result.x[free] / scales[free]) ** 2))  # [-]
        diagnostic = MappingProxyType(dict(
            policy='minimum-capacity-normalized-squared-flux',
            guarantee='local-selection' if nonlinear else 'unique-on-primary-face',
            changed_reactions=tuple(name for name, change, reference in zip(
                self.network.reaction_ids, abs(result.x - flux), np.maximum(abs(flux), 1e-30))
                if change > self.tolerance * reference),
            primary_objective_change=float(_reconciliation_objective(result.x, terms)
                                           - _reconciliation_objective(flux, terms))))
        return result.x, -value, diagnostic

    # Expose the qualified full-flux result and diagnostic contract.
    def solve(self, environment: MetabolicEnvironment, previous_solution=None, *,
              targets: Sequence[ReconciliationTarget], internal_scale: float,
              fva_reactions: Sequence[str] = (), fva_fraction: float = 0.05,
              availability=None) -> FluxSolution:
        """Reconcile kinetic targets with the network and return an audited solution.

        Parameters
        ----------
        environment : MetabolicEnvironment
            Bound overrides and context.
        previous_solution : FluxSolution, optional
            Warm start.
        targets : Sequence[ReconciliationTarget]
            Kinetic targets.
        internal_scale : float
            Internal regularization scale in network coordinates.
        fva_reactions : Sequence[str], optional
            Reactions for flux variability analysis.
        fva_fraction : float, optional
            Allowed relative objective increase for FVA [-]. Default 0.05.
            See flux_variability for exact fits and zero width.
        availability : LinearInventoryAvailability, optional
            Inventory constraint.

        Returns
        -------
        FluxSolution
            Accepted fluxes and diagnostics; also stored as ``last_diagnostics``.

        Raises
        ------
        ValueError
            ``internal_scale`` is invalid or no target is given.
        MetabolicInfeasibleError
            The constraints are infeasible.
        MetabolicNumericalError
            No qualified solution was found.
        """
        self.last_diagnostics = None
        _check_real_values(internal_scale, 'internal_scale')
        if not np.isfinite(internal_scale) or internal_scale <= 0.0:
            raise ValueError("internal_scale must be finite and positive.")
        if not targets:
            raise ValueError("rate reconciliation requires at least one target.")
        lower, upper = self.network.bounds(environment.bound_overrides)
        initial = None if previous_solution is None else np.asarray(previous_solution.fluxes)
        targets = tuple(targets)
        original = _make_terms(self.network, self.internal_reaction_ids, targets, internal_scale)
        factor = _objective_reference(targets, self.network, lower, upper)  # [-]
        factors = np.full(len(lower), factor, dtype=float)  # [-]
        for refine in (False, True):
            scaled_targets = tuple(
                ReconciliationTarget(t.reaction_id, t.value, t.scale * factors[pos])
                for t, pos in zip(targets, original.target_positions))
            scales = internal_scale * factors[original.internal_positions]  # [network flux units]
            result, terms = self._solve_problem(lower, upper, scaled_targets, scales,
                                                initial, availability)
            if refine or not result.success or not np.isfinite(result.fun):
                break
            reference = _objective_reference(scaled_targets, self.network, lower, upper, smallest=True)  # [-]
            if result.fun <= self.tolerance * reference**2:
                break
            if result.fun * self.tolerance < _SLSQP_FTOL:
                # Amplify a small residual before the absolute stopping test masks it.
                factors *= np.sqrt(result.fun)
            elif reference**2 * self.tolerance < _SLSQP_FTOL:
                # A large irreducible loss can hide a smaller independent objective.
                factors = _objective_factors(self.network.stoichiometric_matrix, availability, original)
                if np.all(factors == factor):
                    break
            else:
                break
            initial = result.x
        # Certify a refined convex fit against the dual bound unless the
        # nonnegative sum of squares is already within tolerance of zero.
        if refine and result.success and availability is None and result.fun > self.tolerance:
            if not _reconciliation_certified(
                    result.x, availability=None, lower=lower, upper=upper,
                    matrix=self.network.stoichiometric_matrix, terms=terms, closure=self):
                raise MetabolicNumericalError("Refined reconciliation objective gap exceeds tolerance.")
        objective = result.fun  # [-] retain original solver status and failures
        if result.success:
            terms = original
            objective = _reconciliation_objective(result.x, terms)  # [-] declared residual scales
        residual = self.network.stoichiometric_matrix @ result.x  # [stoichiometric balance units]
        violation = max(float(np.max(lower - result.x)), float(np.max(result.x - upper)), 0.0)  # [declared flux units]
        if result.stage == 'HiGHS' and result.status == 2:
            raise MetabolicInfeasibleError(
                f"rate-reconciled MFA failed: {result.message}",
                network_id=self.network.network_id, lower_bounds=lower,
                upper_bounds=upper, status=result.status,
                environment_context=environment.context,
            )
        if (not result.success or not np.isfinite(objective)
                or not self._acceptable(result.x, lower, upper, availability, coordinates=_flux_scales(terms))):
            raise MetabolicNumericalError(
                f'rate-reconciled MFA unresolved for {self.network.network_id}: '
                f'{result.stage}: {result.status}: {result.message}; '
                f'balance residual={np.max(abs(residual))}, bound violation={violation}')
        fluxes, secondary, tie_break = self._tie_break(result.x, terms, lower, upper, availability)  # [fluxes: declared network flux units; secondary: -; tie_break: label]
        fluxes = np.asarray(fluxes, dtype=float)  # [declared network flux units]
        residual = self.network.stoichiometric_matrix @ fluxes  # [stoichiometric balance units]
        violation = max(float(np.max(lower - fluxes)), float(np.max(fluxes - upper)), 0.0)  # [declared flux units]
        intervals = self.flux_variability(
            environment, targets, internal_scale, fluxes, float(objective),
            fva_reactions, fva_fraction, availability=availability
        ) if fva_reactions else {}
        target_residuals = {  # [-]
            target.reaction_id: float((fluxes[position] - value) / target_scale)
            for target, position, value, target_scale in zip(
                targets, terms.target_positions, terms.target_values, terms.target_scales
            )
        }
        self.last_diagnostics = ReconciliationDiagnostics(
            target_residuals, float(objective), intervals
        )
        fluxes.setflags(write=False)
        lower.setflags(write=False)
        upper.setflags(write=False)
        return FluxSolution(
            reaction_ids=self.network.reaction_ids, fluxes=fluxes,
            primary_objective=-float(objective), secondary_objective=secondary,
            growth_rate=None, lower_bounds=lower, upper_bounds=upper,
            active_lower=tuple(
                name
                for name, value, bound in zip(
                    self.network.reaction_ids, fluxes, lower
                )
                if abs(value - bound) <= self.tolerance * max(abs(value), abs(bound))
            ),
            active_upper=tuple(
                name
                for name, value, bound in zip(
                    self.network.reaction_ids, fluxes, upper
                )
                if abs(value - bound) <= self.tolerance * max(abs(value), abs(bound))
            ),
            mass_balance_residual_inf=float(np.max(np.abs(residual))),
            bound_violation_inf=violation,
            primal_status="optimal" if availability is None else "locally_optimal",
            solver_status=int(result.status), solver_message=str(result.message),
            closure_policy_id=self.closure_id, cache_hit=False,
            fva_intervals=MappingProxyType(intervals) if intervals else None,
            inventory_violation_inf=(None if availability is None else
                                     float(max(0., -np.min(availability.residual(fluxes))))),
            tie_break=tie_break,
        )

    # Compute ranges without changing the accepted original problem.
    def flux_variability(self, environment, targets, internal_scale, nominal_fluxes,
                         optimum: float, reaction_ids: Sequence[str], fraction: float,
                         availability=None) -> dict:
        """Compute flux ranges within an objective tolerance of the optimum.

        Parameters
        ----------
        environment : MetabolicEnvironment
            Bound overrides.
        targets : Sequence[ReconciliationTarget]
            Kinetic targets.
        internal_scale : float
            Internal regularization scale [network flux units].
        nominal_fluxes : ndarray
            Feasible nominal solution in network order [network flux units].
        optimum : float
            Optimal objective value [-].
        reaction_ids : Sequence[str]
            Reactions to analyze.
        fraction : float
            Allowed relative objective increase [-]. Zero keeps the nominal
            penalized coordinates fixed. At an exact fit a positive fraction
            uses the tolerance times the smallest squared nonzero standardized
            target. All-zero targets retain the exact minimum face.
        availability : LinearInventoryAvailability, optional
            Inventory constraint.

        Returns
        -------
        dict[str, tuple of float]
            ``(min, max)`` flux per reaction in network coordinates.

        Raises
        ------
        ValueError
            ``fraction`` is invalid or a reaction is unknown.
        MetabolicNumericalError
            An endpoint fails optimization or original-problem checks.
        """
        _check_real_values((optimum, fraction, internal_scale), 'FVA optimum, fraction and internal_scale')
        _check_real_values(nominal_fluxes, 'nominal_fluxes')
        if not np.isfinite(optimum) or optimum < 0.:
            raise ValueError("FVA optimum must be finite and nonnegative.")
        if not np.isfinite(fraction) or fraction < 0.0:
            raise ValueError("FVA objective fraction must be finite and nonnegative.")
        lower, upper = self.network.bounds(environment.bound_overrides)
        terms = _make_terms(self.network, self.internal_reaction_ids, targets, internal_scale)
        # At zero requested width the penalized coordinates of a convex
        # least-squares minimum are unique. The remaining face can still vary.
        nominal_fluxes = np.asarray(nominal_fluxes, dtype=float)  # [network flux units]
        penalized = terms.diagonal > 0.
        allowance = optimum * fraction  # [-]
        if optimum == 0. and fraction > 0. and np.any(terms.target_values):
            # Respect the tightest nonzero standardized reference. Increasing
            # an unrelated weight must not widen a perfect-fit interval.
            reference = _objective_reference(targets, self.network, lower, upper, smallest=True)  # [-]
            allowance = self.tolerance * reference**2  # [-]
        ceiling = optimum + allowance  # [-]
        if not np.isfinite(ceiling):
            raise ValueError("FVA requires a finite objective ceiling.")
        nominal_score = _reconciliation_objective(nominal_fluxes, terms)  # [-]
        if (not np.isfinite(nominal_score) or nominal_score > ceiling * (1. + self.tolerance)
                or not self._acceptable(nominal_fluxes, lower, upper, availability,
                                        coordinates=_flux_scales(terms))):
            raise MetabolicNumericalError("FVA requires a feasible nominal solution.")
        free = lower < upper
        if allowance == 0.:
            free &= ~penalized
        # Optimize displacements from the feasible nominal point. Eliminate
        # fixed coordinates before rank selection, including fixed nonzeros.
        scale = np.maximum(abs(lower), abs(upper))  # [network flux units]
        width = np.sqrt(allowance / terms.diagonal[penalized])  # [network flux units]
        scale[penalized] = np.minimum(scale[penalized], width)
        active = ~penalized & (nominal_fluxes != 0.)
        scale[active] = np.minimum(scale[active], abs(nominal_fluxes[active]))
        expand = partial(_reconciliation_expand, offset=nominal_fluxes,
                         free=free, variable_scale=scale)
        start = np.zeros(free.sum())  # [-]
        bounds = Bounds((lower - nominal_fluxes)[free] / scale[free],
                        (upper - nominal_fluxes)[free] / scale[free])
        constraints = []
        if allowance > 0.:
            linear = _reconciliation_gradient(nominal_fluxes, terms)[free] * scale[free] / allowance  # [-]
            quadratic = terms.diagonal[free] * scale[free]**2 / allowance  # [-]
            constraints.append(NonlinearConstraint(
                partial(_objective_slack, linear=linear, quadratic=quadratic), 0., np.inf,
                jac=partial(_slack_gradient, linear=linear, quadratic=quadratic)))
        matrix = self.network.stoichiometric_matrix[:, free] * scale[free]  # [balance units]
        norms = np.max(abs(matrix), axis=1, initial=0.)  # [balance units]
        if np.any(norms):
            rows = matrix[norms > 0.] / norms[norms > 0., None]  # [-]
            independent, _, _ = _balance_basis(rows)
            constraints.append(LinearConstraint(rows[independent], 0., 0.))
        if availability is not None:
            constraints.append(NonlinearConstraint(
                partial(_inventory_residual, availability=availability, expand=expand), 0., np.inf,
                jac=partial(_inventory_jacobian, availability=availability, expand=expand,
                            free=free, variable_scale=scale)))
        index = {name: position for position, name in enumerate(self.network.reaction_ids)}
        intervals = {}
        for name in reaction_ids:
            if name not in index:
                raise ValueError(f"FVA references unknown reaction {name!r}.")
            if not free[index[name]]:
                value = float(nominal_fluxes[index[name]])  # [network flux units]
                intervals[name] = (value, value)
                continue
            position = np.count_nonzero(free[:index[name]])
            # Retain the existing normalized SLSQP precision and iteration budget.
            endpoints = []  # [network flux units]
            for direction in (1., -1.):  # [-] minimize, then maximize
                result = minimize(_selected_flux, start, args=(position, direction), jac=True,
                                  bounds=bounds, constraints=constraints, method="SLSQP",
                                  options={"ftol": 1e-10, "maxiter": 2000})
                flux = expand(result.x)  # [network flux units]
                value = _reconciliation_objective(flux, terms)  # [-]
                if (not result.success or not self._acceptable(flux, lower, upper, availability)
                        or not np.isfinite(value) or value > ceiling * (1. + self.tolerance)
                        or direction * (result.x[position] - start[position]) > self.tolerance):
                    raise MetabolicNumericalError(f"Unqualified FVA endpoint for {name!r}: {result.message}")
                endpoints.append(float(flux[index[name]]))
            if endpoints[0] > endpoints[1]:
                raise MetabolicNumericalError(f"Reversed FVA interval for {name!r}.")
            intervals[name] = tuple(endpoints)
        return intervals
