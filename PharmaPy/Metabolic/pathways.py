"""Solve arbitrary input-declared extracellular pathway models.

The declarations define a dimension-independent pathway linear program. State
and pathway identities, exchange coefficients, objectives, bounds, and kinetic
parameters are supplied by the owning simulation input.

"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from types import MappingProxyType
from typing import Optional
import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog, minimize, LinearConstraint

from .closures.base import FluxSolution, MetabolicInfeasibleError, MetabolicNumericalError

FloatArray = NDArray[np.float64]

# Existing numerical policies: solver residuals are targeted one decade below
# the post-solve audit. These do not set physical depletion concentrations.
LP_SOLVER_TOLERANCE = 1e-9  # [-], established HiGHS primal/dual feasibility target
FLUX_AUDIT_TOLERANCE = 1e-8  # [-], established relative original-problem audit budget
LP_OPTIONS = dict(primal_feasibility_tolerance=LP_SOLVER_TOLERANCE,  # [-]
                  dual_feasibility_tolerance=LP_SOLVER_TOLERANCE)
DUAL_ZERO_TOLERANCE = 1e-8  # [-], established conservative zero test for optimal duals


# Condition LP coordinates without changing the declared feasible set.
def _scaled_linprog(c, A_ub=None, b_ub=None, bounds=None, A_eq=None, b_eq=None,
                    method="highs", options=None):
    """Solve a linear program in dimensionless coordinates and restore flux units.

    Parameters
    ----------
    c : ndarray
        Objective coefficients [objective/flux].
    A_ub, A_eq : ndarray or None
        Inequality and equality coefficients [row unit/flux].
    b_ub, b_eq : ndarray or None
        Right sides in each row's declared unit.
    bounds : sequence
        Lower and upper bounds [flux unit]; None denotes an open bound.
    method : str
        SciPy linear-program backend.
    options : dict or None
        Dimensionless solver tolerances and settings.

    Returns
    -------
    OptimizeResult
        Native solver status with ``x`` restored to declared flux coordinates.

    Raises
    ------
    MetabolicNumericalError
        Finite inputs overflow a row-conditioning scale; no infinite audit
        budget or zeroed overflowed constraint is accepted.

    Notes
    -----
    Nonzero capacities divided by nonzero coefficients provide characteristic
    coordinate magnitudes, not additional bounds. Row normalization then makes
    feasibility tolerances independent of a common change in flux units.
    """
    coordinate = np.full(len(c), np.inf)  # [flux unit]
    for matrix, rhs in ((A_ub, b_ub), (A_eq, b_eq)):
        if matrix is None:
            continue
        for row, value in zip(matrix, rhs):
            usable = (row != 0.) & (value != 0.)
            coordinate[usable] = np.minimum(coordinate[usable], abs(value / row[usable]))
    for index, pair in enumerate(bounds):
        nonzero = [abs(value) for value in pair if value is not None and value != 0.]
        if nonzero:
            coordinate[index] = min(coordinate[index], max(nonzero))  # [declared flux units]
    # Homogeneous columns have no declared nonzero flux magnitude. A unit
    # coordinate is a numerical convention only; no physical floor is audited.
    coordinate[~np.isfinite(coordinate)] = 1.  # [declared flux units; unit coordinate for homogeneous columns]
    scaled_rows = []
    for matrix, rhs in ((A_ub, b_ub), (A_eq, b_eq)):
        if matrix is None:
            scaled_rows.append((None, None))
            continue
        scaled = matrix * coordinate  # [row unit]
        row_scale = np.maximum(np.sum(abs(scaled), axis=1), abs(rhs))  # [row unit]
        if not np.isfinite(scaled).all() or not np.isfinite(row_scale).all():
            raise MetabolicNumericalError('Pathway LP row scaling overflowed; change numerical coordinates.')
        row_scale[row_scale == 0.] = 1.  # [-], identity for an all-zero row
        scaled_rows.append((scaled / row_scale[:, None], rhs / row_scale))
    cost = np.asarray(c) * coordinate  # [objective]
    nonzero_cost = abs(cost[cost != 0.])  # [objective]
    cost_scale = np.min(nonzero_cost) if nonzero_cost.size else 1.  # [objective]
    scaled_bounds = [(None if lo is None else lo / scale,  # [-]
                      None if hi is None else hi / scale)
                     for (lo, hi), scale in zip(bounds, coordinate)]
    result = linprog(cost / cost_scale, A_ub=scaled_rows[0][0], b_ub=scaled_rows[0][1],
                     A_eq=scaled_rows[1][0], b_eq=scaled_rows[1][1], bounds=scaled_bounds,
                     method=method, options=options)
    # A nonzero optimal dual multiplier fixes its row throughout the optimal
    # face. Full rank of those rows certifies a singleton; merely active rows
    # at one vertex would not establish uniqueness. The 1e-8 margin [-] is the
    # existing audit budget, larger than the configured dual solver tolerance.
    result.unique_face = False
    if result.success:
        fixed_rows = []
        if A_eq is not None:
            fixed_rows.extend(scaled_rows[1][0])
        if A_ub is not None:
            nonzero_duals = abs(result.ineqlin.marginals) > DUAL_ZERO_TOLERANCE
            fixed_rows.extend(scaled_rows[0][0][nonzero_duals])
        fixed_coordinates = ((abs(result.lower.marginals) > DUAL_ZERO_TOLERANCE)
                             | (abs(result.upper.marginals) > DUAL_ZERO_TOLERANCE))
        fixed_rows.extend(np.eye(len(c))[fixed_coordinates])
        result.unique_face = bool(fixed_rows and np.linalg.matrix_rank(fixed_rows) == len(c))
    if result.x is not None:
        result.x = result.x * coordinate  # [declared flux units]
    return result


def _check_flux_constraints(flux, lower, upper, matrix, capacity):
    """Audit original-unit bounds and rows without a physical tolerance floor.

    Parameters
    ----------
    flux, lower, upper : ndarray
        Candidate and coordinate bounds [flux unit].
    matrix, capacity : ndarray or None
        Original inequality coefficients and right sides in each row's unit.

    Raises
    ------
    MetabolicNumericalError
        A candidate violates the relative 1e-8 feasibility budget, or its
        original-unit residual or absolute contribution scale is nonfinite.
    """
    lower_scale = np.maximum(abs(flux), abs(lower))  # [flux unit]
    upper_scale = np.maximum(abs(flux), abs(upper))  # [flux unit]
    invalid = (not np.isfinite(flux).all()
               or np.any(lower - flux > FLUX_AUDIT_TOLERANCE * lower_scale)
               or np.any(flux - upper > FLUX_AUDIT_TOLERANCE * upper_scale))
    if matrix is not None:
        residual = matrix @ flux - capacity  # [row unit]
        scale = abs(matrix) @ abs(flux) + abs(capacity)  # [row unit]
        invalid = (invalid or not np.isfinite(residual).all() or not np.isfinite(scale).all()
                   or np.any(residual > FLUX_AUDIT_TOLERANCE * scale))
    if invalid:
        raise MetabolicNumericalError('Returned pathway flux violates original-unit constraints.')


# Validate and freeze input arrays before constructing model declarations.
def _identifier_tuple(values, name: str) -> tuple:
    """Freeze an ordered collection without splitting a single identifier.

    Parameters
    ----------
    values : iterable
        State or pathway identifiers.
    name : str
        Declaration field.

    Returns
    -------
    tuple
        Identifiers in the supplied order.

    Raises
    ------
    ValueError
        The field is scalar, unordered or contains a blank or non-string name.
    """
    if isinstance(values, (str, bytes, Mapping, set, frozenset)) or not hasattr(values, '__iter__'):
        raise ValueError(f"{name} must be an ordered collection of identifiers.")
    names = tuple(values)
    if any(not isinstance(item, str) or not item.strip() for item in names):
        raise ValueError(f"{name} must contain nonblank string identifiers.")
    return names


def _check_real_values(values, name: str) -> None:
    """Reject Boolean and complex values before conversion to real numbers.

    Parameters
    ----------
    values : scalar or array_like
        Raw values in the caller's declared units.
    name : str
        Field name for the error.

    Raises
    ------
    ValueError
        A quantity is Boolean or complex.
    """
    if isinstance(values, np.ndarray) and values.dtype.kind in 'iuf':
        return
    if any(isinstance(item, (bool, np.bool_, complex, np.complexfloating))
           for item in np.asarray(values, dtype=object).flat):
        raise ValueError(f"{name} must contain real numbers without booleans or complex values.")


def _readonly_array(values, name: str, shape: tuple) -> np.ndarray:
    """Validate and freeze a vector or matrix in its declared coordinates.

    Parameters
    ----------
    values : array_like
        Numeric values in the field's declared units.
    name : str
        Field label for validation errors.
    shape : tuple of int
        Required vector length or matrix dimensions in declaration order.

    Returns
    -------
    ndarray
        Independent, read-only float array of the requested shape and units.

    Raises
    ------
    ValueError
        Values are boolean, nonfinite or inconsistent with the declared shape.
    """
    _check_real_values(values, name)
    result = np.asarray(values, dtype=float)  # [field-specific units, unchanged]
    if result.ndim != len(shape) or not np.all(np.isfinite(result)):
        kind = "one-dimensional sequence" if len(shape) == 1 else "two-dimensional array"
        raise ValueError(f"{name} must be a finite {kind}.")
    if result.shape != shape:
        if len(shape) == 1:
            raise ValueError(f"{name} must contain {shape[0]} values; got {len(result)}.")
        raise ValueError(f"{name} must have shape {shape}; got {result.shape}.")
    result = result.copy()
    result.setflags(write=False)
    return result


# Declare the input-defined pathway model and its immutable outputs.
@dataclass(frozen=True)
class PathwayModelDefinition:
    """Describe a dimension-independent extracellular pathway optimization.

    The LP maximizes ``objective_coefficients @ v`` over nonnegative pathway
    activities ``v`` [flux unit], subject to uptake capacities on
    ``-exchange_matrix[species] @ v`` and depletion rules.

    Attributes
    ----------
    state_ids : tuple of str
        Extracellular species, in matrix row order.
    pathway_ids : tuple of str
        Pathways, in matrix column order.
    exchange_matrix : ndarray, shape (n_states, n_pathways)
        Species exchange per unit pathway activity [-]; positive is secretion.
    growth_coefficients : ndarray, shape (n_pathways,)
        Specific growth per unit activity [1/flux time per flux unit].
    objective_coefficients : ndarray, shape (n_pathways,)
        Linear objective weights [-].
    parameters : Mapping[str, float]
        Named kinetic parameters in their declared units.
    uptake_constraints : tuple of Mapping
        ``constant``, ``monod``, ``transfer-cap`` or ``provider`` capacities.
    pathway_bound_rules : tuple of Mapping
        ``disable-at-depletion`` rules.
    depletion_tolerance : float
        Concentration at or below which a species counts as depleted for
        Monod uptake and bound rules [mol/m3]. The default 1e-8 mol/m3 is
        a configurable depletion-model threshold, not a general floating-point
        roundoff bound. Select it for the represented concentration scale.
    problem_name : str
        Label used in errors.
    secondary_optimization : Mapping, optional
        ``scaled-minimum-norm`` tie-break with positive ``reference_scales``
        [flux unit] for every pathway.

    Raises
    ------
    ValueError
        Identifiers, arrays, parameters, tolerance, rules or the secondary
        policy are invalid.
    """

    state_ids: tuple
    pathway_ids: tuple
    exchange_matrix: FloatArray
    growth_coefficients: FloatArray
    objective_coefficients: FloatArray
    parameters: Mapping[str, float] = field(default_factory=dict)
    uptake_constraints: tuple = ()
    pathway_bound_rules: tuple = ()
    depletion_tolerance: float = 1.0e-8  # [mol/m3]
    problem_name: str = "configured pathway optimization"
    secondary_optimization: Optional[Mapping] = None

    def __post_init__(self):
        """Validate and freeze the declaration.

        Raises
        ------
        ValueError
            Identifiers are empty or repeated; arrays are nonfinite or misshaped;
            parameters, tolerance or problem name are invalid; the secondary policy
            is malformed; or a rule references unknown names.
        """
        states = _identifier_tuple(self.state_ids, "state_ids")
        pathways = _identifier_tuple(self.pathway_ids, "pathway_ids")
        if not states or len(states) != len(set(states)):
            raise ValueError("state_ids must be unique nonempty identifiers.")
        if not pathways or len(pathways) != len(set(pathways)):
            raise ValueError("pathway_ids must be unique nonempty identifiers.")
        matrix = _readonly_array(  # [state source unit/pathway flux unit]
            self.exchange_matrix, "exchange_matrix", (len(states), len(pathways))
        )
        growth = _readonly_array(  # [growth units per pathway flux unit]
            self.growth_coefficients, "growth_coefficients", (len(pathways),)
        )
        objective = _readonly_array(  # [-]
            self.objective_coefficients, "objective_coefficients", (len(pathways),)
        )
        if not isinstance(self.parameters, Mapping):
            raise ValueError("parameters must be a mapping.")
        _identifier_tuple(self.parameters.keys(), "parameters")
        _check_real_values(list(self.parameters.values()), "parameters")
        _check_real_values(self.depletion_tolerance, "depletion_tolerance")
        parameters = {key: float(value) for key, value in self.parameters.items()}  # [declared parameter units]
        if not np.isfinite(list(parameters.values())).all():
            raise ValueError("parameters must contain named finite values.")
        tolerance = float(self.depletion_tolerance)  # [mol/m3]
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("depletion_tolerance must be finite and nonnegative.")
        if not isinstance(self.problem_name, str) or not self.problem_name.strip():
            raise ValueError("problem_name must be a nonempty string.")
        object.__setattr__(self, "state_ids", states)
        object.__setattr__(self, "pathway_ids", pathways)
        object.__setattr__(self, "exchange_matrix", matrix)
        object.__setattr__(self, "growth_coefficients", growth)
        object.__setattr__(self, "objective_coefficients", objective)
        object.__setattr__(self, "parameters", MappingProxyType(parameters))
        object.__setattr__(self, "uptake_constraints", tuple(
            MappingProxyType(dict(item)) for item in self.uptake_constraints
        ))
        object.__setattr__(self, "pathway_bound_rules", tuple(
            MappingProxyType(dict(item, pathways=_identifier_tuple(item.get("pathways", ()), "pathways")))
            for item in self.pathway_bound_rules
        ))
        secondary = self.secondary_optimization
        if secondary is not None:
            if (not isinstance(secondary, Mapping)
                    or set(secondary) != {'policy', 'reference_scales'}
                    or secondary['policy'] != 'scaled-minimum-norm'):
                raise ValueError('secondary_optimization requires scaled-minimum-norm and reference_scales')
            scales = secondary['reference_scales']
            if not isinstance(scales, Mapping) or set(scales) != set(pathways):
                raise ValueError('reference_scales must name every pathway exactly once')
            if any(isinstance(v, bool) or not isinstance(v, Real)
                   or not np.isfinite(v) or v <= 0. for v in scales.values()):
                raise ValueError('reference_scales must be finite positive numbers')
            object.__setattr__(self, 'secondary_optimization', MappingProxyType(dict(
                policy=secondary['policy'], reference_scales=MappingProxyType(dict(scales)))))
        self._validate_rules()

    def _validate_rules(self):
        """Validate all rule references and registered mathematical forms.

        Raises
        ------
        ValueError
            A rule has an unknown type or reference, missing or extra fields,
            or a parameter outside its uptake law’s physical domain.
        """
        state_set = set(self.state_ids)
        pathway_set = set(self.pathway_ids)
        parameter_set = set(self.parameters)
        uptake_types = {"constant", "monod", "transfer-cap", "provider"}
        identifiers = tuple(rule.get("identifier") for rule in self.uptake_constraints)
        if any(not isinstance(item, str) or not item.strip() for item in identifiers) or len(
            identifiers
        ) != len(set(identifiers)):
            raise ValueError("uptake constraint identifiers must be unique nonempty strings.")
        for rule in self.uptake_constraints:
            required = {"identifier", "type", "species"}
            if not required <= set(rule) or rule["type"] not in uptake_types:
                raise ValueError(f"invalid uptake constraint declaration: {dict(rule)!r}")
            if rule["species"] not in state_set:
                raise ValueError(
                    "uptake constraint references unknown state "
                    f"{rule['species']!r}."
                )
            if rule['type'] == 'provider':
                if set(rule) != required | {'output'} or not isinstance(rule['output'], str) or not rule['output'].strip():
                    raise ValueError('provider uptake requires a named output')
                continue
            parameter_fields = {
                "constant": ("maximum_parameter",),
                "monod": ("maximum_parameter", "half_saturation_parameter"),
                "transfer-cap": (
                    "maximum_parameter", "mass_transfer_parameter", "saturation_parameter",
                ),
            }[rule["type"]]
            allowed = required | set(parameter_fields)
            if set(rule) != allowed:
                raise ValueError(
                    f"uptake constraint fields mismatch for {rule['type']!r}."
                )
            missing = [
                field
                for field in parameter_fields
                if rule.get(field) not in parameter_set
            ]
            if missing:
                raise ValueError(f"uptake constraint has unknown parameter references: {missing}")
            maximum = self.parameters[rule["maximum_parameter"]]  # [flux unit]
            if rule["type"] == "constant" and maximum < 0.:
                raise ValueError("constant uptake capacity must be nonnegative")
            if rule["type"] == "monod":
                if maximum <= 0. or self.parameters[rule["half_saturation_parameter"]] <= 0.:
                    raise ValueError("Monod parameters must be positive.")
            if rule["type"] == "transfer-cap":
                if (maximum <= 0. or self.parameters[rule["mass_transfer_parameter"]] < 0.
                        or self.parameters[rule["saturation_parameter"]] < 0.):
                    raise ValueError("transfer-cap parameters have invalid signs.")
        for rule in self.pathway_bound_rules:
            if (
                set(rule) != {"type", "species", "pathways"}
                or rule.get("type") != "disable-at-depletion"
            ):
                raise ValueError(f"unknown pathway bound rule {rule.get('type')!r}.")
            if rule.get("species") not in state_set:
                raise ValueError("pathway bound rule references an unknown state.")
            selected = rule["pathways"]
            if not selected or not set(selected) <= pathway_set:
                raise ValueError("pathway bound rule references unknown pathways.")

    @classmethod
    def from_mapping(cls, payload):
        """Construct a definition from a JSON-compatible model declaration.

        Parameters
        ----------
        payload : Mapping
            Field values keyed by dataclass field name; every field except
            ``secondary_optimization`` is required.

        Returns
        -------
        PathwayModelDefinition
            Validated immutable definition.

        Raises
        ------
        ValueError
            Required fields are missing or unknown fields are present.
        """
        required = {
            "state_ids", "pathway_ids", "exchange_matrix", "growth_coefficients",
            "objective_coefficients", "parameters", "uptake_constraints",
            "pathway_bound_rules", "depletion_tolerance", "problem_name",
        }
        allowed = required | {'secondary_optimization'}
        if not required <= set(payload) or set(payload) - allowed:
            raise ValueError(
                "pathway model fields mismatch; "
                f"missing={sorted(required - set(payload))}, "
                f"unknown={sorted(set(payload) - allowed)}"
            )
        return cls(**payload)


@dataclass(frozen=True)
class PathwayOptimizationResult(FluxSolution):
    """Represent one optimized pathway allocation and its audited bounds.

    Attributes
    ----------
    extracellular_rates : ndarray, shape (n_states,)
        ``exchange_matrix @ fluxes`` [flux unit], before exchange scaling.
    constraint_limits : Mapping[str, float]
        Evaluated uptake capacity per constraint identifier [flux unit].
    source_intervals : Mapping[str, tuple], optional
        Primary-optimal ranges: ``exchange:<species>`` in the same
        units as extracellular_rates and ``growth`` in the growth-rate basis.
        None means not assessed; infinite endpoints indicate an unbounded range.
    """

    extracellular_rates: FloatArray = None  # [declared flux units]
    constraint_limits: Mapping[str, float] = field(default_factory=dict)
    source_intervals: Mapping = None

    def diagnostics(self):
        """Include available primary-face observable ranges in the existing closure report.

        Returns
        -------
        dict
            Existing numerical evidence and, when assessed, source intervals
            in the extracellular/growth bases documented by this result.
        """
        report = super().diagnostics()
        if self.source_intervals is not None:
            report['source_intervals'] = dict(self.source_intervals)
        return report

    @property
    def status(self):
        """Return the HiGHS status code of the primary solve.

        Returns
        -------
        int
            SciPy ``linprog`` status (0 means optimal).
        """
        return self.solver_status

    @property
    def message(self):
        """Return the solver message.

        Returns
        -------
        str
            Primary or secondary solver message.
        """
        return self.solver_message
# Evaluate the explicitly selected secondary minimum-norm objective.
def _finite_score(coefficients: np.ndarray, fluxes: np.ndarray) -> float:
    """Evaluate a scalar output at a bounded solution.

    Parameters
    ----------
    coefficients : ndarray
        Output weights [output unit/flux unit], in pathway order.
    fluxes : ndarray
        Pathway activities [flux unit] in the same order.

    Returns
    -------
    float
        Weighted sum [declared output unit].

    Raises
    ------
    MetabolicNumericalError
        A finite solution yields a nonfinite output.
    """
    with np.errstate(over='ignore', invalid='ignore'):
        value = float(coefficients @ fluxes)  # [declared output unit]
    if not np.isfinite(value):
        raise MetabolicNumericalError('Pathway solution produced a nonfinite output.')
    return value


def _squared_norm(z: np.ndarray) -> float:
    """Evaluate the selected minimum-norm secondary objective.

    Parameters
    ----------
    z : ndarray
        Normalized optimizer coordinates [-], in the unchanged free/tangent-coordinate order.

    Returns
    -------
    float
        Squared normalized flux norm [-].
    """
    return float(z @ z)


def _squared_norm_gradient(z: np.ndarray) -> np.ndarray:
    """Differentiate the selected minimum-norm secondary objective.

    Parameters
    ----------
    z : ndarray
        Normalized optimizer coordinates [-], in the unchanged free/tangent-coordinate order.

    Returns
    -------
    ndarray
        Derivative in normalized flux-coordinate order [-].
    """
    return 2.0 * z


def _monod_rate(concentration: float, half: float, maximum: float = 1.) -> float:
    """Evaluate maximum S / (K + S) without overflowing the sum or product.

    Parameters
    ----------
    concentration, half : float
        Nonnegative S and positive K on the same concentration basis.
    maximum : float, optional
        Limiting rate [declared rate unit], or unity for the saturation fraction [-].

    Returns
    -------
    float
        Rate in the units of maximum, zero at depletion.
    """
    if concentration <= 0.:
        return 0.
    ratio = float(half) / float(concentration)  # [-]
    if np.isfinite(ratio):
        return maximum / (1. + ratio)
    # K/S overflow implies S < 1 and K + S rounds to K.
    return maximum * concentration / half


# Solve the configured primary problem and qualify secondary choices.
class ConfiguredPathwayModel:
    """Solve an arbitrary input-declared pathway LP without biological identities.

    Parameters
    ----------
    definition : PathwayModelDefinition
        Validated pathway declaration.
    exchange_scale : float, optional
        Conversion from pathway flux units to mol/(kgDW time) [-]. Default 1.0.
    """

    def __init__(self, definition: PathwayModelDefinition, *, exchange_scale=1.):
        """Store the definition and the exchange scale.

        Parameters
        ----------
        definition : PathwayModelDefinition
            Validated pathway declaration.
        exchange_scale : float, optional
            Pathway flux to mol/(kgDW time) conversion. Default 1.0.

        Raises
        ------
        ValueError
            ``exchange_scale`` is not finite and positive.
        """
        self.definition = definition
        self.state_names = definition.state_ids
        self.pathway_ids = definition.pathway_ids
        self.source_matrix = definition.exchange_matrix
        self.growth_coefficients = definition.growth_coefficients  # [growth units per pathway flux unit]
        self.depletion_tolerance = definition.depletion_tolerance  # [mol/m3]
        _check_real_values(exchange_scale, "exchange_scale")
        if not np.isfinite(exchange_scale) or exchange_scale <= 0.:
            raise ValueError('exchange_scale must be finite and positive')
        self.exchange_scale = float(exchange_scale)  # [mol/(kgDW time) per declared flux unit]

    def _limit(self, rule, concentrations, biomass):
        """Evaluate one registered uptake-capacity equation.

        Parameters
        ----------
        rule : Mapping
            ``constant``, ``monod`` or ``transfer-cap`` uptake declaration.
        concentrations : Mapping[str, float]
            Species concentrations [mol/m3].
        biomass : float
            Biomass concentration [kgDW/m3].

        Returns
        -------
        float
            Uptake capacity [flux unit]: ``q_max``; ``q_max S / (K + S)`` (zero at
            or below the depletion tolerance); or ``min(q_max, kLa C_sat / (X
            exchange_scale))`` for transfer caps.

        Raises
        ------
        ValueError
            Biomass is not positive for a transfer cap.
        """
        parameters = self.definition.parameters
        concentration = float(concentrations[rule["species"]])  # [mol/m3]
        # Inventory constraints account for stocks and actual reactor supply;
        # only concentration-dependent kinetics vanish at zero concentration.
        concentration = max(concentration, 0.0)  # [mol/m3]
        maximum = parameters[rule["maximum_parameter"]]  # [declared flux units]
        if rule["type"] == "constant":
            return maximum
        if rule["type"] == "monod":
            half = parameters[rule["half_saturation_parameter"]]  # [mol/m3]
            if concentration <= self.depletion_tolerance:
                return 0.0
            return _monod_rate(concentration, half, maximum)
        if biomass <= 0.0:
            raise ValueError("transfer-cap uptake requires positive biomass concentration.")
        mass_transfer = parameters[rule["mass_transfer_parameter"]]  # [1/declared flux time unit]
        saturation = parameters[rule["saturation_parameter"]]  # [mol/m3]
        return min(maximum, mass_transfer * saturation / biomass / self.exchange_scale)

    # Solve the declared primary pathway objective.
    def solve_fluxes(self, concentrations, biomass=None, *, availability=None, uptake_limits=None,
                     source_ranges: bool = False):
        """Maximize the declared objective under configured uptake and pathway bounds.

        Parameters
        ----------
        concentrations : Mapping[str, float] or array_like
            Species concentrations [mol/m3], by name or in ``state_ids`` order.
        biomass : float
            Biomass concentration [kgDW/m3].
        availability : LinearInventoryAvailability, optional
            Inventory constraint, added through its linear relaxation. Without it,
            exhausted pools (concentration <= 0) cannot supply flux.
        uptake_limits : Mapping[str, float], optional
            Provider capacities [flux unit] for every ``provider`` rule output.
        source_ranges : bool, optional
            Evaluate source ranges on the primary optimal face, before the
            secondary selection. Affine problems always report these ranges so that
            default numerical tie-breaking cannot conceal output ambiguity.
            Only affine availability is supported for this LP diagnostic.

        Returns
        -------
        PathwayOptimizationResult
            Deterministic optimal fluxes, growth rate, rates and audit fields.

        Raises
        ------
        ValueError
            Inputs are misaligned, Boolean, nonfinite or negative where forbidden.
        MetabolicInfeasibleError
            The LP is infeasible.
        MetabolicNumericalError
            HiGHS fails, the tie-break fails, or a bounded output is nonfinite, or the
            returned fluxes violate the constraints by more than 1e-8.

        Notes
        -----
        HiGHS feasibility tolerances are set to 1e-9, one order tighter than the
        1e-8 audit tolerance, so that a solved vector passes the audit. Ties are
        broken lexicographically by pathway identifier (each pathway minimized in
        turn on the optimal face), or by the declared scaled minimum norm.
        When positive optimal dual multipliers certify a unique primary flux,
        lexicographic solves are unnecessary and the audited primary witness is
        retained. An explicitly requested minimum-norm policy still runs.
        Reported ambiguity includes objectives indistinguishable within solver
        tolerances. It does not establish an exact mathematical tie.
        Fixed fluxes retain their solved values: a small pathway coordinate can
        carry a significant physical rate when its exchange coefficients are large.
        """
        if not isinstance(source_ranges, bool):
            raise ValueError('source_ranges must be a boolean')
        if source_ranges and hasattr(availability, 'step_day'):
            raise ValueError('source ranges require affine availability, not a nonlinear relaxation')
        if isinstance(concentrations, Mapping):
            if set(concentrations) != set(self.state_names):
                raise ValueError("concentration identifiers must exactly match state_ids.")
            _check_real_values(list(concentrations.values()), "concentrations")
            state = {name: float(concentrations[name]) for name in self.state_names}  # [mol/m3]
        else:
            values = _readonly_array(  # [declared state concentration units]
                concentrations, "concentrations", (len(self.state_names),)
            )
            state = dict(zip(self.state_names, values))
        if not np.isfinite(list(state.values())).all():
            raise ValueError("concentrations must be finite.")
        _check_real_values(biomass, "biomass")
        biomass_value = float(biomass) if biomass is not None else np.nan  # [kgDW/m3]
        if not np.isfinite(biomass_value) or biomass_value <= 0.0:
            raise ValueError("biomass must be finite and positive.")

        rows = []
        limits = []
        named_limits = {}
        state_index = {name: index for index, name in enumerate(self.state_names)}
        expected = {r['output'] for r in self.definition.uptake_constraints if r['type'] == 'provider'}
        supplied = dict(uptake_limits or {})
        _check_real_values(list(supplied.values()), "uptake_limits")
        if set(supplied) != expected or any(not np.isfinite(v) or v < 0. for v in supplied.values()):
            raise ValueError('provider uptake limits must match declared outputs and be finite nonnegative capacities')
        for rule in self.definition.uptake_constraints:
            limit = (supplied[rule['output']] if rule['type'] == 'provider'  # [declared constraint rate units]
                     else self._limit(rule, state, biomass_value))
            rows.append(-self.source_matrix[state_index[rule["species"]], :])
            limits.append(limit)
            named_limits[rule["identifier"]] = float(limit)  # [declared constraint rate units]

        if availability is None:
            # Without a reactor supply map, exhausted pools cannot supply flux.
            for name, concentration in state.items():
                if concentration <= 0.:
                    rows.append(-self.source_matrix[state_index[name]])
                    limits.append(0.)
        else:
            matrix, capacity = availability.linear_relaxation(None, None)
            rows.extend(matrix)
            limits.extend(capacity)

        lower = np.zeros(len(self.pathway_ids), dtype=float)  # [declared pathway flux units]
        upper = np.full(len(self.pathway_ids), np.inf, dtype=float)
        pathway_index = {name: index for index, name in enumerate(self.pathway_ids)}
        for rule in self.definition.pathway_bound_rules:
            if state[rule["species"]] <= self.depletion_tolerance:
                for pathway in rule["pathways"]:
                    upper[pathway_index[pathway]] = 0.0  # [declared pathway flux units]
        bounds = tuple(  # [declared pathway flux units]
            (float(lo), None if np.isinf(hi) else float(hi))
            for lo, hi in zip(lower, upper)
        )
        a_ub = np.asarray(rows, dtype=float) if rows else None
        b_ub = np.asarray(limits, dtype=float) if limits else None
        # Solve more accurately than the final 1e-8 feasibility audit, including
        # each secondary solve that fixes an optimal pathway allocation.
        nonzero_objective = abs(self.definition.objective_coefficients[self.definition.objective_coefficients != 0.])  # [objective/flux]
        # Preserve every nonzero objective coefficient above the solver's absolute
        # cost tolerance; scaling by the largest can erase a smaller physical term.
        objective_scale = np.min(nonzero_objective) if nonzero_objective.size else 0.  # [objective/flux]
        objective_row = self.definition.objective_coefficients / (objective_scale or 1.)  # [-]
        result = _scaled_linprog(
            c=-objective_row,
            A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs", options=LP_OPTIONS,
        )
        if not result.success:
            if result.status == 2:
                raise MetabolicInfeasibleError(
                    result.message, network_id=self.definition.problem_name,
                    lower_bounds=lower, upper_bounds=upper, status=result.status,
                    environment_context=state)
            raise MetabolicNumericalError(
                f"Pathway LP failed for {self.definition.problem_name}: "
                f"status={result.status}, message={result.message}"
            )

        _check_flux_constraints(result.x, lower, upper, a_ub, b_ub)
        optimum = _finite_score(self.definition.objective_coefficients, result.x)  # [objective units]
        normalized_optimum = _finite_score(objective_row, result.x)  # [flux unit]
        equality = objective_row[None, :] if objective_scale else None  # [-]
        equality_rhs = np.array([normalized_optimum]) if objective_scale else None  # [flux unit]
        deterministic_bounds = list(bounds)  # [declared pathway flux units]
        deterministic_result = result
        secondary_value = None
        policy = 'highs:pathway-lp:lexicographic-id'
        indices = sorted(range(len(self.pathway_ids)), key=self.pathway_ids.__getitem__)
        if self.definition.secondary_optimization is not None:
            deterministic_result, secondary_value = self._minimum_norm(
                result.x, optimum, a_ub, b_ub, lower, upper)
            policy = 'highs:pathway-lp:scaled-minimum-norm'
            indices = ()
        # Positive optimal dual multipliers already certify a singleton face.
        # Re-fixing its floating-point coordinates adds no selection and can
        # make redundant exact equalities numerically inconsistent.
        if result.unique_face:
            indices = ()
        for index in indices:
            pathway = self.pathway_ids[index]
            objective = np.zeros(len(self.pathway_ids), dtype=float)  # [-]
            objective[index] = 1.0  # [-]
            deterministic_result = _scaled_linprog(
                c=objective, A_ub=a_ub, b_ub=b_ub,
                A_eq=equality, b_eq=equality_rhs, bounds=deterministic_bounds, method="highs",
                options=LP_OPTIONS,
            )
            if not deterministic_result.success:
                raise MetabolicNumericalError(f"Pathway LP tie-break failed for {pathway!r}.")
            self._check_primary_face(deterministic_result.x, objective_row, normalized_optimum)
            fixed = float(deterministic_result.x[index])  # [declared pathway flux units]
            deterministic_bounds[index] = (fixed, fixed)  # [declared pathway flux units]

        fluxes = _readonly_array(  # [declared pathway flux units]
            deterministic_result.x, "optimized fluxes", (len(self.pathway_ids),)
        )
        self._check_primary_face(fluxes, objective_row, normalized_optimum)
        _check_flux_constraints(fluxes, lower, upper, a_ub, b_ub)
        rates = _readonly_array(  # [declared flux units]
            self.source_matrix @ fluxes, "extracellular rates", (len(self.state_names),)
        )
        lower.setflags(write=False)
        upper.setflags(write=False)
        if not source_ranges and result.unique_face:
            source_values = dict(zip(('exchange:' + name for name in self.state_names),
                                     self.source_matrix @ result.x))
            source_values['growth'] = _finite_score(self.growth_coefficients, result.x)  # [declared specific-growth units]
            intervals = MappingProxyType({name: (float(value), float(value))
                                          for name, value in source_values.items()})
        else:
            intervals = (self._source_ranges(a_ub, b_ub, bounds, equality, equality_rhs,
                                            objective_row, normalized_optimum, LP_OPTIONS)
                         if source_ranges or not hasattr(availability, "step_day") else None)
        if intervals is not None:
            ambiguous = tuple(name for name, (low, high) in intervals.items()
                              if not np.isfinite([low, high]).all()
                              or high - low > FLUX_AUDIT_TOLERANCE * max(abs(low), abs(high)))
            if ambiguous and self.definition.secondary_optimization is None:
                warnings.warn("The primary pathway optimum has ambiguous biological outputs within solver tolerances: "
                              + ", ".join(ambiguous)
                              + "; lexicographic selection is numerical, not a biological prediction.",
                              UserWarning, stacklevel=2)
        return PathwayOptimizationResult(
            reaction_ids=self.pathway_ids, fluxes=fluxes,
            primary_objective=_finite_score(self.definition.objective_coefficients, fluxes),
            secondary_objective=secondary_value, growth_rate=_finite_score(self.growth_coefficients, fluxes),
            lower_bounds=lower, upper_bounds=upper,
            active_lower=tuple(name for name, value in zip(self.pathway_ids, fluxes) if value == 0.),
            active_upper=tuple(name for name, value, bound in zip(self.pathway_ids, fluxes, upper)
                               if np.isfinite(bound) and abs(value - bound) <= FLUX_AUDIT_TOLERANCE * max(abs(value), abs(bound))),
            mass_balance_residual_inf=None,
            bound_violation_inf=float(max(0., np.max(lower - fluxes), np.max(fluxes - upper),
                                          np.max(a_ub @ fluxes - b_ub) if a_ub is not None else 0.)),
            primal_status='optimal', solver_status=int(result.status),
            solver_message=str(result.message if secondary_value is None
                               else deterministic_result.message), closure_policy_id=policy,
            cache_hit=False, extracellular_rates=rates, constraint_limits=MappingProxyType(named_limits),
            source_intervals=intervals,
            inventory_violation_inf=(None if availability is None else
                                     float(max(0., -np.min(availability.residual(fluxes))))),
        )

    # Audit the unchanged primary-optimal face before selecting a secondary result.
    @staticmethod
    def _check_primary_face(fluxes, objective, optimum):
        """Reject a secondary point that loses the scaled primary optimum.

        Parameters
        ----------
        fluxes : ndarray
            Candidate [flux unit].
        objective : ndarray
            Objective normalized by its smallest nonzero coefficient [-].
        optimum : float
            Primary value in the normalized basis [flux unit].

        Raises
        ------
        MetabolicNumericalError
            Relative optimal-face error exceeds the existing 1e-8 audit budget,
            or the objective value or its absolute scale is nonfinite. No
            unit-sized floor is used: tiny primary values remain meaningful.
        """
        value = float(objective @ fluxes)  # [flux unit]
        scale = max(abs(optimum), float(abs(objective) @ abs(fluxes)))  # [flux unit]
        if not np.isfinite(value) or not np.isfinite(scale) or abs(value - optimum) > FLUX_AUDIT_TOLERANCE * scale:
            raise MetabolicNumericalError('Pathway secondary solve changed the primary optimum.')

    def _source_ranges(self, matrix, capacity, bounds, equality, rhs, objective, optimum, options):
        """Bound each observable source on the certified primary LP face.

        Parameters
        ----------
        matrix, capacity : ndarray or None
            Uptake rows [-] and capacities [flux unit].
        bounds : sequence
            Pathway bounds [flux unit].
        equality, rhs : ndarray or None
            Scaled primary row [-] and optimum [flux unit].
        objective : ndarray
            Normalized primary coefficients [-].
        optimum : float
            Normalized primary optimum [flux unit].
        options : dict
            Existing HiGHS numerical settings.

        Returns
        -------
        Mapping
            Source intervals in extracellular/growth units; not a biological
            uncertainty distribution. Unbounded endpoints are infinite.

        Raises
        ------
        MetabolicNumericalError
            A diagnostic solve fails or does not retain the primary optimum.
        """
        rows = dict(zip(('exchange:' + name for name in self.state_names), self.source_matrix))
        rows['growth'] = self.growth_coefficients  # [growth units per pathway flux unit]
        intervals = {}
        for name, row in rows.items():
            nonzero_row = abs(row[row != 0.])  # [source/flux]
            row_scale = np.min(nonzero_row) if nonzero_row.size else 0.  # [source/flux]
            endpoints = []
            for sign in (1., -1.):
                solved = _scaled_linprog(sign * row / (row_scale or 1.), A_ub=matrix, b_ub=capacity,
                                 A_eq=equality, b_eq=rhs, bounds=bounds, method='highs', options=options)
                if solved.status == 3:
                    endpoints.append(-sign * np.inf)
                    continue
                if not solved.success:
                    raise MetabolicNumericalError(f'Source range failed for {name}: {solved.message}')
                self._check_primary_face(solved.x, objective, optimum)
                lower = np.array([pair[0] for pair in bounds])  # [flux unit]
                upper = np.array([np.inf if pair[1] is None else pair[1] for pair in bounds])  # [flux unit]
                _check_flux_constraints(solved.x, lower, upper, matrix, capacity)
                endpoints.append(_finite_score(row, solved.x))  # [reported source unit]
            intervals[name] = tuple(endpoints)
        return MappingProxyType(intervals)

    # Select and qualify the requested secondary minimum-norm solution.
    def _minimum_norm(self, initial, optimum, matrix, capacity, lower, upper):
        """Minimize declared squared normalized flux on the primary optimal face.

        Parameters
        ----------
        initial : ndarray, shape (n_pathways,)
            Primary optimal fluxes [flux unit].
        optimum : float
            Primary objective value [-].
        matrix : ndarray or None
            Inequality matrix ``A`` of ``A v <= b``.
        capacity : ndarray or None
            Inequality right-hand side ``b``.
        lower, upper : ndarray, shape (n_pathways,)
            Flux bounds [flux unit].

        Returns
        -------
        tuple
            ``(result, secondary_value)``: SciPy result with ``x`` in flux units,
            and ``-sum((v / scale)^2)`` [-] in maximization convention.

        Raises
        ------
        MetabolicNumericalError
            SLSQP fails, or its point fails feasibility (1e-8) or the first-order
            optimality certificate.

        Notes
        -----
        A supporting LP checks that ``2 z . (z - z*) <= 1e-7 max(1, z . z)``, a
        first-order optimality test for this convex quadratic program.
        """
        declared = self.definition.secondary_optimization['reference_scales']
        scales = np.array([declared[name] for name in self.pathway_ids], dtype=float)  # [declared pathway flux units]
        # A common coordinate factor improves conditioning without changing the minimizer.
        coordinates = scales * (np.max(abs(initial / scales)) or 1.)  # [declared pathway flux units]
        objective = self.definition.objective_coefficients * coordinates  # [objective units per normalized coordinate]
        norm = np.max(abs(objective))  # [objective units]
        equality = (objective / norm)[None, :] if norm else None
        rhs = np.array([optimum / norm]) if norm else None
        constraints = []
        if equality is not None:
            constraints.append(LinearConstraint(equality, rhs, rhs))
        inequality = None
        if matrix is not None:
            inequality = matrix * coordinates  # [inequality row units]
            row_scale = np.maximum(np.max(abs(inequality), axis=1), abs(capacity))  # [inequality row units]
            row_scale[row_scale == 0.] = 1.  # [same row scale; zero row uses a unit denominator]
            inequality = inequality / row_scale[:, None]  # [-]
            capacity = capacity / row_scale  # [-]
            selected = np.ones(len(capacity), dtype=bool)
            if equality is not None:
                # An inequality parallel to the fixed objective is constant on
                # the optimal face; duplicating it can stall SLSQP at a vertex.
                projection = (inequality @ equality[0]) / (equality[0] @ equality[0])  # [-]
                remainder = inequality - projection[:, None] * equality  # [-]
                selected = np.max(abs(remainder), axis=1) > (
                    32 * np.finfo(float).eps * np.max(abs(inequality), axis=1))
            if selected.any():
                constraints.append(LinearConstraint(inequality[selected], -np.inf, capacity[selected]))
        bounds = list(zip(lower / coordinates, upper / coordinates))  # [-]
        result = minimize(_squared_norm, initial / coordinates,
                          jac=_squared_norm_gradient, bounds=bounds, constraints=constraints,
                          method='SLSQP', options={'ftol': 1e-12, 'maxiter': 1000})
        z = result.x
        self._check_minimum_norm(result, inequality, capacity, equality, rhs,
                                 lower / coordinates, upper / coordinates)
        result.x = z * coordinates  # [declared pathway flux units]
        # FluxSolution records secondary scores in maximization convention.
        relative_flux = result.x / scales  # [-]
        return result, -_finite_score(relative_flux, relative_flux)

    @staticmethod
    def _check_minimum_norm(result, inequality, capacity, equality, rhs, lower, upper):
        """Check a scaled QP candidate independently of its solver status.

        Parameters
        ----------
        result : scipy.optimize.OptimizeResult
            Candidate scaled fluxes ``x`` [-] and solver status/message.
        inequality, capacity : ndarray or None
            Scaled inequality matrix and capacities [-].
        equality, rhs : ndarray or None
            Scaled primary-objective equality and right-hand side [-].
        lower, upper : ndarray
            Scaled flux bounds [-].

        Raises
        ------
        MetabolicNumericalError
            Feasibility exceeds 1e-8 or the supporting LP finds a descent gap
            greater than 1e-7 times max(1, squared norm). These are the existing
            numerical qualification budgets, not relaxed physical constraints.
        """
        z = result.x  # [-]
        certificate = linprog(2. * z, A_ub=inequality, b_ub=capacity,
                              A_eq=equality, b_eq=rhs,
                              bounds=list(zip(lower, upper)), method='highs')
        if (not result.success or not np.isfinite(z).all() or not certificate.success
                or np.min(z - lower) < -1e-8
                or np.min(upper - z) < -1e-8
                or (equality is not None and np.max(abs(equality @ z - rhs)) > 1e-8)
                or (inequality is not None and np.max(inequality @ z - capacity) > 1e-8)
                or 2. * z @ (z - certificate.x) > 1e-7 * max(1., z @ z)):
            raise MetabolicNumericalError(f'Pathway minimum-norm selection failed: {result.message}')

    # Audit resource-free production independently of a simulated trajectory.
    def exchange_keys(self, reserved: str) -> tuple:
        """Keep model outputs distinct from species with the same name.

        Parameters
        ----------
        reserved : str
            Model output key in the target mapping.

        Returns
        -------
        tuple of str
            Species keys in state order. Prefix all exchanges on collision
            so even identifiers already starting with "exchange:" stay unique.
        """
        if reserved in self.state_names:
            return tuple("exchange:" + name for name in self.state_names)
        return self.state_names

    def audit_closed_uptake(self) -> dict:
        """Screen for growth or secretion without net uptake; not elemental closure.

        Returns
        -------
        dict
            ``status`` (``'PASS'``, ``'FAIL'`` or ``'UNRESOLVED'``) and the maximum
            growth or export reachable with total activity <= 1 and no uptake.
            Maxima use declared output units per unit activity. If a species
            is named "growth", all species keys are prefixed with "exchange:".
            Inconclusive solves or failed feasibility checks return UNRESOLVED.
        """
        count = len(self.pathway_ids)
        matrix = np.vstack((-self.source_matrix, np.ones(count)))  # [exchange/activity; -]
        capacity = np.r_[np.zeros(len(self.state_names)), 1.]  # [zero uptake; unit total activity]
        # With no positive entry in a row, each consumer must be zero:
        # nonnegative activities cannot offset even a tiny negative term.
        consumption_only = self.source_matrix[np.all(self.source_matrix <= 0., axis=1)]
        blocked = np.any(consumption_only < 0., axis=0)
        lower = np.zeros(count)  # [-], normalized activity
        upper = np.where(blocked, 0., 1.)  # [-], total activity is at most one
        bounds = list(zip(lower, upper))  # [-]
        maxima = {}  # [declared output per unit activity]
        for name, objective in [('growth', self.growth_coefficients),
                                *zip(self.exchange_keys('growth'), self.source_matrix)]:
            try:
                result = _scaled_linprog(-objective, matrix, capacity, bounds, options=LP_OPTIONS)
                if not result.success:
                    return dict(status='UNRESOLVED', reason=result.message)
                _check_flux_constraints(result.x, lower, upper, matrix, capacity)
            except MetabolicNumericalError as error:
                return dict(status='UNRESOLVED', reason=str(error))
            # Zero activity is feasible. Compare against the contributing
            # terms in this output's own units, never a shared physical floor.
            value = float(objective @ result.x)  # [output/activity]
            scale = float(abs(objective) @ result.x)  # [output/activity]
            if not np.isfinite([value, scale]).all() or value < 0. or 0. < value <= FLUX_AUDIT_TOLERANCE * scale:
                return dict(status='UNRESOLVED', reason=f'Uncertain closed-uptake maximum for {name}')
            maxima[name] = value
        return dict(status='FAIL' if max(maxima.values()) > 0. else 'PASS',
                    maximum_exports=maxima, scope='Normalized total pathway activity <= 1; no net uptake.')
