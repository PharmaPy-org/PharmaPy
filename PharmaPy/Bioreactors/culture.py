"""Input-declared kinetic rule graphs for native cell-culture mechanisms."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import exp, isfinite
from types import MappingProxyType

import numpy as np

from PharmaPy.Metabolic.pathways import _identifier_tuple, _monod_rate
from .input_format import _finite_number


# Operand counts follow the formulas in _evaluate. Reductions need at least one term.
_OPERANDS = {'negate': 1, 'exp': 1, 'subtract': 2, 'divide': 2, 'monod': 2,
             'saturating-uptake': 3,
             'greater-select': 3, 'quadratic': 4, 'exponential-saturation': 3}
_REDUCTIONS = {'add', 'multiply', 'minimum', 'maximum'}
_LEAVES = {'ref', 'parameter', 'constant', 'concentration', 'state', 'condition', 'accepted_flux',
           'source_rate'}


# Flatten configured parameter groups without changing their values.
def _flatten(values, prefix=""):
    """Flatten nested parameter or constant groups into dotted scalar names.

    Parameters
    ----------
    values : Mapping
        Nested mapping of numbers, lists of numbers, or further mappings.
    prefix : str, optional
        Name prefix for this level. Default ``''``.

    Returns
    -------
    dict[str, float]
        Scalars keyed by dotted path, such as ``'rates.mu_max'`` or
        ``'yields.0'``. Units are those declared by the input.
    """
    result = {}
    for key, value in dict(values).items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            result.update(_flatten(value, name))
        elif isinstance(value, (list, tuple)):
            if not all(_finite_number(item) for item in value):
                raise ValueError(f"{name} requires finite real numbers")
            result.update(
                {f"{name}.{i}": float(item) for i, item in enumerate(value)}
            )
        else:
            if not _finite_number(value):
                raise ValueError(f"{name} requires a finite real number")
            result[name] = float(value)  # [per-entry declared units]
    return result


# Declare ordered biological inputs and the live-state snapshot contract.
@dataclass(frozen=True)
class CultureModelDefinition:
    """Declare species-independent kinetics, reconciliation, and rate mappings.

    All biological identities, coefficients and units come from the input; the
    class only validates structure and freezes the declaration.

    Attributes
    ----------
    extracellular_species : tuple of str
        Reactor species visible to the kinetics.
    internal_reactions : tuple of str
        Network reactions regularized by the reconciliation objective.
    rule_graph : tuple of Mapping
        Ordered kinetic rules (``identifier``, ``expression``).
    kinetic_outputs : Mapping
        Rule names for ``growth`` and ``death`` [1/day] and ``exchange_fluxes``
        (reaction -> rule). Optional ``reported_rates`` maps native output names
        to ``unit``, ``basis`` and either a kinetic ``rule`` or a post-reconciliation
        ``expression``. Expressions read ``accepted_flux`` in original network
        coordinates; neither form adds differential states.
    exchange_mappings, degradation_mappings : tuple of Mapping
        Species-to-reaction coefficients [-] and first-order degradation rules
        [1/day].
    product_mapping : Mapping
        Product reaction and its molecular or carbon mass [g/mol] or [g/C-mol].
    constants, parameters : Mapping[str, float]
        Flattened named values in their declared units.
    reconciliation_relative_bound, reconciliation_bound_increment : float
        Maximum relative target interval and search increment [-]; required for
        the ``relative-regularized`` policy.
    reconciliation_policy : str
        ``'relative-regularized'``, ``'unweighted'`` or ``'unit-scaled'``.

    Raises
    ------
    ValueError
        Identifiers are empty or repeated, corrections or the policy are
        malformed, or the graph references undeclared rules.
    """

    extracellular_species: tuple
    internal_reactions: tuple
    rule_graph: tuple
    kinetic_outputs: dict
    exchange_mappings: tuple
    degradation_mappings: tuple
    product_mapping: dict
    constants: dict
    parameters: dict
    normalization_exclusions: tuple = ()
    condition_bounds: dict = None
    reconciliation_relative_bound: float = None  # [-]
    reconciliation_bound_increment: float = None  # [-]
    problem_name: str = "configured rate-reconciled culture"
    parameter_corrections: dict = None
    untargeted_exchanges: tuple = ()
    flux_basis: dict = None
    reconciliation_policy: str = "relative-regularized"
    reconciliation_scaling: dict = None

    def __post_init__(self):
        """Validate and freeze the declaration.

        Raises
        ------
        ValueError
            Species, reactions or rule identifiers are empty or repeated; a parameter
            correction is unknown or malformed; untargeted exchanges are invalid;
            the reconciliation policy or its bounds are invalid; or the rule graph
            contains forward references or misses a kinetic output.
        """
        object.__setattr__(self, "flux_basis", MappingProxyType({
            key: MappingProxyType(dict(value)) for key, value in (self.flux_basis or {}).items()
        }))
        species = _identifier_tuple(self.extracellular_species, 'extracellular species')
        internal = _identifier_tuple(self.internal_reactions, 'internal reactions')
        if not species or len(species) != len(set(species)):
            raise ValueError("extracellular species must be nonempty and unique")
        if not internal or len(internal) != len(set(internal)):
            raise ValueError("internal reactions must be nonempty and unique")
        rules = tuple(MappingProxyType(dict(item)) for item in self.rule_graph)
        identifiers = [item.get("identifier") for item in rules]
        _identifier_tuple(identifiers, 'rule identifiers')
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("rule identifiers must be nonempty and unique")
        object.__setattr__(self, "extracellular_species", species)
        object.__setattr__(self, "internal_reactions", internal)
        object.__setattr__(self, "rule_graph", rules)
        object.__setattr__(self, "kinetic_outputs", MappingProxyType(dict(self.kinetic_outputs)))
        object.__setattr__(
            self,
            "exchange_mappings",
            tuple(MappingProxyType(dict(item)) for item in self.exchange_mappings),
        )
        object.__setattr__(
            self,
            "degradation_mappings",
            tuple(MappingProxyType(dict(item)) for item in self.degradation_mappings),
        )
        object.__setattr__(self, "product_mapping", MappingProxyType(dict(self.product_mapping)))
        object.__setattr__(self, "constants", MappingProxyType(_flatten(self.constants)))
        parameters = _flatten(self.parameters)
        corrections = dict(self.parameter_corrections or {})
        for name, declaration in corrections.items():
            if name not in parameters:
                raise ValueError(f"correction references unknown parameter {name!r}")
            if set(declaration) - {"kind", "choice", "source"}:
                raise ValueError(f"unknown correction fields for {name!r}")
            kind, choice = declaration.get("kind"), declaration.get("choice")
            if kind not in {"multiplicative", "additive"}:
                raise ValueError("correction kind must be multiplicative or additive")
            if choice not in {"neutral", "supplied"}:
                raise ValueError("correction choice must be neutral or supplied")
            value = parameters[name]
            if not np.isfinite(value):
                raise ValueError(f"correction {name!r} must be finite")
            if choice == "neutral" and value != (1.0 if kind == "multiplicative" else 0.0):
                raise ValueError(f"neutral correction {name!r} requires its neutral value")
            source = declaration.get("source")
            if choice == "supplied" and (not isinstance(source, str) or not source.strip()):
                raise ValueError(f"supplied correction {name!r} requires a source")
        object.__setattr__(self, "parameters", MappingProxyType(parameters))
        object.__setattr__(self, "parameter_corrections", MappingProxyType({
            name: MappingProxyType(dict(item)) for name, item in corrections.items()
        }))
        untargeted = tuple(self.untargeted_exchanges)
        exchanges = set(self.kinetic_outputs["exchange_fluxes"])
        if len(untargeted) != len(set(untargeted)) or not set(untargeted) <= exchanges:
            raise ValueError("untargeted exchanges must be unique declared exchange reactions")
        if not exchanges - set(untargeted):
            raise ValueError("rate reconciliation requires at least one kinetic target")
        object.__setattr__(self, "untargeted_exchanges", untargeted)
        object.__setattr__(
            self,
            "condition_bounds",
            MappingProxyType(dict(self.condition_bounds or {})),
        )
        if self.reconciliation_policy not in {"relative-regularized", "unweighted", "unit-scaled"}:
            raise ValueError("unknown reconciliation_policy")
        if self.reconciliation_policy == 'unit-scaled' and not self.flux_basis:
            raise ValueError('unit-scaled reconciliation requires declared flux_basis')
        if self.reconciliation_policy != "relative-regularized":
            if (self.reconciliation_relative_bound is not None
                    or self.reconciliation_bound_increment is not None):
                raise ValueError(f"{self.reconciliation_policy} reconciliation requires null relative target bounds")
            _validate_graph(self)
            return
        bound = self.reconciliation_relative_bound  # [-]
        if not _finite_number(bound) or bound < 0.5:
            raise ValueError(
                "reconciliation_relative_bound must be explicitly supplied "
                "as a finite value of at least 0.5"
            )
        object.__setattr__(self, "reconciliation_relative_bound", float(bound))
        increment = self.reconciliation_bound_increment
        if not _finite_number(increment) or increment <= 0.0:
            raise ValueError(
                "reconciliation_bound_increment must be explicitly supplied "
                "as a finite positive value"
            )
        object.__setattr__(self, "reconciliation_bound_increment", float(increment))
        _validate_graph(self)

    @classmethod
    def from_mapping(cls, payload):
        """Construct a definition from a JSON-compatible mapping.

        Parameters
        ----------
        payload : Mapping
            Field values keyed by dataclass field name.

        Returns
        -------
        CultureModelDefinition
            Validated immutable definition.
        """
        return cls(**payload)


@dataclass(frozen=True)
class CultureSnapshot:
    """Expose the native reactor state to a configured kinetic rule graph.

    Attributes
    ----------
    concentrations_mmol_l : dict[str, float]
        Extracellular concentrations [mmol/L].
    volume_l : float
        Liquid volume [L].
    viable_cells_million, dead_cells_million : float
        Viable and dead cell counts [10^6 cell].
    product_g : float
        Cumulative product [g].
    ivcd_million_cell_day_per_ml : float
        Integral of viable cell density [10^6 cell day/mL].
    biomass_kg : float, optional
        Dry biomass [kgDW] for biomass-basis cultures. Default 0.0.
    temperature_k : float, optional
        Live liquid temperature [K]. Default 298.15 K preserves standalone
        snapshots made before thermal support.
    """

    concentrations_mmol_l: dict
    volume_l: float
    viable_cells_million: float
    dead_cells_million: float
    product_g: float
    ivcd_million_cell_day_per_ml: float
    biomass_kg: float = 0.0  # [kgDW]
    temperature_k: float = 298.15  # [K]; established native phase default

    @property
    def viable_cell_density_million_ml(self):
        """Return viable cell density.

        Returns
        -------
        float
            Viable cells per volume [10^6 cell/mL].
        """
        return self.viable_cells_million / (self.volume_l * 1000.0)


# Validate graph dependencies before evaluating any kinetic output.
def _references(expression, key="ref"):
    """Collect every value stored under one reference key in an expression.

    Parameters
    ----------
    expression : object
        Rule-graph expression.
    key : str, optional
        Reference key, such as ``'ref'``, ``'state'`` or ``'accepted_flux'``.
        Default ``'ref'``.

    Returns
    -------
    set
        Referenced names found anywhere in the expression.

    Raises
    ------
    ValueError
        An expression has invalid fields, operands or numeric literals.
    """
    if _finite_number(expression):
        return set()
    if not isinstance(expression, Mapping):
        raise ValueError('expression must be a finite number or a mapping')
    if len(expression) == 1 and expression.keys() <= _LEAVES:
        field, name = next(iter(expression.items()))
        if not isinstance(name, str) or not name:
            raise ValueError(f'expression requires a name for {field}')
        return {name} if field == key else set()

    op = expression.get('op')
    if not isinstance(op, str) or (op not in _OPERANDS and op not in _REDUCTIONS):
        raise ValueError(f'unsupported expression operator {op!r}')
    fields = {'op', 'args'}
    if op == 'greater-select':
        fields.add('threshold')
        if not _finite_number(expression.get('threshold')):
            raise ValueError('greater-select expression requires a finite threshold')
    args = expression.get('args')
    if set(expression) != fields or not isinstance(args, list) or not args:
        raise ValueError(f'{op} expression requires {sorted(fields)} and a nonempty args list')
    if op in _OPERANDS and len(args) != _OPERANDS[op]:
        raise ValueError(f'{op} expression requires {_OPERANDS[op]} operands')
    found = set()
    for item in args:
        found.update(_references(item, key))
    return found


def _validate_references(expression, context, **available):
    """Check all branches against the names supplied at evaluation time.

    Parameters
    ----------
    expression : Mapping or float
        Declarative expression with units determined by its consumer.
    context : str
        Input field for error messages.
    **available : collection of str or None
        Names by leaf type. Omitted types are forbidden. None delegates
        validation to the caller, such as a provider checking its outputs.

    Raises
    ------
    ValueError
        An expression is malformed or references an unavailable name.
    """
    for leaf in sorted(_LEAVES):
        names = available.get(leaf, ())
        if names is None:
            continue
        unknown = _references(expression, leaf) - set(names)
        if unknown:
            label = 'accepted flux' if leaf == 'accepted_flux' else leaf
            raise ValueError(f"{context}: unknown {label} {sorted(unknown)}")


def _validate_graph(definition, outputs=None):
    """Check rule structure, ordering and required outputs.

    Parameters
    ----------
    definition : object
        Object exposing ``rule_graph`` and, when ``outputs`` is None,
        ``kinetic_outputs``.
    outputs : Iterable[str], optional
        Rule names that must be defined. Defaults to the definition's growth,
        death and exchange-flux outputs.

    Raises
    ------
    ValueError
        A rule has extra fields, references accepted fluxes before
        reconciliation, refers to a later rule, or a required output is missing.
    """
    if not isinstance(definition.parameters, Mapping) or not isinstance(definition.constants, Mapping):
        raise ValueError("parameters and constants must be mappings")
    if not all(_finite_number(value) for value in definition.parameters.values()):
        raise ValueError("parameters must be finite real numbers")
    if not all(_finite_number(value) for value in definition.constants.values()):
        raise ValueError("constants must be finite real numbers")
    available = set()
    for rule in definition.rule_graph:
        if not isinstance(rule, Mapping) or set(rule) != {"identifier", "expression"}:
            raise ValueError("rules require only identifier and expression")
        name = rule['identifier']
        if not isinstance(name, str) or not name.strip() or name in available:
            raise ValueError("rule identifiers must be unique nonempty strings")
        for field, values in (('parameter', definition.parameters), ('constant', definition.constants)):
            missing = _references(rule['expression'], field) - values.keys()
            if missing:
                raise ValueError(f"unknown {field} names {sorted(missing)}")
        if _references(rule['expression'], 'source_rate'):
            raise ValueError('source_rate requires the thermal source mapping')
        if _references(rule['expression'], 'accepted_flux'):
            raise ValueError('accepted fluxes are only available after reconciliation')
        unknown = _references(rule["expression"]) - available
        if unknown:
            raise ValueError(f"rule graph contains forward references {sorted(unknown)}")
        available.add(rule["identifier"])
    required = (set(outputs) if outputs is not None else
                {definition.kinetic_outputs["growth"], definition.kinetic_outputs["death"],
                 *dict(definition.kinetic_outputs["exchange_fluxes"]).values()})
    if not required <= available:
        raise ValueError("kinetic outputs reference undeclared rules")


# Evaluate explicit graph operations on the declared physical bases.
def _evaluate(expr, values, definition, state, conditions, accepted_fluxes=None):
    """Evaluate one rule-graph expression.

    Parameters
    ----------
    expr : float or Mapping
        Literal, reference node (``ref``, ``parameter``, ``constant``,
        ``concentration``, ``state``, ``condition``, ``accepted_flux``,
        ``source_rate``) or
        operator node.
    values : Mapping[str, float]
        Previously evaluated rules.
    definition : object
        Object exposing ``parameters`` and ``constants``.
    state : object
        Reactor snapshot; ``concentration`` nodes read
        ``concentrations_mmol_l`` [mmol/L]. Thermal expressions additionally
        accept ``source_rate`` leaves from ``source_rates_kg_s`` [kg/s].
    conditions : Mapping[str, float]
        Declared operating conditions.
    accepted_fluxes : Mapping[str, float], optional
        Reconciled fluxes, available only to post-reconciliation expressions.

    Returns
    -------
    float
        Expression value in the units implied by its operands.

    Raises
    ------
    ValueError
        The operator is unsupported, a Monod half-saturation constant is not
        finite and positive, or accepted fluxes are referenced before
        reconciliation.

    Notes
    -----
    ``monod`` evaluates ``max(S, 0) / (K + max(S, 0))`` [-], so a roundoff-
    negative concentration does not create negative uptake. ``saturating-uptake``
    includes the maximum rate as its third operand. ``quadratic``
    evaluates ``a x^2 + b x + c`` with ``args = (a, b, c, x)``.
    """
    if _finite_number(expr):
        return float(expr)
    if set(expr) == {"ref"}:
        return values[expr["ref"]]
    if set(expr) == {"parameter"}:
        return definition.parameters[expr["parameter"]]
    if set(expr) == {"constant"}:
        return definition.constants[expr["constant"]]
    if set(expr) == {"concentration"}:
        return state.concentrations_mmol_l[expr["concentration"]]
    if set(expr) == {"state"}:
        return float(getattr(state, expr["state"]))
    if set(expr) == {"source_rate"}:
        return float(state.source_rates_kg_s[expr["source_rate"]])
    if set(expr) == {"condition"}:
        return float(conditions[expr["condition"]])
    if set(expr) == {'accepted_flux'}:
        if accepted_fluxes is None:
            raise ValueError('accepted fluxes are only available after reconciliation')
        return accepted_fluxes[expr['accepted_flux']]
    op = expr.get("op")
    if op == "greater-select":
        condition, positive, negative = expr["args"]
        branch = (positive if _evaluate(condition, values, definition, state, conditions, accepted_fluxes)
                  > float(expr["threshold"]) else negative)
        return _evaluate(branch, values, definition, state, conditions, accepted_fluxes)
    args = [
        _evaluate(item, values, definition, state, conditions, accepted_fluxes)
        for item in expr["args"]
    ]
    if op == "add":
        return sum(args)
    if op == "multiply":
        return float(np.prod(args))
    if op == "subtract":
        return args[0] - args[1]
    if op == "divide":
        if args[1] == 0.:
            raise ValueError('rule graph division by zero')
        return args[0] / args[1]
    if op == "negate":
        return -args[0]
    if op == "exponential-saturation":
        concentration, reference, theta = args  # [matching concentration units, theta dimensionless]
        # At depletion, replay can undershoot zero by roundoff. Only the
        # identity multiplier is independent of this feature. Keep the state intact.
        if theta == 0. and isfinite(reference) and reference > 0.:
            if -np.finfo(float).eps * reference <= concentration <= 0.:
                return 1.
        if not all(map(isfinite, args)) or concentration < 0. or reference <= 0.:
            raise ValueError("correction requires a finite nonnegative input and positive reference")
        # Equivalent form avoids overflow of x + K at large finite concentrations.
        total = float(concentration) + float(reference)  # [declared concentration]
        fraction = concentration / total if isfinite(total) else 1. / (1. + reference / concentration)  # [-]
        try:
            multiplier = exp(theta * fraction)  # [-]
        except OverflowError as error:
            raise ValueError("correction multiplier exceeds floating-point range") from error
        if multiplier == 0.:
            raise ValueError("correction multiplier underflowed to zero")
        return multiplier
    if op == "exp":
        return float(np.exp(args[0]))
    if op == "maximum":
        return max(args)
    if op == "minimum":
        return min(args)
    if op in ("monod", "saturating-uptake"):
        half_saturation = args[1]  # [same concentration unit as substrate]
        if not np.isfinite(args[0]):
            raise ValueError('Monod substrate must be finite')
        if not _finite_number(half_saturation) or half_saturation <= 0.:
            raise ValueError('Monod half-saturation must be finite and positive')
        return _monod_rate(*args)
    if op == "quadratic":
        return args[0] * args[3] ** 2 + args[1] * args[3] + args[2]
    raise ValueError(f"unsupported kinetic operator {op!r}")


# Evaluate the validated rate graph in dependency order.
def evaluate_rule_graph(definition, state, conditions):
    """Evaluate all input-declared scalar kinetic equations in dependency order.

    Parameters
    ----------
    definition : object
        Object exposing ``rule_graph``, ``parameters`` and ``constants``.
    state : object
        Reactor snapshot read by ``concentration`` and ``state`` nodes.
    conditions : Mapping[str, float]
        Declared operating conditions.

    Returns
    -------
    Mapping[str, float]
        Read-only rule values keyed by identifier, in their declared units.

    Raises
    ------
    ValueError
        A rule evaluates to a nonfinite value.
    """
    values = {}
    for rule in definition.rule_graph:
        value = _evaluate(rule["expression"], values, definition, state, conditions)
        if not np.isfinite(value):
            raise ValueError(f"kinetic rule {rule['identifier']!r} is nonfinite")
        values[rule["identifier"]] = value
    return MappingProxyType(values)
