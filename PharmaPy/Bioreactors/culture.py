"""Input-declared kinetic rule graphs for native cell-culture mechanisms."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .input_format import _finite_number


# Operand counts follow the formulas in _evaluate. Reductions need at least one term.
_OPERANDS = {'negate': 1, 'exp': 1, 'subtract': 2, 'divide': 2, 'monod': 2,
             'greater-select': 3, 'quadratic': 4}
_REDUCTIONS = {'add', 'multiply', 'minimum', 'maximum'}
_LEAVES = {'ref', 'parameter', 'constant', 'concentration', 'state', 'condition', 'accepted_flux'}


# Declare ordered biological inputs and the live-state snapshot contract.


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
    """

    concentrations_mmol_l: dict
    volume_l: float
    viable_cells_million: float
    dead_cells_million: float
    product_g: float
    ivcd_million_cell_day_per_ml: float
    biomass_kg: float = 0.0  # [kgDW]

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
        ``concentration``, ``state``, ``condition``, ``accepted_flux``) or
        operator node.
    values : Mapping[str, float]
        Previously evaluated rules.
    definition : object
        Object exposing ``parameters`` and ``constants``.
    state : object
        Reactor snapshot; ``concentration`` nodes read
        ``concentrations_mmol_l`` [mmol/L].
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
    negative concentration does not create negative uptake. ``quadratic``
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
    if op == "exp":
        return float(np.exp(args[0]))
    if op == "maximum":
        return max(args)
    if op == "minimum":
        return min(args)
    if op == "monod":
        concentration = max(args[0], 0.0)  # [concentration unit shared by both Monod operands]
        half_saturation = args[1]  # [same concentration unit as substrate]
        if not np.isfinite(args[0]):
            raise ValueError('Monod substrate must be finite')
        if not _finite_number(half_saturation) or half_saturation <= 0.:
            raise ValueError('Monod half-saturation must be finite and positive')
        # Divide by the larger operand before adding to avoid overflow.
        if concentration > half_saturation:
            return 1. / (1. + half_saturation / concentration)
        ratio = concentration / half_saturation  # [-]
        return ratio / (1. + ratio)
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
