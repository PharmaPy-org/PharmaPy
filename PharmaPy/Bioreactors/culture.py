"""Input-declared kinetic rule graphs for native cell-culture mechanisms."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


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
            result.update(
                {f"{name}.{i}": float(item) for i, item in enumerate(value)}
            )
        else:
            result[name] = float(value)  # [per-entry declared units]
    return result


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
    """
    if not isinstance(expression, dict):
        return set()
    found = {expression[key]} if set(expression) == {key} else set()
    for value in expression.values():
        if isinstance(value, dict):
            found.update(_references(value, key))
        elif isinstance(value, list):
            for item in value:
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
    available = set()
    for rule in definition.rule_graph:
        if set(rule) != {"identifier", "expression"}:
            raise ValueError("rules require only identifier and expression")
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
        The operator is unsupported, or accepted fluxes are referenced before
        reconciliation.

    Notes
    -----
    ``monod`` evaluates ``max(S, 0) / (K + max(S, 0))`` [-], so a roundoff-
    negative concentration does not create negative uptake. ``quadratic``
    evaluates ``a x^2 + b x + c`` with ``args = (a, b, c, x)``.
    """
    if isinstance(expr, (int, float)):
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
        for item in expr.get("args", ())
    ]
    if op == "add":
        return sum(args)
    if op == "multiply":
        return float(np.prod(args))
    if op == "subtract":
        return args[0] - args[1]
    if op == "divide":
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
        return concentration / (args[1] + concentration)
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
