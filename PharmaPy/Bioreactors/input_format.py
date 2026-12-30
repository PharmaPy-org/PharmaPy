"""Validate the single combined bioreactor declaration and compile native inputs."""

from copy import deepcopy
from math import isfinite
from numbers import Real

import numpy as np

from .BioreactorUnitConverter import BioreactorUnitConverter


PATHWAY_FIELDS = (
    "state_ids", "pathway_ids", "exchange_matrix", "growth_coefficients",
    "objective_coefficients", "uptake_constraints", "pathway_bound_rules",
    "depletion_tolerance", "problem_name", "flux_basis", "rule_graph", "constants",
    "secondary_optimization",
)
CULTURE_FIELDS = (
    "extracellular_species", "internal_reactions", "rule_graph", "kinetic_outputs",
    "exchange_mappings", "degradation_mappings", "product_mapping", "constants",
    "normalization_exclusions", "condition_bounds", "reconciliation_relative_bound",
    "reconciliation_bound_increment", "untargeted_exchanges", "parameter_corrections",
    "problem_name", "flux_basis", "reconciliation_policy", "reconciliation_scaling",
)
MECHANISM_FIELDS = (
    "schema_version", "mechanism", "parameters", "model", "network",
    "rate_provider", "transport", "flux_time_unit", "recipes", "state",
)
NUMERICAL_FIELDS = (
    "backend", "step", "relative_tolerance", "absolute_tolerance", "maximum_step",
    "jacobian_relative_step", "jacobian_state_scale",
)
UPTAKE_FIELDS = (
    "identifier", "type", "species", "maximum_parameter",
    "half_saturation_parameter", "mass_transfer_parameter", "saturation_parameter",
)
PARAMETER_GROUPS = (
    "rates", "affinities", "yields", "maintenance", "responses",
    "coefficients", "corrections",
)
KINETIC_FIELDS = (
    "extracellular_species", "rule_graph", "kinetic_outputs", "exchange_mappings",
    "degradation_mappings", "product_mapping", "constants", "condition_bounds",
    "flux_basis",
)
DIRECT_FIELDS = ('rule_graph', 'species_mass_rates', 'rate_unit', 'constants', 'reported_rates')
RECONCILIATION_FIELDS = tuple(key for key in CULTURE_FIELDS if key not in KINETIC_FIELDS)
STATE_FIELDS = (
    "species", "biomass_kg", "viable_cells_million", "dead_cells_million",
    "product_g", "integral",
)


# Validate fields and normalize the supported input layouts.
def _finite_number(value):
    """Check a numeric input before coercion can turn a Boolean into a quantity.

    Parameters
    ----------
    value : object
        Scalar in the field's declared units.

    Returns
    -------
    bool
        Whether the value is a finite real number other than a Boolean.
    """
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _numeric_vector(values, name: str) -> np.ndarray:
    """Validate a vector before mixed Boolean and numeric inputs lose their types.

    Parameters
    ----------
    values : array_like
        One-dimensional samples in the declared field unit.
    name : str
        Field name for diagnostics.

    Returns
    -------
    ndarray
        Finite floating-point samples in the original units and order.

    Raises
    ------
    ValueError
        The input is not a vector of finite real quantities.
    """
    samples = np.asarray(values, dtype=object)  # [field unit]
    if samples.ndim != 1 or not all(_finite_number(value) for value in samples):
        raise ValueError(f"{name} must be a one-dimensional vector of finite numbers")
    return samples.astype(float)


def _parameters(values, prefix=""):
    """Read compact coefficient groups as the solvers' named scalar parameters.

    Parameters
    ----------
    values : Mapping or list
        Nested parameter group; list entries are named by position.
    prefix : str, optional
        Dotted prefix of this level. Default ``''``.

    Returns
    -------
    dict[str, float]
        Finite scalars keyed by dotted name, in their declared units.

    Raises
    ------
    ValueError
        An identifier is empty or contains a dot, or a value is not a finite
        real number.
    """
    result = {}
    items = enumerate(values) if isinstance(values, list) else values.items()
    for key, value in items:
        if not str(key) or "." in str(key):
            raise ValueError("parameter identifiers must be nonempty and cannot contain dots")
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, (dict, list)):
            result.update(_parameters(value, name))
        elif _finite_number(value):
            result[name] = value
        else:
            raise ValueError(f"parameter {name!r} needs a finite numeric value")
    return result


def _blank(value):
    """Report whether a template slot was left unfilled.

    Parameters
    ----------
    value : object
        Declaration value.

    Returns
    -------
    bool
        True for None, an empty list, or a mapping whose values are all blank.
    """
    if isinstance(value, dict):
        return all(_blank(item) for item in value.values())
    return value is None or value == []


def _provider_input(value):
    """Remove blank template slots from the built-in rule-graph declaration.

    Parameters
    ----------
    value : object
        Provider declaration or null value; registered providers retain their
        own field semantics and are returned unchanged.

    Returns
    -------
    object
        Rule-graph mapping without blank fields, or the original value.

    Raises
    ------
    ValueError
        A rule-graph declaration contains unsupported fields.
    """
    if not isinstance(value, dict) or value.get("type") != "rule-graph":
        return value
    allowed = {'type', 'output_units', 'identifier', 'version', 'validity_domain', 'extrapolation'}
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f'unsupported rule-graph provider fields: {sorted(unknown)}')
    result = {key: item for key, item in value.items() if item is not None}
    return result


def _keys(value, fields, name):
    """Require a mapping to contain exactly the declared fields.

    Parameters
    ----------
    value : object
        Candidate mapping.
    fields : Iterable[str]
        Required field names.
    name : str
        Section label for error messages.

    Raises
    ------
    ValueError
        ``value`` is not a mapping, or its keys differ from ``fields``.
    """
    if not isinstance(value, dict) or set(value) != set(fields):
        unknown = sorted(set(value) - set(fields)) if isinstance(value, dict) else []
        detail = f"; unsupported {unknown}" if unknown else ""
        raise ValueError(f"{name} requires exactly {list(fields)}{detail}")


def _numerical_keys(value, name):
    """Validate solver settings and optional inventory acceptance.

    Parameters
    ----------
    value : object
        Numerical mapping; method is a dimensionless choice and inventory
        acceptance contains explicitly unit-bearing absolute error budgets.
    name : str
        Section name for the error message.

    Raises
    ------
    ValueError
        The mapping is missing required fields or includes unknown fields.
    """
    fields = NUMERICAL_FIELDS
    if isinstance(value, dict):
        for optional in ('method', 'inventory_acceptance'):
            if optional in value:
                fields = (*fields, optional)
    _keys(value, fields, name)
    acceptance = value.get('inventory_acceptance')
    if acceptance is not None and (not isinstance(acceptance, dict) or not acceptance):
        raise ValueError('inventory_acceptance must be a nonempty state mapping')


def _active(value, fields, name):
    """Keep active fields and require every inactive field to be null.

    Parameters
    ----------
    value : Mapping
        Section declaration.
    fields : Iterable[str]
        Fields used by the selected mechanism.
    name : str
        Section label for error messages.

    Returns
    -------
    dict
        Active, non-null fields only.

    Raises
    ------
    ValueError
        An inactive field carries a value.
    """
    inactive = [key for key, item in value.items() if key not in fields and item is not None]
    if inactive:
        raise ValueError(f"inactive {name} fields must be null: {inactive}")
    return {key: item for key, item in value.items() if key in fields and item is not None}


# Compile the canonical declaration into the existing mechanism constructors.
def normalize_forward_inputs(document: dict, definition=None) -> tuple[dict, dict]:
    """Validate one combined schema-3 declaration without modifying the caller.

    Parameters
    ----------
    document : dict
        Physical setup in ``operation``, solver settings in ``numerical``, and
        named mechanism sections. All scientific quantities retain explicit
        units; molecular amounts are converted to the native mechanism basis.
    definition : None, optional
        Reserved to diagnose removed separate-input calls. A separate mechanism
        is no longer an accepted public input.

    Returns
    -------
    tuple of dict
        Private construction and mechanism arguments. These compiled mappings
        are not a second accepted input schema and cannot be resubmitted.

    Raises
    ------
    ValueError
        The declaration uses a removed layout, unknown fields, inactive model
        values, invalid parameter groups or unsupported molecular units.
    """
    from .relationships import expand_relationships

    if definition is not None:
        raise ValueError('pass one combined schema-3 input alone; migrate separate case and mechanism inputs')
    if not isinstance(document, dict) or document.get('schema_version') != 3:
        raise ValueError('combined input requires schema_version 3; schemas 1 and 2 are no longer supported')
    declaration = deepcopy(document)
    declaration.pop('$comment', None)
    _keys(declaration, (*MECHANISM_FIELDS, 'operation', 'numerical'), 'combined input')
    operation = declaration.pop('operation')
    if not isinstance(operation, dict) or not {'conditions', 'recipe'} <= operation.keys():
        raise ValueError('operation requires conditions and recipe mappings')
    conditions = operation.pop('conditions')
    recipe = operation.pop('recipe')
    if not isinstance(conditions, dict) or not isinstance(recipe, dict):
        raise ValueError('operation conditions and recipe must be mappings')
    recipes = declaration['recipes']
    if not isinstance(recipes, dict):
        raise ValueError('recipes must be a mapping of names to event lists')
    for name, events in recipes.items():
        if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
            raise ValueError(f'recipes.{name} must be a list of event mappings')
    numerical = declaration.pop('numerical')
    _numerical_keys(numerical, 'numerical')
    kind = declaration['mechanism']
    sections = {'pathways': PATHWAY_FIELDS,
                'kinetics': tuple(dict.fromkeys((*KINETIC_FIELDS, *DIRECT_FIELDS))),
                'reconciliation': RECONCILIATION_FIELDS}
    selected_sections = {'pathway-lp': {'pathways'},
                         'configured-kinetics': {'kinetics'},
                         'rate-reconciled-culture': {'kinetics', 'reconciliation'}}
    if kind not in selected_sections:
        raise ValueError(f'unsupported biological mechanism {kind!r}')
    _keys(declaration['model'], sections, 'model sections')
    _keys(declaration['parameters'], PARAMETER_GROUPS, 'parameter groups')
    if any(not isinstance(group, dict) for group in declaration['parameters'].values()):
        raise ValueError('each parameter group must be a mapping')
    parameters = _parameters(declaration['parameters'])  # [declared parameter units]
    model = {}
    for name, fields in sections.items():
        section = declaration['model'][name]
        if not isinstance(section, dict) or set(section) - set(fields):
            raise ValueError(f'unsupported fields in model.{name}')
        if name not in selected_sections[kind]:
            if not _blank(section):
                raise ValueError(f'inactive model.{name} must be empty')
            continue
        if name == 'kinetics':
            fields = DIRECT_FIELDS if kind == 'configured-kinetics' else KINETIC_FIELDS
        for key, value in section.items():
            if key not in fields and not _blank(value):
                raise ValueError(f'inactive model.{name}.{key} must be empty')
            if key in fields and value is not None:
                model[key] = value
    state = declaration['state']
    _keys(state, STATE_FIELDS, 'state')
    _keys(state['species'], ('unit', 'amounts'), 'initial species amounts')
    if not isinstance(state['species']['amounts'], dict):
        raise ValueError('initial species amounts must be a mapping')
    for name, amount in state['species']['amounts'].items():
        if not _finite_number(amount):
            raise ValueError(f'initial amount for {name!r} must be a finite number')
    if kind == 'configured-kinetics':
        state = _active(state, {'species'}, 'state')
        inactive = ('network', 'transport', 'flux_time_unit')
    else:
        unit = state['species']['unit']
        if unit not in BioreactorUnitConverter.MOLAR:
            raise ValueError('initial species amount unit must be a supported molecular amount')
        target = 'mol' if kind == 'pathway-lp' else 'mmol'
        factor = BioreactorUnitConverter.convert(1., unit, target)  # [target amount / declared amount]
        amounts = {name: value * factor for name, value in state['species']['amounts'].items()}  # [mol or mmol]
        volume = operation['initial_volume']  # [declared volume unit]
        liters = BioreactorUnitConverter.convert(volume['value'], volume['unit'], 'L')  # [L]
        if kind == 'pathway-lp':
            _active(state, {'species', 'biomass_kg'}, 'state')
            state = dict(biomass_kg=state['biomass_kg'],
                         liquid_volume_m3=liters / 1000., species_mol=amounts)  # [kgDW], [m3], [mol]
            model['parameters'] = parameters
            inactive = ('network',)
        else:
            if state['biomass_kg'] is not None:
                population = {'biomass_kg'}
            else:
                population = {'viable_cells_million', 'dead_cells_million', 'integral'}
            state = _active(state, {'species', 'product_g'} | population, 'state')
            state.pop('species')
            state.update(volume_l=liters, species_mmol=amounts)  # [L], [mmol]
            inactive = ('transport', 'flux_time_unit')
    for key in inactive:
        if not _blank(declaration[key]):
            raise ValueError(f'inactive {key} must be empty for {kind}')
    result = {key: declaration[key] for key in ('mechanism', 'recipes')}
    result.update(model=model, state=state)
    for key in ('network', 'transport', 'flux_time_unit'):
        if key not in inactive:
            result[key] = declaration[key]
    result['rate_provider'] = _provider_input(declaration['rate_provider'])
    if kind != 'pathway-lp':
        result['parameters'] = parameters
    if model.get('rule_graph') is not None:
        model = expand_relationships(model, parameters)
        result['model'] = model
    if kind == 'pathway-lp':
        for rule in model['uptake_constraints']:
            _keys(rule, ('identifier', 'type', 'species', 'output')
                  if rule.get('type') == 'provider' else UPTAKE_FIELDS, 'uptake constraint')
        active_rules = []
        for rule in model['uptake_constraints']:
            active_rules.append({key: value for key, value in rule.items()
                                 if value is not None})
        model['uptake_constraints'] = active_rules
    case = dict(biology=dict(conditions=conditions, mechanism=kind),
                numerics={key: value for key, value in numerical.items() if value is not None},
                operation=operation, recipe=recipe)
    return case, result
