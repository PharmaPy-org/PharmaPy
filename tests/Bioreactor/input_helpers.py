"""Construct canonical test declarations from editable physical/model sections."""
from copy import deepcopy
import json
from pathlib import Path


# Fixtures expose convenient named-unit quantities; public inputs always declare units.
def event_input(event):
    """Construct a canonical event from editable test quantities.

    Parameters
    ----------
    event : dict
        Fixture event with explicit quantities or unit-named test values.

    Returns
    -------
    dict
        Independent canonical event; values and physical units are unchanged.

    Raises
    ------
    ValueError
        Two test fields specify the same physical quantity.
    """
    result = {key: value for key, value in deepcopy(event).items() if value is not None}
    quantities = [('volume_l', 'volume', 'L'), ('volume_l_h', 'volume_flow', 'L/h'),
                  ('density_kg_l', 'density', 'kg/L'),
                  ('target_concentration_mmol_l', 'target_concentration', 'mmol/L')]
    for old, new, unit in quantities:
        if old in result:
            if new in result:
                raise ValueError(f'duplicate test quantity {new}')
            result[new] = dict(unit=unit, value=result.pop(old))
    for old, unit in [('concentrations_mmol_l', 'mmol/L'), ('concentrations_g_l', 'g/L')]:
        if old in result:
            if 'concentrations' in result:
                raise ValueError('duplicate test concentrations')
            result['concentrations'] = dict(unit=unit, values=result.pop(old))
    return result


# Tests can edit independent sections; only combined declarations reach production.
def input_sections(document):
    """Return independent editable sections of a canonical declaration.

    Parameters
    ----------
    document : dict
        Combined input with explicitly unit-bearing scientific quantities.

    Returns
    -------
    tuple of dict
        Physical/numerical sections and mechanism sections, retaining values.
    """
    definition = deepcopy(document)
    operation = definition.pop('operation')
    case = dict(operation=operation, numerics=definition.pop('numerical'),
                biology=dict(conditions=operation.pop('conditions')),
                recipe=operation.pop('recipe'))
    return case, definition


def canonical_input(case, definition=None):
    """Combine edited test sections without adding defaults or converting units.

    Parameters
    ----------
    case : dict
        Whole canonical input or physical/numerical test sections.
    definition : dict, optional
        Mechanism test sections; never a production input format on its own.

    Returns
    -------
    dict
        Combined input with original values and units.
    """
    if definition is None:
        result = deepcopy(case)
    else:
        result = deepcopy(definition)
        result['operation'] = dict(deepcopy(case['operation']),
                                   conditions=deepcopy(case['biology']['conditions']),
                                   recipe=deepcopy(case['recipe']))
        result['numerical'] = deepcopy(case['numerics'])
    result['recipes'] = {name: [event_input(event) for event in events]
                         for name, events in result['recipes'].items()}
    return result


def read_input_json(path: Path):
    """Read a canonical fixture or an editable section requested by a test.

    Parameters
    ----------
    path : Path
        Fixture path. The virtual ``case.json`` name selects physical sections
        from the single adjacent ``mechanism.json``; no second file exists.

    Returns
    -------
    object
        Selected section or original non-mechanism JSON content, with units.
    """
    path = Path(path)
    if path.name == 'case.json':
        return input_sections(json.loads(path.with_name('mechanism.json').read_text()))[0]
    document = json.loads(path.read_text())
    if path.name == 'mechanism.json' and document.get('schema_version') == 3:
        return input_sections(document)[1]
    return document


def build_case(inputs):
    """Build a native assembly from test sections and its thermo path.

    Parameters
    ----------
    inputs : tuple
        Editable case/model sections with scientific units and thermo path.

    Returns
    -------
    NativeBioreactorAssembly
        The production builder's native assembly.
    """
    from PharmaPy.Bioreactors import build_bioreactor
    case, definition, thermo = inputs
    return build_bioreactor(canonical_input(case, definition), thermo_path=thermo)
