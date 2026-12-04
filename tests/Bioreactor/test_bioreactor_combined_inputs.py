"""Combined input packaging preserves physical declarations and rejects ambiguous inputs."""

from .input_helpers import canonical_input, build_case, read_input_json

from .input_helpers import canonical_input, input_sections
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor, BioreactorUnitConverter
from PharmaPy.Bioreactors.input_format import normalize_forward_inputs

EXAMPLES = Path(__file__).parents[2]/'examples/bioreactors'
INPUTS = tuple(EXAMPLES / folder / 'mechanism.json' for folder in (
    'generic_batch/inputs', 'generic_fed_batch/inputs',
    'generic_chemostat/inputs', 'generic_chemostat/inputs/kinetics',
    'batch_ecoli_dfba/inputs',
    'ecoli_ye_fed_batch/reconciliation/inputs',
    'ecoli_ye_fed_batch/reconciliation/inputs/F11',
    'Doyle_Exercise_4_15/inputs',
))


@pytest.mark.parametrize('path', INPUTS, ids=[str(path.relative_to(EXAMPLES)) for path in INPUTS])
def test_reordered_sections_build_identical_native_objects(path):
    """Preserve native construction and input ownership in both input layouts.

    Parameters
    ----------
    path : Path
        Existing combined process input, including its declared physical units.
    """
    document = json.loads(path.read_text())
    original = deepcopy(document)
    case, definition = input_sections(document)
    assert normalize_forward_inputs(document) == normalize_forward_inputs(canonical_input(case, definition))
    # Variants intentionally share the nearest parent thermodynamic definition.
    thermo = next(candidate for parent in path.parents
                  for candidate in (parent/'thermo.json', parent/'inputs/thermo.json')
                  if candidate.exists())
    combined = build_bioreactor(canonical_input(document), thermo_path=thermo)
    separate = build_bioreactor(canonical_input(case, definition), thermo_path=thermo)
    assert type(combined.unit) is type(separate.unit)
    np.testing.assert_array_equal(combined.phase.mass_j, separate.phase.mass_j)
    np.testing.assert_array_equal(combined.time_grid, separate.time_grid)
    assert combined.events == separate.events
    assert document == original
    BioreactorUnitConverter.from_inputs(path)


@pytest.mark.parametrize('name', ['generic_batch', 'generic_fed_batch', 'generic_chemostat'])
def test_recombined_sections_preserve_histories(name):
    folder = EXAMPLES/name/'inputs'
    document = json.loads((folder/'mechanism.json').read_text())
    case, definition = input_sections(document)
    combined = build_bioreactor(canonical_input(document), thermo_path=folder/'thermo.json').solve()
    separate = build_bioreactor(canonical_input(case, definition), thermo_path=folder/'thermo.json').solve()
    assert len(combined) == len(separate)
    for actual, expected in zip(combined, separate):
        for field in ('time', 'mass_j_liquid0', 'vessel_vol'):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


@pytest.mark.parametrize('field', ['operation', 'numerical'])
def test_missing_combined_sections_are_rejected(field):
    document = json.loads((EXAMPLES/'generic_batch/inputs/mechanism.json').read_text())
    del document[field]
    with pytest.raises(ValueError, match='combined input'):
        normalize_forward_inputs(document)


def test_combined_configuration_has_no_silent_precedence():
    """Reject competing input forms and preserve order-independent declarations."""
    document = json.loads((EXAMPLES/'generic_batch/inputs/mechanism.json').read_text())
    case, _ = input_sections(document)
    with pytest.raises(ValueError, match='alone'):
        normalize_forward_inputs(case, document)
    for key, value in [('numerics', {}), ('biology', {})]:
        invalid = dict(document, **{key: value})
        with pytest.raises(ValueError, match='unsupported'):
            normalize_forward_inputs(invalid)
    shuffled = dict(reversed(list(document.items())))
    assert normalize_forward_inputs(shuffled) == normalize_forward_inputs(document)
