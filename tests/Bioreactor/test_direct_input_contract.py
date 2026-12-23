"""Canonical direct inputs and real provider outputs before reactor assembly."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from PharmaPy.Bioreactors.input_format import normalize_forward_inputs
from PharmaPy.Bioreactors.rate_providers import build_rate_provider

EXAMPLE = Path(__file__).parents[2] / 'examples/bioreactors/direct_kinetics/batch.json'


# Independent field identities and a single explicit multiplication qualify the handoff.
def test_normalization_preserves_physical_declarations_and_input():
    declaration = json.loads(EXAMPLE.read_text())
    original = deepcopy(declaration)
    case, definition = normalize_forward_inputs(declaration)
    assert declaration == original
    assert case['operation']['mode'] == 'batch'
    assert definition['state']['species']['unit'] == 'mol'
    assert definition['state']['species']['amounts']['nutrient'] == .01  # [mol], fixture charge
    assert definition['parameters']['rates.conversion'] == 1.  # [1/h], fixture rate
    assert definition['model']['species_mass_rates'] == {'nutrient': 'loss', 'water': 'gain'}


def test_unknown_numerical_field_is_rejected_without_mutating_inputs():
    declaration = json.loads(EXAMPLE.read_text())
    declaration['numerical']['misspelled_tolerance'] = 1.e-9  # [-], typo must not select a numerical policy
    original = deepcopy(declaration)
    with pytest.raises(ValueError, match='numerical'):
        normalize_forward_inputs(declaration)
    assert declaration == original


def test_real_rule_provider_preserves_named_units_and_value():
    # These are the actual lightweight graph and snapshot contracts consumed
    # by ConfiguredRates; no native collaborator is replaced at runtime.
    definition = SimpleNamespace(rule_graph=[{'identifier': 'source', 'expression':
        {'op': 'multiply', 'args': [{'parameter': 'rate'}, {'concentration': 'substrate'}]}}],
        parameters={'rate': 2.}, constants={})  # [1/h], concentration below is [mmol/L]
    snapshot = SimpleNamespace(concentrations_mmol_l={'substrate': 3.})  # [mmol/L]
    provider = build_rate_provider({'type': 'rule-graph', 'output_units':
                                    {'source': 'mmol/(L h)'}}, definition, ('source',))
    result = provider.evaluate(snapshot, {})
    assert dict(result.units) == {'source': 'mmol/(L h)'}
    assert result.rates['source'] == pytest.approx(6., rel=0., abs=0.)  # [mmol/(L h)], exactly representable 2/h times 3 mmol/L


# Reject malformed declarations before a plausible numerical result can hide them.
@pytest.mark.parametrize('expression', [
    {'op': 'multiply', 'arg': [1.]},
    {'op': 'add', 'args': []},
    {'op': 'negate', 'args': [1., 1.]},
    {'op': 'divide', 'args': [1.]},
    {'op': 'exp', 'args': [1.], 'extra': True},
    {'op': 'greater-select', 'threshold': 0., 'args': [1., 1., {'op': 'multiply'}]},
    {'op': 'greater-select', 'threshold': True, 'args': [1., 1., 1.]},
    {'op': 'multiply', 'args': [True]},
    {'op': 'multiply', 'args': '1'},
    {'op': 'typo', 'args': [1.]},
])
def test_malformed_rule_is_rejected_before_evaluation(expression):
    # Dimensionless identity operands isolate graph structure from rate magnitudes.
    definition = SimpleNamespace(parameters={}, constants={}, rule_graph=[
        {'identifier': 'source', 'expression': expression}])
    with pytest.raises(ValueError, match='expression'):
        build_rate_provider({'type': 'rule-graph', 'output_units': {'source': '1/h'}},
                            definition, ('source',))


@pytest.mark.parametrize('amount', [True, '1', None, float('nan')])
def test_amount_requires_a_finite_number(amount):
    document = json.loads(EXAMPLE.read_text())
    document['state']['species']['amounts']['nutrient'] = amount  # [mol]
    with pytest.raises(ValueError, match='amount'):
        normalize_forward_inputs(document)


@pytest.mark.parametrize('recipes', [[], {'batch': False}, {'batch': {}}, {'batch': [None]}])
def test_recipes_require_named_lists_of_events(recipes):
    document = json.loads(EXAMPLE.read_text())
    document['recipes'] = recipes
    with pytest.raises(ValueError, match='recipes'):
        normalize_forward_inputs(document)
