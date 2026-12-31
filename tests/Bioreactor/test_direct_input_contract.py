"""Canonical direct inputs and real provider outputs before reactor assembly."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PharmaPy.Bioreactors import BioreactorUnitConverter as Units

from PharmaPy.Bioreactors.culture import CultureSnapshot
from PharmaPy.Bioreactors.input_format import normalize_forward_inputs
from PharmaPy.Bioreactors.rate_providers import (
    RuleGraphRateProvider, build_rate_provider, register_rate_provider,
)

EXAMPLE = Path(__file__).parents[2] / 'examples/bioreactors/direct_kinetics/batch/inputs/mechanism.json'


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


@pytest.mark.parametrize("name", [None, False, "", "  "])
def test_registration_rejects_invalid_provider_names(name):
    """Reject missing, Boolean and blank names before changing the registry.

    Parameters
    ----------
    name : object
        Invalid provider identifier.
    """
    with pytest.raises(ValueError, match="provider registration requires"):
        register_rate_provider(name, RuleGraphRateProvider)


def test_real_rule_provider_preserves_named_units_and_value():
    # These are the actual lightweight graph and snapshot contracts consumed
    # by ConfiguredRates; no native collaborator is replaced at runtime.
    definition = SimpleNamespace(rule_graph=[{'identifier': 'source', 'expression':
        {'op': 'multiply', 'args': [{'parameter': 'rate'}, {'concentration': 'substrate'}]}}],
        parameters={'rate': 2.}, constants={})  # [1/h], concentration below is [mmol/L]
    snapshot = CultureSnapshot({'substrate': 3.}, 1., 0., 0., 0., 0.)  # [mmol/L], [L], two [10^6 cells], [g], [10^6 cell day/mL]
    # The known rate lies exactly on both inclusive bounds [mmol/(L h)].
    provider = build_rate_provider({'type': 'rule-graph', 'output_units': {'source': 'mmol/(L h)'},
                                    'validity_domain': {'source': [6., 6.]},
                                    'extrapolation': 'error'}, definition, ('source',))
    result = provider.evaluate(snapshot, {})
    assert dict(result.units) == {'source': 'mmol/(L h)'}
    assert result.rates['source'] == pytest.approx(6., rel=0., abs=0.)  # [mmol/(L h)], exactly representable 2/h times 3 mmol/L


# Reject malformed declarations before a plausible numerical result can hide them.
@pytest.mark.parametrize('bounds', ['01', {'0': 2, '1': 3}, [False, True],
                                    ['0', '1'], None, [0., float('inf')]])
def test_provider_rejects_non_numeric_intervals(bounds):
    # A dimensionless constant isolates the domain declaration from rate evaluation.
    definition = SimpleNamespace(parameters={}, constants={}, rule_graph=[
        {'identifier': 'source', 'expression': 0.}])
    declaration = {'type': 'rule-graph', 'output_units': {'source': '-'},
                   'validity_domain': {'source': bounds}, 'extrapolation': 'error'}
    with pytest.raises(ValueError, match='validity bounds'):
        build_rate_provider(declaration, definition, ('source',))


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


def test_normalization_keeps_supplied_policy_entries():
    document = json.loads(EXAMPLE.read_text())
    assert isinstance(Units.from_inputs(EXAMPLE), Units)
    assert isinstance(Units.from_inputs(document), Units)
    for bad_version in (1, 2):
        legacy = dict(document, schema_version=bad_version)
        with pytest.raises(ValueError, match='schema'):
            Units.from_inputs(legacy)
    with pytest.raises(ValueError, match='separate|combined|mechanism'):
        Units.from_inputs(document, {'model': {}})
    document['numerical'].update(method=[], inventory_acceptance={'mass_j': None})
    definition = SimpleNamespace(rule_graph=[dict(identifier='gain', expression=1.)],
                                 parameters={}, constants={})
    for bounds in (None, [], {}):
        document['rate_provider'] = dict(type='rule-graph', output_units={'gain': '1/h'},
                                         validity_domain={'gain': bounds})
        case, model = normalize_forward_inputs(document)
        assert case['numerics']['method'] == []
        assert case['numerics']['inventory_acceptance'] == {'mass_j': None}
        with pytest.raises(ValueError, match='bounds|interval|finite'):
            build_rate_provider(model['rate_provider'], definition, ('gain',))


def test_provider_rejects_invalid_names_units_and_unknown_operands():
    rule = dict(identifier='rate', expression=1.)  # [1/h], constant unit rate
    definition = SimpleNamespace(rule_graph=[rule], parameters={}, constants={})
    declaration = dict(type='rule-graph', output_units={'rate': '1/h'})
    for units in ({'rate': None}, {'rate': ' '}, {'rate': '1/h', 'extra': '1/h'}):
        with pytest.raises(ValueError, match='output_units'):
            build_rate_provider(dict(declaration, output_units=units), definition, ('rate',))
    for rules in ([rule, rule], [dict(rule, expression={'parameter': 'missing'})],
                  [dict(rule, expression={'constant': 'missing'})]):
        definition.rule_graph = rules
        with pytest.raises(ValueError, match='unique|unknown'):
            build_rate_provider(declaration, definition, ('rate',))


@pytest.mark.parametrize('constants', [{'factor': True}, {'factor': '1.0'}, {'factor': float('nan')}, []])
def test_provider_rejects_non_numeric_constants(constants):
    """Rule-graph validation rejects Boolean, string, nonfinite, and non-mapping constants.

    Parameters
    ----------
    constants : object
        Invalid constant declaration supplied to the provider.
    """
    rule = dict(identifier='rate', expression={'op': 'multiply', 'args': [2., {'constant': 'factor'}]})
    definition = SimpleNamespace(rule_graph=[rule], parameters={}, constants=constants)
    declaration = dict(type='rule-graph', output_units={'rate': '1/h'})
    with pytest.raises(ValueError, match='constants'):
        build_rate_provider(declaration, definition, ('rate',))


@pytest.mark.parametrize('parameters', [{'factor': True}, {'factor': '1.0'}, {'factor': float('inf')}, []])
def test_provider_rejects_non_numeric_parameters(parameters):
    """Rule-graph validation rejects Boolean, string, nonfinite, and non-mapping parameters.

    Parameters
    ----------
    parameters : object
        Invalid parameter declaration supplied directly to the provider.
    """
    rule = dict(identifier='rate', expression={'op': 'multiply', 'args': [2., {'parameter': 'factor'}]})
    definition = SimpleNamespace(rule_graph=[rule], parameters=parameters, constants={})
    declaration = dict(type='rule-graph', output_units={'rate': '1/h'})
    with pytest.raises(ValueError, match='parameters'):
        build_rate_provider(declaration, definition, ('rate',))


@pytest.mark.parametrize('field, bad', [('identifier', False), ('identifier', '  '), ('version', [])])
def test_provider_rejects_invalid_identity_metadata(field, bad):
    """Rule-graph provider requires nonblank string identifier and version metadata.

    Parameters
    ----------
    field : str
        Metadata field name.
    bad : object
        Malformed metadata value.
    """
    rule = dict(identifier='rate', expression=1.)  # [1/h]
    definition = SimpleNamespace(rule_graph=[rule], parameters={}, constants={})
    declaration = {'type': 'rule-graph', 'output_units': {'rate': '1/h'}, field: bad}
    with pytest.raises(ValueError, match='identifier|version'):
        build_rate_provider(declaration, definition, ('rate',))


@pytest.mark.parametrize('field, bad', [
    ('rate_key', False), ('rate_key', '  '), ('rate_key', ''),
    ('provider_id', False), ('provider_id', '  '),
    ('version', 123), ('version', '  '),
])
def test_rate_provider_result_rejects_invalid_names_and_identity(field, bad):
    """``RateProviderResult`` validates rate keys, provider_id, and version directly.

    Parameters
    ----------
    field : {'rate_key', 'provider_id', 'version'}
        Field to corrupt.
    bad : object
        Invalid non-string or blank value.
    """
    from PharmaPy.Bioreactors.rate_providers import RateProviderResult

    kwargs = dict(
        rates={'rate': 1.},  # [1/h]
        units={'rate': '1/h'},
        provider_id='rule-graph',
        version='1.0',
        inside_validity_domain=True,
        diagnostics={},
    )
    if field == 'rate_key':
        kwargs['rates'] = {bad: 1.}  # [1/h]
        kwargs['units'] = {bad: '1/h'}
    else:
        kwargs[field] = bad
    with pytest.raises(ValueError, match='rate names|identity and version'):
        RateProviderResult(**kwargs)
