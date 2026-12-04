"""Strict built-in provider declarations retain real rule-graph evaluation."""

import pytest

from PharmaPy.Bioreactors import build_rate_provider
from PharmaPy.Bioreactors.culture import CultureModelDefinition


# A constant inverse-time graph isolates configuration from biological assumptions.
def definition():
    """Return a native culture definition with one declared constant rate.

    Returns
    -------
    CultureModelDefinition
        Growth output in [1/day]; no extracellular conversion is represented.
    """
    return CultureModelDefinition.from_mapping({
        'extracellular_species': ['A'], 'internal_reactions': ['uptake'],
        'rule_graph': [{'identifier': 'growth', 'expression': 1.0}],
        'kinetic_outputs': {'growth': 'growth', 'death': 'growth', 'exchange_fluxes': {'uptake': 'growth'}},
        'exchange_mappings': [], 'degradation_mappings': [], 'product_mapping': {},
        'constants': {}, 'parameters': {},
        'reconciliation_relative_bound': 0.5,  # [-], initial search half-width
        'reconciliation_bound_increment': 0.1,  # [-], declared search increment
    })


# Unknown fields must never disable a declared scientific validity constraint.
@pytest.mark.parametrize('key', ['validity_domian', 'extrapolaton', 'output_unit'])
def test_provider_rejects_unknown_fields(key):
    declaration = {'type': 'rule-graph', 'output_units': {'growth': '1/day'}, key: {}}
    with pytest.raises(ValueError, match='unsupported rule-graph provider fields'):
        build_rate_provider(declaration, definition(), ('growth',))


def test_provider_rejects_unknown_extrapolation_without_domain():
    declaration = {'type': 'rule-graph', 'output_units': {'growth': '1/day'},
                   'extrapolation': 'ignore'}
    with pytest.raises(ValueError, match='extrapolation must be error or allow'):
        build_rate_provider(declaration, definition(), ('growth',))
