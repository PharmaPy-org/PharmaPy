"""Real culture declarations on explicit population and kinetic bases."""
import json
from pathlib import Path
import pytest
from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.Bioreactors.input_format import normalize_forward_inputs
from PharmaPy.Bioreactors.culture import CultureModelDefinition, CultureSnapshot, evaluate_rule_graph

FIXTURE = Path(__file__).parent / 'fixtures/synthetic_culture/inputs/mechanism.json'


# The supplied synthetic fixture defines constant growth and death coefficients.
def test_population_model_preserves_declared_graph_and_initial_inventory():
    declaration = json.loads(FIXTURE.read_text())
    _, normalized = normalize_forward_inputs(declaration)
    mapping = dict(normalized['model'], parameters=normalized['parameters'])
    model = CultureModelDefinition.from_mapping(mapping)
    assert model.extracellular_species == tuple(mapping['extracellular_species'])
    assert dict(model.parameters) == normalized['parameters']
    assert normalized['state']['viable_cells_million'] == 1.  # [10^6 cell], fixture initial viable population
    snapshot = CultureSnapshot({'nutrient': 10.}, 1., 1., 0., 0., 0.)  # [mmol/L], [L], [10^6 cell], [10^6 cell], [g], [10^6 cell day/mL]
    result = evaluate_rule_graph(model, snapshot, {})
    assert result[model.kinetic_outputs['growth']] == model.parameters['rates.growth']  # [1/day], declared constant-rate fixture


def test_boolean_initial_population_is_rejected():
    case = json.loads(FIXTURE.read_text())
    case['state']['dead_cells_million'] = False
    with pytest.raises(ValueError, match='dead_cells_million'):
        build_bioreactor(case, thermo_path=FIXTURE.with_name('thermo.json'))
