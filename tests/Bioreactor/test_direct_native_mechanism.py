"""Configured source and physical-basis contracts with real native reactors."""
import json
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.Bioreactors.construction_checks import density_contract
from PharmaPy.Bioreactors.input_format import normalize_forward_inputs
from PharmaPy.Bioreactors.mechanisms import ConfiguredRates, WorkingVolume
from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.Reactors_Refactored import BatchReactor

EXAMPLES = Path(__file__).parents[2] / 'examples/bioreactors/direct_kinetics'
MASS_ATOL = 1.e-9  # [kg], 100 solver absolute-error units for the one-hour integration


# Native public solves independently establish the volumetric-rate conversion.
def test_configured_source_follows_native_first_order_balance():
    declaration = json.loads((EXAMPLES / 'batch.json').read_text())
    case, definition = normalize_forward_inputs(declaration)
    phase = LiquidPhase(EXAMPLES / 'thermo.json', mass=1., mass_frac=[.001, .999], verbose=False)  # [kg], [-]; one gram nutrient in one kilogram charge
    mechanism = ConfiguredRates(phase, definition['model'], definition['parameters'], {})
    volume = WorkingVolume(phase, .001)  # [m3], one litre
    phase.mechanisms = [mechanism, volume]
    backend = ScipyBackend(options={'rtol': 1.e-9, 'atol': 1.e-11})  # [-], [native state units]
    reactor = BatchReactor(integrator=backend, isothermal=True)
    reactor.Phases = phase
    reactor.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), item)
                                   for item in phase.mechanisms]
    times = np.array([0., 1800., 3600.])  # [s], half-hour samples
    reactor.solve_unit(time_grid=times, verbose=False)
    expected = .001 * np.exp(-times / 3600.)  # [kg], analytical one-per-hour decay
    np.testing.assert_allclose(reactor.result.mass_j_liquid0[:, 0], expected,
                               rtol=0., atol=MASS_ATOL)
    np.testing.assert_allclose(reactor.result.mass_j_liquid0.sum(axis=1), 1.,
                               rtol=0., atol=MASS_ATOL)  # [kg], closed mass balance


def test_density_contract_rejects_inconsistent_declared_volume():
    declaration = json.loads((EXAMPLES / 'batch.json').read_text())
    case, _ = normalize_forward_inputs(declaration)
    phase = LiquidPhase(EXAMPLES / 'thermo.json', mass=1., mass_frac=[.001, .999], verbose=False)  # [kg], [-]
    operation = case['operation']
    operation['density'] = {'mode': 'constant-mixture', 'value': 1., 'unit': 'kg/L'}  # [kg/L], fixed mixture basis
    operation['initial_volume'] = {'value': 2., 'unit': 'L'}  # [L], inconsistent with 1 kg and 1 kg/L
    with pytest.raises(ValueError, match='initial_mass_kg must agree'):
        density_contract(operation, phase)


# Invalid solver inputs must fail at construction, before backend coercion.
@pytest.mark.parametrize('name', ['relative_tolerance', 'absolute_tolerance'])
@pytest.mark.parametrize('value', [True, '1', 0., -1., float('nan'), float('inf')])
def test_invalid_tolerance_fails_at_construction(name, value):
    document = json.loads((EXAMPLES / 'batch.json').read_text())
    document['numerical'][name] = value  # [-] relative or [native state units] absolute
    with pytest.raises(ValueError, match=name):
        build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')


@pytest.mark.parametrize('section, name', [
    ('operation', 'temperature_k'), ('operation', 'initial_mass_kg'),
    ('operation', 'carrier_density_kg_l'), ('operation', 'initial_volume'),
    ('operation', 'runtime'), ('numerical', 'step'), ('numerical', 'maximum_step'),
])
def test_boolean_cannot_supply_a_physical_quantity(section, name):
    document = json.loads((EXAMPLES / 'batch.json').read_text())
    field = document[section][name]
    if isinstance(field, dict):
        field['value'] = True
    else:
        document[section][name] = True
    with pytest.raises(ValueError, match=name):
        build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')


@pytest.mark.parametrize('budget', [
    {'value': True}, {'values': {'nutrient': 0., 'water': True}},
])
def test_inventory_budget_rejects_boolean_limits(budget):
    # A Boolean must never grant a one-kilogram allowance for a signed residual.
    document = json.loads((EXAMPLES / 'batch.json').read_text())
    document['numerical']['inventory_acceptance'] = {'mass_j': dict(unit='kg', **budget)}
    assembly = build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')
    with pytest.raises(ValueError, match='inventory_acceptance'):
        assembly.solve()
