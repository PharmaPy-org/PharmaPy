"""Public target additions with real phases, fixed-volume and stock balances.

The inherited static two-species fixture has equal 1 kg/L species densities and
100 g/mol nutrient. Scale and unit variants retain the same 10 mmol/L charge.
"""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor


FIXTURE = Path(__file__).parent / 'fixtures/direct_conversion'
ROUNDING_RTOL = 1e-12  # [-], algebraic mixing budget of one part per trillion


# Reuse the explicit synthetic zero-conversion model; no biological fit is assumed.
def target_inputs(volume_l: float, event: dict, policy: str) -> dict:
    """Scale a static charge and insert one endpoint addition.

    Parameters
    ----------
    volume_l : float
        Initial working volume [L]; density is 1 kg/L.
    event : dict
        Canonical event with concentrations/volumes in declared quantity units.
    policy : str
        Native or working-volume interpretation.

    Returns
    -------
    dict
        Public schema-3 input with 10 mmol/L initial nutrient and 1 s runtime.
    """
    document = json.loads((FIXTURE / 'mechanism.json').read_text())
    document['operation'].update(initial_mass_kg=volume_l, volume_policy=policy)
    document['operation']['initial_volume'] = {'value': volume_l, 'unit': 'L'}  # [L]
    document['state']['species']['amounts']['nutrient'] = .01 * volume_l  # [mol], 10 mmol/L
    document['operation']['runtime'] = {'value': 1., 'unit': 's'}  # [s], static test window
    document['operation']['recipe']['time_unit'] = 's'
    document['numerical'] = dict.fromkeys(document['numerical'])
    document['numerical']['backend'] = 'fixed-step'
    document['numerical']['step'] = {'value': 1., 'unit': 's'}  # [s], exact zero-source update
    document['recipes']['batch'] = [dict(event, time={'value': 1., 'unit': 's'})]
    return document


# Public preflight rejects an unspecified native volume-change model.
@pytest.mark.unit
@pytest.mark.parametrize('target', [10., 20.])
def test_native_target_rejected_before_solving_or_input_mutation(target):
    """Reject both zero-dose and positive-dose native targets consistently.

    Parameters
    ----------
    target : float
        Requested nutrient concentration [mmol/L].
    """
    document = target_inputs(1., {'event_type': 'target_concentration',
        'target_species': 'nutrient',
        'target_concentration': {'value': target, 'unit': 'mmol/L'}}, 'native')
    original = deepcopy(document)
    with pytest.raises(ValueError, match='target_concentration requires working-volume; use stock_to_target'):
        build_bioreactor(document, thermo_path=FIXTURE / 'thermo.json')
    assert document == original


@pytest.mark.integration
@pytest.mark.parametrize('volume_l', [1e-6, 1., 1e4])
@pytest.mark.parametrize('value,unit', [(20., 'mmol/L'), (.02, 'mol/L'), (2., 'g/L')])
def test_working_target_preserves_volume_and_known_mass_across_units(volume_l, value, unit):
    """The known 1 g/L solute increment reaches 20 mmol/L at every scale.

    Parameters
    ----------
    volume_l : float
        Initial volume [L], from microlitre to industrial 10 m3.
    value : float
        Target value in the supplied concentration unit.
    unit : str
        Concentration unit; all variants declare 20 mmol/L for MW=100 g/mol.
    """
    document = target_inputs(volume_l, {'event_type': 'target_concentration',
        'target_species': 'nutrient',
        'target_concentration': {'value': value, 'unit': unit}}, 'working-volume')
    assembly = build_bioreactor(document, thermo_path=FIXTURE / 'thermo.json')
    before, after = assembly.solve()
    index = list(assembly.phase.name_species).index('nutrient')
    np.testing.assert_allclose(after.mass_j_liquid0[:, index], .002 * volume_l, rtol=ROUNDING_RTOL, atol=0.)  # [kg], 2 g/L
    np.testing.assert_allclose(after.vessel_vol, volume_l / 1000., rtol=ROUNDING_RTOL, atol=0.)  # [m3]
    np.testing.assert_allclose(after.mass_j_liquid0.sum(axis=1), 1.001 * volume_l, rtol=ROUNDING_RTOL, atol=0.)  # [kg], original charge + 1 g/L solute
    assert len(before.time) >= 2


@pytest.mark.integration
@pytest.mark.parametrize('operation', ['stock_to_target', 'feed'])
def test_native_volume_defined_additions_keep_independent_mixing_balance(operation):
    """Native stock/solution additions retain their distinct volume contracts.

    Parameters
    ----------
    operation : str
        Stock-to-target adds 1/8 L; a solution feed adds a declared 1/5 L.
    """
    event = {'event_type': operation, 'composition': 'supplied',
        'concentrations': {'unit': 'mmol/L', 'values': {'nutrient': 100.}},
        'density': {'unit': 'kg/L', 'value': 1.}}  # [mmol/L], [kg/L], known synthetic stock
    if operation == 'stock_to_target':
        event.update(target_species='nutrient', target_concentration={'value': 20., 'unit': 'mmol/L'})
        final_volume = 1.125  # [L], (20-10)/(100-20)=1/8 L added
        nutrient_mass = .00225  # [kg], (10+100/8) mmol times 100 g/mol
    else:
        event.update(volume={'value': .2, 'unit': 'L'}, volume_basis='solution')
        final_volume = 1.2  # [L], declared 1/5 L addition
        nutrient_mass = .003  # [kg], (10+100/5) mmol times 100 g/mol
    document = target_inputs(1., event, 'native')
    assembly = build_bioreactor(document, thermo_path=FIXTURE / 'thermo.json')
    _, after = assembly.solve()
    index = list(assembly.phase.name_species).index('nutrient')
    np.testing.assert_allclose(after.mass_j_liquid0[:, index], nutrient_mass, rtol=ROUNDING_RTOL, atol=0.)
    np.testing.assert_allclose(after.vessel_vol, final_volume / 1000., rtol=ROUNDING_RTOL, atol=0.)
    np.testing.assert_allclose(after.mass_j_liquid0.sum(axis=1), final_volume, rtol=ROUNDING_RTOL, atol=0.)  # [kg], rho=1 kg/L


@pytest.mark.integration
@pytest.mark.parametrize('molecular_weight, initial_mass', [(100., .001), (250., .0025)])  # [g/mol], [kg]
@pytest.mark.parametrize('event_type', ['target_concentration', 'stock_to_target'])
def test_already_met_target_adds_no_material(tmp_path, molecular_weight,
                                            initial_mass, event_type):
    """Preserve zero-dose targets for different real phase molecular weights.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated thermodynamic input directory.
    molecular_weight : float
        Nutrient molecular weight [g/mol]; 10 mmol initially gives the paired mass.
    initial_mass : float
        Independently specified initial nutrient mass [kg] in the one-litre charge.
    event_type : str
        Ideal solute-only target or finite-stock addition.
    """
    properties = json.loads((FIXTURE / 'thermo.json').read_text())
    properties['nutrient']['mw'] = molecular_weight  # [g/mol]
    thermo_path = tmp_path / 'thermo.json'
    thermo_path.write_text(json.dumps(properties))
    event = dict(event_type=event_type, target_species='nutrient',
                 target_concentration={'value': 10., 'unit': 'mmol/L'})  # [mmol/L], already present
    if event_type == 'stock_to_target':
        event['concentrations'] = {'unit': 'mmol/L', 'values': {'nutrient': 100.}}  # [mmol/L], concentrated stock
        event['density'] = {'value': 1., 'unit': 'kg/L'}  # [kg/L], same density as the charge
    document = target_inputs(1., event, 'working-volume')  # [L], fixed charge
    assembly = build_bioreactor(document, thermo_path=thermo_path)
    before, after = assembly.solve()
    index = list(assembly.phase.name_species).index('nutrient')
    np.testing.assert_allclose(after.mass_j_liquid0[:, index], initial_mass,
                               rtol=ROUNDING_RTOL, atol=0.)
    np.testing.assert_allclose(after.mass_j_liquid0[0], before.mass_j_liquid0[-1],
                               rtol=ROUNDING_RTOL, atol=0.)
    np.testing.assert_allclose(after.vessel_vol, .001, rtol=ROUNDING_RTOL, atol=0.)  # [m3], unchanged litre
