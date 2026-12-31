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

EXAMPLES = Path(__file__).parents[2] / 'examples/bioreactors/direct_kinetics/batch/inputs'
MASS_ATOL = 1.e-9  # [kg], 100 solver absolute-error units for the one-hour integration


# Native public solves independently establish the volumetric-rate conversion.
def test_configured_source_follows_native_first_order_balance():
    declaration = json.loads((EXAMPLES / 'mechanism.json').read_text())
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


def test_density_contract_rejects_inconsistent_declared_volume(tmp_path):
    """Omitted density uses native liquid density rather than carrier density."""
    declaration = json.loads((EXAMPLES / 'mechanism.json').read_text())
    case, _ = normalize_forward_inputs(declaration)
    thermo = json.loads((EXAMPLES / 'thermo.json').read_text())
    for entry in thermo.values():
        if isinstance(entry, dict) and 'rho_liq' in entry:
            entry['rho_liq'] = 1100.  # [kg/m3], differs from 1.0 kg/L carrier density
    thermo_path = tmp_path / 'thermo_1100.json'
    thermo_path.write_text(json.dumps(thermo))
    phase = LiquidPhase(thermo_path, mass=1., mass_frac=[.001, .999], verbose=False)  # [kg], [-]
    operation = case['operation']
    operation['carrier_density_kg_l'] = 1.  # [kg/L], must not be silently substituted
    operation['initial_volume'] = {'value': 1., 'unit': 'L'}  # [L], matches carrier only
    with pytest.raises(ValueError, match='initial_mass_kg must agree'):
        density_contract(operation, phase)
    operation['density'] = {'mode': 'constant-mixture', 'value': 1., 'unit': 'kg/L'}  # [kg/L], fixed mixture basis
    operation['initial_volume'] = {'value': 2., 'unit': 'L'}  # [L], disagrees with 1 kg at 1 kg/L
    with pytest.raises(ValueError, match='initial_mass_kg must agree'):
        density_contract(operation, phase)


# Invalid solver inputs must fail at construction, before backend coercion.
@pytest.mark.parametrize('name', ['relative_tolerance', 'absolute_tolerance'])
@pytest.mark.parametrize('value', [True, '1', 0., -1., float('nan'), float('inf')])
def test_invalid_tolerance_fails_at_construction(name, value):
    document = json.loads((EXAMPLES / 'mechanism.json').read_text())
    document['numerical'][name] = value  # [-] relative or [native state units] absolute
    with pytest.raises(ValueError, match=name):
        build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')


@pytest.mark.parametrize('section, name', [
    ('operation', 'temperature_k'), ('operation', 'initial_mass_kg'),
    ('operation', 'carrier_density_kg_l'), ('operation', 'initial_volume'),
    ('operation', 'runtime'), ('numerical', 'step'), ('numerical', 'maximum_step'),
])
def test_boolean_cannot_supply_a_physical_quantity(section, name):
    document = json.loads((EXAMPLES / 'mechanism.json').read_text())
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
    document = json.loads((EXAMPLES / 'mechanism.json').read_text())
    document['numerical']['inventory_acceptance'] = {'mass_j': dict(unit='kg', **budget)}
    assembly = build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')
    with pytest.raises(ValueError, match='inventory_acceptance'):
        assembly.solve()


# Output names share the native packed-state and history namespaces.
@pytest.mark.parametrize('name', ['mass_j', 'working_volume', 'mole_conc', 'mass_j_liquid0', 'gain_rate'])
def test_reported_rate_preserves_native_state(name):
    """Exercise reported outputs alongside a two-component mass history.

    Parameters
    ----------
    name : str
        Native state name, phase-qualified name or distinct output name.
    """
    document = json.loads((EXAMPLES / 'mechanism.json').read_text())
    document['model']['kinetics']['reported_rates'] = {name: dict(rule='gain', unit='g/(L h)', basis='volumetric')}
    if name != 'gain_rate':
        with pytest.raises(ValueError, match='reported_rates'):
            build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json').solve()
        return
    history = build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json').solve()[0]
    assert history.mass_j_liquid0.shape == (len(history.time), 2)
    np.testing.assert_allclose(history.gain_rate_liquid0, np.exp(-history.time / 3600.), rtol=1e-6)


def test_density_follows_each_stream_composition():
    from copy import deepcopy
    from PharmaPy.Bioreactors.mechanisms import DeclaredStreamDensity

    phase = LiquidPhase(EXAMPLES / 'thermo.json', mass=1., mass_frac=[.1, .9], verbose=False)  # [kg], [-]
    phase.mechanisms = DeclaredStreamDensity(500.)  # [kg/m3], half the thermodynamic value
    for stream in (phase.to_stream(), deepcopy(phase)):
        stream.updatePhase(mass_frac=[.2, .8])  # [-], different from the source
        assert stream.getDensity() == pytest.approx(500.)
        np.testing.assert_allclose(stream.mass_conc, [100., 400.])  # [kg/m3]
        np.testing.assert_allclose(stream.mole_conc * stream.mw, [100., 400.])
    np.testing.assert_allclose(phase.mass_conc, [50., 450.])

    phase.mechanisms = [WorkingVolume(phase, .002)]  # [m3], 1 kg at 500 kg/m3
    stream = phase.to_stream()
    stream.updatePhase(mass_frac=[.2, .8])  # [-]
    stream.mass_flow = .5  # [kg/s], half the original numerical magnitude
    assert stream.vol_flow == pytest.approx(.001)  # [m3/s]
    np.testing.assert_allclose(stream.mass_conc, [100., 400.])
    np.testing.assert_allclose(phase.mass_conc, [50., 450.])
    assert phase.vol == pytest.approx(.002)  # [m3]


@pytest.mark.parametrize('bad', [True, '1.0'])
def test_configuration_rejects_implicit_numbers(bad):
    """Reject values that would otherwise turn into a plausible unit value.

    Parameters
    ----------
    bad : bool or str
        Non-numeric input on the basis of each tested field.
    """
    from PharmaPy.Bioreactors.mechanisms import DeclaredStreamDensity

    for section, field, value in [('operation', 'density', dict(mode='constant-mixture', value=bad, unit='kg/L')),
                                  ('operation', 'conditions', {'gain': bad}),
                                  ('numerical', 'jacobian_relative_step', bad),
                                  ('numerical', 'jacobian_state_scale', bad)]:
        document = json.loads((EXAMPLES / 'mechanism.json').read_text())
        document[section][field] = value
        with pytest.raises(ValueError, match='real|finite|positive'):
            build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')
    document = json.loads((EXAMPLES / 'mechanism.json').read_text())
    document['model']['kinetics']['constants'] = {'k_bad': bad}
    document['model']['kinetics']['rule_graph'][1]['expression']['args'][0] = {'constant': 'k_bad'}
    with pytest.raises(ValueError, match='constants|real|finite'):
        build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')
    with pytest.raises(ValueError, match='finite|positive'):
        DeclaredStreamDensity(bad)


def test_conservation_checks_numeric_coefficients_before_conversion():
    from PharmaPy.Bioreactors.construction_checks import reaction_contract

    phase = LiquidPhase(EXAMPLES / 'thermo.json', mass=1., mass_frac=[.1, .9], verbose=False)  # [kg], [-]
    reaction = dict(nutrient=-1., water=1.)  # [kg/extent], equal mass exchange
    mass = dict(unit='kg', coefficients=dict(nutrient=1., water=1.), absolute_tolerance=0.)  # [-], [kg/extent]
    declaration = dict(basis='kg/extent', reactions={'transfer': reaction}, invariants={'mass': mass})
    assert reaction_contract(declaration, phase)['status'] == 'passed'
    for mapping, field in [(reaction, 'water'), (mass['coefficients'], 'water'), (mass, 'absolute_tolerance')]:
        original = mapping[field]
        mapping[field] = True
        with pytest.raises(ValueError, match='finite'):
            reaction_contract(declaration, phase)
        mapping[field] = original


def test_native_molar_rate_scale_and_component_budgets():
    document = json.loads((EXAMPLES / 'mechanism.json').read_text())
    document['model']['kinetics']['rate_unit'] = 'mol/(L h)'
    assembly = build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')
    # One mol/(L h) at 100 g/mol corresponds to 100 kg/(m3 h).
    assert assembly.mechanism.rate_scale[0] == pytest.approx(100. / 3600.)
    from PharmaPy.Bioreactors.numerical import inventory_limits

    assembly.unit.compile_structure()
    limits = inventory_limits(assembly.unit, {'mass_j': {'unit': 'g', 'values': {'water': 2., 'nutrient': 1.}}})
    np.testing.assert_allclose(next(iter(limits.values())), [.001, .002])  # [kg], native order


@pytest.mark.parametrize('method', [[], {}, 'unknown'])
def test_solver_method_must_be_a_supported_string(method):
    """Keep malformed solver choices distinct from omitted defaults.

    Parameters
    ----------
    method : object
        Empty container or unsupported method name.
    """
    document = json.loads((EXAMPLES / 'mechanism.json').read_text())
    document['numerical']['method'] = method
    with pytest.raises(ValueError, match='scipy method'):
        build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')


@pytest.mark.parametrize('field', ['concentration', 'state', 'condition'])
def test_direct_snapshot_rejects_unknown_names_in_inactive_branches(field):
    document = json.loads((EXAMPLES / 'mechanism.json').read_text())
    rule = document['model']['kinetics']['rule_graph'][0]
    rule['expression'] = dict(op='greater-select', threshold=0.,
                              args=[1., rule['expression'], {field: 'missing'}])  # [-] selector
    with pytest.raises(ValueError, match=f'unknown {field}.*missing'):
        build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')


def test_declared_density_preserves_native_composition_contract():
    from PharmaPy.Bioreactors.mechanisms import DeclaredStreamDensity

    phase = LiquidPhase(EXAMPLES / 'thermo.json', mass=1., mass_frac=[.1, .9], verbose=False)  # [kg], [-]
    profile = [[.2, .8], [.5, .5], [.7, .3]]  # [-] unequal row and species counts
    mole = [.25, .75]  # [-] selected over mass fractions for molar density
    expected_profile = phase.getDensity(mass_frac=profile, basis='mole')  # [kmol/m3]
    expected = phase.getDensity(mole_frac=mole, basis='mole')  # [kmol/m3] both pure densities 1000 kg/m3
    phase.mechanisms = DeclaredStreamDensity(500.)  # [kg/m3] half the native density
    result = phase.getDensity(mass_frac=profile)  # [kg/m3]
    assert np.shape(result) == (len(profile),)
    np.testing.assert_allclose(result, [500.] * len(profile))
    np.testing.assert_allclose(phase.getDensity(profile, basis='mole'), expected_profile / 2.)
    assert phase.getDensity(profile[0], mole, basis='mole') == pytest.approx(expected / 2.)
    for invalid in (dict(phase='vapor'), dict(phase=''), dict(mass_frac=[1., 0., 0.]), dict(weights=[1.])):
        with pytest.raises(ValueError):
            phase.getDensity(**invalid)


def test_conservation_cannot_pass_nonfinite_residuals():
    from PharmaPy.Bioreactors.construction_checks import reaction_contract

    phase = LiquidPhase(EXAMPLES / 'thermo.json', mass=1., mass_frac=[.1, .9], verbose=False)  # [kg], [-]
    limit = np.finfo(float).max  # [mol/extent] stress the conversion and subsequent dot product
    reaction = dict(nutrient=-limit, water=limit)  # [mol/extent]
    mass = dict(unit='kg', coefficients=dict(nutrient=100., water=100.), absolute_tolerance=0.)  # [-], [kg/extent]
    declaration = dict(basis='mol/extent', reactions={'transfer': reaction}, invariants={'mass': mass})
    with pytest.raises(ValueError, match='finite'):
        reaction_contract(declaration, phase)


def test_declared_density_concentration_round_trip(tmp_path):
    """Concentration setters close solvent against declared density without drift."""
    from PharmaPy.Bioreactors.mechanisms import DeclaredStreamDensity

    thermo = json.loads((EXAMPLES / 'thermo.json').read_text())
    for entry in thermo.values():
        if isinstance(entry, dict) and 'rho_liq' in entry:
            entry['rho_liq'] = 2000.  # [kg/m3], twice the declared mixture density
    thermo_path = tmp_path / 'thermo_2000.json'
    thermo_path.write_text(json.dumps(thermo))
    phase = LiquidPhase(
        thermo_path, mass=1., mass_frac=[.2, .8], name_solv='water', verbose=False,
    )  # [kg], [-]
    phase.mechanisms = DeclaredStreamDensity(1000.)  # [kg/m3]
    for target in (phase, phase.to_stream()):
        expected_mass_frac = target.mass_frac.copy()  # [-]
        expected_mass_conc = target.mass_conc.copy()  # [kg/m3]
        expected_mole_conc = target.mole_conc.copy()  # [mol/L]
        target.updatePhase(mass_conc=expected_mass_conc)
        np.testing.assert_allclose(target.mass_frac, expected_mass_frac, rtol=1e-12, atol=0.)
        np.testing.assert_allclose(target.mass_conc, expected_mass_conc, rtol=1e-12, atol=0.)
        target.updatePhase(mole_conc=expected_mole_conc)
        np.testing.assert_allclose(target.mass_frac, expected_mass_frac, rtol=1e-12, atol=0.)
        np.testing.assert_allclose(target.mole_conc, expected_mole_conc, rtol=1e-12, atol=0.)
        with pytest.raises(ValueError, match='exceeds liquid mixture density'):
            target.updatePhase(mass_conc=[1200., 0.])  # [kg/m3], solute > 1000 kg/m3
        with pytest.raises(ValueError, match='finite and nonnegative'):
            target.updatePhase(mass_conc=[-1., 1000.])  # [kg/m3]
        with pytest.raises(ValueError, match='finite and nonnegative'):
            target.updatePhase(mass_conc=[True, 0.])

    # Uninitialized phases (mass_frac is None) must still close against DeclaredStreamDensity.
    empty_phase = LiquidPhase(thermo_path, name_solv='water', verbose=False)
    empty_phase.mechanisms = DeclaredStreamDensity(1000.)  # [kg/m3]
    empty_phase.mass_conc = [200., 0.]  # [kg/m3]
    np.testing.assert_allclose(empty_phase.mass_frac, [0.2, 0.8], rtol=1e-12, atol=0.)  # [-]
    empty_mole_phase = LiquidPhase(thermo_path, name_solv='water', verbose=False)
    empty_mole_phase.mechanisms = DeclaredStreamDensity(1000.)  # [kg/m3]
    empty_mole_phase.mole_conc = [2., 0.]  # [mol/L]
    expected_solute_mass = 2. * empty_mole_phase.mw[0]  # [kg/m3]
    np.testing.assert_allclose(
        empty_mole_phase.mass_frac,
        [expected_solute_mass / 1000., 1. - expected_solute_mass / 1000.],
        rtol=1e-12, atol=0.,
    )

    # Three-species phases/streams with unequal MWs must reject broadcastable bad shapes.
    thermo['tracer'] = dict(thermo['nutrient'])
    thermo['tracer']['mw'] = 200.  # [g/mol], twice nutrient MW
    thermo['nutrient']['mw'] = 100.  # [g/mol]
    three_path = tmp_path / 'thermo_three.json'
    three_path.write_text(json.dumps(thermo))
    three_phase = LiquidPhase(
        three_path, mass=1., mass_frac=[0.1, 0.9, 0.], name_solv='water', verbose=False,
    )  # [kg], [-]
    three_phase.mechanisms = DeclaredStreamDensity(1000.)  # [kg/m3]
    for target in (three_phase, three_phase.to_stream()):
        for bad in (1.0, [1.0], [[1.0]], [1.0, 2.0]):
            with pytest.raises(ValueError, match='must have shape'):
                target.updatePhase(mole_conc=bad)
            with pytest.raises(ValueError, match='must have shape'):
                target.updatePhase(mass_conc=bad)
