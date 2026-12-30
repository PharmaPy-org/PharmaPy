"""Native algebraic oxygen-demand outputs for the source F10/F11 kinetics.

Eq. 19 of doi:10.3390/bioengineering12101081 is checked independently at
asymmetric concentrations. Short public solves prove native result replay and
unchanged carbon trajectories. No dissolved-oxygen/control validation is claimed.
"""

from .input_helpers import canonical_input, build_case, read_input_json

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor


pytestmark = pytest.mark.integration

INPUTS = Path(__file__).parents[2] / 'examples/bioreactors/ecoli_ye_fed_batch/direct/inputs'
RECONCILIATION = Path(__file__).parents[2] / 'examples/bioreactors/ecoli_ye_fed_batch/reconciliation/inputs'
THERMO = RECONCILIATION / 'F10/thermo.json'


# Real fixture construction and independent qualification helpers.
def _inputs(run='F10'):
    """Load a short source-configured case without feed events.

    Parameters
    ----------
    run : str, optional
        Source experiment identity.

    Returns
    -------
    tuple
        Case, mechanism and thermo path, retaining all original physical units.
    """
    folder = INPUTS / run
    case = read_input_json(folder / 'case.json')
    mechanism = read_input_json(folder / 'mechanism.json')
    case['operation']['runtime']['value'] = 0.2  # [h]; short pre-feed qualification
    mechanism['recipes'][case['recipe']['name']] = []
    return case, mechanism, folder / 'thermo.json'


def _specific_demand(concentrations, parameters):
    """Evaluate the paper's independent specific oxygen balance.

    Parameters
    ----------
    concentrations : Mapping
        Species concentrations [g/L], each scalar or aligned vector.
    parameters : Mapping
        Published kinetic coefficients in the example's declared bases.

    Returns
    -------
    ndarray or float
        Specific oxygen demand [g O2/(gDW h)], Eq. 19. Carbon fractions are
        from S3 Constants/LabScale, with substrate and acetate both 1/30 C-mol/g.
    """
    p = parameters
    substrate = np.maximum(concentrations['glucose'], 0.)  # [g/L]
    acetate = np.maximum(concentrations['acetate'], 0.)  # [g/L]
    fraction_a = np.maximum(concentrations['fraction_a'], 0.)  # [g/L]
    fraction_b = np.maximum(concentrations['fraction_b'], 0.)  # [g/L]
    uptake_s = p['qS_max'] * substrate / (p['K_S'] + substrate)  # [g/(gDW h)]
    uptake_a = p['qYEF_A_max'] * fraction_a / (p['K_YEF_A'] + fraction_a)  # [g/(gDW h)]
    uptake_b = p['qYEF_B_max'] * fraction_b / (p['K_YEF_B'] + fraction_b)  # [g/(gDW h)]
    oxidative = uptake_s * p['K_qSox'] / (p['K_qSox'] + uptake_s) / (
        1. + uptake_a / p['Ki_YEA_qSox'] + uptake_b / p['Ki_YEB_qSox'])  # [g/(gDW h)]
    acetate_uptake = p['qAc_max'] * acetate / (p['K_A'] + acetate) / (
        1. + substrate / p['Ki_AS'])  # [g/(gDW h)]
    growth_s = (oxidative - p['qm']) * p['Y_XSem']  # [1/h]
    growth_a = acetate_uptake * p['Y_XA']  # [1/h]
    growth_ye = uptake_a * p['Y_XYEF_A'] + uptake_b * p['Y_XYEF_B']  # [1/h]
    # S3 oxygen yields [g O2/g substrate] and carbon contents [C-mol/g].
    return (p['Y_OS'] * (oxidative - growth_s * 0.041 * 30.)
            + p['Y_OA'] * (acetate_uptake - growth_a * 0.041 * 30.)
            + p['Y_OYE'] * (uptake_a + uptake_b - growth_ye * 0.041 / 0.0364))


# Public-path regressions, independent balances, and failure qualification.
@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_native_oxygen_outputs_match_independent_equation_and_preserve_carbon(run):
    """Reported rates use accepted replay states and leave solver states unchanged.

    Parameters
    ----------
    run : str
        F10 or F11 source configuration for a short native solve.
    """
    case, mechanism, thermo = _inputs(run)
    assembly = build_bioreactor(canonical_input(case, mechanism), thermo_path=thermo)
    history = assembly.solve()[0]
    # Native kg/m3 is numerically g/L; every species is read by name.
    concentrations = {name: history.mass_j_liquid0[:, i] / np.asarray(history.vessel_vol).reshape(-1)
                      for i, name in enumerate(assembly.phase.name_species)}  # [g/L]
    expected = _specific_demand(concentrations, mechanism['parameters']['coefficients'])  # [g O2/(gDW h)]
    np.testing.assert_allclose(np.asarray(history.specific_oxygen_uptake_liquid0).reshape(-1),
                               expected, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(history.oxygen_uptake_liquid0).reshape(-1),
                               expected * concentrations['biomass'], rtol=1e-12)
    plain = deepcopy(mechanism)
    del plain['model']['kinetics']['reported_rates']
    baseline = build_bioreactor(canonical_input(case, plain), thermo_path=thermo).solve()[0]
    np.testing.assert_array_equal(history.time, baseline.time)
    np.testing.assert_array_equal(history.mass_j_liquid0, baseline.mass_j_liquid0)
    assert not hasattr(baseline, 'oxygen_uptake_liquid0')


def test_reported_rate_units_and_unknown_rule_fail_explicitly():
    """An output declaration cannot relabel a material source or invent a rule."""
    case, mechanism, thermo = _inputs()
    reports = mechanism['model']['kinetics']['reported_rates']
    reports['oxygen_uptake']['rule'] = 'absent_rule'
    with pytest.raises(ValueError, match='kinetic outputs reference undeclared rules'):
        build_bioreactor(canonical_input(case, mechanism), thermo_path=thermo)
    case, mechanism, thermo = _inputs()
    name = next(iter(mechanism['model']['kinetics']['species_mass_rates'].values()))
    mechanism['model']['kinetics']['reported_rates']['oxygen_uptake']['rule'] = name
    mechanism['model']['kinetics']['reported_rates']['oxygen_uptake']['unit'] = '1/h'
    with pytest.raises(ValueError, match='conflicting'):
        build_bioreactor(canonical_input(case, mechanism), thermo_path=thermo)


def test_inactive_rule_branch_still_requires_declared_inputs():
    case, mechanism, thermo = _inputs()
    rule = mechanism['model']['kinetics']['rule_graph'][0]
    rule['expression'] = {'op': 'greater-select', 'threshold': 0., 'args': [
        1., rule['expression'], {'condition': 'missing'}]}
    with pytest.raises(ValueError, match='unknown condition.*missing'):
        build_bioreactor(canonical_input(case, mechanism), thermo_path=thermo)


def test_oxygen_replay_uses_both_sides_of_a_dilution_event():
    """Well-mixed dilution changes volumetric demand without a stale live phase."""
    case, mechanism, thermo = _inputs()
    mechanism['recipes'][case['recipe']['name']] = [
        {'event_type': 'feed', 'time': 0.1, 'volume_l': 0.1, 'volume_basis': 'solution', 'composition': 'nutrient-free',
         'concentrations_g_l': {}, 'density_kg_l': 1.}]
    # Synthetic 0.1 L carrier addition at 0.1 h to the 1 L source fixture.
    assembly = build_bioreactor(canonical_input(case, mechanism), thermo_path=thermo)
    histories = assembly.solve()
    assert len(histories) == 2
    before, after = histories
    for history in histories:
        concentrations = {name: history.mass_j_liquid0[:, i] / np.asarray(history.vessel_vol).reshape(-1)
                          for i, name in enumerate(assembly.phase.name_species)}  # [g/L]
        expected = _specific_demand(concentrations, mechanism['parameters']['coefficients'])
        np.testing.assert_allclose(np.asarray(history.oxygen_uptake_liquid0).reshape(-1),
                                   expected * concentrations['biomass'], rtol=1e-12)
    assert before.time[-1] == after.time[0]
    assert before.oxygen_uptake_liquid0[-1] > after.oxygen_uptake_liquid0[0]


@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_reconciled_reported_rates_preserve_inventory(run):
    """Generic reported rules replay through native outputs without changing states."""
    folder = RECONCILIATION / run
    path = folder / 'mechanism.json'
    config = json.loads(path.read_text())
    config['operation']['runtime'] = {'unit': 'h', 'value': 0.2}  # [h]; pre-feed replay check.
    config['recipes'][run] = []
    plain = deepcopy(config)
    config['model']['kinetics']['kinetic_outputs']['reported_rates'] = {
        'glucose_demand': {'rule': 'glucose_flux', 'unit': 'mmol/(gDW h)',
                           'basis': 'Glucose kinetic target per dry biomass.'}}
    for rule in ('q_oxygen', 'oxygen_uptake'):
        del config['rate_provider']['output_units'][rule]
    assembly = build_bioreactor(config, thermo_path=folder / 'thermo.json')
    history = assembly.solve()[0]
    baseline = build_bioreactor(plain, thermo_path=folder / 'thermo.json').solve()[0]
    np.testing.assert_array_equal(history.mass_j_liquid0, baseline.mass_j_liquid0)
    np.testing.assert_array_equal(history.biomass_kg_liquid0, baseline.biomass_kg_liquid0)
    np.testing.assert_array_equal(history.vessel_vol, baseline.vessel_vol)
    index = assembly.phase.name_species.index('glucose')
    glucose = history.mass_j_liquid0[:, index]/history.vessel_vol.reshape(-1)  # [g/L].
    p = config['parameters']['coefficients']
    thermo = json.loads((folder / 'thermo.json').read_text())
    expected = p['qS_max']*glucose/(p['K_S']+glucose)*1000/thermo['glucose']['mw']  # [mmol/(gDW h)]; 1000 mmol/mol.
    np.testing.assert_allclose(np.asarray(history.glucose_demand_liquid0).reshape(-1), expected, rtol=1e-12)


@pytest.mark.parametrize('backend', ['scipy', pytest.param('assimulo', marks=pytest.mark.assimulo)])
@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_reconciled_oxygen_matches_equation_and_preserves_carbon(run, backend):
    """Native reports match independent Eq19 and preserve all physical states."""
    if backend == 'assimulo':
        pytest.importorskip('assimulo.solvers.sundials')
    folder = RECONCILIATION / run
    config = json.loads((folder / 'mechanism.json').read_text())
    config['operation']['runtime'] = {'unit': 'h', 'value': 0.2}  # [h]; pre-feed replay.
    config['numerical']['backend'] = backend
    if backend == 'assimulo':
        config['numerical']['jacobian_relative_step'] = None
        config['numerical']['jacobian_state_scale'] = None
    config['recipes'][run] = []
    plain = deepcopy(config)
    del plain['model']['kinetics']['kinetic_outputs']['reported_rates']
    for rule in ('q_oxygen', 'oxygen_uptake'):
        del plain['rate_provider']['output_units'][rule]
    assembly = build_bioreactor(config, thermo_path=folder / 'thermo.json')
    history = assembly.solve()[0]
    baseline = build_bioreactor(plain, thermo_path=folder / 'thermo.json').solve()[0]
    for field in ('time', 'mass_j_liquid0', 'biomass_kg_liquid0', 'product_g_liquid0', 'vessel_vol'):
        np.testing.assert_array_equal(getattr(history, field), getattr(baseline, field))
    concentrations = {name: history.mass_j_liquid0[:, i]/history.vessel_vol.reshape(-1)
                      for i, name in enumerate(assembly.phase.name_species)}  # [g/L].
    expected = _specific_demand(concentrations, config['parameters']['coefficients'])  # [g O2/(gDW h)].
    np.testing.assert_allclose(history.specific_oxygen_uptake_liquid0.reshape(-1), expected, rtol=1e-12)
    np.testing.assert_allclose(history.oxygen_uptake_liquid0.reshape(-1), expected*concentrations['biomass'], rtol=1e-12)
    np.testing.assert_allclose(history.accepted_oxygen_uptake_liquid0.reshape(-1),
                               expected*concentrations['biomass'], rtol=2e-6, atol=1e-12)
    assert assembly.mechanism.reported_rates['specific_oxygen_uptake']['unit'] == 'g/(gDW h)'
    assert assembly.mechanism.reported_rates['oxygen_uptake']['unit'] == 'g/(L h)'


def test_reconciled_reporting_reads_population_on_both_event_sides():
    """Replay uses the accepted auxiliary population rather than live solve state."""
    config = json.loads((RECONCILIATION/'F10/mechanism.json').read_text())
    config['operation']['runtime'] = {'unit': 'h', 'value': .2}  # [h]; short withdrawal fixture.
    config['recipes']['F10'] = [{'event_type': 'sample', 'time': .1,
                                'volume': {'unit': 'L', 'value': .1}}]  # [h], [L]; remove 10% of initial liquid.
    kinetics = config['model']['kinetics']
    kinetics['rule_graph'].append({'identifier': 'population_report', 'expression': {'state': 'biomass_kg'}})
    kinetics['kinetic_outputs']['reported_rates']['population_report'] = {
        'rule': 'population_report', 'unit': 'kgDW', 'basis': 'Accepted dry biomass inventory'}
    config['rate_provider']['output_units']['population_report'] = 'kgDW'
    histories = build_bioreactor(config, thermo_path=THERMO).solve()
    assert len(histories) == 2
    for history in histories:
        np.testing.assert_array_equal(history.population_report_liquid0, history.biomass_kg_liquid0)
    np.testing.assert_allclose(histories[1].population_report_liquid0[0],
                               .9*histories[0].population_report_liquid0[-1], rtol=1e-12)


@pytest.mark.parametrize('change, message', [
    ('rule', 'undeclared rules'), ('unit', 'conflicting'), ('basis', 'named rule, unit and physical basis')])
def test_reconciled_reporting_rejects_invalid_declarations(change, message):
    """Reporting cannot invent rules, relabel network units or omit its basis."""
    config = json.loads((RECONCILIATION/'F10/mechanism.json').read_text())
    report = {'rule': 'glucose_flux', 'unit': 'mmol/(gDW h)', 'basis': 'Kinetic glucose demand'}
    report[change] = {'rule': 'absent_rule', 'unit': '1/h', 'basis': ''}[change]
    config['model']['kinetics']['kinetic_outputs']['reported_rates'] = {'diagnostic': report}
    with pytest.raises(ValueError, match=message):
        build_bioreactor(config, thermo_path=THERMO)


@pytest.mark.parametrize('backend', ['scipy', pytest.param('assimulo', marks=pytest.mark.assimulo)])
def test_accepted_flux_report_obeys_active_bound_and_preserves_states(backend):
    """A zero growth cap separates accepted growth from its positive target."""
    if backend == 'assimulo':
        pytest.importorskip('assimulo.solvers.sundials')
    config = json.loads((RECONCILIATION/'F10/mechanism.json').read_text())
    config['operation']['runtime'] = {'unit': 'h', 'value': .02}  # [h]; short constrained batch.
    config['recipes']['F10'] = []
    config['numerical']['backend'] = backend
    if backend == 'assimulo':
        config['numerical']['jacobian_relative_step'] = None
        config['numerical']['jacobian_state_scale'] = None
    for reaction in config['network']['reactions']:
        if reaction['identifier'] == 'growth':
            reaction['lower'] = reaction['upper'] = 0.  # [1/h]; independently prescribed zero-growth bound.
    plain = deepcopy(config)
    reports = config['model']['kinetics']['kinetic_outputs']['reported_rates']
    reports['accepted_growth'] = {
        'expression': {'accepted_flux': 'growth'}, 'unit': '1/h',
        'basis': 'Accepted network growth per hour'}
    reports['requested_growth'] = {
        'rule': config['model']['kinetics']['kinetic_outputs']['growth'],
        'unit': '1/day', 'basis': 'Kinetic growth target per day'}
    history = build_bioreactor(config, thermo_path=THERMO).solve()[0]
    baseline = build_bioreactor(plain, thermo_path=THERMO).solve()[0]
    # The active equality bound fixes growth exactly; atol covers the closure's
    # documented 2e-7 relative feasibility allowance at its unit growth scale.
    np.testing.assert_allclose(history.accepted_growth_liquid0, 0., atol=2e-7, rtol=0.)
    assert np.all(history.requested_growth_liquid0 > 0.)
    for field in ('time', 'mass_j_liquid0', 'biomass_kg_liquid0', 'vessel_vol'):
        np.testing.assert_array_equal(getattr(history, field), getattr(baseline, field))


@pytest.mark.parametrize('leaf', ['accepted_flux', 'state', 'condition', 'parameter',
                                  'constant', 'concentration', 'source_rate'])
def test_report_rejects_unavailable_reference(leaf):
    config = json.loads((RECONCILIATION/'F10/mechanism.json').read_text())
    config['model']['kinetics']['kinetic_outputs']['reported_rates']['invalid_flux'] = {
        'expression': {leaf: 'absent'}, 'unit': '1/h', 'basis': 'Growth'}
    with pytest.raises(ValueError, match='reported_rates.invalid_flux: unknown .*absent'):
        build_bioreactor(config, thermo_path=THERMO)


@pytest.mark.parametrize('reverse_reactions', [False, True])
def test_accepted_oxygen_is_zero_for_a_closed_network_with_positive_targets(reverse_reactions):
    """Zero reaction bounds imply zero oxygen use despite positive kinetic demand."""
    config = json.loads((RECONCILIATION/'F10/mechanism.json').read_text())
    config['operation']['runtime'] = {'unit': 'h', 'value': .02}  # [h]; short closed-network fixture.
    config['recipes']['F10'] = []
    for reaction in config['network']['reactions']:
        reaction['lower'] = reaction['upper'] = 0.  # [declared network flux units]; no accepted reaction.
    if reverse_reactions:
        config['network']['reactions'].reverse()
    assembly = build_bioreactor(config, thermo_path=THERMO)
    history = assembly.solve()[0]
    assert np.all(history.oxygen_uptake_liquid0 > 0.)
    # An exactly fixed zero network has zero oxygen demand, independently of
    # yield coefficients, reaction order, and the kinetic target magnitude.
    # The 1e-14 g/(L h) absolute arithmetic budget is stricter than the nominal
    # 1e-12 report budget: fixed zero fluxes require no integration-error allowance.
    np.testing.assert_allclose(history.accepted_oxygen_uptake_liquid0, 0., atol=1e-14, rtol=0.)
    np.testing.assert_allclose(history.biomass_kg_liquid0, config['state']['biomass_kg'],
                               rtol=1e-12, atol=0.)  # Integration roundoff; no growth or withdrawal.
