"""Independent balances verify the configured native fed-batch demonstration."""

from .input_helpers import canonical_input, read_input_json, input_sections

from functools import partial
import json
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from PharmaPy.Bioreactors import predict_measurements, read_observations

ROOT = Path(__file__).parents[2]
EXAMPLE = ROOT / 'examples/bioreactors/ecoli_ye_fed_batch'
pytestmark = [pytest.mark.integration, pytest.mark.slow]
DIRECT = EXAMPLE / 'direct'


# Real fixture construction and independent qualification helpers.
def _culture_reference_rhs(t, y, *, p, flow, feed):
    """Evaluate independent concentration and volume balances.

    Parameters
    ----------
    t : float
        Integration time [h].
    y : ndarray
        Ordered state vector; component units and order are specified in Notes.
    p : dict
        Declared uptake capacities [g/(g biomass h)], concentration constants [g/L], and yields [g/g] on the example's stated mass bases.
    flow : float
        Inlet volume flow [L/h].
    feed : ndarray
        Ordered inlet species concentrations [g/L].

    Returns
    -------
    list of float
        Species concentration derivatives [g/(L h)] and volume derivative [L/h].

    Notes
    -----
    State columns are biomass, glucose, acetate, fraction_a, fraction_b
    [g/L], followed by volume [L]; the independent time basis is h.
    """
    x, s, a, ya, yb = np.maximum(y[:5], 0.)  # [g/L]
    qs = p['qS_max']*s/(s+p['K_S'])  # [g/(gDW h)]
    qa = p['qYEF_A_max']*ya/(ya+p['K_YEF_A'])  # [g/(gDW h)]
    qb = p['qYEF_B_max']*yb/(yb+p['K_YEF_B'])  # [g/(gDW h)]
    ox = qs/(1+qa/p['Ki_YEA_qSox']+qb/p['Ki_YEB_qSox']) * p['K_qSox']/(p['K_qSox']+qs)  # [g/(gDW h)]
    ac = p['qAc_max']*a/(a+p['K_A'])/(1+s/p['Ki_AS'])  # [g/(gDW h)]
    mu = ((ox-p['qm'])*p['Y_XSem']+qa*p['Y_XYEF_A']
          +qb*p['Y_XYEF_B']+ac*p['Y_XA'])  # [1/h]
    reaction = x*np.array([mu, -qs, (qs-ox)*p['Y_AS']-ac, -qa, -qb])  # [g/(L h)]
    return np.r_[reaction+flow/y[-1]*(feed-y[:5]), flow]


def _rename_culture_inputs(value, *, renamed):
    """Rename configured species without changing the process equations.

    Parameters
    ----------
    value : object
        JSON-compatible content; numeric physical values are preserved.
    renamed : dict of str
        Original-to-new identifier mapping; numeric physical values are unchanged.

    Returns
    -------
    object
        Input content with species identifiers consistently renamed.
    """
    if isinstance(value, dict):
        return {renamed.get(k, k): _rename_culture_inputs(v, renamed=renamed) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rename_culture_inputs(v, renamed=renamed) for v in value]
    return renamed.get(value, value) if isinstance(value, str) else value


def independent_solution(case, config, times):
    """Source equations in concentrations, independent of native rule evaluation.

    Parameters
    ----------
    case : dict
        Operating input with explicit time, volume, temperature, and recipe units.
    config : dict
        Biological input; species, coefficients, bounds, and flux bases retain their declared units.
    times : ndarray
        Requested sampling times [h] for the independent concentration oracle.

    Returns
    -------
    ndarray
        Rows at requested times [h]; columns are five concentrations [g/L] followed by volume [L].
    """
    p = config['parameters']['coefficients']
    species = ['biomass', 'glucose', 'acetate', 'fraction_a', 'fraction_b']
    thermo = read_input_json(DIRECT / 'inputs' / case['recipe']['name'] / 'thermo.json')
    volume = case['operation']['initial_volume']['value']  # [L]
    y = np.array([config['state']['species']['amounts'][n] * thermo[n]['mw'] / volume  # [first five entries: g/L; final entry: L]
                  for n in species] + [volume])
    events = config['recipes'][case['recipe']['name']]
    end = case['operation']['runtime']['value']  # [h]
    assert case['recipe']['time_unit'] == 'h'
    for event in events:
        for field, unit in [('volume', 'L'), ('volume_flow', 'L/h'), ('concentrations', 'g/L')]:
            if field in event:
                assert event[field]['unit'] == unit
    boundaries = sorted({0., end, *(e['time'] for e in events)})  # [h]
    prediction = np.full((len(times), 6), np.nan)  # [first five columns: g/L; final column: L]
    flow = 0.  # [L/h]
    feed = np.zeros(5)  # [g/L]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        for e in (e for e in events if e['time'] == start):
            if e['event_type'] == 'flow':
                flow = e['volume_flow']['value']  # [L/h]
                feed = np.array([e['concentrations']['values'].get(n, 0.) for n in species])  # [g/L]
            elif e['event_type'] == 'sample':
                y[-1] -= e['volume']['value']  # [L]
            else:
                added = e['volume']['value']  # [L]
                stock = np.array([e['concentrations']['values'].get(n, 0.) for n in species])  # [g/L]
                y[:5] = (y[:5]*y[-1] + stock*added)/(y[-1]+added)  # [g/L]
                y[-1] += added  # [L]

        rhs = partial(_culture_reference_rhs, p=p, flow=flow, feed=feed)

        # Keep Radau error targets below the comparison budgets and cap steps
        # at half the 0.1 h output interval to resolve changes between samples.
        solved = solve_ivp(rhs, (start, stop), y, method='Radau', rtol=1e-10,
                           atol=1e-12, max_step=.05, dense_output=True)
        assert solved.success
        mask = (times >= start) & (times < stop)
        if mask.any():
            prediction[mask] = solved.sol(times[mask]).T
        y = solved.y[:, -1]  # [first five entries: g/L; final entry: L]
    prediction[times == end] = y  # [first five entries: g/L; final entry: L]
    return prediction


@pytest.fixture(scope='module')
def native_runs(tmp_path_factory):
    """Run both real example backends in isolated temporary directories.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Factory for isolated temporary artifact directories.

    Yields
    ------
    dict
        Notebook execution namespace containing actual native results, inputs, and their explicit units.
    """
    output = tmp_path_factory.mktemp('ecoli_ye')
    namespace = {'__name__': '__notebook__'}
    notebook = read_input_json(DIRECT / 'workflow.ipynb')
    for step, cell in enumerate((c for c in notebook['cells'] if c['cell_type'] == 'code'), 1):
        exec(compile(''.join(cell['source']), f'workflow:step-{step}', 'exec'), namespace)
        if step == 1:
            namespace['EXPORT_DIR'] = output
    yield namespace
    plt.close('all')


# Public-path regressions, independent balances, and failure qualification.
@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_native_feed_inventory_and_independent_kinetics(native_runs, run):
    case, config = next((c, m) for c, m in map(input_sections, native_runs['configurations']) if c['recipe']['name'] == run)
    assert native_runs['assemblies'][run].input_audit()['feed_composition'] == 'COMPLETE'
    rows = native_runs['tables'][run]
    times = np.array([r['time_h'] for r in rows])  # [h]
    keys = ['biomass_g_l', 'glucose_g_l', 'acetate_g_l', 'fraction_a_g_l', 'fraction_b_g_l', 'volume_l']
    values = np.array([[r[k] for k in keys] for r in rows])  # [g/L for five species, L for volume]
    assert np.isfinite(values).all() and values.min() >= -1e-10
    events = config['recipes'][run]
    # Ignore discontinuity sides in the continuous comparison; test those exactly below.
    smooth = np.ones(len(times), dtype=bool)
    for e in events:
        smooth &= ~np.isclose(times, e['time'], atol=1e-8, rtol=0.)
    expected = independent_solution(case, config, times[smooth])  # [g/L for five species, L for volume]
    # Compare concentrations to 20 ppm of the larger of 1 g/L and the
    # reference magnitude. The absolute floor covers depleted species.
    np.testing.assert_allclose(values[smooth, :5], expected[:, :5], atol=2e-5, rtol=2e-5)
    # Piecewise constant flow integrates exactly up to arithmetic roundoff.
    np.testing.assert_allclose(values[smooth, 5], expected[:, 5], atol=1e-11, rtol=0.)
    volume = case['operation']['initial_volume']['value']  # [L]
    flow = 0.  # [L/h]
    previous = 0.  # [h]
    for e in events:
        volume += flow*(e['time']-previous)  # [L]
        previous = e['time']  # [h]
        if e['event_type'] == 'flow':
            flow = e['volume_flow']['value']  # [L/h]
        else:
            volume += e['volume']['value'] * (-1 if e['event_type'] == 'sample' else 1)
        hits = np.flatnonzero(np.isclose(times, e['time'], atol=1e-9, rtol=0.))
        if e["event_type"] in {'sample', 'feed'}:
            assert len(hits) == 2
            before, after = rows[hits[0]], rows[hits[1]]
            for n in ['biomass', 'glucose', 'acetate', 'fraction_a', 'fraction_b']:
                if e['event_type'] == 'sample':
                    np.testing.assert_allclose(after[n+'_g_l'], before[n+'_g_l'], atol=1e-10)
                else:
                    addition = e['volume']['value']*e['concentrations']['values'].get(n, 0.)  # [g]
                    np.testing.assert_allclose(after[n+'_g']-before[n+'_g'], addition, atol=1e-10)
    volume += flow*(case['operation']['runtime']['value']-previous)  # [L]
    assert rows[-1]['volume_l'] == pytest.approx(volume, abs=1e-11)
    assert (native_runs['EXPORT_DIR'] / run / 'trajectories.csv').exists()


@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_declared_predictions_match_workbook_columns(native_runs, run):
    declaration = read_input_json(EXAMPLE / 'reference/observations.json')
    assert native_runs['assemblies'][run].input_audit()['feed_composition'] == 'COMPLETE'
    rows = native_runs['tables'][run]
    # Use the first row at each endpoint for pre-event readings. Zero placeholders
    # request predictions independently of any experimental measurements.
    end = next(row for row in rows if row['time_h'] == rows[-1]['time_h'])
    samples = {name: dict(time_h=[end['time_h'], 0.], g_l=[0., 0.])  # [h, g/L]
               for name in declaration['fields']}
    observations = read_observations(declaration, samples)
    assembly = native_runs['assemblies'][run]
    histories = native_runs['solutions'][run][1]
    predictions = predict_measurements(assembly, histories, declaration, observations)
    for name, field in predictions.measurements.items():
        column = name + '_g_l'
        expected = [rows[0][column], end[column]]  # [g/L] sorted into native time order
        np.testing.assert_allclose(field.values, expected, rtol=1e-12)  # unit-conversion roundoff


def test_notebook_adapter_accepts_renamed_species_and_new_recipe(tmp_path):
    notebook = read_input_json(DIRECT / 'workflow.ipynb')
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    namespace = {}
    for cell in cells[:2]:
        exec(''.join(cell['source']), namespace)
    properties = read_input_json(namespace['INPUT_DIRS'][0] / 'thermo.json')
    names = list(properties)
    renamed = {n: f'component_{i}' for i, n in enumerate(names)}

    rename = partial(_rename_culture_inputs, renamed=renamed)

    config = rename(namespace['configurations'][0])
    config['model']['kinetics'].pop('reported_rates')
    config['operation']['runtime']['value'] = .4
    config['recipes'][config['operation']['recipe']['name']] = [
        dict(time=.1, event_type='flow', composition='supplied', volume_flow={'value': .1, 'unit': 'L/h'},
             concentrations={'values': {renamed['glucose']: 1.}, 'unit': 'g/L'},
             density={'value': 1., 'unit': 'kg/L'}),
        dict(time=.2, event_type='feed', composition='nutrient-free', volume={'value': .1, 'unit': 'L'},
             concentrations={'values': {}, 'unit': 'g/L'},
             density={'value': 1., 'unit': 'kg/L'}, volume_basis='solution'),
        dict(time=.3, event_type='sample', volume={'value': .05, 'unit': 'L'}),
    ]
    thermo = rename(properties)
    path = tmp_path / 'thermo.json'
    path.write_text(json.dumps(thermo))
    namespace.update(configurations=[config], INPUT_DIRS=[tmp_path])
    for cell in cells[2:5]:
        exec(''.join(cell['source']), namespace)
    phase, history = namespace['solutions'][config['operation']['recipe']['name']]
    assert set(phase.name_species) == set(renamed.values())
    assert history[-1].vessel_vol[-1] == pytest.approx(.00108, abs=1e-12)
    assert np.isfinite(history[-1].mass_j_liquid0).all()


def test_alternative_units_preserve_full_forward_trajectories(native_runs):
    notebook = read_input_json(DIRECT / 'workflow.ipynb')
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    namespace = {}
    for cell in cells[:2]:
        exec(''.join(cell['source']), namespace)
    configurations = deepcopy(namespace['configurations'])
    for folder, config in zip(namespace['INPUT_DIRS'], configurations):
        thermo = read_input_json(folder / 'thermo.json')
        op, numerics = config['operation'], config['numerical']
        op['initial_volume'] = dict(unit='mL', value=op['initial_volume']['value']*1000.)
        op['runtime'] = dict(unit='min', value=op['runtime']['value']*60.)
        numerics['step'] = dict(unit='s', value=numerics['step']['value']*3600.)
        numerics['maximum_step'] = dict(unit='min', value=numerics['maximum_step']['value']/60.)
        state = config['state']['species']
        state['amounts'] = {n: v*thermo[n]['mw'] for n, v in state['amounts'].items()}
        state['unit'] = 'g'
        for event in config['recipes'][config['operation']['recipe']['name']]:
            event['time'] = dict(unit='min', value=event['time']*60.)
            if 'volume_flow' in event:
                event['volume_flow'] = dict(unit='mL/min', value=event['volume_flow']['value']*1000./60.)
            if 'volume' in event:
                event['volume'] = dict(unit='mL', value=event['volume']['value']*1000.)
            if 'concentrations' in event:
                event['concentrations'] = dict(unit='mmol/L', values={
                    n: v*1000./thermo[n]['mw'] for n, v in event['concentrations']['values'].items()})
            if 'density' in event:
                event['density'] = dict(unit='kg/m3', value=event['density']['value']*1000.)
        kinetics = config['model']['kinetics']
        for species, output in list(kinetics['species_mass_rates'].items()):
            name = output + '_converted'
            kinetics['rule_graph'].append(dict(identifier=name, expression={
                'op': 'multiply', 'args': [{'ref': output}, 1000./(60.*thermo[species]['mw'])]}))
            kinetics['species_mass_rates'][species] = name
        kinetics['rate_unit'] = 'mol/(m3 min)'
    namespace['configurations'] = configurations
    for cell in cells[2:5]:
        exec(''.join(cell['source']), namespace)
    for run, rows in namespace['tables'].items():
        reference = native_runs['tables'][run]
        # Compare both sides of every event as well as the continuous trajectories.
        np.testing.assert_allclose([list(r.values()) for r in rows],
                                   [list(r.values()) for r in reference], rtol=2e-6, atol=2e-6)


def test_builder_rejects_conflicting_quantity_declarations(native_runs):
    from PharmaPy.Bioreactors import build_bioreactor
    document = deepcopy(native_runs['configurations'][0])
    document['recipes'][document['operation']['recipe']['name']] = [
        dict(time=0., event_type='sample', volume_l=1., volume=dict(value=2., unit='L'))]
    with pytest.raises(ValueError, match='unsupported.*volume_l'):
        build_bioreactor(document, thermo_path=str(DIRECT / 'inputs/F10/thermo.json'))



@pytest.mark.parametrize('backend', ['scipy', 'fixed-step'])
@pytest.mark.parametrize('policy', ['working-volume', 'native'])
def test_configured_multiple_inlets_stop_and_sampling(backend, policy):
    from PharmaPy.Bioreactors import build_bioreactor
    case, config = [read_input_json(DIRECT / 'inputs/F10' / f)
                    for f in ('case.json', 'mechanism.json')]
    case['operation'].update(runtime=dict(value=1., unit='h'), volume_policy=policy)
    case['numerics']['backend'] = backend
    if backend == 'fixed-step':
        case['numerics'] = {k: v if k in {'backend', 'step'} else None
                            for k, v in case['numerics'].items()}
    for rule in config['model']['kinetics']['rule_graph']:
        rule['expression'] = 0.
    # Solvent-only inlets have the same native and declared density in this fixture.
    config['recipes'][case['recipe']['name']] = [
        dict(time=0., event_type='flow', inlet='first', volume_l_h=.1,
             concentrations_mmol_l={}, composition='nutrient-free', density_kg_l=1.),
        dict(time=0., event_type='flow', inlet='second', volume_l_h=.2,
             concentrations_mmol_l={}, composition='nutrient-free', density_kg_l=1.),
        dict(time=.5, event_type='flow', inlet='first', volume_l_h=0.),
        dict(time=.5, event_type='sample', volume_l=.115),
        dict(time=.75, event_type='flow', inlet='second', volume_l_h=0.),
    ]
    case['recipe']['require_complete_inputs'] = True
    assembly = build_bioreactor(canonical_input(case, config), thermo_path=str(DIRECT / 'inputs/F10/thermo.json'))
    initial = assembly.phase.mass_j.copy()
    result = assembly.solve()
    carrier = list(assembly.phase.name_species).index(assembly.carrier_species)
    expected = initial.copy()
    expected[carrier] += .15
    expected *= .9
    expected[carrier] += .05
    np.testing.assert_allclose(result[-1].mass_j_liquid0[-1], expected, rtol=1e-9, atol=1e-12)
    assert result[-1].vessel_vol[-1] == pytest.approx(.001085, abs=1e-12)
    assert assembly.unit.inlet_connections == []
    assert assembly.diagnostics(result)['optimization'] is None


def test_batch_rejects_continuous_inlet():
    from PharmaPy.Bioreactors import build_bioreactor
    case, config = [read_input_json(DIRECT / 'inputs/F10' / f)
                    for f in ('case.json', 'mechanism.json')]
    case['operation']['mode'] = 'batch'
    config['recipes'][case['recipe']['name']] = [dict(time=0., event_type='flow', volume_l_h=.1)]
    with pytest.raises(ValueError, match='fed-batch'):
        build_bioreactor(canonical_input(case, config), thermo_path=str(DIRECT / 'inputs/F10/thermo.json')).solve()


def test_configured_kinetics_accepts_shared_blank_template_sections():
    from PharmaPy.Bioreactors import build_bioreactor
    case, config = [read_input_json(DIRECT / 'inputs/F10' / f)
                    for f in ('case.json', 'mechanism.json')]
    template = read_input_json(ROOT / 'doc/online_docs/bioreactors/templates/mechanism.json')
    template['model']['kinetics'].update(config['model']['kinetics'])
    config['model'] = template['model']
    original = deepcopy((case, config))
    assembly = build_bioreactor(canonical_input(case, config), thermo_path=str(DIRECT / 'inputs/F10/thermo.json'))
    assert type(assembly.mechanism).__name__ == 'ConfiguredRates'
    assert (case, config) == original


def test_configured_batch_uses_the_same_builder_and_balances():
    from PharmaPy.Bioreactors import build_bioreactor
    case, config = [read_input_json(DIRECT / 'inputs/F10' / f)
                    for f in ('case.json', 'mechanism.json')]
    case['operation'].update(mode='batch', runtime=dict(value=2., unit='h'))
    config['recipes'][case['recipe']['name']] = []
    assembly = build_bioreactor(canonical_input(case, config), thermo_path=str(DIRECT / 'inputs/F10/thermo.json'))
    result, = assembly.solve()
    expected = independent_solution(case, config, result.time/3600.)
    names = list(assembly.phase.name_species)
    indices = [names.index(n) for n in ['biomass', 'glucose', 'acetate', 'fraction_a', 'fraction_b']]
    concentrations = result.mass_j_liquid0[:, indices] / np.asarray(result.vessel_vol).reshape(-1, 1)
    np.testing.assert_allclose(concentrations, expected[:, :5], atol=1e-7, rtol=1e-6)


@pytest.mark.assimulo
def test_workflow_notebook_schema():
    """Validate the raw workbook before a notebook reader can repair its IDs."""
    nbformat = pytest.importorskip('nbformat')
    document = read_input_json(DIRECT / 'workflow.ipynb')
    identifiers = [cell['id'] for cell in document['cells']]
    assert len(set(identifiers)) == len(identifiers)
    nbformat.validate(document)
