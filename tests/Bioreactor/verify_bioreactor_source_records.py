"""Source observations and single-counted F10/F11 feed accounting.

The locally reconstructed records are original processed operating/oxygen observations from
source revision c8d18b53, not generated evidence. These audits preserve
the nominal profile scenario and distinguish it from logged glucose-feed totals.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


from PharmaPy.Bioreactors import (
    BioreactorUnitConverter, build_bioreactor, predict_measurements, read_observations, sampling_times,
)
from PharmaPy.Bioreactors.diagnostics import observation_report
from .input_helpers import canonical_input, read_input_json


pytestmark = pytest.mark.integration


EXAMPLE = Path(__file__).parents[2] / 'examples/bioreactors/ecoli_ye_fed_batch'

# Direct RMSE at 4b97f77e, rounded upward to the next 0.001 g/L for reporting.
# Each pair is (post-initial sample count [-], regression ceiling [g/L]).
REPLAY_LIMITS = {
    'F10': {
        'biomass': {'batch': (7, 1.600), 'fed': (6, 2.123)},
        'glucose': {'batch': (11, 1.823), 'fed': (6, 2.101)},
        'acetate': {'batch': (11, 0.060), 'fed': (5, 0.178)},
    },
    'F11': {
        'biomass': {'batch': (7, 1.527), 'fed': (6, 1.910)},
        'glucose': {'batch': (11, 0.753), 'fed': (6, 2.650)},
        'acetate': {'batch': (11, 0.087), 'fed': (6, 0.132)},
    },
}


def test_reference_records_match_pinned_extraction():
    """Check all four measured records and both input pairs across checkout line endings."""
    folder = EXAMPLE / 'reference'
    manifest = read_input_json(folder / 'provenance.json')
    hashes = manifest['reference_sha256'].copy()
    assert set(hashes) == {'operating_records.json', 'oxygen_observations.json'}
    for run in ('F10', 'F11'):
        hashes[f'inputs/{run}/thermo.json'] = manifest['thermo_sha256']
        hashes[f'{run}.json'] = manifest['experiments'][run]['reference_sha256']
        hashes[f'inputs/{run}/mechanism.json'] = manifest['experiments'][run]['mechanism_sha256']
    for name, expected in hashes.items():
        assert (folder / name).is_file(), 'Run prepare_reference.py with the pinned checkout first'
        content = (folder / name).read_text(encoding='utf-8')
        assert hashlib.sha256(content.encode('utf-8')).hexdigest() == expected, name


@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_nominal_glucose_profile_is_one_feed_not_a_second_liquid(run):
    """The glucose log and profile share identity; recipes count only one.

    Parameters
    ----------
    run : str
        F10 or F11 operating record and nominal feed configuration.
    """
    source = read_input_json(EXAMPLE / 'reference/operating_records.json')
    channels = source['experiments'][run]
    assert channels['Feed']['ilabname'] == 'Cumulated_feed_volume_glucose'
    assert source['raw_workbook']['columns']['Y:Z'] == 'Glu (Feed [V])'
    assert source['raw_workbook']['columns']['AA:AB'] == 'Glu (Profile)'
    assert channels['Acid']['vals'] == channels['Medium']['vals'] == []
    folder = EXAMPLE / 'reference/inputs' / run
    model = json.loads((folder / 'mechanism.json').read_bytes())
    events = model['recipes'][run]
    flows = [event for event in events if event['event_type'] == 'flow']
    np.testing.assert_allclose([e['time'] for e in flows], channels['Profile']['times'], rtol=0., atol=1e-12)
    assert all(e['volume_flow']['unit'] == 'L/h' for e in flows)
    # 600 g/L glucose stock, paper Table 2 and S3 Constants/LabScale.
    np.testing.assert_allclose([e['volume_flow']['value'] * 600. for e in flows], channels['Profile']['vals'], rtol=1e-12)
    end_h = model['operation']['runtime']['value']  # [h]
    boundaries_h = np.r_[channels['Profile']['times'], end_h]  # [h]
    nominal_glucose = np.dot(np.diff(boundaries_h), channels['Profile']['vals'])  # [g]
    assert nominal_glucose == pytest.approx(103.5, abs=1e-12)  # [g]; independent profile sum
    assert nominal_glucose / 600. == pytest.approx(0.1725, abs=1e-12)  # [L]
    # Direct copies must preserve every nonzero operation, including its order.
    for channel, kind in [('Base', 'feed'), ('Sample', 'sample')]:
        series = channels[channel]
        expected = [(t, v) for t, v in zip(series['times'], series['vals']) if v]  # [h, L]
        actual = [(e['time'], e['volume']['value']) for e in events if e['event_type'] == kind]  # [h, L]
        assert all(e['volume']['unit'] == 'L' for e in events if e['event_type'] == kind)
        np.testing.assert_array_equal(actual, expected)
    # Actual logged feed volumes differ from the nominal scenario: do not call
    # this discrepancy a second liquid and do not silently replace either record.
    assert not np.isclose(sum(channels['Feed']['vals']), nominal_glucose / 600., rtol=0.01)


@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_original_measurements_have_traceable_sources_and_oxygen_is_not_assumed_nonlimiting(run):
    """Preserve source references and the measured low-DOT observations.

    Parameters
    ----------
    run : str
        F10 or F11 experiment identity.
    """
    oxygen = read_input_json(EXAMPLE / 'reference/oxygen_observations.json')
    observed = oxygen['experiments'][run]
    assert len(observed['time_h']) == len(observed['percent_air_saturation'])
    assert min(observed['percent_air_saturation']) < 30.  # [% air saturation]; stated control target
    assert oxygen['source']['revision'] == 'c8d18b53105f695af0d99ee0126544a623b6ff65'


@pytest.mark.slow
@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_source_measurements_reach_native_predictions(run):
    """Check direct predictions and report signed errors by run and phase.

    Parameters
    ----------
    run : str
        Source experiment identifier.
    """
    folder = EXAMPLE / 'reference'
    inputs = folder / 'inputs' / run
    declaration = read_input_json(folder / 'observations.json')
    data = read_input_json(folder / f'{run}.json')['measurements']
    observations = read_observations(declaration, data)
    model = json.loads((inputs / 'mechanism.json').read_bytes())
    assembly = build_bioreactor(model, thermo_path=inputs / 'thermo.json')
    assert assembly.input_audit()['feed_composition'] == 'COMPLETE'
    samples = sampling_times(observations)  # [s]
    histories = assembly.solve(report_times=samples)
    predicted = predict_measurements(assembly, histories, declaration, observations)
    assert predicted.measurements.keys() == data.keys() == REPLAY_LIMITS[run].keys()

    # Exclude initial conditions. The pre-event sample at feed start belongs to batch.
    start_h = min(e['time'] for e in model['recipes'][run] if e['event_type'] == 'flow')  # [h]
    start = BioreactorUnitConverter.convert(start_h, 'h', 's')  # [s]
    windows = {'batch': (samples[samples > 0].min(), start),
               'fed': (samples[samples > start].min(), samples[-1])}  # [s], inclusive
    report = observation_report(assembly, histories, declaration, observations, windows=windows)
    for name, source in data.items():
        times = np.asarray(source['time_h'])  # [h]
        order = np.argsort(times, kind='stable')
        measured = observations.measurements[name]
        result = predicted.measurements[name]
        np.testing.assert_array_equal(measured.values, np.asarray(source['g_l'])[order])
        np.testing.assert_array_equal(result.x, times[order] * 3600)  # [s], seconds per hour
        assert result.units == 'g/L' and result.event_side == 'pre'
        assert result.values.shape == times.shape and np.isfinite(result.values).all()
        errors = result.values - measured.values  # [g/L]
        for phase, (lower, upper) in windows.items():
            mask = (result.x >= lower) & (result.x <= upper)
            metrics = report['fields'][name]['metrics'][phase]
            count, ceiling = REPLAY_LIMITS[run][name][phase]  # [-], [g/L]
            assert metrics['count'] == count
            print(f'{run} {name} {phase} [g/L] n={count} RMSE={metrics["rmse"]:.6f} '
                  f'bias={metrics["bias"]:.6f} MAE={np.mean(abs(errors[mask])):.6f} '
                  f'max|error|={metrics["maximum_absolute"]:.6f}')
            for time, error in zip(times[order][mask], errors[mask]):
                print(f'  {time:g} h: {error:+.6f} g/L')
            assert metrics['rmse'] <= ceiling, (run, name, phase, metrics)


@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_baseline_predictions_cover_every_source_observation(run):
    folder = EXAMPLE / 'reference/inputs' / run
    declaration = read_input_json(EXAMPLE / 'reference/observations.json')
    source = read_input_json(EXAMPLE / f'reference/{run}.json')['measurements']
    observations = read_observations(declaration, source)
    for name, entry in source.items():
        np.testing.assert_array_equal(observations.measurements[name].values, entry['g_l'])
        np.testing.assert_allclose(observations.measurements[name].x,
                                   np.asarray(entry['time_h']) * 3600., rtol=1e-15)
    case = read_input_json(folder / 'case.json')
    mechanism = read_input_json(folder / 'mechanism.json')
    assembly = build_bioreactor(canonical_input(case, mechanism), thermo_path=str(folder / 'thermo.json'))
    histories = assembly.solve(report_times=sampling_times(observations))
    prediction = predict_measurements(assembly, histories, declaration, observations)
    post_declaration = copy.deepcopy(declaration)
    for field in post_declaration['fields'].values():
        field['event_side'] = 'post'
    post = predict_measurements(assembly, histories, post_declaration,
                                read_observations(post_declaration, source))
    names = list(assembly.phase.name_species)
    rows = np.concatenate([h.time for h in histories])
    masses = np.concatenate([h.mass_j_liquid0 for h in histories])
    volumes = np.concatenate([np.asarray(h.vessel_vol).reshape(-1) for h in histories])
    for name, measurement in prediction.measurements.items():
        values = measurement.values  # [declared field units]
        assert values.shape == observations.measurements[name].values.shape
        assert np.isfinite(values).all() and values.min() >= 0.
        # Independent read of the first recorded state at each sampling time [g/L].
        first = [np.flatnonzero(rows == t)[0] for t in observations.measurements[name].x]
        expected = masses[first, names.index(name)] / volumes[first]
        np.testing.assert_allclose(values, expected, rtol=1e-14)
        # Well-mixed withdrawal leaves concentrations unchanged, so the
        # declared pre-sample side is not a modeling choice here.
        np.testing.assert_allclose(post.measurements[name].values, values, rtol=1e-12)
    # Amount basis for a species that is not first in the phase: the molecular
    # weight must be the measured species' own, read here from thermo.json.
    assert names.index('glucose') > 0
    molar = copy.deepcopy(declaration)
    molar['fields']['glucose']['unit'] = 'mmol/L'
    glucose_mw = read_input_json(folder / 'thermo.json')['glucose']['mw']  # [g/mol]
    molar_source = copy.deepcopy(source)
    molar_source['glucose']['g_l'] = (np.asarray(source['glucose']['g_l']) * 1000. / glucose_mw).tolist()  # [mmol/L], declared column now converted
    molar_prediction = predict_measurements(assembly, histories, molar,
        read_observations(molar, molar_source))
    np.testing.assert_allclose(molar_prediction.measurements['glucose'].values,
                               prediction.measurements['glucose'].values * 1000. / glucose_mw, rtol=1e-14)


def test_reconciled_source_campaign(tmp_path):
    """Compare both mechanisms on the same prepared observations and operations."""
    import matplotlib.pyplot as plt
    from .test_bioreactor_ecoli_reconciliation import compare_campaigns, run_campaign

    inputs = EXAMPLE / 'reference/inputs'
    try:
        direct = run_campaign(EXAMPLE / 'direct', inputs, tmp_path / 'direct')
        reconciled = run_campaign(EXAMPLE / 'reconciliation', inputs / 'reconciliation',
                                  tmp_path / 'reconciliation')
        compare_campaigns(reconciled, direct)
    finally:
        plt.close('all')
