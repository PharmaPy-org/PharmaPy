"""Source observations and single-counted F10/F11 feed accounting.

The locally reconstructed records are original processed operating/oxygen observations from
source revision c8d18b53, not generated evidence. These audits preserve
the nominal profile scenario and distinguish it from logged glucose-feed totals.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


from PharmaPy.Bioreactors import build_bioreactor, predict_measurements, read_observations, sampling_times
from .input_helpers import read_input_json


pytestmark = pytest.mark.integration


EXAMPLE = Path(__file__).parents[2] / 'examples/bioreactors/ecoli_ye_fed_batch'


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
    """Exercise the prepared source inputs through the public measurement path.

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
    histories = assembly.solve(report_times=sampling_times(observations))
    predicted = predict_measurements(assembly, histories, declaration, observations)
    assert predicted.measurements.keys() == data.keys()
    for name, source in data.items():
        times = np.asarray(source['time_h'])  # [h]
        order = np.argsort(times, kind='stable')
        measured = observations.measurements[name]
        result = predicted.measurements[name]
        np.testing.assert_array_equal(measured.values, np.asarray(source['g_l'])[order])
        np.testing.assert_array_equal(result.x, times[order] * 3600)  # [s], seconds per hour
        assert result.units == 'g/L' and result.event_side == 'pre'
        assert result.values.shape == times.shape and np.isfinite(result.values).all()
