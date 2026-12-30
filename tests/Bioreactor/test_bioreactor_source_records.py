"""Offline checks of source preparation with synthetic channels and nominal inputs."""

from hashlib import sha256
import json

import pytest

from examples.bioreactors.ecoli_ye_fed_batch.prepare_reference import EXAMPLE, checked, source_recipe


pytestmark = pytest.mark.unit


def test_reference_properties_match_both_nominal_inputs():
    """Each run supplies the same pinned property table for private replay."""
    manifest = json.loads((EXAMPLE / 'reference/provenance.json').read_bytes())
    for run in ('F10', 'F11'):
        path = EXAMPLE / 'direct/inputs' / run / 'thermo.json'
        content = path.read_text(encoding='utf-8').encode('utf-8')
        assert sha256(content).hexdigest() == manifest['thermo_sha256']


# A changed byte must invalidate the input before parsing.
def test_source_digest_rejects_altered_contents():
    original = b'{"run":1}'
    digest = sha256(original).hexdigest()
    assert checked(original, digest, 'source.json') == original
    with pytest.raises(ValueError, match='SHA-256 mismatch for source.json'):
        checked(b'{"run":2}', digest, 'source.json')


@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_profile_is_single_counted_and_preserves_event_order(run):
    """One 6 g/h dose at 600 g/L is 0.01 L/h even with a separate pump log.

    Parameters
    ----------
    run : str
        Nominal input providing the event templates.
    """
    model = json.loads((EXAMPLE / 'direct/inputs' / run / 'mechanism.json').read_bytes())
    channels = {
        'Profile': dict(times=[1., 2.], vals=[6., 0.]),  # [h], [g/h], start then stop
        'Feed': dict(times=[1.], vals=[.009]),  # [h], [L], independent pump log
        'Base': dict(times=[.5], vals=[.002]),  # [h], [L], liquid addition
        'Sample': dict(times=[0., 1.], vals=[0., .003]),  # [h], [L], first draw is empty
    }
    events = source_recipe(model, channels)
    assert [event['event_type'] for event in events] == ['feed', 'flow', 'sample', 'flow']
    assert [event['time'] for event in events] == [.5, 1., 1., 2.]
    assert events[0]['volume'] == dict(unit='L', value=.002)
    assert events[2]['volume'] == dict(unit='L', value=.003)
    assert events[1]['volume_flow']['value'] == pytest.approx(.01, abs=1e-15)  # [L/h], roundoff only
    assert events[3]['volume_flow']['value'] == 0.
    channels['Sample']['times'].pop()
    with pytest.raises(ValueError, match='Unpaired times and values for Sample'):
        source_recipe(model, channels)
