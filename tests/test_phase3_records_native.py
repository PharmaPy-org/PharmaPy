"""Native event-side metadata and unfitted record round trips, without a solver."""

import json

import numpy as np
import pytest

from PharmaPy.ParamEstim import Experiment, Measurement
from PharmaPy.Records import CalibrationRecord, DataSource, ModelRevision, ParameterRecord

pytestmark = pytest.mark.unit


# A forward-only native record has parameter seeds, never invented fitted values.
def forward_record(side=None):
    """Build a native record for repeated concentration observations.

    Parameters
    ----------
    side : str or None
        Event-side metadata, with None retaining the existing native default.

    Returns
    -------
    CalibrationRecord
        Unfitted record of concentrations [kg/m3] sampled at times [s].
    """
    times = [0., 1., 1.]  # [s], repeated samples at a scheduled discontinuity
    values = [2., 3., 4.]  # [kg/m3], asymmetric replicate observations
    measurement = Measurement(x=times, values=values, units='kg/m3',
                              basis='mass concentration', event_side=side)
    return CalibrationRecord('forward', {'run': Experiment({'product': measurement})},
        [ParameterRecord('rate', '1/s', 1., fitted=None)],
        [DataSource('observations', 'synthetic', 'test fixture')],
        ModelRevision('test model', revision='test', pharmapy_version=None),
        output_names=['product'])


@pytest.mark.parametrize('side', [None, 'pre', 'post'])
def test_native_event_side_survives_field_normalization_and_record_roundtrip(side):
    record = forward_record(side)
    measurement = record.experiments['run'].measurements['product']
    assert measurement.field == 'product'
    assert measurement.event_side == side
    restored = CalibrationRecord.from_json(record.to_json())
    actual = restored.experiments['run'].measurements['product']
    assert actual.event_side == side
    np.testing.assert_array_equal(actual.x, [0., 1., 1.])
    np.testing.assert_array_equal(actual.values, [2., 3., 4.])
    assert actual.units == 'kg/m3'
    assert restored.parameters[0].fitted is None
    assert restored.solver is None
    encoded = record.to_dict()['experiments'][0]['measurements'][0]
    assert ('event_side' in encoded) == (side is not None)


def test_event_sides_follow_measurement_names_across_reordering():
    """Two samples of one output straddle an event. A second output is undeclared."""
    payload = forward_record('pre').to_dict()
    before = payload['experiments'][0]['measurements'][0]
    after = dict(before, name='after', event_side='post')
    other = dict(before, name='substrate', field='substrate')
    del other['event_side']
    payload['output_names'].append('substrate')
    expected = {'product': ('product', 'pre'), 'after': ('product', 'post'),
                'substrate': ('substrate', None)}
    for order in ([before, other, after], [after, before, other]):
        payload['experiments'][0]['measurements'] = order
        record = CalibrationRecord.from_json(json.dumps(payload))
        restored = CalibrationRecord.from_json(record.to_json())
        measurements = restored.experiments['run'].measurements
        assert list(measurements) == [item['name'] for item in order]
        assert {name: (item.field, item.event_side)
                for name, item in measurements.items()} == expected

    assert forward_record('pre') != forward_record('post')
    after['event_side'] = 'unknown'
    with pytest.raises(ValueError, match='event_side'):
        CalibrationRecord.from_json(json.dumps(payload))


@pytest.mark.parametrize('side', ['before', '', 0, [], {}])
def test_native_measurement_rejects_unknown_event_side(side):
    with pytest.raises(ValueError, match='event_side must be None, pre or post'):
        Measurement(x=[0.], values=[1.], event_side=side)
