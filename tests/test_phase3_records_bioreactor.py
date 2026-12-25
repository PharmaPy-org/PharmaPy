"""Native bioreactor measurement import, event sampling and unfitted replay.

Actual PharmaPy phases and SciPy trajectories supply both sides of a pulse;
analytical dilution verifies values independently of the observation mapper.
"""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from PharmaPy.Bioreactors import predict_measurements, read_observations, sampling_times
from PharmaPy.ParamEstim import Experiment
from PharmaPy.Records import (CalibrationRecord, DataSource, FieldIdentity,
                             FieldRecord, ModelRevision, ParameterRecord, Transformation)
from tests.Bioreactor.direct_helpers import native_case

pytestmark = pytest.mark.integration


# This declared callback input is shared by import and relocated forward replay.
def observation_inputs():
    """Return two pulse-side concentration declarations and reordered samples.

    Returns
    -------
    tuple of dict
        Declaration and observations: times [h], concentrations [g/L].
    """
    fields = {}
    for name, side in [('after', 'post'), ('before', 'pre')]:
        fields[name] = dict(species='nutrient', quantity='concentration',
                           unit='g/L', event_side=side, time_key='t', value_key='y')
    declaration = dict(schema_version=1, time_unit='h', fields=fields)
    source = {'after': {'t': [.25, 0., .25], 'y': [3./1.1, 1., 3./1.1]},
              'before': {'t': [.25, 0.], 'y': [1., 1.]}}  # [h], [g/L]
    return declaration, source


def replay_forward(rate, *, declaration, source_data):
    """Run the actual reactor from recorded observation callback inputs.

    Parameters
    ----------
    rate : float
        Nutrient conversion rate constant [1/h].
    declaration, source_data : dict
        Original measurement declaration and samples [declared units].

    Returns
    -------
    Experiment
        Native predicted concentrations with time [s].
    """
    observations = read_observations(declaration, source_data)
    assembly = native_case(rate=rate, pulse=True)
    histories = assembly.solve(report_times=sampling_times(observations))
    return predict_measurements(assembly, histories, declaration, observations)


def test_native_observations_preserve_source_order_units_replicates_and_event_side():
    declaration, source = observation_inputs()
    original = deepcopy(source)
    observed = read_observations(declaration, source)
    assert isinstance(observed, Experiment)
    assert list(observed.measurements) == ['after', 'before']
    np.testing.assert_array_equal(observed.measurements['after'].x, [0., 900., 900.])
    np.testing.assert_allclose(observed.measurements['after'].values, [1., 3./1.1, 3./1.1])
    assert observed.kwargs['source_data'] == original
    source['after']['y'][0] = -1.  # [g/L], mutate caller only to prove retained copy
    assert observed.kwargs['source_data'] == original
    predicted = replay_forward(0., **observed.kwargs)
    for name in observed.measurements:
        actual = predicted.measurements[name]
        np.testing.assert_allclose(actual.values, observed.measurements[name].values,
                                   rtol=1e-12, atol=1e-12)
        assert actual.event_side == declaration['fields'][name]['event_side']
        assert actual.units == 'g/L'
    # Exact dilution (1 g + 2 g)/(1 L + 0.1 L), with a 1e-12 floating-point budget.
    np.testing.assert_allclose(predicted.measurements['after'].values[-1], 3./1.1,
                               rtol=1e-12, atol=1e-12)


def test_native_forward_record_roundtrip_replays_without_parallel_provenance(tmp_path):
    declaration, source = observation_inputs()
    observations = read_observations(declaration, source)
    predictions = replay_forward(0., **observations.kwargs)
    digest = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    fields = [FieldRecord(FieldIdentity(name, 'measurement_prediction', item.units,
                        basis=item.basis), item.x, item.values, experiment='pulse')
              for name, item in predictions.measurements.items()]
    record = CalibrationRecord('pulse', {'pulse': observations},
        [ParameterRecord('rate', '1/h', 0., fitted=None)],
        [DataSource('source', 'synthetic', 'open test fixture', sha256=digest)],
        ModelRevision('native pulse fixture', revision='test', pharmapy_version=None),
        output_names=list(observations.measurements), fields=fields,
        transformations=[Transformation('Stable paired time sort; hours to seconds',
            fields=list(observations.measurements), source='source',
            parameters={'time_factor': 3600., 'sort_kind': 'stable'})])
    path = tmp_path / 'relocated' / 'forward.json'
    path.parent.mkdir()
    record.save(path)
    path.write_text(json.dumps(json.loads(path.read_text()), sort_keys=True))
    restored = CalibrationRecord.load(path)
    result = replay_forward(restored.parameters[0].seed,
                            **restored.experiments['pulse'].kwargs)
    assert restored.sources[0].sha256 == digest
    assert restored.parameters[0].fitted is None
    assert restored.solver is None
    assert restored.experiments['pulse'].kwargs['source_data'] == source
    for field in restored.fields:
        np.testing.assert_array_equal(result.measurements[field.name].x, field.x)
        np.testing.assert_allclose(result.measurements[field.name].values, field.values,
                                   rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('key, value', [('t', [[0., .25]]), ('y', [[1., 1.]])])
def test_observation_import_rejects_matrix_instead_of_silently_flattening(key, value):
    declaration, source = observation_inputs()
    source['before'][key] = value
    with pytest.raises(ValueError, match='one-dimensional'):
        read_observations(declaration, source)


def test_native_prediction_rejects_missing_exact_sampling_time():
    declaration, source = observation_inputs()
    assembly = native_case(pulse=True)
    histories = assembly.solve()
    source['before']['t'] = [np.nextafter(.25, 1.)]  # [h], distinct from pulse time
    source['before']['y'] = [1.]  # [g/L]
    shifted = read_observations(declaration, source)
    with pytest.raises(RuntimeError, match='absent from the solution'):
        predict_measurements(assembly, histories, declaration, shifted)


# The same physical instant can carry two different concentration readings.
@pytest.mark.parametrize('time', [0., .25, .5])  # [h] start, midpoint and endpoint
def test_pulse_predictions_preserve_both_sides(time):
    assembly = native_case(pulse=True)
    assembly.events[0]['time'] = time  # [h]
    declaration, source = observation_inputs()
    for field in source.values():
        field.update(t=[time], y=[0.])  # [h, g/L] synthetic placeholders independent of predictions
    observed = read_observations(declaration, source)
    histories = assembly.solve(report_times=sampling_times(observed))
    predictions = predict_measurements(assembly, histories, declaration, observed)
    # No reaction. The pulse adds 2 g in 0.1 L to 1 g in 1 L.
    for name, expected in [('before', 1.), ('after', 3./1.1)]:  # [g/L]
        field = predictions.measurements[name]
        np.testing.assert_array_equal(field.x, observed.measurements[name].x)
        np.testing.assert_allclose(field.values, [expected], rtol=1e-12)  # dilution roundoff budget


@pytest.mark.parametrize('column', ['t', 'y'])
def test_observation_flags_are_not_zero_samples(column):
    declaration, source = observation_inputs()
    source['after'][column][1] = False
    with pytest.raises(ValueError, match='after.*finite'):
        read_observations(declaration, source)
