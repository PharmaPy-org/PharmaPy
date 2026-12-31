"""Native records preserve source identity, unfitted state and relocated replay.

Synthetic observations test archival fidelity; short runs and a generic
analytical process test numerical replay.
"""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor, predict_measurements, read_observations, sampling_times
from PharmaPy.Records import CalibrationRecord, FieldIdentity, FieldRecord
from examples.bioreactors._shared.records import (forward_record, native_fields,
                                                replay_forward, validate_snapshots)

ROOT = Path(__file__).parents[2]
ECOLI = ROOT / 'examples/bioreactors/ecoli_ye_fed_batch'
pytestmark = pytest.mark.integration


# Read original inputs into the single native record contract.
def source_record(run='F10', *, source_data=None, short=False):
    """Construct an unfitted native source record with synthetic measurements.

    Parameters
    ----------
    run : str
        Original source experiment identifier.
    source_data : dict, optional
        Explicit observation variant in declared hours and g/L.
    short : bool
        Select a 0.2 h pre-feed numerical replay window without changing observations.

    Returns
    -------
    CalibrationRecord
        Native record containing canonical inputs, source identity and parameter seeds.
    """
    folder = ECOLI / 'reference'
    manifest = json.loads((folder/'provenance.json').read_text())
    inputs = ECOLI / 'direct/inputs' / run
    case = json.loads((inputs/'mechanism.json').read_text())
    if short:
        case['operation']['runtime']['value'] = .2  # [h], pre-feed replay qualification
        case['recipes'][run] = []
    # Distinct grids and values exercise ordering and identity independently of source access.
    data = source_data if source_data is not None else {
        'biomass': dict(time_h=[0., 1.], g_l=[.1, .2]),  # [h], [g/L]
        'glucose': dict(time_h=[0., .5, 1.], g_l=[10., 9., 8.]),  # [h], [g/L]
        'acetate': dict(time_h=[.5, 1.], g_l=[.2, .3])}  # [h], [g/L]
    return forward_record(run, case, json.loads((inputs/'thermo.json').read_text()),
        json.loads((folder/'observations.json').read_text()), data,
        provenance=dict(origin='synthetic', sharing_conditions='Test fixture'), parameter_metadata=manifest['parameter_metadata'],
        revision='test-working-tree')


@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_source_values_and_order_survive_native_roundtrip_and_sorted_json(run, tmp_path):
    record = source_record(run)
    original = record.to_dict()
    path = tmp_path/'record.json'
    record.save(path)
    path.write_text(json.dumps(json.loads(path.read_text()), sort_keys=True))
    loaded = CalibrationRecord.load(path)
    restored = loaded.experiments[run]
    expected = record.experiments[run]
    assert list(restored.measurements) == ['biomass', 'glucose', 'acetate']
    assert [item.name for item in loaded.parameters] == [item.name for item in record.parameters]
    assert restored.kwargs['source_data'] == expected.kwargs['source_data']
    for name, item in restored.measurements.items():
        np.testing.assert_array_equal(item.x, expected.measurements[name].x)
        np.testing.assert_array_equal(item.values, expected.measurements[name].values)
        assert item.units == expected.measurements[name].units
        assert item.uncertainty is None
    assert all(item.fitted is None for item in loaded.parameters)
    assert loaded.solver is None
    assert loaded.to_dict() == original
    validate_snapshots(loaded)


@pytest.mark.parametrize('input_name', ['case', 'thermo', 'declaration', 'source_data', 'species_order'])
def test_replay_rejects_tampered_snapshot_before_creating_files(input_name, tmp_path):
    record = source_record()
    # Native kwargs use encoded mappings; reconstruct with changed snapshots while
    # preserving original native DataSource hashes to exercise the replay boundary.
    experiments = dict(record.experiments)
    experiment = experiments['F10']
    snapshots = deepcopy(dict(experiment.kwargs))
    if input_name == 'species_order':
        snapshots['output_order']['thermo'].reverse()
        input_name = 'thermo'
    else:
        snapshots[input_name]['tampered'] = 'sentinel'
    from PharmaPy.ParamEstim import Experiment
    experiments['F10'] = Experiment(experiment.measurements, kwargs=snapshots)
    changed = CalibrationRecord(record.case, experiments, record.parameters,
        record.sources, record.model, output_names=list(experiment.measurements))
    with pytest.raises(ValueError, match=f'input snapshot hash mismatch: {input_name}'):
        replay_forward(changed, tmp_path/'must-not-exist')
    assert not (tmp_path/'must-not-exist').exists()


@pytest.mark.parametrize('change', ['value', 'time', 'channel'])
def test_replay_checks_archived_observations_before_writing(change, tmp_path):
    from PharmaPy.ParamEstim import Experiment

    record = source_record()
    original = record.experiments['F10']
    measurements = deepcopy(dict(original.measurements))
    if change == 'value':
        measurements['biomass'].values.flat[0] += 1.  # [g/L], change only the recorded sample
    elif change == 'time':
        measurements['biomass'].x[-1] += 1.  # [s], shift only the last sample
    else:
        del measurements['glucose']
    altered = Experiment(measurements, kwargs=original.kwargs)
    changed = CalibrationRecord(record.case, {'F10': altered}, record.parameters,
        record.sources, record.model, output_names=list(measurements))
    with pytest.raises(ValueError, match='recorded observations'):
        replay_forward(changed, tmp_path/'replay', predict=False)
    assert not (tmp_path/'replay').exists()


def test_replay_rejects_incomplete_parameter_coverage(tmp_path):
    record = source_record()
    changed = CalibrationRecord(record.case, record.experiments, record.parameters[:-1],
        record.sources, record.model, output_names=list(record.experiments['F10'].measurements))
    with pytest.raises(ValueError, match='every input parameter'):
        replay_forward(changed, tmp_path/'must-not-exist')
    assert not (tmp_path/'must-not-exist').exists()


def test_missing_samples_singletons_and_reordered_replicates_retain_original_identity(tmp_path):
    original = source_record()
    data = deepcopy(original.experiments['F10'].kwargs['source_data'])
    data['acetate'] = {'time_h': [1.5, .5, 1.5], 'g_l': [.16, .08, .17]}  # [h], [g/L]
    data['glucose'] = {'time_h': [1.5], 'g_l': [.2]}  # [h], [g/L], synthetic singleton
    record = source_record(source_data=data)
    record.save(tmp_path/'sparse.json')
    restored = CalibrationRecord.load(tmp_path/'sparse.json').experiments['F10']
    np.testing.assert_array_equal(restored.measurements['glucose'].x, [5400.])
    np.testing.assert_array_equal(restored.measurements['glucose'].values, [.2])
    np.testing.assert_array_equal(restored.measurements['acetate'].values, [.08, .16, .17])
    assert restored.kwargs['source_data'] == data
    assert len(restored.measurements['biomass'].values) > 1


@pytest.mark.parametrize('content', ['{"different": true}', '{'])
def test_replay_preserves_conflicting_or_invalid_input(tmp_path, content):
    path = tmp_path / 'thermo.json'
    path.write_text(content)
    with pytest.raises(ValueError, match='thermo.json'):
        replay_forward(source_record(short=True), tmp_path, predict=False)
    assert path.read_text() == content


@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_source_cases_relocate_and_replay_actual_native_fields(run, tmp_path):
    record = source_record(run, short=True)
    assembly, histories, _ = replay_forward(record, tmp_path/'first', predict=False)
    fields = native_fields(assembly.unit, histories, run)
    archived = CalibrationRecord(record.case, record.experiments, record.parameters,
        record.sources, record.model, output_names=list(record.experiments[run].measurements),
        fields=fields)
    archived.save(tmp_path/'forward.json')
    # Sorting JSON object keys must preserve the native mass column order.
    path = tmp_path/'forward.json'
    path.write_text(json.dumps(json.loads(path.read_text()), sort_keys=True))
    restored = CalibrationRecord.load(path)
    # A relocated, equivalent input belongs to the caller, including its formatting.
    destination = tmp_path / 'relocated'
    destination.mkdir()
    path = destination / 'thermo.json'
    thermo = json.loads((tmp_path / 'first/thermo.json').read_text())
    path.write_text(json.dumps(dict(reversed(thermo.items()))))
    with pytest.raises(ValueError, match='species order'):
        replay_forward(restored, destination, predict=False)
    properties = {name: dict(reversed(props.items())) for name, props in thermo.items()}
    formatted = json.dumps(properties, indent=2)
    path.write_text(formatted)
    replay, repeated, _ = replay_forward(restored, destination, predict=False)
    assert path.read_text() == formatted
    actual = native_fields(replay.unit, repeated, run)
    assert [field.to_dict() for field in actual] == [field.to_dict() for field in restored.fields]
    by_name = {field.name: field for field in actual}
    assert by_name['segment0.oxygen_uptake_liquid0'].identity.kind == 'algebraic'
    assert by_name['segment0.oxygen_uptake_liquid0'].identity.units == 'g/(L h)'
    mass = by_name['segment0.mass_j_liquid0']
    assert mass.identity.kind == 'state'
    assert mass.identity.units == 'kg'
    assert list(mass.columns) == list(assembly.phase.name_species)


def test_generic_prediction_and_native_fields_replay_from_native_record(tmp_path):
    folder = ROOT/'examples/bioreactors/generic_batch/inputs'
    case = json.loads((folder/'mechanism.json').read_text())
    thermo = json.loads((folder/'thermo.json').read_text())
    declaration = {'schema_version': 1, 'time_unit': 'h', 'fields': {'nutrient': {
        'species': 'nutrient', 'quantity': 'concentration', 'unit': 'mmol/L',
        'event_side': 'pre', 'time_key': 't', 'value_key': 'y'}}}
    data = {'nutrient': {'t': [.05, 1.234, 2.71], 'y': [1., .9, .8]}}  # [h], [mmol/L]
    metadata = {'rates.uptake.nutrient': {'unit': 'mol/(kgDW h)', 'basis': 'dry biomass', 'bounds': None, 'bounds_status': 'forward seed; no fit performed'},
        'corrections.theta': {'unit': '-', 'basis': 'log multiplier', 'bounds': None, 'bounds_status': 'forward seed; no fit performed'},
        'corrections.reference_concentration': {'unit': 'mmol/L', 'basis': 'liquid', 'bounds': None, 'bounds_status': 'forward seed; no fit performed'}}
    observations = read_observations(declaration, data)
    assembly = build_bioreactor(case, thermo_path=folder/'thermo.json')
    histories = assembly.solve(report_times=sampling_times(observations))
    predictions = predict_measurements(assembly, histories, declaration, observations)
    record = forward_record('generic', case, thermo, declaration, data,
        parameter_metadata=metadata, provenance={'sharing_conditions': 'open test fixture', 'origin': 'synthetic'},
        revision='test', predictions=predictions, fields=native_fields(assembly.unit, histories, 'generic'))
    record.save(tmp_path/'run.json')
    loaded = CalibrationRecord.load(tmp_path/'run.json')
    _, _, repeated = replay_forward(loaded, tmp_path/'relocated')
    np.testing.assert_array_equal(repeated.measurements['nutrient'].values,
                                  predictions.measurements['nutrient'].values)
    prediction = next(field for field in loaded.fields if field.identity.kind == 'measurement_prediction')
    np.testing.assert_array_equal(prediction.values, repeated.measurements['nutrient'].values)


def test_native_replay_rejects_misaligned_prediction_grid_before_solving(tmp_path):
    record = source_record()
    measurement = record.experiments['F10'].measurements['biomass']
    shifted = measurement.x + 1.  # [s], deliberately wrong observation grid
    prediction = FieldRecord(FieldIdentity('biomass', 'measurement_prediction',
        measurement.units, basis=measurement.basis), shifted, measurement.values,
        experiment='F10')
    changed = CalibrationRecord(record.case, record.experiments, record.parameters,
        record.sources, record.model, output_names=list(record.experiments['F10'].measurements),
        fields=[prediction])
    with pytest.raises(ValueError, match='prediction grid and shape'):
        replay_forward(changed, tmp_path/'must-not-exist')
    assert not (tmp_path/'must-not-exist').exists()


def test_parameter_free_forward_record_replays_inert_inventory(tmp_path):
    """Preserve a parameter-free process and its original observation ordering.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated location for native record serialization and relocated replay.
    """
    folder = ROOT / 'examples/bioreactors/direct_kinetics/batch/inputs'
    case = json.loads((folder / 'mechanism.json').read_text())
    thermo = json.loads((folder / 'thermo.json').read_text())
    case['parameters'] = {group: {} for group in case['parameters']}
    # An inert batch has identically zero species sources [kg/s], no fit seed.
    case['model']['kinetics']['rule_graph'] = [{'identifier': 'zero', 'expression': 0.0}]
    case['model']['kinetics']['species_mass_rates'] = {'nutrient': 'zero', 'water': 'zero'}
    declaration = {'schema_version': 1, 'time_unit': 's', 'fields': {'nutrient': {
        'species': 'nutrient', 'quantity': 'concentration', 'unit': 'g/L',
        'event_side': 'post', 'time_key': 't', 'value_key': 'y'}}}
    data = {'nutrient': {'t': [1800., 0.], 'y': [1., 1.]}}  # [s], [g/L]; source order deliberate
    record = forward_record('inert', case, thermo, declaration, data,
        parameter_metadata={}, provenance={'sharing_conditions': 'open test fixture', 'origin': 'synthetic'},
        revision='test')
    record.save(tmp_path / 'inert.json')
    restored = CalibrationRecord.load(tmp_path / 'inert.json')
    assert restored.parameters == ()
    assert restored.solver is None
    assert restored.fitted_values is None
    assert restored.experiments['inert'].kwargs['source_data'] == data
    assembly, histories, predictions = replay_forward(restored, tmp_path / 'relocated')
    measurement = predictions.measurements['nutrient']
    assert measurement.event_side == 'post'
    np.testing.assert_array_equal(measurement.x, [0., 1800.])
    # No transport or reaction: initial 1 g nutrient and 999 g water persist.
    expected = {'nutrient': .001, 'water': .999}  # [kg]
    np.testing.assert_allclose(histories[-1].mass_j_liquid0[-1],
        [expected[name] for name in assembly.phase.name_species], rtol=0., atol=1e-15)
    # A few binary rounding units allow native density/concentration conversion.
    np.testing.assert_allclose(measurement.values, [1., 1.], rtol=0., atol=1e-14)
    with pytest.raises(ValueError, match='parameter-free forward record'):
        restored.estimation_inputs()
