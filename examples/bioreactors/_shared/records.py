"""Build and replay native forward records for maintained bioreactor examples.

This adapter stores only PharmaPy CalibrationRecord objects. Snapshot hashes
are checked at replay; no alternative serialization or optimizer is introduced.
"""
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from PharmaPy.Bioreactors import build_bioreactor, predict_measurements, read_observations, sampling_times
from PharmaPy.Bioreactors.input_format import _parameters
from PharmaPy.ParamEstim import Experiment
from PharmaPy.Records import (CalibrationRecord, DataSource, FieldIdentity, FieldRecord,
                             ModelRevision, ParameterRecord, Transformation)
from PharmaPy.DataClasses import StateCollection


# Snapshot identity and native fields.
def snapshot_hash(value: Mapping, *, output_order: Optional[Sequence[str]] = None) -> str:
    """Hash a finite JSON snapshot independently of mapping key order.

    Parameters
    ----------
    value : Mapping
        Scientific input with declared units, unchanged from its source.
    output_order : sequence of str, optional
        Native species, reported rate or measurement order. Older records
        without this metadata retain their stored mapping order.

    Returns
    -------
    str
        SHA-256 of canonical compact JSON.

    Raises
    ------
    ValueError, TypeError
        The snapshot contains nonfinite numbers or non-JSON values.
    """
    if output_order is not None:
        value = {'output_order': list(output_order), 'snapshot': value}
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def native_fields(unit: object, histories: Sequence, experiment: str) -> list[FieldRecord]:
    """Represent accepted native output segments with native FieldRecord objects.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Solved native vessel with output metadata.
    histories : sequence
        Accepted native histories; time [s], fields in native units.
    experiment : str
        Record experiment name.

    Returns
    -------
    list of FieldRecord
        Ordered state and algebraic fields, with segment identity in each name
        and species order in columns. Native metadata supplies units and basis.
    """
    metadata = dict(unit.solver_state_collection.states)
    metadata.update(unit.output_state_collection.states)
    result = []
    for segment, history in enumerate(histories):
        for key, state in metadata.items():
            name = StateCollection.format_key(key)
            values = np.asarray(getattr(history, name))  # [native field units]
            phase = key.phaseref
            location = ('global' if phase is None else
                        f'{phase.phase_type}[{phase.index}]')
            identity = FieldIdentity(f'segment{segment}.{name}',
                'state' if state.state_type == 'diff' else 'algebraic', state.units,
                basis='native ' + state.name, description=f'{name}; phase {location}')
            columns = list(state.index) if state.index is not None else None
            result.append(FieldRecord(identity, history.time, values,
                                      columns=columns, experiment=experiment))
    return result


def _validated_observations(record: CalibrationRecord) -> Experiment:
    """Check replay input identity and declared parameter coverage before solving.

    Parameters
    ----------
    record : CalibrationRecord
        Native forward record with one experiment and input snapshots in kwargs.

    Returns
    -------
    Experiment
        Reconstructed measurements in declared units with sample times [s].

    Raises
    ------
    ValueError
        Snapshots, observations, parameter coverage or prediction grids disagree.
    """
    if len(record.experiments) != 1:
        raise ValueError('forward replay requires exactly one recorded experiment')
    if record.fitted_values is not None:
        raise ValueError('forward replay requires an unfitted record; export fitted process inputs first')
    experiment = next(iter(record.experiments.values()))
    snapshots = experiment.kwargs
    sources = {source.name: source for source in record.sources}
    for name in ('case', 'thermo', 'declaration', 'source_data'):
        order = snapshots.get('output_order', {}).get(name)
        if name not in snapshots or name not in sources or sources[name].sha256 != snapshot_hash(
                snapshots[name], output_order=order):
            raise ValueError(f'input snapshot hash mismatch: {name}')
    parameters = _parameters(snapshots['case']['parameters'])  # [parameter-specific units]
    actual = {item.name: item.seed for item in record.parameters}  # [parameter-specific units]
    if parameters != actual:
        raise ValueError('record parameters must cover every input parameter with its declared seed')
    declaration = dict(snapshots['declaration'])
    channels = snapshots.get('output_order', {}).get('declaration')
    if channels is not None:
        declaration['fields'] = {name: declaration['fields'][name] for name in channels}
    observations = read_observations(declaration, snapshots['source_data'])
    if experiment.measurements.keys() != observations.measurements.keys():
        raise ValueError('recorded observations differ from source channels')
    for name, expected in observations.measurements.items():
        stored = experiment.measurements[name]
        # Replay is a lossless transformation, so no fitting tolerance applies.
        if (stored.units != expected.units or stored.basis != expected.basis
                or stored.x_units != expected.x_units or stored.event_side != expected.event_side
                or not np.array_equal(stored.x, expected.x)
                or not np.array_equal(stored.values, expected.values)
                or not np.array_equal(stored.uncertainty, expected.uncertainty)):
            raise ValueError(f'recorded observations differ from source for {name}')
    for field in record.fields:
        if field.identity.kind != 'measurement_prediction':
            continue
        measurement = experiment.measurements[field.name]
        if not np.array_equal(field.x, measurement.x) or field.values.shape != measurement.values.shape:
            raise ValueError('prediction grid and shape must match the native observation')
    return observations


def validate_snapshots(record: CalibrationRecord) -> None:
    """Check a forward record without writing inputs or running the model.

    Parameters
    ----------
    record : CalibrationRecord
        Unfitted native record with source observations and replay inputs.

    Raises
    ------
    ValueError
        Inputs, parameters, observations or prediction grids disagree.
    """
    _validated_observations(record)


# Example orchestration uses the shared record objects directly.
def forward_record(name: str, case: Mapping, thermo: Mapping, declaration: Mapping,
                   source_data: Mapping, *, parameter_metadata: Mapping,
                   provenance: Mapping, revision: str,
                   predictions: Optional[Experiment] = None,
                   fields: Sequence[FieldRecord] = ()) -> CalibrationRecord:
    """Build a self-contained native unfitted record from declared example inputs.

    Parameters
    ----------
    name : str
        Experiment identity.
    case, thermo, declaration, source_data : Mapping
        Canonical process input, native properties, observation declaration and
        original observations, all retaining their declared physical units.
    parameter_metadata : Mapping
        Per-parameter unit, basis, bounds or unfitted bound rationale.
    provenance : Mapping
        Existing source manifest with explicit native source origin, sharing conditions
        and transformation notes. Origin is never inferred from public access.
    revision : str
        Model source revision, supplied by the caller.
    predictions : Experiment, optional
        Actual native predictions in observation units.
    fields : sequence of FieldRecord
        Native state/algebraic output segments, if available.

    Returns
    -------
    CalibrationRecord
        Native forward record; no fitted values or optimizer execution claimed.

    Raises
    ------
    ValueError
        Metadata omits a parameter, inputs are nonfinite or predictions misalign.
    """
    observations = read_observations(declaration, source_data)
    snapshots = dict(case=dict(case), thermo=dict(thermo),
                     declaration=dict(declaration), source_data=dict(source_data))
    order = {'thermo': list(thermo), 'declaration': list(observations.measurements)}
    rates = case.get('model', {}).get('kinetics', {}).get('reported_rates')
    if rates:
        order['case'] = list(rates)
    experiment = Experiment(observations.measurements, kwargs=dict(snapshots, output_order=order))
    values = _parameters(case['parameters'])  # [parameter-specific units]
    if set(values) != set(parameter_metadata):
        raise ValueError('metadata must cover every input parameter')
    parameters = []
    for identifier, value in values.items():
        metadata = parameter_metadata[identifier]
        if not metadata.get('unit') or not metadata.get('basis'):
            raise ValueError(f'parameter {identifier} needs declared unit and basis')
        if metadata.get('bounds') is None and not metadata.get('bounds_status'):
            raise ValueError(f'parameter {identifier} needs a reason for unspecified bounds')
        bounds = metadata.get('bounds')  # [parameter units], None means no fit bounds supplied
        parameters.append(ParameterRecord(identifier, metadata['unit'], value,
            lower=None if bounds is None else bounds[0], upper=None if bounds is None else bounds[1],
            fitted=None, description='; '.join(str(metadata[key]) for key in
                ('basis', 'bounds_status', 'source') if key in metadata)))
    sharing = provenance['sharing_conditions']
    sources = [DataSource(key, provenance['origin'] if key == 'source_data' else 'unknown',
                          sharing, role='replay snapshot',
                          sha256=snapshot_hash(value, output_order=order.get(key)),
                          description=('Original observations' if key == 'source_data' else
                                       'Caller-supplied replay configuration; origin not independently classified'))
               for key, value in snapshots.items()]
    for index, source in enumerate(provenance.get('sources', [])):
        sources.append(DataSource(f'reference{index}', provenance['origin'], sharing,
            uri=source.get('uri'), revision=source.get('revision'), sha256=source.get('sha256'),
            role=source.get('role'), description=source.get('path')))
    transformations = [Transformation('Stable paired time sort; source time converted to seconds',
                       fields=list(experiment.measurements), source='source_data')]
    for item in provenance.get('transformations', []):
        transformations.append(Transformation(item['operation'],
            fields=() if item['field'] == 'all' else (item['field'],), source='source_data'))
    uncertainty = provenance.get('uncertainty', {})
    if uncertainty:
        transformations.append(Transformation(uncertainty['meaning'], source='source_data',
                                               parameters=uncertainty.get('source_settings', {})))
    outputs = list(fields)
    if predictions is not None:
        for field_name, measurement in predictions.measurements.items():
            identity = FieldIdentity(field_name, 'measurement_prediction', measurement.units,
                                     basis=measurement.basis)
            outputs.append(FieldRecord(identity, measurement.x, measurement.values, experiment=name))
    record = CalibrationRecord(name, {name: experiment}, parameters, sources,
        ModelRevision('configured bioreactor', revision=revision),
        output_names=list(experiment.measurements), transformations=transformations, fields=outputs)
    validate_snapshots(record)
    return record


def replay_forward(record: CalibrationRecord, directory: Path, *, predict: bool = True) -> tuple:
    """Replay native snapshot inputs after checking identity, independent of old paths.

    Parameters
    ----------
    record : CalibrationRecord
        Native forward record produced by this example adapter.
    directory : Path
        Destination for the existing thermo input reconstructed from its snapshot.
    predict : bool
        Solve at all observation times and return predictions. False retains
        only the declared simulation horizon, useful for short replay checks.

    Returns
    -------
    tuple
        Actual assembly, accepted histories, and native predictions or None.

    Raises
    ------
    ValueError
        Snapshot identity fails, the destination contains a conflicting
        thermo.json, or the native process input is invalid.
    """
    observations = _validated_observations(record)
    experiment = next(iter(record.experiments.values()))
    inputs = experiment.kwargs
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    thermo_path = directory / 'thermo.json'
    # JSON formatters can sort keys. Only the recorded column sequence is authoritative.
    order = inputs.get('output_order', {})
    thermo = {name: inputs['thermo'][name] for name in order.get('thermo', inputs['thermo'])}
    case = deepcopy(inputs['case'])
    if 'case' in order:
        kinetics = case['model']['kinetics']
        kinetics['reported_rates'] = {name: kinetics['reported_rates'][name] for name in order['case']}
    payload = json.dumps(thermo, allow_nan=False)
    try:
        with thermo_path.open('x') as stream:
            stream.write(payload)
    except FileExistsError:
        try:
            existing = json.loads(thermo_path.read_text())
        except ValueError as error:
            raise ValueError('Existing thermo.json is invalid') from error
        # Native mass columns follow species order. Property order is immaterial.
        if snapshot_hash(existing) != snapshot_hash(thermo) or list(existing) != list(thermo):
            raise ValueError('Existing thermo.json differs in content or species order')
    assembly = build_bioreactor(case, thermo_path=thermo_path)
    histories = assembly.solve(report_times=sampling_times(observations) if predict else None)
    predictions = (predict_measurements(assembly, histories, observations.kwargs['declaration'], observations)
                   if predict else None)
    return assembly, histories, predictions
