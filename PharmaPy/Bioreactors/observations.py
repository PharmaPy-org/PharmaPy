"""Map native bioreactor states to declared measured fields.

A measurement declaration names each observed field, the phase species it
measures, the reported unit and, at a scheduled event time, whether the sample
represents the state before or after that event. Observed values stay in their
source files. Predictions are read from accepted solver states at the exact
sampling times (see ``NativeBioreactorAssembly.solve(report_times=...)``); no
interpolation between reported grid points is performed.

Observations and predictions use native ``Measurement``/``Experiment`` objects.
Stable paired sorting meets their nondecreasing-time contract. The original
source mapping and declaration remain in the experiment callback arguments,
so source order, repeated samples and replay inputs are never discarded.
"""

from collections.abc import Mapping
from copy import deepcopy
from typing import Optional, Sequence

import numpy as np

from PharmaPy.ParamEstim import Experiment, Measurement

from .BioreactorUnitConverter import BioreactorUnitConverter
from .construction import NativeBioreactorAssembly
from .input_format import _numeric_vector


# Declaration layout ----------------------------------------------------------
_DECLARATION_FIELDS = {"schema_version", "time_unit", "fields"}
_FIELD_KEYS = {"species", "quantity", "unit", "event_side", "time_key", "value_key"}
_QUANTITIES = {"concentration", "temperature"}
_EVENT_SIDES = {"pre", "post"}


# Validation helpers ------------------------------------------------------------
def _validate_declaration(declaration: Mapping,
                          species_names: Optional[Sequence[str]] = None) -> dict:
    """Validate a measurement declaration and return its fields in order.

    Parameters
    ----------
    declaration : Mapping
        ``schema_version`` (1), ``time_unit`` (a ``TIME`` unit of the source
        sampling times) and ``fields``: an ordered mapping from field name to
        ``species``, ``quantity`` (``'concentration'`` or ``'temperature'``), ``unit`` (an
        amount-per-volume unit such as ``'g/L'`` or ``'mmol/L'``),
        ``event_side`` (``'pre'`` or ``'post'``), and the source-file column
        names ``time_key`` and ``value_key``. Temperature uses ``species: null``
        and unit ``K`` or ``degC``. A ``$comment`` entry is ignored.
    species_names : Sequence[str], optional
        Phase species; when given, every concentration field must measure one
        of them. Temperature fields describe the liquid as a whole.

    Returns
    -------
    dict
        Field declarations keyed by field name, in declaration order.

    Raises
    ------
    ValueError
        Keys are missing or unknown, the schema version, time unit, quantity,
        unit or event side is unsupported, or a species is absent from the
        phase.
    """
    if not isinstance(declaration, Mapping):
        raise ValueError("measurement declaration must be a mapping")
    keys = set(declaration) - {"$comment"}
    if keys != _DECLARATION_FIELDS:
        raise ValueError(f"measurement declaration requires exactly {sorted(_DECLARATION_FIELDS)}")
    if type(declaration["schema_version"]) is not int or declaration["schema_version"] != 1:
        raise ValueError("unsupported measurement schema_version")
    if declaration["time_unit"] not in BioreactorUnitConverter.TIME:
        raise ValueError("measurement time_unit must be s, min, h or day")
    fields = declaration["fields"]
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError("measurement fields must be a nonempty mapping")
    result = {}
    for name, field in fields.items():
        if not isinstance(name, str) or not name:
            raise ValueError("measurement field names must be nonempty strings")
        if not isinstance(field, Mapping) or set(field) != _FIELD_KEYS:
            raise ValueError(f"measurement field {name!r} requires exactly {sorted(_FIELD_KEYS)}")
        columns = field['time_key'], field['value_key']
        if not all(isinstance(key, str) and key.strip() for key in columns) or columns[0] == columns[1]:
            raise ValueError(f"measurement field {name!r} requires distinct nonempty time and value keys")
        if field["quantity"] not in _QUANTITIES:
            raise ValueError(f"measurement field {name!r} quantity must be concentration or temperature")
        if field["event_side"] not in _EVENT_SIDES:
            raise ValueError(f"measurement field {name!r} event_side must be pre or post")
        if field["quantity"] == "temperature":
            if field["species"] is not None or field["unit"] not in {"K", "degC"}:
                raise ValueError("temperature fields require species null and unit K or degC")
        else:
            if species_names is not None and field["species"] not in species_names:
                raise ValueError(f"measurement field {name!r} measures unknown species {field['species']!r}")
            # Probe the unit once; the molecular weight only enables amount bases.
            BioreactorUnitConverter.convert(1., "kg/m3", field["unit"], molecular_weight_g_mol=1.)
        result[name] = dict(field)
    return result


def _predict_fields(assembly, histories, fields: Mapping, sampling: Mapping) -> dict:
    """Read actual native states into measurement objects without dummy observations.

    Parameters
    ----------
    assembly : NativeBioreactorAssembly
        Native species and molecular weights [g/mol].
    histories : sequence
        Accepted native states, including both sides of scheduled events.
    fields : Mapping
        Validated field declarations and output units.
    sampling : Mapping
        Sorted requested times [s] for each declared field.

    Returns
    -------
    dict
        Native Measurement objects containing actual concentrations/temperatures.

    Raises
    ------
    RuntimeError
        An exact requested time is absent from the accepted solution.
    """
    names = list(assembly.phase.name_species)
    from .construction import _ordered_events
    from .diagnostics import _boundary_rows, _segments

    segments = _segments(histories, 'mass_j_liquid0', names)
    times = np.concatenate([time for time, _ in segments])  # [s]
    masses = np.concatenate([values for _, values in segments])  # [kg]
    volumes = np.concatenate([values[:, 0] for _, values in _segments(histories, 'vessel_vol')])  # [m3]
    # A saved history may precede the assembly's current solve window.
    recipe = _ordered_events(assembly.events, assembly.event_time_unit)
    jumps = {time for time, event in recipe if event['event_type'] != 'flow'}
    boundaries = _boundary_rows(histories, segments)
    predicted = {}
    for name, field in fields.items():
        rows = []
        for time in sampling[name]:  # [s]
            matches = np.flatnonzero(times == time)
            if not matches.size:
                raise RuntimeError(f"sampling time {time} s for {name!r} is absent from the solution; "
                                   "solve with report_times=sampling_times(observations)")
            if time in jumps:
                key = (time, field['event_side'])
                if key not in boundaries:
                    raise ValueError(f"requested event side unavailable at {time} s")
                rows.append(boundaries[key])
            else:
                rows.append(matches[0] if field['event_side'] == 'pre' else matches[-1])
        if field["quantity"] == "temperature":
            temperatures = np.concatenate([np.asarray(h.global_temp, dtype=float).reshape(-1)
                                           for h in histories])  # [K]
            celsius_offset = 273.15 if field["unit"] == "degC" else 0.0  # [K]; exact Celsius definition
            values = temperatures[rows] - celsius_offset  # [field unit]
        else:
            index = names.index(field["species"])
            concentration = masses[rows, index] / volumes[rows]  # [kg/m3]
            values = BioreactorUnitConverter.convert(
                concentration, "kg/m3", field["unit"],
                molecular_weight_g_mol=assembly.phase.mw[index])  # [field unit]
        predicted[name] = Measurement(name, sampling[name], np.atleast_1d(values),
            units=field['unit'], basis=field['quantity'], x_units='s', event_side=field['event_side'])
    return predicted


# Public measurement path -------------------------------------------------------
def read_observations(declaration: Mapping, data: Mapping) -> Experiment:
    """Import concentrations into native measurements with explicit source retention.

    Parameters
    ----------
    declaration : Mapping
        Field/species, concentration units, source time units and event sides.
    data : Mapping
        Per-field source time and value vectors in their declared units.

    Returns
    -------
    Experiment
        Measurements in declaration order, stably sorted by time [s]. Equal
        times retain their source order. ``kwargs['declaration']`` and
        ``kwargs['source_data']`` retain private copies of the original inputs
        for a model callback and native record replay. Original row positions
        are recovered by ``np.argsort(source_times, kind='stable')``; applying
        that permutation's inverse restores the input order.

    Raises
    ------
    ValueError
        Fields are missing or vectors are empty, nonfinite or not one-dimensional.

    Notes
    -----
    This explicit import transformation replaces the former unordered dictionary
    output. Source values are never interpolated, clipped or dropped. A native
    ``Transformation`` in a saved record should document paired stable sorting
    and conversion of source time units to seconds.
    """
    fields = _validate_declaration(declaration)
    measurements = {}
    for name, field in fields.items():
        entry = data.get(name) if isinstance(data, Mapping) else None
        if not isinstance(entry, Mapping) or not {field['time_key'], field['value_key']} <= set(entry):
            raise ValueError(f"observations lack field {name!r} or its declared columns")
        sampled = _numeric_vector(entry[field['time_key']], f"{name} times")  # [source time unit]
        observed = _numeric_vector(entry[field['value_key']], f"{name} values")  # [field unit]
        if not sampled.size or sampled.shape != observed.shape:
            raise ValueError(f"observations for {name!r} need equal nonempty one-dimensional vectors")
        order = np.argsort(sampled, kind='stable')
        times = np.atleast_1d(BioreactorUnitConverter.convert(
            sampled[order], declaration['time_unit'], 's'))  # [s]
        measurements[name] = Measurement(name, times, observed[order],
            units=field['unit'], basis=field['quantity'], x_units='s',
            event_side=field['event_side'])
    return Experiment(measurements, kwargs={
        'declaration': deepcopy(declaration), 'source_data': deepcopy(data)})


def sampling_times(observations: Experiment) -> np.ndarray:
    """Return distinct native observation times for ``solve(report_times=...)``.

    Parameters
    ----------
    observations : Experiment
        Native measurements with time in seconds.

    Returns
    -------
    ndarray
        Sorted distinct sampling times [s], shape (n,).

    Raises
    ------
    ValueError
        The experiment does not declare seconds as its independent-variable unit.
    """
    if observations.x_units != 's':
        raise ValueError('bioreactor observations must declare x_units=s')
    return np.unique(np.concatenate([measurement.x
                     for measurement in observations.measurements.values()]))


def predict_measurements(assembly: "NativeBioreactorAssembly", histories: Sequence,
                         declaration: Mapping, observations: Experiment) -> Experiment:
    """Predict native observations with explicit event sides and physical units.

    Parameters
    ----------
    assembly : NativeBioreactorAssembly
        Solved native vessel and phase with molecular weights [g/mol].
    histories : sequence
        Accepted native histories solved at all observation times [s].
    declaration : Mapping
        Concentration or temperature declarations and output units.
    observations : Experiment
        Native measurements with nondecreasing times [s].

    Returns
    -------
    Experiment
        Actual predicted measurements in declaration order, retaining callback inputs.

    Raises
    ------
    ValueError
        The declaration is invalid for the assembly's phase, or the
        observations do not cover exactly the declared fields, or the
        requested side of an operation is absent.
    RuntimeError
        An exact requested time is absent from accepted states.

    Notes
    -----
    A concentration is the species inventory divided by the recorded liquid
    volume, ``mass_j / vessel_vol`` [kg/m3], converted to the declared unit
    with the phase molecular weight. At a material event, ``event_side``
    selects the recorded state before (``'pre'``) or after (``'post'``)
    the operation. Repeated timestamps alone do not identify these sides.
    Temperature is reported in kelvin or degrees Celsius.
    """
    fields = _validate_declaration(declaration, assembly.phase.name_species)
    if list(observations.measurements) != list(fields):
        raise ValueError("observations must cover exactly the declared fields in order")
    original = observations.kwargs.get('declaration')
    if original is not None and original['fields'] != fields:
        raise ValueError('measurement identity differs from the retained declaration')
    sampling_times(observations)
    for name, field in fields.items():
        measurement = observations.measurements[name]
        if measurement.basis != field['quantity']:
            raise ValueError('measurement identity requires the declared quantity basis')
        if measurement.event_side != field['event_side'] or measurement.units != field['unit']:
            raise ValueError('measurement event side and units must match the declaration')
    sampled = {name: item.x for name, item in observations.measurements.items()}  # [s]
    predictions = _predict_fields(assembly, histories, fields, sampled)
    return Experiment(predictions, args=observations.args, kwargs=observations.kwargs)
