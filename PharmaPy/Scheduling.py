"""Export reference batches from a solved PharmaPy flowsheet as STN data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import floor, fsum, isfinite, ulp
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Union

if TYPE_CHECKING:
    from PharmaPy.SimExec import SimulationExec


@dataclass(frozen=True)
class BatchTask:
    """Map a simulated unit's reference batch to scheduling states.

    Parameters
    ----------
    resource : str
        Identifier of the equipment occupied by the task. Tasks that use the
        same identifier share one unit of equipment.
    inputs_kg, outputs_kg : mapping of str to float
        Mass consumed and produced per reference batch [kg], keyed by
        declared material state. Include only positive amounts. A state may
        represent a complete stream or inventory of known composition.

    Notes
    -----
    These amounts are a case-level declaration. Declare all material inputs
    and the outputs tracked by the scheduler. An output excluded from the
    scheduling inventory leaves a yield below one. A different recipe or
    batch size requires a separate simulation and declaration.
    """

    resource: str
    inputs_kg: Mapping[str, float]
    outputs_kg: Mapping[str, float]


def _check_name(name: str, kind: str) -> None:
    """Require a nonblank string identifier for the named STN entity.

    Parameters
    ----------
    name : str
        Identifier [-] supplied for the scheduling entity.
    kind : str
        Entity description for errors.

    Raises
    ------
    ValueError
        If the identifier is not a nonblank string.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'{kind} must have a nonblank string name.')


def _quantity(value: float, field: str, *, positive: bool = False) -> float:
    """Convert a validated scheduling quantity to a JSON-compatible float.

    Parameters
    ----------
    value : float
        Quantity [kg] for a material mass or [s] for a time.
    field : str
        Quantity name, including units, for errors.
    positive : bool, optional
        Require a strictly positive value. Otherwise zero is accepted.

    Returns
    -------
    float
        Finite value in the input units.

    Raises
    ------
    ValueError
        If the quantity is not real, finite, or within the required range.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{field} must be a real number.')
    try:
        value = float(value)  # [kg] or [s], same basis as the input
    except OverflowError as error:
        raise ValueError(f'{field} must be finite.') from error
    if not isfinite(value) or value < 0 or (positive and value == 0):
        constraint = 'positive' if positive else 'nonnegative'
        raise ValueError(f'{field} must be finite and {constraint}.')
    return 0.0 if value == 0 else value


def _record(index: Union[str, tuple[str, str], tuple[str, int]],
            value: float) -> dict[str, Any]:
    """Encode an indexed STN parameter using the scheduling JSON format.

    Parameters
    ----------
    index : str or tuple
        State name for a single index, or a pair of names or a state and
        discrete period [-] for a compound index.
    value : float
        Parameter in the units defined in :func:`export_batch_stn`.

    Returns
    -------
    dict
        JSON-compatible ``index`` and ``value`` fields in the input units.
    """
    return {'index': list(index) if isinstance(index, tuple) else index,
            'value': value}


def export_batch_stn(
        simulation: SimulationExec, tasks: Mapping[str, BatchTask], *,
        period_seconds: float, horizon_periods: int,
        storage_capacities_kg: Mapping[str, float],
        initial_inventory_kg: Mapping[str, float],
        demand_kg: Mapping[tuple[str, int], float],
        mass_balance_tolerance_kg: float = 0.0) -> dict[str, Any]:
    """Build a fixed-batch State-Task Network from selected solved units.

    Parameters
    ----------
    simulation : SimulationExec
        Solved flowsheet. Task duration is the full result span [s] published
        in ``time_processing`` after a successful solve. Export before another
        solve attempt changes the case. A continued solve can retain earlier
        segments, so declare masses for its entire retained reference batch.
        A partial solve publishes durations only for units it solves.
    tasks : mapping of str to BatchTask
        Reference batches keyed by solved unit name. One task and one
        compatible resource per selected unit. Input and output masses [kg]
        are supplied by the case. For edges between selected units, a
        predecessor's output and its successor's input must share a state.
        The caller accounts for handoffs across unselected intermediate units.
    period_seconds : float
        Positive duration [s] of a discrete scheduling period.
    horizon_periods : int
        Positive final period index [-]. The time grid starts at zero.
    storage_capacities_kg : mapping of str to float
        Material states and their finite storage limits [kg].
    initial_inventory_kg : mapping of str to float
        Initial charge in each state [kg]. Omitted states start empty.
    demand_kg : mapping of (str, int) to float
        Withdrawals [kg] by material state and period index in the horizon.
    mass_balance_tolerance_kg : float, optional
        Absolute numerical or measurement allowance [kg] for a tracked
        output total above the input total. Defaults to arithmetic roundoff
        only. Supply a documented estimate of mass uncertainty to allow more.
        Exported material amounts retain the declared values.

    Returns
    -------
    dict
        PharmaPy fixed-batch STN JSON instance. Sets: ``I`` (tasks in
        ``simulation.execution_names`` order), ``J`` (distinct resources in
        first-seen task order), and ``K`` (material states in
        ``storage_capacities_kg`` order). Scalars: ``delta`` (period width
        [s]) and ``lastT`` (final discrete period index [-] on grid
        ``0..lastT``). Parameter tables are lists of
        ``{"index": ..., "value": ...}`` records with sparse semantics (absent
        ``S0``/``demand`` entries are zero; absent arc/compatibility entries
        are unavailable): ``I_i_k_minus`` and ``I_i_k_plus`` (``[task, state]``
        -> ``1`` [-]), ``rho_minus`` and ``rho_plus`` (``[task, state]`` ->
        kg per kg of reference input batch), ``I_i_j_prod``
        (``[task, resource]`` -> ``1`` [-]), ``tau_p`` (``[task, resource]`` ->
        physical duration [s]), ``tau`` (``[task, resource]`` -> integer
        reserved periods [-]), ``beta_min`` and ``beta_max``
        (``[task, resource]`` -> equal fixed reference input mass [kg]),
        ``gamma`` and ``S0`` (``state`` -> capacity / initial inventory [kg]),
        ``demand`` (``[state, period]`` -> withdrawal [kg]), and ``cost``
        (empty list in this prototype; zero per-start cost).

    Raises
    ------
    ValueError
        If the reference case lacks tasks, a selected unit is continuous
        (``is_continuous`` is true), a selected unit lacks a positive duration
        or declared material states, an edge lacks a common state, a task
        exceeds the planning horizon, or a quantity is invalid.

    Notes
    -----
    The discrete-time STN formulation follows Kondili, Pantelides, and Sargent
    (1993, *Computers & Chemical Engineering*, 17(2), 211–227) and Shah,
    Pantelides, and Sargent (1993, *Computers & Chemical Engineering*, 17(2),
    229–244); the JSON key names and record layout above define PharmaPy's own
    fixed-batch export contract.

    The batch-size coordinate is the total input mass. Both bounds are set to
    the simulated reference size because scaling duration and yield away from
    that case is unverified. The duration is rounded up to the first positive
    grid endpoint at or beyond the recorded physical time. For a duration
    already equal to an endpoint, the task occupies exactly that many periods.
    A task starting at period ``t`` occupies its resource over ``[t, t + tau)``,
    consumes its declared inputs at ``t``, and releases its declared outputs at
    ``t + tau`` (where a downstream task may consume them at the same grid
    point); starts must finish by ``lastT`` and initial inventory ``S0`` is
    available before period-zero events. Continuous units (``is_continuous``
    true, whose ``time_processing`` is a simulation horizon rather than a batch
    occupancy) are rejected. Semibatch units have ``is_continuous = False`` and
    may be exported when the caller declares total feed mass in ``inputs_kg``
    and accepts the start-consumption/completion-release approximation. The
    exporter validates declarations and does not itself solve or certify
    schedule feasibility. It leaves composition, operating conditions,
    equipment sizing, cleaning and economics to the caller's documented case
    assumptions.
    """
    for field, mapping in (
        ('tasks', tasks), ('storage_capacities_kg', storage_capacities_kg),
        ('initial_inventory_kg', initial_inventory_kg), ('demand_kg', demand_kg),
    ):
        if not isinstance(mapping, Mapping):
            raise ValueError(f'{field} must be a mapping.')
    if not tasks:
        raise ValueError('Select at least one solved unit for STN export.')
    if (isinstance(horizon_periods, bool)
            or not isinstance(horizon_periods, Integral)
            or horizon_periods <= 0):
        raise ValueError('horizon_periods must be a positive integer.')
    horizon_periods = int(horizon_periods)  # [-], final grid index
    period_seconds = _quantity(period_seconds, 'period_seconds [s]',
                               positive=True)  # [s]
    mass_balance_tolerance_kg = _quantity(
        mass_balance_tolerance_kg, 'mass_balance_tolerance_kg [kg]')  # [kg]
    durations = getattr(simulation, 'time_processing', {})  # [s], by unit
    if not isinstance(durations, Mapping):
        raise ValueError('STN export requires completed unit processing times [s].')
    task_names = [name for name in simulation.execution_names if name in tasks]
    unknown = [name for name in tasks if name not in simulation.execution_names]
    if unknown:
        raise ValueError(f'STN tasks are not flowsheet units: {unknown!r}.')
    for name in task_names:
        unit = getattr(simulation, name, None)
        if bool(getattr(unit, 'is_continuous', False)):
            raise ValueError(
                f'Task {name!r} refers to continuous unit '
                f'{type(unit).__name__}; fixed-batch STN export supports '
                'only batch units.'
            )
    for name, task in tasks.items():
        if not isinstance(task, BatchTask):
            raise ValueError(f'Task {name!r} must be declared with a BatchTask.')
        if (not isinstance(task.inputs_kg, Mapping)
                or not isinstance(task.outputs_kg, Mapping)):
            raise ValueError(f'Task {name!r} input and output masses must be '
                             'mappings from states to kilograms.')

    capacities = {}  # [kg], by material state
    for state, capacity in storage_capacities_kg.items():
        _check_name(state, 'Material state')
        capacities[state] = _quantity(capacity, f'Capacity for {state!r} [kg]')

    data = {
        'I': task_names,
        'J': [],
        'K': list(capacities),
        'delta': period_seconds,  # [s]
        'lastT': horizon_periods,  # [-]
        'I_i_k_minus': [], 'I_i_k_plus': [],  # [-]
        'rho_minus': [], 'rho_plus': [],  # [kg/kg reference batch]
        'I_i_j_prod': [],  # [-]
        'tau_p': [], 'tau': [],  # [s], [periods]
        'beta_min': [], 'beta_max': [],  # [kg of reference batch]
        'cost': [],  # [currency/task start], unspecified costs default to zero
        'gamma': [_record(state, capacity)
                  for state, capacity in capacities.items()],  # [kg]
        'S0': [], 'demand': [],  # [kg]
    }
    resources = {}
    for name in task_names:
        _check_name(name, 'Task')
        task = tasks[name]
        _check_name(task.resource, 'Resource')
        resources[task.resource] = None
        if name not in durations:
            raise ValueError(f'Task {name!r} has no solved processing time [s].')
        duration = _quantity(durations[name], f'Duration for {name!r} [s]',
                             positive=True)  # [s]
        duration_in_periods = duration / period_seconds  # [-]
        if not isfinite(duration_in_periods):
            raise ValueError(f'Task {name!r} exceeds the scheduling horizon.')
        periods = max(1, floor(duration_in_periods))  # [periods]
        # The quotient can be slightly above an integer even when the
        # represented grid endpoint equals the simulated duration.
        if periods * period_seconds < duration:
            periods += 1  # [periods], advance to the first covering endpoint
        if periods > horizon_periods:
            raise ValueError(f'Task {name!r} exceeds the scheduling horizon.')
        inputs = _material_amounts(name, task.inputs_kg, capacities)  # [kg]
        outputs = _material_amounts(name, task.outputs_kg, capacities)  # [kg]
        try:
            batch_size = fsum(inputs.values())  # [kg], total reference input
            tracked_output = fsum(outputs.values())  # [kg], tracked products
        except OverflowError as error:
            raise ValueError(f'Task {name!r} exceeds the representable '
                             'reference batch mass [kg].') from error
        # Charge and outlet totals are independently represented. Allow one
        # representable increment for each, or the caller's larger allowance
        # when the reference measurements or solve have known uncertainty.
        roundoff = ulp(batch_size) + ulp(tracked_output)  # [kg]
        allowance = max(roundoff, mass_balance_tolerance_kg)  # [kg]
        if tracked_output - batch_size > allowance:
            raise ValueError(f'Task {name!r} outputs more mass [kg] than its '
                             'declared inputs supply.')
        for direction, amounts in (('minus', inputs), ('plus', outputs)):
            for state, amount in amounts.items():
                index = (name, state)
                ratio = amount / batch_size  # [kg/kg reference batch]
                if not isfinite(ratio) or ratio <= 0:
                    raise ValueError(f'Task {name!r}, state {state!r} has an '
                                     'unrepresentable mass coefficient.')
                data[f'I_i_k_{direction}'].append(_record(index, 1))
                data[f'rho_{direction}'].append(_record(index, ratio))

        index = (name, task.resource)
        data['I_i_j_prod'].append(_record(index, 1))
        data['tau_p'].append(_record(index, duration))
        data['tau'].append(_record(index, periods))
        data['beta_min'].append(_record(index, batch_size))
        data['beta_max'].append(_record(index, batch_size))
    for name in task_names:
        for successor in simulation.graph.get(name, ()):
            if (successor in tasks and set(tasks[name].outputs_kg)
                    .isdisjoint(tasks[successor].inputs_kg)):
                raise ValueError(f'Tasks {name!r} and {successor!r} must share '
                                 'a material state for their flowsheet edge.')
    data['J'] = list(resources)

    for state, amount in initial_inventory_kg.items():
        if state not in capacities:
            raise ValueError(f'Initial inventory refers to unknown state {state!r}.')
        amount = _quantity(amount, f'Initial inventory for {state!r} [kg]')  # [kg]
        if amount > capacities[state]:
            raise ValueError(f'Initial inventory for {state!r} exceeds its capacity.')
        data['S0'].append(_record(state, amount))
    for index, amount in demand_kg.items():
        if not isinstance(index, tuple) or len(index) != 2:
            raise ValueError('Demand keys must be (state, period) pairs.')
        state, period = index
        if state not in capacities:
            raise ValueError(f'Demand refers to unknown state {state!r}.')
        if (isinstance(period, bool) or not isinstance(period, Integral)
                or not 0 <= period <= horizon_periods):
            raise ValueError(f'Demand period {period!r} is outside the time grid '
                             'or is not an integer.')
        amount = _quantity(amount, f'Demand for {state!r} [kg]')  # [kg]
        data['demand'].append(_record((state, int(period)), amount))
    return data


def _material_amounts(task: str, amounts: Mapping[str, float],
                      capacities: Mapping[str, float]) -> dict[str, float]:
    """Validate one direction of a reference batch's material mapping.

    Parameters
    ----------
    task : str
        Scheduling task name [-].
    amounts : mapping of str to float
        Reference masses [kg] consumed or produced per state.
    capacities : mapping of str to float
        Declared material state names and storage capacities [kg].

    Returns
    -------
    dict of str to float
        Validated material names and masses [kg] in declared order.

    Raises
    ------
    ValueError
        If no materials were supplied, a state is undeclared, or a mass is
        outside the supported positive finite range.
    """
    if not amounts:
        raise ValueError(f'Task {task!r} must declare input and output mass.')
    validated = {}  # [kg], reference batch amounts by material state
    for state, amount in amounts.items():
        if state not in capacities:
            raise ValueError(f'Task {task!r} uses unknown state {state!r}.')
        validated[state] = _quantity(amount, f'{task!r}/{state!r} mass [kg]',
                                     positive=True)
    return validated
