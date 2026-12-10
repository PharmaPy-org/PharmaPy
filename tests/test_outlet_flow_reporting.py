"""What a vessel reports discharging is what its right-hand side discharged.

Scope: the outlet flow a ``MultiPhaseVessel`` reports after a solve:
``result.outlet_vol_flow`` from the results replay, the final
``outlet_conditions`` behind ``Outlet``, and ``outputs['vol_flow']``, which
``SimulationExec`` hands the next unit as its feed. During the nucleation
start-up of a continuous crystallizer the positivity limiter throttles the
outlet below what the level controller asks for. The replay and the final
conditions resolved the outlet without the limiter, so they reported the
request instead of what left. Also the rest of what this unit hands on: every
field of ``outputs``, the live ``outlet_values`` a coupled solve serves
after each evaluation, and ``output_states_at``, the replay's single step.

The expected flow is the right-hand side's own: after ``unit_model``
evaluates a point, the vessel's material-contribution buffer holds the outlet
transfers as the limiter left them, and those are what the material balance
removed. Fixture: the supersaturated, crystal-free continuous crystallizer
of ``tests/Flowsheet/test_flowsheet_refactored.py``, its level held by the
outlet, on the default integrator. Integration lane: each test solves at
least the start-up second of it, without Assimulo.

Units: vol_flow [m**3/s], time [s], mass_conc [kg/m**3], temp [K],
x_grid [um], vol [m**3].
"""

import os

import numpy as np
import pytest

from PharmaPy.Crystallizers_Refactored import ContinuousCrystallizer
from PharmaPy.DataClasses import StateKey
from PharmaPy.Kinetics import CrystKinetics
from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ProcessControl_Refactored import ContinuousVesselController
from PharmaPy.SimExec import SimulationExec
from PharmaPy.Streams_Refactored import LiquidStream
from PharmaPy.Utilities import CoolingWater

pytestmark = pytest.mark.integration

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

# A crystal-free vessel fed with its own supersaturated liquid, so nucleation
# starts at once and the outlet asks for more solid than there yet is.
TEMP = 278.15  # [K], below the 4.94 kg/m**3 solubility of C
CONC = np.array([0.0, 0.0, 40.0, 0.0, 0.0])  # [kg/m**3], supersaturated in C
VOLUME = 0.06  # [m**3]
FEED_VOLFLOW = 1e-5  # [m**3/s]
X_GRID = np.geomspace(1, 1500, num=35)  # [um]

# The case-study crystallization of C, as
# tests/Flowsheet/test_flowsheet_refactored.py sets it up.
# [kg/m**3], [kg/(m**3 K)], [kg/(m**3 K**2)]: polynomial solubility of C.
SOLUBILITY = np.array([2.269e2, -1.88e0, 3.89e-3])
NUCL_PRIM = (3e8, 0, 3)  # [k, E, n] with k [#/(m**3 s)], E [J/mol], n [-]
# [k, E, n, s_2] with k [#/(m**3 s)] per volume moment to the power s_2,
# E [J/mol], n and s_2 [-].
NUCL_SEC = (4.46e10, 0, 2, 1e-5)
GROWTH = (5, 0, 1.32)  # [k, E, n] with k [um/s], E [J/mol], n [-]
DISSOLUTION = (1, 0, 1)  # [k, E, n] with k [um/s], E [J/mol], n [-]

H_CONV = 10000.0  # [W/(m**2 K)]
DIAMETER = 0.4  # [m]
UTILITY_FLOW = 1.0  # [kg/s], cooling water at TEMP

# The limiter engages within the first seconds, so a minute covers it.
RUNTIME = 60.0  # [s]

# Below this the test would not be exercising the limiter at all.
MIN_THROTTLING = 0.01  # [-]
# The report and the right-hand side evaluate the same arithmetic.
REPORT_RTOL = 1e-10  # [-]


def _continuous_crystallizer():
    """Return the supersaturated, crystal-free continuous crystallizer.

    Returns
    -------
    ContinuousCrystallizer
        Fed with its own liquid at FEED_VOLFLOW, level held by its default
        volume loop, temperature held at TEMP.
    """
    unit = ContinuousCrystallizer(
        h_conv=H_CONV, diam=DIAMETER,
        controller=ContinuousVesselController(temp_func=lambda t: TEMP))

    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=[0, 0, 1, 0, 0])
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components='C', solvent_name='solvent',
        x_grid=X_GRID, distrib_init=np.zeros_like(X_GRID))

    unit.Phases = [LiquidPhase(DATA_PATH, temp=TEMP, mass_conc=CONC,
                               vol=VOLUME, name_solv='solvent'),
                   solid]
    unit.CrystKinetics = CrystKinetics(
        SOLUBILITY, nucl_prim=NUCL_PRIM, nucl_sec=NUCL_SEC, growth=GROWTH,
        dissolution=DISSOLUTION)
    unit.Inlet = LiquidStream(DATA_PATH, temp=TEMP, mass_conc=CONC,
                              vol_flow=FEED_VOLFLOW, name_solv='solvent')
    unit.Utility = CoolingWater(mass_flow=UTILITY_FLOW, temp_in=TEMP)

    return unit


def _solver_states(unit):
    """Return the solved trajectory as solver vectors, one row per time.

    Parameters
    ----------
    unit : MultiPhaseVessel
        A solved vessel.

    Returns
    -------
    numpy.ndarray
        (n_times, n_states) array.
    """
    collection = unit.solver_state_collection
    time = np.asarray(unit.result.time)  # [s]

    histories = {
        key: np.asarray(getattr(unit.result, collection.format_key(key)))
        for key in collection.keys
    }

    return np.array([
        collection.pack({key: values[i] for key, values in histories.items()})
        for i in range(time.size)
    ])


def _discharged_and_requested(unit, time, states):
    """Evaluate the right-hand side at each point; return what it discharged
    and what the level controller asked for.

    Parameters
    ----------
    unit : MultiPhaseVessel
        A solved vessel.
    time : numpy.ndarray
        Times [s].
    states : numpy.ndarray
        Solver vectors at those times, one row per time.

    Returns
    -------
    tuple of numpy.ndarray
        (discharged, requested) total outlet flows [m**3/s].

    Notes
    -----
    ``unit_model`` leaves the outlet transfers it evaluated, as the
    positivity limiter scaled them, in the vessel's material-contribution
    buffer, and the material balance removed exactly those. The request is
    the same outlets resolved again without the limiter.
    """
    discharged = np.empty(len(time))  # [m**3/s]
    requested = np.empty(len(time))  # [m**3/s]

    for i, (t, y) in enumerate(zip(time, states)):
        y = np.asarray(y, dtype=float)
        unit.unit_model(t, y)

        buffer = unit._material_contributions
        discharged[i] = sum(transfer.vol_flow
                            for transfer in buffer.aux[buffer.OUTLET])

        completed_state = unit.complete_state(
            unit.solver_state_collection.unpack(y), t)
        _, operating_conditions = unit.get_operating_conditions(
            t, completed_state)
        unthrottled = unit._resolve_outlets(completed_state,
                                            operating_conditions)
        requested[i] = sum(transfer.vol_flow
                           for connection in unthrottled
                           for transfer in connection)

    return discharged, requested


def test_reported_outlet_flow_is_what_left():
    """result.outlet_vol_flow equals the throttled flow, point by point."""
    unit = _continuous_crystallizer()
    time, states = unit.solve_unit(runtime=RUNTIME, verbose=False)

    discharged, requested = _discharged_and_requested(unit, time, states)

    # The check means something only if the limiter actually throttled.
    throttling = np.max(1.0 - discharged / requested)  # [-]
    assert throttling > MIN_THROTTLING

    np.testing.assert_allclose(np.ravel(unit.result.outlet_vol_flow),
                               discharged, rtol=REPORT_RTOL)


def test_final_outlet_is_what_left():
    """outlet_conditions, behind unit.Outlet, is the throttled final outlet.

    The run is ended where the limiter throttles hardest, so the final point
    tells a throttled outlet from an unthrottled one. The transfers are
    compared rather than the outlet stream's phase volumes: a solid stream
    phase takes its volume from its size distribution, which differs from the
    flow the vessel draws whether or not the limiter is engaged.
    """
    probe = _continuous_crystallizer()
    time, states = probe.solve_unit(runtime=RUNTIME, verbose=False)

    discharged, requested = _discharged_and_requested(probe, time, states)
    hardest = float(time[np.argmax(1.0 - discharged / requested)])  # [s]

    unit = _continuous_crystallizer()
    time, states = unit.solve_unit(runtime=hardest, verbose=False)

    discharged, requested = _discharged_and_requested(
        unit, time[-1:], states[-1:])

    assert 1.0 - discharged[0] / requested[0] > MIN_THROTTLING

    final = sum(transfer.vol_flow
                for connection in unit.outlet_conditions
                for transfer in connection)  # [m**3/s]

    np.testing.assert_allclose(final, discharged[0], rtol=REPORT_RTOL)


def test_flowsheet_feeds_the_next_unit_what_left():
    """A downstream unit is fed the upstream unit's throttled discharge."""
    flst = SimulationExec(DATA_PATH, flowsheet='CR01 --> CR02')
    flst.CR01 = _continuous_crystallizer()
    flst.CR02 = _continuous_crystallizer()
    flst.SolveFlowsheet(
        kwargs_run={'CR01': {'runtime': RUNTIME, 'verbose': False},
                    'CR02': {'runtime': RUNTIME, 'verbose': False}},
        verbose=False)

    upstream = flst.CR01
    time = np.asarray(upstream.result.time)  # [s]
    discharged, _ = _discharged_and_requested(
        upstream, time, _solver_states(upstream))

    # Connections writes the trajectory onto the wrapper or the inner phase
    # depending on what it was handed; look in both.
    stream = flst.CR02.inlet_connections[0].stream
    arrived = getattr(stream, 'y_inlet', None) or next(
        phase.y_inlet for phase in stream if getattr(phase, 'y_inlet', None))

    np.testing.assert_allclose(np.ravel(arrived['vol_flow']), discharged,
                               rtol=REPORT_RTOL)


def test_outputs_hand_on_the_result_fields_in_order():
    """outputs carries the result's own arrays, named and ordered as before.

    The population is cast to float, the outlet flow is the replayed
    discharge, raveled; the other fields keep the result's dtype.
    """
    unit = _continuous_crystallizer()
    unit.solve_unit(runtime=RUNTIME, verbose=False)
    result = unit.result

    expected = {
        'mole_conc': np.asarray(result.mole_conc_liquid0),
        'distrib': np.asarray(result.distrib_solid0, dtype=float),
        'temp': np.asarray(result.global_temp),
        'vol_flow': np.ravel(np.asarray(result.outlet_vol_flow)),
    }

    outputs = unit.outputs

    assert list(outputs) == ['mole_conc', 'distrib', 'temp', 'vol_flow']
    assert list(outputs) == unit.names_states_out
    for name, values in expected.items():
        assert outputs[name].dtype == values.dtype
        np.testing.assert_array_equal(outputs[name], values)


def test_outlet_values_are_what_left():
    """After each evaluation, outlet_values is the outlet that left.

    At every accepted point the live outlet equals the replayed outputs, and
    its flow is the throttled one the material balance removed.
    """
    unit = _continuous_crystallizer()
    time, states = unit.solve_unit(runtime=RUNTIME, verbose=False)
    outputs = unit.outputs

    discharged, requested = _discharged_and_requested(unit, time, states)
    assert np.max(1.0 - discharged / requested) > MIN_THROTTLING

    for index, (point_time, point_states) in enumerate(zip(time, states)):
        unit.unit_model(point_time, np.asarray(point_states, dtype=float))
        live = unit.outlet_values()

        assert list(live) == list(outputs)
        np.testing.assert_allclose(live['vol_flow'], discharged[index],
                                   rtol=REPORT_RTOL)
        for name, value in live.items():
            np.testing.assert_allclose(value, outputs[name][index],
                                       rtol=REPORT_RTOL)


def test_output_states_at_is_one_step_of_the_replay():
    """Stepping a replay vessel through the points reproduces the result.

    find_output_states_from_replay takes exactly these steps on one pseudo,
    so every output state agrees to the last bit; and the outlet flow is the
    one the right-hand side discharged, not the controller's request.
    """
    unit = _continuous_crystallizer()
    time, states = unit.solve_unit(runtime=RUNTIME, verbose=False)
    collection = unit.solver_state_collection

    pseudo = unit.create_pseudo()
    stepped = {key: [] for key in unit.output_state_collection.states}

    for point_time, point_states in zip(time, states):
        outputs = pseudo.output_states_at(
            point_time, collection.unpack(np.asarray(point_states)))

        assert list(outputs) == list(stepped)
        for key, value in outputs.items():
            stepped[key].append(value)

    for key, values in stepped.items():
        np.testing.assert_array_equal(
            np.asarray(values),
            getattr(unit.result, collection.format_key(key)))

    discharged, requested = _discharged_and_requested(unit, time, states)
    assert np.max(1.0 - discharged / requested) > MIN_THROTTLING
    np.testing.assert_allclose(
        np.ravel(stepped[StateKey('outlet_vol_flow')]), discharged,
        rtol=REPORT_RTOL)
