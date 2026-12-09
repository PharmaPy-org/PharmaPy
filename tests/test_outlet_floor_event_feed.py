"""Outlet-floor event of the default continuous level loop, time-varying feed.

``DefaultContinuousVesselVolume`` asks for the outlet flow
``inlet + K * (V - V_target)`` and floors it at zero, and its state event
``outlet_flow_sign`` lets the integrator stop where that request crosses zero.
The right-hand side computes the request from the feed resolved at each point,
which follows a ``DynamicInlet`` or an upstream unit's outlet trajectory. The
event used to read the inlet connection's template stream instead, so it was
placed with a flow the vessel never received.

Reading the upstream history at every event evaluation also reaches the
times where an upstream unit's own event fired, which its solve reports
twice. The interpolation of that history divided by the zero time step
there, so ``interpolate_inputs`` now keeps the last sample of a repeated
time. The last test runs such a flowsheet; the interpolation itself is
covered in ``tests/test_inlet_interpolation_contract.py``.

Fixture: isothermal, non-reacting ``ContinuousReactor`` units holding the feed
composition at 313.15 K, so the liquid density is constant and the volume
changes by exactly the volume fed minus the volume drained. A vessel starting
below its target with an explicit gain keeps its outlet closed until
``F + K * (V - V_target)`` reaches zero, so that time follows from the feed
alone. The feed is a steady stream, a ``DynamicInlet`` whose flow drops at a
set time, or the outlet trajectory of an upstream reactor. The solves use
SciPy BDF at tight tolerances and take a few seconds in all; none needs
Assimulo.
"""

import os

import numpy as np
import pytest

from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.ProcessControl import DynamicInput
from PharmaPy.ProcessControl_Refactored import DefaultContinuousVesselVolume
from PharmaPy.Reactors_Refactored import ContinuousReactor
from PharmaPy.SimExec import SimulationExec
from PharmaPy.Streams_Refactored import LiquidStream

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

TEMP = 313.15  # [K]
# A, B, C, D, solvent. Holdup and feed share it and nothing reacts, so the
# density, and with it the volume per kilogram, never changes.
MOLE_CONC = np.array([0.5, 0.5, 0.0, 0.0, 0.0])  # [mol/L]

NOMINAL_FEED_FLOW = 1e-5  # [m**3/s], the template stream's flow
REDUCED_FEED_FLOW = 5e-6  # [m**3/s], the feed after the drop

TARGET_VOLUME = 0.06  # [m**3]
START_VOLUME = 0.05  # [m**3], below target, so the outlet starts closed
# Explicit gain: with K fixed, the event crosses zero at the volume
# V_target - F / K, which depends on the feed flow F alone.
LEVEL_GAIN = 1e-2  # [1/s]

# Single vessel: the drop comes while the outlet is still closed, at
# 0.055 m**3, below both opening volumes (0.059 and 0.0595 m**3).
VESSEL_DROP_TIME = 500.0  # [s]
# Upstream unit: its drop comes after the downstream outlet has opened
# (900 s) and after the template flow would open it (969.3 s).
UPSTREAM_DROP_TIME = 1200.0  # [s]
RUNTIME = 2000.0  # [s]
# Grid on which the upstream outlet history is recorded. The downstream
# feed interpolates the three nearest samples, so it is the nominal flow
# until one interval before the drop. Left to its own steps the upstream
# solve, whose state does not move, records nothing between 222 s and
# 1222 s, and the drop is then interpolated from 222 s on.
UPSTREAM_SAMPLE_INTERVAL = 10.0  # [s]

# Tight enough that the solver error in the switch time is about 1e-5 s;
# the default 1e-6 leaves the single-vessel switch about 0.04 s late.
SOLVER_RTOL = 1e-10  # [-]
SOLVER_ATOL = 1e-12  # [kg], the solver states are species masses

# Volumes and flows recomputed from the species masses and the density sit
# a few ulps from the constructed ones (1.4e-14 at most here).
ALGEBRA_RTOL = 1e-12  # [-]
# The analytic opening time takes a hard floor. The soft floor's bridge,
# 1e-3 of the feed wide, drains under 1e-10 m**3 before the root, delaying
# it by under 1e-5 s, and the solver's volume error dV adds dV / F. The
# roots land 1.6e-5 s and 1.1e-5 s late; the template flow put them 100 s
# early and 69 s late.
EVENT_TIME_ATOL = 1e-2  # [s]
# The end volumes match the analytic relaxation to 1.5e-10 here; a
# disturbance at the switch has decayed by exp(-6) or more by the end.
END_VOLUME_RTOL = 1e-8  # [-]


def _dropping_feed_flow(time, drop_time):
    """Feed flow that drops from the nominal to the reduced rate.

    Parameters
    ----------
    time : float
        Time [s].
    drop_time : float
        Time of the drop [s].

    Returns
    -------
    float
        Volumetric feed flow [m**3/s]: ``NOMINAL_FEED_FLOW`` before
        ``drop_time``, ``REDUCED_FEED_FLOW`` from it on.
    """
    if time < drop_time:
        return NOMINAL_FEED_FLOW

    return REDUCED_FEED_FLOW


def _dropping_feed(drop_time):
    """Stream at the nominal flow, driven by a ``DynamicInlet`` that drops.

    Parameters
    ----------
    drop_time : float
        Time of the drop [s].

    Returns
    -------
    LiquidStream
        Feed whose template ``vol_flow`` is ``NOMINAL_FEED_FLOW``
        [m**3/s] and whose ``DynamicInlet`` follows
        ``_dropping_feed_flow``.
    """
    stream = LiquidStream(DATA_PATH, temp=TEMP, mole_conc=MOLE_CONC.copy(),
                          vol_flow=NOMINAL_FEED_FLOW, name_solv="solvent")

    dynamic = DynamicInput()
    dynamic.add_variable("vol_flow", _dropping_feed_flow,
                         args_control=(drop_time,))
    stream.DynamicInlet = dynamic

    return stream


def _level_controlled_reactor(volume, target_volume):
    """Non-reacting isothermal reactor holding the feed composition.

    Parameters
    ----------
    volume : float
        Initial liquid volume [m**3].
    target_volume : float
        Volume the level loop holds [m**3].

    Returns
    -------
    ContinuousReactor
        Reactor solved by SciPy BDF at ``SOLVER_RTOL`` and ``SOLVER_ATOL``,
        its outlet trimmed by ``DefaultContinuousVesselVolume`` with gain
        ``LEVEL_GAIN`` [1/s]. No inlet is attached.
    """
    unit = ContinuousReactor(
        integrator=ScipyBackend(
            options={"rtol": SOLVER_RTOL, "atol": SOLVER_ATOL}),
        isothermal=True,
        controller=DefaultContinuousVesselVolume(
            target_volume=target_volume, K=LEVEL_GAIN),
    )
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP,
                              mole_conc=MOLE_CONC.copy(), vol=volume,
                              name_solv="solvent")

    return unit


def _event_times(unit, time_grid):
    """Times the solve reported besides the requested grid.

    Parameters
    ----------
    unit : ContinuousReactor
        Solved unit.
    time_grid : numpy.ndarray
        Requested output times [s].

    Returns
    -------
    numpy.ndarray
        Reported times not on ``time_grid`` [s], in order: the event roots
        and the points where ScipyBackend re-armed them.
    """
    time = np.asarray(unit.result.time)  # [s]

    return time[~np.isin(time, time_grid)]


@pytest.mark.unit
def test_event_uses_the_feed_resolved_at_its_own_time():
    """Before and after the drop, the event follows the arriving feed."""
    unit = _level_controlled_reactor(START_VOLUME, TARGET_VOLUME)
    unit.Inlet = _dropping_feed(VESSEL_DROP_TIME)
    unit.compile_structure()
    states = unit.create_solver_init_states()

    assert [event.name for event in unit.compiled_events] == [
        "outlet_flow_sign"]

    times = (0.2 * VESSEL_DROP_TIME, 1.2 * VESSEL_DROP_TIME)  # [s]
    feed_flows = [_dropping_feed_flow(time, VESSEL_DROP_TIME)
                  for time in times]  # [m**3/s]

    # One time on each side of the drop. At the second the arriving feed
    # differs from the template stream's flow, which the event used to read.
    assert feed_flows == [NOMINAL_FEED_FLOW, REDUCED_FEED_FLOW]

    for time, feed_flow in zip(times, feed_flows):
        expected = feed_flow + LEVEL_GAIN * (
            START_VOLUME - TARGET_VOLUME)  # [m**3/s]

        value = unit.evaluate_events(time, states)[0]  # [m**3/s]

        assert value == pytest.approx(expected, rel=ALGEBRA_RTOL)


@pytest.mark.integration
def test_outlet_opens_on_the_event_after_a_dynamic_inlet_drop():
    """The event is the switch, 100 s after the template flow put it.

    Closed, the vessel fills at the nominal flow until the drop and at the
    reduced flow after it, so it opens at ``V_target - F_reduced / K``. The
    template flow put the event where ``V_target - F_nominal / K`` is
    reached, at 1300 s.
    """
    unit = _level_controlled_reactor(START_VOLUME, TARGET_VOLUME)
    unit.Inlet = _dropping_feed(VESSEL_DROP_TIME)
    time_grid = np.array([0.0, RUNTIME])  # [s]

    unit.solve_unit(time_grid=time_grid, verbose=False)

    volume_at_drop = (
        START_VOLUME + NOMINAL_FEED_FLOW * VESSEL_DROP_TIME)  # [m**3]
    opening_volume = (
        TARGET_VOLUME - REDUCED_FEED_FLOW / LEVEL_GAIN)  # [m**3]
    opening_time = VESSEL_DROP_TIME + (
        (opening_volume - volume_at_drop) / REDUCED_FEED_FLOW)  # [s], 1400

    event_times = _event_times(unit, time_grid)  # [s]

    assert event_times.size > 0
    assert event_times[0] == pytest.approx(opening_time,
                                           abs=EVENT_TIME_ATOL)

    # Open, dV/dt = F - (F + K (V - V_target)), so the volume relaxes to
    # the target from the opening volume with time constant 1 / K.
    end_volume = TARGET_VOLUME - (REDUCED_FEED_FLOW / LEVEL_GAIN) * np.exp(
        -LEVEL_GAIN * (RUNTIME - opening_time))  # [m**3]

    assert np.ravel(unit.result.vessel_vol)[-1] == pytest.approx(
        end_volume, rel=END_VOLUME_RTOL)


@pytest.mark.integration
def test_outlet_opens_on_the_event_with_an_upstream_trajectory_feed():
    """A flowsheet feed places the event by the flow arriving, not the last.

    The upstream reactor starts at its target, so it passes its feed
    through and its outlet drops at ``UPSTREAM_DROP_TIME``. The downstream
    reactor, fed that outlet history, opens at ``V_target - F_nominal / K``
    after 900 s. Its template is the upstream's final outlet, at the
    reduced flow, which put the event where
    ``F_reduced + K * (V - V_target)`` crosses zero on the relaxing volume,
    ``ln(F_nominal / F_reduced) / K`` = 69.3 s later.
    """
    flowsheet = SimulationExec(DATA_PATH, flowsheet="U01 --> U02")
    flowsheet.U01 = _level_controlled_reactor(TARGET_VOLUME, TARGET_VOLUME)
    flowsheet.U01.Inlet = _dropping_feed(UPSTREAM_DROP_TIME)
    flowsheet.U02 = _level_controlled_reactor(START_VOLUME, TARGET_VOLUME)

    upstream_grid = np.arange(
        0.0, RUNTIME + UPSTREAM_SAMPLE_INTERVAL,
        UPSTREAM_SAMPLE_INTERVAL)  # [s]
    time_grid = np.array([0.0, RUNTIME])  # [s]

    flowsheet.SolveFlowsheet(
        kwargs_run={"U01": {"time_grid": upstream_grid, "verbose": False},
                    "U02": {"time_grid": time_grid, "verbose": False}},
        verbose=False)

    template_flow = sum(
        phase.vol_flow
        for phase in flowsheet.U02.inlet_connections[0].stream)  # [m**3/s]

    # The fixture premise: the downstream template carries the reduced
    # flow, whereas the nominal flow arrives until the drop.
    assert template_flow == pytest.approx(REDUCED_FEED_FLOW,
                                          rel=ALGEBRA_RTOL)

    opening_time = (TARGET_VOLUME - NOMINAL_FEED_FLOW / LEVEL_GAIN
                    - START_VOLUME) / NOMINAL_FEED_FLOW  # [s], 900

    event_times = _event_times(flowsheet.U02, time_grid)  # [s]

    assert event_times.size > 0
    assert event_times[0] == pytest.approx(opening_time,
                                           abs=EVENT_TIME_ATOL)

    # Open, the volume relaxes to the target whatever the feed does, since
    # the outlet tracks it: dV/dt = -K (V - V_target).
    end_volume = TARGET_VOLUME - (NOMINAL_FEED_FLOW / LEVEL_GAIN) * np.exp(
        -LEVEL_GAIN * (RUNTIME - opening_time))  # [m**3]

    assert np.ravel(flowsheet.U02.result.vessel_vol)[-1] == pytest.approx(
        end_volume, rel=END_VOLUME_RTOL)


def _steady_feed():
    """Stream at the nominal flow, with no ``DynamicInlet``.

    Returns
    -------
    LiquidStream
        Feed at ``NOMINAL_FEED_FLOW`` [m**3/s] and the holdup
        composition.
    """
    return LiquidStream(DATA_PATH, temp=TEMP, mole_conc=MOLE_CONC.copy(),
                        vol_flow=NOMINAL_FEED_FLOW, name_solv="solvent")


def _repeated_times(unit):
    """Times a solved unit reported twice.

    Parameters
    ----------
    unit : ContinuousReactor
        Solved unit.

    Returns
    -------
    numpy.ndarray
        Each reported time [s] that the next reported time repeats.
    """
    time = np.asarray(unit.result.time)  # [s]

    return time[1:][np.diff(time) == 0]


@pytest.mark.integration
def test_a_downstream_unit_runs_on_an_upstream_history_with_a_repeated_time():
    """A flowsheet runs when the upstream unit's own event repeats a time.

    Both reactors start below their target on the nominal feed. The
    upstream outlet opens where ``F + K * (V - V_target)`` reaches zero,
    at 900 s, and the upstream history reports that time twice. The
    downstream reactor, fed that history, receives nothing before it and
    ``F * (1 - exp(-K * tau))`` after, ``tau = t - 900 s``, so its volume
    is ``V_start + F * (tau - (1 - exp(-K * tau)) / K)``. In its request
    ``F_in + K * (V - V_target)`` the exponentials cancel, and its outlet
    opens at ``tau = (V_target - V_start) / F`` = 1000 s, at 1900 s. The
    event's read of the upstream history used to give a NaN feed at the
    repeated time.
    """
    flowsheet = SimulationExec(DATA_PATH, flowsheet="U01 --> U02")
    flowsheet.U01 = _level_controlled_reactor(START_VOLUME, TARGET_VOLUME)
    flowsheet.U01.Inlet = _steady_feed()
    flowsheet.U02 = _level_controlled_reactor(START_VOLUME, TARGET_VOLUME)

    flowsheet.SolveFlowsheet(
        kwargs_run={"U01": {"runtime": RUNTIME, "verbose": False},
                    "U02": {"runtime": RUNTIME, "verbose": False}},
        verbose=False)

    fill_time = (TARGET_VOLUME - START_VOLUME) / NOMINAL_FEED_FLOW  # [s]
    upstream_opening = fill_time - 1 / LEVEL_GAIN  # [s], 900
    downstream_opening = upstream_opening + fill_time  # [s], 1900

    upstream_repeats = _repeated_times(flowsheet.U01)  # [s]
    # The premise: the upstream history repeats its event time.
    assert upstream_repeats.size > 0
    assert upstream_repeats[0] == pytest.approx(upstream_opening,
                                                abs=EVENT_TIME_ATOL)

    downstream_volume = np.ravel(flowsheet.U02.result.vessel_vol)  # [m**3]
    assert np.all(np.isfinite(downstream_volume))

    # The downstream feed is the upstream history as interpolated, not the
    # analytic flow; the opening lands 4e-5 s early.
    downstream_repeats = _repeated_times(flowsheet.U02)  # [s]
    assert downstream_repeats.size > 0
    assert downstream_repeats[0] == pytest.approx(downstream_opening,
                                                  abs=EVENT_TIME_ATOL)
