"""PI(D) control: the loops of ``ProcessControl_Refactored``, and the jacket key.

``PIDLoop`` is the arithmetic of one ISA-form loop with back-calculation
anti-windup and derivative action on a filtered measurement; its memory is
solver states of the vessel. The controllers built on it hold a vessel's
volume with the outlet (``PIDContinuousVesselVolume``,
``PIDContinuousVesselController``) and its temperature with the jacket
(``PIDTemperatureController``, ``JacketPIDContinuousVesselController``), the
jacket through the operating condition
``OperatingKey('temp_in', port='utility')``. What is pinned here:

- the PI volume loop holds the volume where the proportional loop leaves an
  offset, since the test liquid densifies as it reacts, and at the end
  ``Kc I / Ti`` carries the reported outflow's departure from the feed;
- with an integral time of 1e12 s the loop is the proportional loop;
- derivative action adds a filtered volume that starts at the volume;
- the jacket PI loop tracks a set-point step against a reaction heat load,
  its default integral time is ``m cp / (U A)`` of the charge, and
  back-calculation keeps a loop held at its jacket limit from winding up;
- a ``PIDLoop`` on one member of a ConcurrentVessel, measuring another,
  removes the offset that the proportional loop leaves;
- a jacket temperature a controller sets reaches the energy balance, the
  reported duty and the utility's outlet temperature, and wins over a
  ``DynamicInlet``;
- the loop's arithmetic, its states and the controllers' input checks;
- a tolerance given to the level integral (``abs_tol``) resolves it and the
  volume an order of magnitude better than the solver's default, and the
  jacket controller gives each loop's states their own.

The reactor is that of ``tests/test_concurrent_vessel.py``. Everything runs
on SciPy (BDF) with a 60 s step cap; the longest test solves the
ConcurrentVessel pair over 12 h twice, about 20 s. The compiled backends are
tested in ``tests/test_pid_control_compiled.py``.

Units: vol [m**3], vol_flow [m**3/s], mole_conc [kmol/m**3], temp [K],
time [s].
"""

import os

import numpy as np
import pytest

from PharmaPy import xp
from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink
from PharmaPy.DataClasses import (OperatingKey, PhaseRef,
                                  ResolvedPhaseTransfer,
                                  ResolvedStreamConnection, StateKey,
                                  StreamConditions)
from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Kinetics import RxnKinetics
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.ProcessControl_Refactored import (
    ContinuousVesselController, Controller,
    JacketPIDContinuousVesselController, PIDContinuousVesselController,
    PIDLoop, PIDTemperatureController)
from PharmaPy.Reactors_Refactored import BatchReactor, ContinuousReactor
from PharmaPy.Streams_Refactored import LiquidStream
from PharmaPy.Utilities import CoolingWater

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

# The reactor of tests/test_concurrent_vessel.py. Its species densities
# differ (A 1230, B 865, C 1200, D 867 kg/m**3), so the liquid's volume
# changes as it reacts and the outlet must differ from the feed to hold it.
RXNS = ['A + B --> C', 'C + A --> D']
K_VALS = np.array([2.654e4, 5.3e2])  # [L/(mol s)], both second order
EA_VALS = np.array([4.0e4, 3.0e4])  # [J/mol]
TEMP = 313.15  # [K]
CONC_INIT = np.array([0.33, 0.33, 0, 0, 0])  # [kmol/m**3]
FEED_CONC = np.array([0.5, 0.5, 0, 0, 0])  # [kmol/m**3]
VOLUME = 0.06  # [m**3]
FEED_VOLFLOW = 1e-5  # [m**3/s]
H_CONV = 10000.0  # [W/(m**2 K)]
DIAMETER = 0.4  # [m]
UTILITY_FLOW = 1.0  # [kg/s] of cooling water

RUN = 3 * 3600.0  # [s], about two residence times
GRID = np.linspace(0.0, RUN, 31)  # [s]
MAX_STEP = 60.0  # [s], the step cap of tests/test_concurrent_vessel.py

# DefaultContinuousVesselVolume's default gain, the inverse of a hundredth of
# the residence time, and the PI loop's default integral time, 4 / Kc.
LEVEL_GAIN = 1.0 / (0.01 * VOLUME / FEED_VOLFLOW)  # [1/s]
LEVEL_INTEGRAL_TIME = 4.0 / LEVEL_GAIN  # [s]

OUTLET = OperatingKey("vol_flow", connection=0, port="outlet")


def _reactor(controller, integrator=None, fed=True, utility=False,
             delta_hrxn=None, cls=ContinuousReactor):
    """Return the reactor with a controller.

    Parameters
    ----------
    controller : Controller
        The reactor's controller.
    integrator : IntegratorBackend, optional
        SciPy (BDF) with ``MAX_STEP`` by default.
    fed : bool, optional
        Give a continuous reactor a feed of FEED_CONC at FEED_VOLFLOW; one
        fed through a link has none of its own.
    utility : bool, optional
        Give it a jacket of cooling water at TEMP and UTILITY_FLOW.
    delta_hrxn : list of float, optional
        Heats of reaction [J/mol]; none by default.
    cls : type, optional
        Reactor class; a batch reactor gets no feed.

    Returns
    -------
    MultiPhaseVessel
    """
    if integrator is None:
        integrator = ScipyBackend(options={'maxh': MAX_STEP})

    unit = cls(integrator=integrator, controller=controller, h_conv=H_CONV,
               diam=DIAMETER)
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP, mole_conc=CONC_INIT,
                              vol=VOLUME, name_solv='solvent')
    kinetics = {} if delta_hrxn is None else {"delta_hrxn": delta_hrxn}
    unit.RxnKinetics = RxnKinetics(path=DATA_PATH, rxn_list=RXNS,
                                   k_params=K_VALS, ea_params=EA_VALS,
                                   **kinetics)

    if fed and cls is ContinuousReactor:
        unit.Inlet = LiquidStream(DATA_PATH, temp=TEMP, mole_conc=FEED_CONC,
                                  vol_flow=FEED_VOLFLOW, name_solv='solvent')

    if utility:
        unit.Utility = CoolingWater(mass_flow=UTILITY_FLOW, temp_in=TEMP)

    return unit


def _volume_offset(unit):
    """Return the final volume's relative departure from VOLUME [-]."""
    volume = np.ravel(unit.result.vessel_vol)  # [m**3]
    return volume[-1] / VOLUME - 1


# ---------------------------------------------------------------------
# The loop's arithmetic
# ---------------------------------------------------------------------

@pytest.mark.unit
def test_the_loop_law_and_rates():
    """ISA form, by hand, for both actions; the states are built once."""
    loop = PIDLoop("x", action="reverse", derivative=True, units="K")
    integral, filtered = StateKey("x_integral"), StateKey("x_filtered")
    state = {integral: 6.0, filtered: 299.0}  # [K s], [K]
    setpoint, measured = 300.0, 298.0  # [K]
    gain, ti, td, tf = 2.0, 3.0, 5.0, 0.5  # [-], [s], [s], [s]

    # e = -(298 - 300) = 2 K; I / Ti = 2 K; the filtered slope is
    # (298 - 299) / 0.5 = -2 K/s, and the derivative term -1 * 5 * -2 = 10 K.
    assert loop.law(state, setpoint, measured, gain, ti, td, tf,
                    bias=setpoint) == pytest.approx(300.0 + 2.0 * 14.0)

    # Applied 4 K below the law: dI/dt = 2 + 3 / (2 * 3) * (-4) = 0 K.
    rates = loop.rates(state, setpoint, measured, 328.0, 324.0, gain, ti,
                       tf)
    assert rates[integral] == pytest.approx(0.0, abs=1e-12)
    assert rates[filtered] == pytest.approx(-2.0)
    # A tracking time twice as long halves the pull: 2 - 1 = 1 K.
    assert loop.rates(state, setpoint, measured, 328.0, 324.0, gain, ti, tf,
                      tracking_time=2 * ti)[integral] == pytest.approx(1.0)

    direct = PIDLoop("level", action="direct", units="m3")
    assert direct.error(1.0, 1.5) == 0.5
    assert [state.name for state in direct.solver_states] == [
        "level_integral"]
    assert direct.solver_states is direct.solver_states
    assert loop.solver_states[0].units == "(K) s"
    assert not loop.solver_states[0].limit_negative_inventory

    with pytest.raises(PharmaPyValueError, match="'direct' or 'reverse'"):
        PIDLoop("x", action="inverse")


@pytest.mark.unit
def test_the_controllers_states_come_level_first_then_temperature():
    controller = JacketPIDContinuousVesselController(
        lambda time: TEMP, derivative_time=60.0,
        temperature={"derivative_time": 30.0})

    assert [key.name for key in controller.solver_state_keys] == [
        "level_integral", "level_filtered", "temperature_integral",
        "temperature_filtered"]
    assert PIDTemperatureController(lambda time: TEMP).solver_state_keys == (
        StateKey("temperature_integral"),)


@pytest.mark.unit
@pytest.mark.parametrize("settings, message", [
    ({"jacket_limits": (300.0,)}, "pair"),
    ({"jacket_limits": (350.0, 300.0)}, "lower limit above"),
    ({"closed_loop_fraction": 0.0}, "positive"),
])
def test_the_temperature_loop_checks_its_settings(settings, message):
    with pytest.raises(PharmaPyValueError, match=message):
        PIDTemperatureController(lambda time: TEMP, **settings)


@pytest.mark.unit
def test_the_volume_law_needs_the_states_of_the_point():
    unit = _reactor(PIDContinuousVesselController(lambda time: TEMP))

    with pytest.raises(PharmaPyValueError, match="completed_state"):
        unit.controller.requested_outlet_flow(unit)


@pytest.mark.unit
def test_the_default_tunings():
    """Ti = 4 / Kc and Tf = Td / 10; the jacket's Kc = 4, Ti = tau_ht."""
    level = PIDContinuousVesselController(lambda time: TEMP,
                                          target_volume=VOLUME,
                                          derivative_time=60.0)  # [m**3], [s]
    gain, integral_time, derivative_time, filter_time = level.level_tuning(
        FEED_VOLFLOW)

    assert gain == pytest.approx(LEVEL_GAIN)
    assert integral_time == pytest.approx(LEVEL_INTEGRAL_TIME)
    assert (derivative_time, filter_time) == (60.0, pytest.approx(6.0))

    jacket = PIDTemperatureController(lambda time: TEMP, derivative_time=30.0)
    jacket.heat_transfer_time = 170.0  # [s], as at a first evaluation
    assert jacket.temperature_tuning() == (
        pytest.approx(4.0), 170.0, 30.0, pytest.approx(3.0))


def _outlets(*flows):
    """Return one outlet connection whose transfers carry these flows.

    Parameters
    ----------
    *flows : float or None
        Volumetric flow of each transfer [m**3/s]; None for one unset.

    Returns
    -------
    StreamConditions
    """
    transfers = [ResolvedPhaseTransfer(
        connection=None, mapping=None, vessel_phase=None, stream_phase=None,
        vol_flow=flow, species_flow=None, direction='outlet')
        for flow in flows]
    return StreamConditions([ResolvedStreamConnection(connection=None,
                                                      transfers=transfers)])


@pytest.mark.unit
def test_the_applied_outflow_counts_an_unset_flow_as_zero():
    applied = PIDContinuousVesselController.applied_outlet_flow

    assert applied(_outlets(2e-6, None, 3e-6), 1.0) == pytest.approx(5e-6)
    assert applied(_outlets(None), 1.0) == 0.0
    # Before the first evaluation there are no outlets to read.
    assert applied(None, 1.0) == 1.0


@pytest.mark.unit
def test_the_integral_tracks_a_floored_outlet():
    """A vessel a third below its target: the law asks for a negative outflow.

    The floor shuts the outlet, so the applied flow is 0 and, with Tt = Ti,
    dI/dt = e + (0 - (F_in + Kc e)) / Kc = -F_in / Kc, not the error e. The
    gain is that of the target's residence time, 1 / (0.01 V_target / F_in).
    """
    target = 1.5 * VOLUME  # [m**3]
    unit = _reactor(PIDContinuousVesselController(lambda time: TEMP,
                                                  target_volume=target))
    rates = _start_rates(unit)
    block = unit.solver_state_collection.slices[StateKey("level_integral")]
    gain = 1.0 / (0.01 * target / FEED_VOLFLOW)  # [1/s]

    assert rates[block][0] == pytest.approx(-FEED_VOLFLOW / gain, rel=1e-9)
    # The premise: the error itself is over thirty times larger.
    assert abs(VOLUME - target) > 30 * FEED_VOLFLOW / gain


# ---------------------------------------------------------------------
# PI volume loop
# ---------------------------------------------------------------------

# The proportional loop must leave an offset of at least 1e-5 of the volume,
# and the PI loop remove all but 1e-3 of it: the thresholds these
# controllers were first tested with. Measured: 9.5e-5, and 2.6e-4 of it.
OFFSET_FLOOR = 1e-5  # [-]
OFFSET_LEFT = 1e-3  # [-]


@pytest.mark.integration
def test_a_pi_volume_loop_removes_the_proportional_offset():
    proportional = _reactor(ContinuousVesselController(
        temp_func=lambda time: TEMP))
    proportional.solve_unit(time_grid=GRID, verbose=False)

    integral = _reactor(PIDContinuousVesselController(
        temp_func=lambda time: TEMP))
    integral.solve_unit(time_grid=GRID, verbose=False)

    # The proportional loop needs an error to hold an outflow different
    # from the inflow; the PI loop's integral carries that instead.
    assert abs(_volume_offset(proportional)) > OFFSET_FLOOR
    assert abs(_volume_offset(integral)) < OFFSET_LEFT * abs(
        _volume_offset(proportional))


# At the end the volume error is gone, so the outlet asks for
# F_in + Kc I / Ti: Kc I / Ti equals the reported outflow less the feed, to
# what is left of Kc e, 2.6e-4 of the outflow's departure as the volume
# offset above. Measured: 2.6e-4 relative.
CARRIED_RTOL = 1e-3  # [-]
# The integral has stopped moving over the last of 30 output steps: the
# threshold it was first tested with. Measured: 4.3e-4.
STILL_RTOL = 1e-3  # [-]


@pytest.mark.integration
def test_the_integral_is_a_reported_state_carrying_the_outflow():
    unit = _reactor(PIDContinuousVesselController(
        temp_func=lambda time: TEMP))
    unit.solve_unit(time_grid=GRID, verbose=False)

    assert StateKey("level_integral") in unit.solver_state_collection.keys

    integral = np.ravel(unit.result.level_integral)  # [m**3 s]

    assert integral.shape == GRID.shape
    assert integral[0] == 0.0
    assert abs(integral[-1] - integral[-2]) < STILL_RTOL * abs(integral[-1])

    outflow = np.ravel(unit.result.outlet_vol_flow)[-1]  # [m**3/s]
    carried = LEVEL_GAIN * integral[-1] / LEVEL_INTEGRAL_TIME  # [m**3/s]
    assert carried == pytest.approx(outflow - FEED_VOLFLOW, rel=CARRIED_RTOL)


# With Ti = 1e12 s the integral, about e * RUN = 0.07 m**3 s at the end,
# moves the outlet by Kc I / Ti, 1e-10 of it: far below the solvers' error.
# Both reactors are integrated at a relative tolerance of 1e-10, so the
# states agree to about that, relative to the largest value of each.
# Measured: 3.0e-12 (volume), 1.4e-11 (species masses).
NO_INTEGRAL_TIME = 1e12  # [s]
TIGHT = {'maxh': MAX_STEP, 'rtol': 1e-10, 'atol': 1e-12}
PROPORTIONAL_RTOL = 1e-9  # [-]
# The outlet reads the volume error, V - V_target, so it carries the
# volume's integration error amplified by Kc V / F_in = 100. Measured:
# 3.0e-10, during the first output step, where the outlet moves fastest.
PROPORTIONAL_OUTLET_RTOL = 1e-8  # [-]


@pytest.mark.integration
def test_with_a_very_long_integral_time_the_loop_is_proportional():
    proportional = _reactor(ContinuousVesselController(lambda time: TEMP),
                            integrator=ScipyBackend(options=TIGHT))
    proportional.solve_unit(time_grid=GRID, verbose=False)

    loop = _reactor(PIDContinuousVesselController(
        lambda time: TEMP, integral_time=NO_INTEGRAL_TIME),
        integrator=ScipyBackend(options=TIGHT))
    loop.solve_unit(time_grid=GRID, verbose=False)

    for name, rtol in (("vessel_vol", PROPORTIONAL_RTOL),
                       ("mass_j_liquid0", PROPORTIONAL_RTOL),
                       ("outlet_vol_flow", PROPORTIONAL_OUTLET_RTOL)):
        expected = np.asarray(getattr(proportional.result, name))
        np.testing.assert_allclose(
            np.asarray(getattr(loop.result, name)), expected, rtol=0,
            atol=rtol * np.max(np.abs(expected)), err_msg=name)


@pytest.mark.integration
def test_derivative_action_adds_a_filtered_measurement():
    controller = PIDContinuousVesselController(
        temp_func=lambda time: TEMP, derivative_time=60.0)  # [s]
    unit = _reactor(controller)
    unit.solve_unit(time_grid=GRID, verbose=False)

    assert StateKey("level_filtered") in unit.solver_state_collection.keys
    # The filter starts at the measured volume, so there is no kick.
    assert np.ravel(unit.result.level_filtered)[0] == pytest.approx(VOLUME)
    # The threshold it was first tested with. Measured: 2.4e-8.
    assert abs(_volume_offset(unit)) < 1e-6

    # The filter follows the volume with a lag of Tf = Td / 10 = 6 s, a
    # small part of the volume's own excursion over the run (1.3e-5 m**3).
    # Measured: 1.7e-2 of it.
    volume = np.ravel(unit.result.vessel_vol)  # [m**3]
    filtered = np.ravel(unit.result.level_filtered)  # [m**3]
    excursion = np.max(np.abs(volume - volume[0]))  # [m**3]
    assert np.max(np.abs(filtered - volume)) < 0.1 * excursion


# ---------------------------------------------------------------------
# PI temperature loop through the jacket
# ---------------------------------------------------------------------

STEP_TIME = 3600.0  # [s]
STEP_TO = 303.15  # [K]
HEAT_OF_REACTION = [-8e4, -6e4]  # [J/mol], exothermic: a load to reject
JACKET_RANGE = (273.15, 373.15)  # [K], wide enough never to bind


def _step(time):
    """Return the set point: TEMP, then STEP_TO from STEP_TIME [K]."""
    return TEMP if time < STEP_TIME else STEP_TO


def _jacket_loop(integral_time=None):
    """Solve the reactor with the jacket PI loop and the set-point step.

    Parameters
    ----------
    integral_time : float, optional
        ``Ti`` [s] of the temperature loop; ``m cp / (U A)`` by default.

    Returns
    -------
    before : float
        Temperature error just before the step [K].
    end : float
        Temperature error at the end [K].
    unit : ContinuousReactor
    """
    unit = _reactor(
        JacketPIDContinuousVesselController(
            temp_func=_step,
            temperature={"jacket_limits": JACKET_RANGE,
                         "integral_time": integral_time}),
        utility=True, delta_hrxn=HEAT_OF_REACTION)
    unit.solve_unit(time_grid=GRID, verbose=False)

    time = unit.result.time  # [s]
    temp = np.ravel(unit.result.global_temp)  # [K]

    return (abs(temp[time <= STEP_TIME][-1] - TEMP), abs(temp[-1] - STEP_TO),
            unit)


@pytest.mark.integration
def test_the_jacket_loop_tracks_a_set_point_step_under_load():
    before, end, unit = _jacket_loop()

    # A proportional loop alone holds the reaction heat with a steady error
    # (an integral time far longer than the run switches the integral off).
    p_before, p_end, _ = _jacket_loop(integral_time=NO_INTEGRAL_TIME)

    # The thresholds it was first tested with. Measured: 0.13 and 0.17 K
    # with the proportional loop; 4.1e-4 and 9.9e-7 K with the PI loop.
    assert p_before > 0.05 and p_end > 0.05
    assert before < 1e-3 and end < 1e-4
    assert abs(_volume_offset(unit)) < 1e-6

    # The default integral time is the charge's m cp / (U A): its liquid's
    # mass and specific heat, the series coefficient of vessel and water
    # film, and the wetted wall of a cylinder of DIAMETER (no base area).
    charge = _reactor(Controller()).Phases.Liquids[0]
    heat_capacity = charge.mass * charge.getCp(basis='mass')  # [J/K]
    coefficient = 1 / (1 / H_CONV + 1 / unit.Utility.h_conv)  # [W/(m**2 K)]
    area = 4 * VOLUME / DIAMETER  # [m**2]
    assert unit.controller.heat_transfer_time == pytest.approx(
        heat_capacity / (coefficient * area), rel=1e-12)


def _overshoot_after_saturation(tracking_time):
    """Return how far the temperature falls below STEP_TO after the step.

    A jacket that cannot reach the new set point at first saturates; with
    a narrow range the loop sits at its limit for a while.

    Parameters
    ----------
    tracking_time : float or None
        ``Tt`` [s] of the anti-windup; None for ``Ti``.

    Returns
    -------
    float
        Largest ``STEP_TO - T`` after the step [K].
    """
    unit = _reactor(
        JacketPIDContinuousVesselController(
            temp_func=_step,
            temperature={"jacket_limits": (300.15, 373.15),
                         "integral_time": 600.0,
                         "tracking_time": tracking_time}),
        utility=True, delta_hrxn=HEAT_OF_REACTION)
    unit.solve_unit(time_grid=np.linspace(0, RUN, 301), verbose=False)

    time = unit.result.time  # [s]
    temp = np.ravel(unit.result.global_temp)  # [K]

    return np.max(STEP_TO - temp[time > STEP_TIME])


@pytest.mark.integration
def test_back_calculation_limits_windup_at_the_jacket_limit():
    with_tracking = _overshoot_after_saturation(tracking_time=None)
    without = _overshoot_after_saturation(tracking_time=NO_INTEGRAL_TIME)

    # Measured: 0.14 K with tracking, 1.1 K without.
    assert with_tracking < without


@pytest.mark.unit
def test_a_jacket_loop_needs_a_utility_balance():
    unit = _reactor(PIDTemperatureController(lambda time: TEMP),
                    cls=BatchReactor)

    with pytest.raises(PharmaPyValueError,
                       match="PIDTemperatureController acts through the "
                             "jacket"):
        unit.solve_unit(time_grid=GRID, verbose=False)


# ---------------------------------------------------------------------
# A PI loop across two members of a ConcurrentVessel
# ---------------------------------------------------------------------

# The loop holds R02's reactant A, which R01's feed moves strongly. (R02's
# intermediate C, which test_concurrent_vessel.py controls, sits near its
# maximum over feed rate at these conditions, so a loop on it converges over
# a day rather than a few hours.)
A_INDEX = 0
A_SET = 0.0045  # [kmol/m**3], about 1.2 times R02's open-loop value
FEED_FLOOR = 0.05  # [-], smallest share of the nominal feed


class PIFeedFromDownstream(ContinuousVesselController):
    """R01's feed flow from R02's [A], with integral action.

    Shaped like ``FeedFromDownstream`` of
    ``tests/test_traced_right_hand_side.py``, the proportional version. The
    integral is a solver state of R01, the vessel that owns the controller,
    although the measurement is R02's. Written to the tracing rules.
    """

    FEED_KEY = OperatingKey('vol_flow', connection=0,
                            phaseref=PhaseRef('liquid', 0), port='inlet')

    def __init__(self, downstream, gain=8.0, integral_time=3600.0,
                 integral=True):
        """Follow a vessel.

        Parameters
        ----------
        downstream : MultiPhaseVessel
            Vessel whose [A] is measured.
        gain : float, optional
            Relative feed change per relative error [-].
        integral_time : float, optional
            ``Ti`` [s].
        integral : bool, optional
            Integral action; without it the loop is proportional.
        """
        super().__init__(temp_func=lambda time: TEMP)

        self.downstream = downstream
        self.gain = gain  # [-]
        self.integral_time = integral_time  # [s]
        self.feed_loop = PIDLoop("feed", action="reverse", integral=integral)
        self.feed_integral = 0.0  # [s], of a relative error

    @property
    def solver_states(self):
        """The level loop's states (none), then the feed loop's."""
        return tuple(super().solver_states) + self.feed_loop.solver_states

    def _law(self, completed_state):
        """Return the measurement [-], the law and the applied share [-]."""
        measured = (self.downstream.Phases.Liquids[0].mole_conc[A_INDEX]
                    / A_SET)  # [-]
        law = self.feed_loop.law(completed_state, 1.0, measured, self.gain,
                                 self.integral_time, bias=1.0)  # [-]
        return measured, law, xp.maximum(law, FEED_FLOOR)

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Set the feed on the first pass and the outlet on the second.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.
        """
        if resolved_inlets is None:
            self.operating_conditions[self.FEED_KEY] = (
                FEED_VOLFLOW * self._law(completed_state)[2])  # [m**3/s]
            return

        super().actuate(time, completed_state, unit, resolved_inlets,
                        resolved_outlets)

    def get_solver_state_rates(self, time, completed_state, unit,
                               resolved_inlets=None, resolved_outlets=None,
                               operating_conditions=None):
        """Return the feed loop's rates (``PIDLoop.rates``).

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets, operating_conditions
            As ``Controller.get_solver_state_rates``.

        Returns
        -------
        dict
        """
        rates = dict(super().get_solver_state_rates(
            time, completed_state, unit, resolved_inlets, resolved_outlets,
            operating_conditions))

        measured, law, applied = self._law(completed_state)
        rates.update(self.feed_loop.rates(
            completed_state, 1.0, measured, law, applied, self.gain,
            self.integral_time))

        return rates


def cross_unit_pair(integrator=None, integral=True):
    """Return R01, fed from R02's [A] by a PI loop, feeding R02.

    Parameters
    ----------
    integrator : IntegratorBackend, optional
        The pair's backend; the default backend when None.
    integral : bool, optional
        Integral action in R01's feed loop.

    Returns
    -------
    ConcurrentVessel
    """
    r02 = _reactor(ContinuousVesselController(temp_func=lambda time: TEMP),
                   fed=False)
    r01 = _reactor(PIFeedFromDownstream(r02, integral=integral))

    return ConcurrentVessel({'R01': r01, 'R02': r02},
                            [StreamLink('R01', 'R02')],
                            integrator=integrator)


def final_a(pair):
    """Return R02's final [A] [kmol/m**3]."""
    return float(np.asarray(pair['R02'].result.mole_conc_liquid0)[-1, A_INDEX])


LONG_GRID = np.linspace(0.0, 12 * 3600.0, 49)  # [s]


@pytest.mark.integration
def test_a_pi_loop_across_members_removes_the_offset():
    proportional = cross_unit_pair(ScipyBackend(options={'maxh': MAX_STEP}),
                                   integral=False)
    proportional.solve_unit(time_grid=LONG_GRID, verbose=False)

    integral = cross_unit_pair(ScipyBackend(options={'maxh': MAX_STEP}))
    integral.solve_unit(time_grid=LONG_GRID, verbose=False)

    p_error = abs(final_a(proportional) / A_SET - 1)  # [-]
    pi_error = abs(final_a(integral) / A_SET - 1)  # [-]

    # The thresholds it was first tested with. Measured: 1.3e-2, and 2.0e-2
    # of it.
    assert p_error > 5e-3
    assert pi_error < 0.05 * p_error
    assert (StateKey("feed_integral")
            in integral['R01'].solver_state_collection.keys)


# ---------------------------------------------------------------------
# The jacket temperature as a manipulated variable
# ---------------------------------------------------------------------

JACKET = 290.0  # [K], what the controller sets
UTILITY_TEMP = 300.0  # [K], the utility's own, which it overrides
REACTION_HEAT = [-5e4, -5e4]  # [J/mol], a load for the jacket
SHORT_GRID = np.linspace(0.0, 1800.0, 7)  # [s]


class FixedJacket(Controller):
    """Set the jacket inlet temperature to a number, and nothing else."""

    def __init__(self, temp_in):
        """Keep the temperature.

        Parameters
        ----------
        temp_in : float
            Jacket inlet temperature [K].
        """
        super().__init__()
        self.temp_in = temp_in  # [K]

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Set ``unit.UTILITY_TEMPERATURE`` on the first pass.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.
        """
        if resolved_inlets is None:
            self.operating_conditions[unit.UTILITY_TEMPERATURE] = (
                self.temp_in)


class UtilityInlet:
    """A utility ``DynamicInlet`` that sets both temperature and flow."""

    def __init__(self, temp_in, mass_flow):
        """Keep the inputs.

        Parameters
        ----------
        temp_in : float
            Utility inlet temperature [K].
        mass_flow : float
            Utility mass flow [kg/s].
        """
        self.temp_in = temp_in  # [K]
        self.mass_flow = mass_flow  # [kg/s]
        self.controllable = ()
        self.parent_instance = None

    def evaluate_inputs(self, time):
        """Return the inputs [K], [kg/s] at a time [s]."""
        return {"temp_in": self.temp_in, "mass_flow": self.mass_flow}


def _jacketed_batch(controller, temp_in=UTILITY_TEMP, mass_flow=UTILITY_FLOW,
                    dynamic_inlet=None):
    """Return a batch reactor with a reaction heat load and a jacket.

    Parameters
    ----------
    controller : Controller
        The reactor's controller.
    temp_in : float, optional
        The utility's inlet temperature [K].
    mass_flow : float, optional
        The utility's flow [kg/s].
    dynamic_inlet : object, optional
        The utility's ``DynamicInlet``.

    Returns
    -------
    BatchReactor
    """
    unit = _reactor(controller, cls=BatchReactor, delta_hrxn=REACTION_HEAT)
    unit.Utility = CoolingWater(mass_flow=mass_flow, temp_in=temp_in)
    unit.Utility.DynamicInlet = dynamic_inlet

    return unit


def _start_rates(unit):
    """Return the rates of the solver states at the start, per second.

    The right-hand side: the temperature's rate [K/s] reads the jacket.
    """
    unit.compile_structure()
    unit.reset()
    states = np.asarray(unit.create_solver_init_states(), dtype=float)
    return np.array(unit.unit_model(0.0, states), dtype=float)


def _reported_duty(unit):
    """Return the duty ``q_ht`` [W] the result reports along a solve."""
    unit.solve_unit(time_grid=SHORT_GRID, verbose=False)
    return np.ravel(unit.result.q_ht)


def _final_outlet_temperature(unit):
    """Return the utility's outlet temperature [K] after a solve."""
    unit.solve_unit(time_grid=SHORT_GRID, verbose=False)
    return np.ravel(unit.Utility.temp_out)


# The three places the jacket temperature is read: the right-hand side, the
# replay of the results, and the final conditions.
SITES = {
    "rates": _start_rates,
    "duty": _reported_duty,
    "outlet_temperature": _final_outlet_temperature,
}
# Both reactors run the same arithmetic on the same numbers.
SITE_RTOL = 1e-12  # [-]


@pytest.mark.integration
@pytest.mark.parametrize("site", list(SITES))
def test_the_jacket_temperature_a_controller_sets_reaches(site):
    measure = SITES[site]

    overridden = measure(_jacketed_batch(FixedJacket(JACKET)))
    expected = measure(_jacketed_batch(Controller(), temp_in=JACKET))
    unchanged = measure(_jacketed_batch(Controller()))

    np.testing.assert_allclose(overridden, expected, rtol=SITE_RTOL, atol=0)
    # The premise: the utility's own temperature gives other numbers.
    assert np.max(np.abs(unchanged - expected)) > 1e-3 * np.max(
        np.abs(expected))


@pytest.mark.integration
def test_the_jacket_temperature_a_controller_sets_wins_over_a_dynamic_inlet():
    """The temperature is the controller's; the flow still the inlet's."""
    dynamic = UtilityInlet(temp_in=280.0, mass_flow=2.0)  # [K], [kg/s]
    overridden = _jacketed_batch(FixedJacket(JACKET), dynamic_inlet=dynamic)
    overridden.solve_unit(time_grid=SHORT_GRID, verbose=False)

    expected = _jacketed_batch(Controller(), temp_in=JACKET,
                               mass_flow=dynamic.mass_flow)
    expected.solve_unit(time_grid=SHORT_GRID, verbose=False)

    for name in ("global_temp", "q_ht"):
        np.testing.assert_allclose(
            np.ravel(getattr(overridden.result, name)),
            np.ravel(getattr(expected.result, name)), rtol=SITE_RTOL,
            atol=0, err_msg=name)

    # temp_out = temp_in + q / (m cp) reads the inlet's flow, which a utility
    # of its own flow would not have.
    assert overridden.Utility.temp_out == pytest.approx(
        expected.Utility.temp_out, rel=SITE_RTOL)
    own_flow = _jacketed_batch(Controller(), temp_in=JACKET)
    assert overridden.Utility.temp_out != pytest.approx(
        _final_outlet_temperature(own_flow)[0], rel=1e-6)


@pytest.mark.unit
def test_without_the_key_the_utility_temperature_is_used():
    """No key, or no operating conditions: the utility's own inlet."""
    unit = _jacketed_batch(Controller())

    assert unit.UTILITY_TEMPERATURE == OperatingKey("temp_in",
                                                    port="utility")
    assert unit._get_utility_inputs(0.0, {}) == (UTILITY_TEMP, UTILITY_FLOW)
    assert unit._get_utility_inputs(0.0, None) == (UTILITY_TEMP,
                                                   UTILITY_FLOW)
    assert unit._get_utility_inputs(
        0.0, {OUTLET: 1.0, unit.UTILITY_TEMPERATURE: JACKET}) == (
            JACKET, UTILITY_FLOW)


@pytest.mark.unit
def test_the_pid_controllers_give_each_loops_states_their_own_tolerance():
    """By name, as their sizes differ; the states not named keep None."""
    controller = JacketPIDContinuousVesselController(
        lambda time: TEMP, derivative_time=60.0,  # [s]
        abs_tol={"level_integral": 1e-9,  # [m**3 s]
                 "temperature_integral": 1e-4})  # [K s]
    unit = _reactor(controller, utility=True)
    unit.compile_structure()  # as every solve does first

    atol = unit.solver_absolute_tolerances(1e-6)
    slices = unit.solver_state_collection.slices

    assert atol[slices[StateKey("level_integral")]] == [1e-9]
    assert atol[slices[StateKey("temperature_integral")]] == [1e-4]
    assert atol[slices[StateKey("level_filtered")]] == [1e-6]
    assert controller.solver_state_abs_tols() == {
        StateKey("level_integral"): 1e-9,
        StateKey("level_filtered"): None,
        StateKey("temperature_integral"): 1e-4}

    jacket_only = PIDTemperatureController(
        lambda time: TEMP, abs_tol={"temperature_integral": 1e-4})  # [K s]
    assert jacket_only.solver_state_abs_tols() == {
        StateKey("temperature_integral"): 1e-4}


@pytest.mark.integration
def test_a_tolerance_on_the_level_integral_resolves_it():
    """Against a solve at rtol 1e-10 and atol 1e-14 (about 5 s in all).

    The integral ends near 1.4e-3 m**3 s, which the solver's default
    absolute tolerance of 1e-6 resolves to about a thousandth. Measured on
    SciPy (BDF): its largest error is 2.2e-7 m**3 s with the default and
    1.9e-8 with ``abs_tol`` 1e-10, and the volume's 3.4e-9 and 8.0e-11
    m**3.
    """
    def solve(abs_tol, options):
        unit = _reactor(PIDContinuousVesselController(
            lambda time: TEMP, abs_tol=abs_tol),
            integrator=ScipyBackend(options={"maxh": MAX_STEP, **options}))
        unit.solve_unit(runtime=RUN, time_grid=GRID, verbose=False)
        return (np.ravel(unit.result.level_integral),  # [m**3 s]
                np.ravel(unit.result.vessel_vol))  # [m**3]

    reference = solve(None, {"rtol": 1e-10, "atol": 1e-14})
    default = solve(None, {})
    resolved = solve({"level_integral": 1e-10}, {})

    def errors(result):
        return [np.max(np.abs(got - want))
                for got, want in zip(result, reference)]

    integral_default, volume_default = errors(default)
    integral_resolved, volume_resolved = errors(resolved)

    assert integral_resolved < 0.2 * integral_default
    assert volume_resolved < 0.1 * volume_default
