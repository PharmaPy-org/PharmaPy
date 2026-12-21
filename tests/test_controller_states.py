"""Controllers that keep memory as solver states.

A controller declares solver states (``Controller.solver_states``) and gives
their rates (``get_solver_state_rates``), or, for a state declared ``'alg'``,
their residuals (``get_solver_state_residuals``). The vessel integrates them
with its other states. What is pinned here:

- a PI level loop whose integral is a solver state removes the offset that
  the proportional loop leaves, and the integral carries what that offset
  carried;
- the integral is a solver state and part of the result, a solve without
  ``reset()`` continues it, and ``reset()`` returns it to its start;
- a controller whose states the vessel did not register is refused when the
  vessel compiles, and a state without a starting value when a solve starts;
- a controller's ``abs_tol`` reaches the solver's tolerances of its states,
  also when set after they were registered, and is checked;
- the outlet-floor event reads the integral from the state it is given;
- a ConcurrentVessel member keeps its controller's states;
- an algebraic controller state (an outlet set so that mass out equals mass
  in) gives what the same law written explicitly gives, alone and in a
  ConcurrentVessel, on IDA and on CasADi's IDAS; an ODE backend refuses it;
- control steps on JaxAssimuloBackend and CasadiBackend continue the
  integral as AssimuloBackend does.

The reactor is that of ``tests/test_concurrent_vessel.py``. The core tests
run on SciPy (BDF) in a few seconds; the ``assimulo`` and ``jax`` tests need
those stacks, and each jax test compiles one or two units (about a second
each).

Units: vol [m**3], vol_flow [m**3/s], mole_conc [kmol/m**3], temp [K],
time [s].
"""

import os

import numpy as np
import pytest

from PharmaPy import xp
from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink
from PharmaPy.DataClasses import (OperatingKey, PhaseRef, StateKey,
                                  StateVariable)
from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Kinetics import RxnKinetics
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.ProcessControl_Refactored import (ContinuousVesselController,
                                                Controller)
from PharmaPy.Reactors_Refactored import ContinuousReactor
from PharmaPy.Streams_Refactored import LiquidStream

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

# The reactor of tests/test_concurrent_vessel.py. Its species densities
# differ, so the liquid's volume changes as it reacts and the outlet must
# differ from the feed to hold the volume.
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

RUN = 3 * 3600.0  # [s], about two residence times
GRID = np.linspace(0.0, RUN, 31)  # [s]
MAX_STEP = 60.0  # [s], the step cap of tests/test_concurrent_vessel.py

# DefaultContinuousVesselVolume's default gain: the inverse of a hundredth of
# the residence time.
RESIDENCE_TIME = VOLUME / FEED_VOLFLOW  # [s]
LEVEL_GAIN = 1.0 / (0.01 * RESIDENCE_TIME)  # [1/s]
# With the integral, the volume error e obeys e'' + Kc e' + (Kc / Ti) e = 0,
# which has a double root, the fastest response without overshoot, at
# Ti = 4 / Kc.
INTEGRAL_TIME = 4.0 / LEVEL_GAIN  # [s]
# The integral's scale is Ti times the proportional offset, 240 s times
# 6e-6 m**3, or 1.4e-3 m**3 s (measured). The solvers' default absolute
# tolerance of 1e-6 would resolve it to a thousandth of itself; this resolves
# it to about 1e-7, as 1e-6 kg resolves the reactor's species masses of 1 to
# 50 kg.
INTEGRAL_ABS_TOL = 1e-10  # [m**3 s]

OUTLET = OperatingKey("vol_flow", connection=0, port="outlet")


class PILevel(ContinuousVesselController):
    """Hold the volume with a PI loop on the outlet.

    The outlet asks for ``F_in + Kc (e + I / Ti)``, with the volume error
    ``e = V - V_target`` [m**3] and its integral ``I`` [m**3 s], a solver
    state, and the gain ``Kc`` [1/s] of ``DefaultContinuousVesselVolume``.
    The law reads ``I`` from ``completed_state`` only. Written to the
    tracing rules, so the jax tests can compile it.
    """

    solver_states = (
        StateVariable(name="level_integral", dim=1, units="m3 s",
                      state_type="diff", abs_tol=INTEGRAL_ABS_TOL),
    )
    INTEGRAL = StateKey("level_integral")

    def __init__(self, integral_time=INTEGRAL_TIME):
        """Set the integral time.

        Parameters
        ----------
        integral_time : float, optional
            Ti [s].
        """
        super().__init__(lambda time: TEMP)
        self.integral_time = integral_time  # [s]
        self.level_integral = 0.0  # [m**3 s], the value a solve starts from

    def requested_outlet_flow(self, unit, resolved_inlets=None,
                              completed_state=None):
        """Return the PI request before the no-backflow floor.

        Parameters
        ----------
        unit, resolved_inlets
            As ``DefaultContinuousVesselVolume.requested_outlet_flow``.
        completed_state : dict
            States of the point, the integral among them.

        Returns
        -------
        float
            Outlet flow [m**3/s].
        """
        inlet_flow = self.total_inlet_flow(unit, resolved_inlets)  # [m**3/s]
        error = unit.Phases.vol - self.target_volume  # [m**3]
        integral = completed_state[self.INTEGRAL]  # [m**3 s]

        return inlet_flow + self.get_gain(inlet_flow) * (
            error + integral / self.integral_time)

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Set the outlet, floored as ``DefaultContinuousVesselVolume`` does.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.
        """
        if resolved_inlets is None:
            return

        inlet_flow = self.total_inlet_flow(unit, resolved_inlets)  # [m**3/s]

        if xp.is_traced(inlet_flow):
            floor_flow = xp.maximum(inlet_flow,
                                    np.finfo(float).eps)  # [m**3/s]
        else:
            floor_flow = max(inlet_flow, np.finfo(float).eps)  # [m**3/s]

        self.operating_conditions[OUTLET] = self.soft_floor(
            self.requested_outlet_flow(unit, resolved_inlets,
                                       completed_state),
            self.floor_width * floor_flow)

    def get_solver_state_rates(self, time, completed_state, unit,
                               resolved_inlets=None, resolved_outlets=None,
                               operating_conditions=None):
        """Return dI/dt = e.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets, operating_conditions
            As ``Controller.get_solver_state_rates``.

        Returns
        -------
        dict
            ``{level_integral: e}`` [m**3].
        """
        return {self.INTEGRAL: unit.Phases.vol - self.target_volume}


def _proportional():
    """Return the proportional level loop that PILevel extends.

    Returns
    -------
    ContinuousVesselController
    """
    return ContinuousVesselController(temp_func=lambda time: TEMP)


def _reactor(controller, integrator=None, fed=True):
    """Return the continuous reactor with a controller.

    Parameters
    ----------
    controller : Controller
        The reactor's controller.
    integrator : IntegratorBackend, optional
        SciPy (BDF) with ``MAX_STEP`` by default.
    fed : bool, optional
        Give it a feed of FEED_CONC at FEED_VOLFLOW; a reactor fed through a
        link has none of its own.

    Returns
    -------
    ContinuousReactor
    """
    if integrator is None:
        integrator = ScipyBackend(options={'maxh': MAX_STEP})

    unit = ContinuousReactor(integrator=integrator, controller=controller,
                             h_conv=H_CONV, diam=DIAMETER)
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP, mole_conc=CONC_INIT,
                              vol=VOLUME, name_solv='solvent')
    unit.RxnKinetics = RxnKinetics(path=DATA_PATH, rxn_list=RXNS,
                                   k_params=K_VALS, ea_params=EA_VALS)

    if fed:
        unit.Inlet = LiquidStream(DATA_PATH, temp=TEMP, mole_conc=FEED_CONC,
                                  vol_flow=FEED_VOLFLOW, name_solv='solvent')

    return unit


def _final_volume_error(unit):
    """Return the volume's departure from VOLUME at the end [m**3]."""
    return np.ravel(unit.result.vessel_vol)[-1] - VOLUME


# ---------------------------------------------------------------------
# A PI level loop
# ---------------------------------------------------------------------

# The proportional loop must leave an offset of at least 1e-5 of the volume.
# Measured: 9.5e-5, as the outlet runs 9.5e-8 m**3/s above the feed.
OFFSET_FLOOR = 1e-5  # [-]
# The PI loop must remove all but 1e-3 of it. Measured: 2.6e-4.
OFFSET_LEFT = 1e-3  # [-]
# At the end both loops ask the outlet for the same departure from the feed:
# Kc e for the proportional loop, Kc I / Ti for the PI loop, whose error is
# gone. The two reactors differ by the proportional offset, 1e-4 of the
# volume, so I / Ti equals that offset to about 1e-4. Measured: 1.8e-4.
CARRIED_RTOL = 1e-3  # [-]


@pytest.mark.integration
def test_a_pi_level_loop_removes_the_proportional_offset():
    proportional = _reactor(_proportional())
    proportional.solve_unit(time_grid=GRID, verbose=False)

    integral = _reactor(PILevel())
    integral.solve_unit(time_grid=GRID, verbose=False)

    offset = _final_volume_error(proportional)  # [m**3]

    assert abs(offset) > OFFSET_FLOOR * VOLUME
    assert abs(_final_volume_error(integral)) < OFFSET_LEFT * abs(offset)

    carried = np.ravel(integral.result.level_integral)[-1] / INTEGRAL_TIME
    assert carried == pytest.approx(offset, rel=CARRIED_RTOL)


@pytest.mark.integration
def test_the_integral_continues_from_solve_to_solve_and_reset_restores_it():
    unit = _reactor(PILevel())
    key = StateKey("level_integral")

    unit.solve_unit(runtime=RUN / 2, verbose=False)
    first = unit.result
    unit.solve_unit(runtime=RUN / 2, verbose=False)
    second = unit.result

    assert key in unit.solver_state_collection.keys
    assert "level_integral" in second.di_states
    assert np.ravel(first.level_integral)[0] == 0.0
    assert np.ravel(first.level_integral)[-1] != 0.0
    assert second.time[0] == first.time[-1]
    assert (np.ravel(second.level_integral)[0]
            == np.ravel(first.level_integral)[-1])
    assert (unit.controller.level_integral
            == np.ravel(second.level_integral)[-1])

    # reset() returns the integral to its start; the target volume the loop
    # took from the vessel at its first evaluation stays.
    target = unit.controller.target_volume  # [m**3]
    unit.reset()

    assert unit.controller.level_integral == 0.0
    assert unit.controller.target_volume == target

    unit.solve_unit(runtime=RUN / 2, verbose=False)

    np.testing.assert_array_equal(unit.result.level_integral,
                                  first.level_integral)


@pytest.mark.unit
@pytest.mark.parametrize("change", ["assigned_after_phases", "replaced"])
def test_a_controller_whose_states_the_vessel_did_not_register_is_refused(
        change):
    if change == "assigned_after_phases":
        unit = _reactor(_proportional())
        unit.controller = PILevel()
        message = (r"\(PILevel\).*\['level_integral'\] that the vessel has "
                   r"not registered.*constructor")
    else:
        unit = _reactor(PILevel())
        unit.controller = _proportional()
        message = (r"\(ContinuousVesselController\).*\['level_integral'\] "
                   r"registered for a controller it no longer has")

    with pytest.raises(PharmaPyValueError, match=message):
        unit.solve_unit(time_grid=GRID, verbose=False)


@pytest.mark.unit
def test_a_solver_state_without_a_starting_value_is_refused():
    controller = PILevel()
    controller.level_integral = None
    unit = _reactor(controller)

    with pytest.raises(PharmaPyValueError,
                       match=r"PILevel declares the solver state "
                             r"'level_integral' but gives no value"):
        unit.solve_unit(time_grid=GRID, verbose=False)


@pytest.mark.unit
def test_the_controller_solver_state_api():
    """What a controller without states declares, and one with a state."""
    plain = Controller()
    key = StateKey("level_integral")

    assert plain.solver_state_keys == ()
    assert plain.get_solver_state_rates(0.0, {}, None) == {}
    assert plain.get_solver_state_residuals(0.0, {}, None) == {}

    controller = PILevel()
    assert controller.solver_state_keys == (key,)
    assert controller.owns_state(key)
    assert not controller.owns_state(StateKey("mass_j",
                                              PhaseRef("liquid", 0)))
    assert controller.initial_solver_state(key) == 0.0

    controller.update_solver_states({key: 0.5})  # [m**3 s]
    assert controller.level_integral == 0.5
    assert controller.initial_solver_state(key) == 0.5


def _integral_tolerance(unit, default=1e-6):
    """Return what the solver gets for the integral, and for the rest.

    Parameters
    ----------
    unit : ContinuousReactor
        With a PILevel controller.
    default : float, optional
        The solver's own absolute tolerance.

    Returns
    -------
    integral : float or None
        The integral's absolute tolerance [m**3 s]; None when no state of
        the unit declares one, so the solver keeps ``default`` for all.
    others : set of float or None
        Those of the other states.
    """
    unit.compile_structure()  # as every solve does first
    atol = unit.solver_absolute_tolerances(default)

    if atol is None:
        return None, None

    integral = unit.solver_state_collection.slices[StateKey("level_integral")]
    others = np.delete(atol, np.arange(len(atol))[integral])

    return float(atol[integral][0]), set(others.tolist())


@pytest.mark.unit
def test_a_controllers_abs_tol_reaches_the_solver_from_the_next_solve():
    """The template's tolerance, then the controller's, set on it late.

    PILevel's template gives the integral 1e-10. The controller's
    ``abs_tol``, as one value or by name, replaces it, also when set after
    the vessel registered the state; None returns to the template's.
    """
    controller = PILevel()
    unit = _reactor(controller)

    assert _integral_tolerance(unit) == (INTEGRAL_ABS_TOL, {1e-6})

    controller.abs_tol = 1e-8  # [m**3 s], after the phases
    assert _integral_tolerance(unit) == (1e-8, {1e-6})

    controller.abs_tol = {"level_integral": 1e-9}  # [m**3 s]
    assert _integral_tolerance(unit) == (1e-9, {1e-6})

    controller.abs_tol = None
    assert _integral_tolerance(unit) == (INTEGRAL_ABS_TOL, {1e-6})

    # A controller without states has nothing to give one to.
    plain = _proportional()
    plain.abs_tol = 1e-8
    assert _integral_tolerance(_reactor(plain)) == (None, None)


@pytest.mark.unit
@pytest.mark.parametrize("abs_tol, message", [
    ({"level_intergal": 1e-9}, r"names \['level_intergal'\], which are not "
                               r"its solver states \['level_integral'\]"),
    (0.0, r"abs_tol of 'level_integral' must be positive, not 0.0"),
    ({"level_integral": -1e-9}, r"must be positive, not -1e-09"),
], ids=["unknown_name", "zero", "negative"])
def test_a_controllers_abs_tol_is_checked_when_the_vessel_compiles(
        abs_tol, message):
    controller = PILevel()
    controller.abs_tol = abs_tol
    unit = _reactor(controller)

    with pytest.raises(PharmaPyValueError, match=message):
        unit.solve_unit(time_grid=GRID, verbose=False)


@pytest.mark.unit
def test_the_outlet_floor_event_reads_the_integral_from_the_state():
    """The event places the surface with the integral the solver holds.

    ``evaluate_events`` copies the state onto the controller first, so the
    attribute is set to another value before the event function itself is
    called with the state.
    """
    unit = _reactor(PILevel())
    unit.compile_structure()
    unit.reset()
    states = np.asarray(unit.create_solver_init_states(), dtype=float)

    integral = 0.24  # [m**3 s], I / Ti = 1e-3 m**3
    states[unit.solver_state_collection.slices[PILevel.INTEGRAL]] = integral

    # At the charge the volume is on target (it is the target), so the
    # request is the feed plus the integral action. The law computes it in
    # another order and from the charge's volume, so it may differ by
    # rounding only.
    expected = FEED_VOLFLOW + LEVEL_GAIN * integral / INTEGRAL_TIME

    names = [event.name for event in unit.compiled_events]
    index = names.index("outlet_flow_sign")

    values = unit.evaluate_events(0.0, states)
    assert values[index] == pytest.approx(expected, rel=1e-12)

    completed = unit.complete_state(
        unit.solver_state_collection.unpack(states), 0.0)
    unit.update_phases_from_state(completed)
    unit.controller.level_integral = 0.0  # [m**3 s]

    value = unit.compiled_events[index].function(0.0, completed, unit)
    assert value == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------
# A ConcurrentVessel member
# ---------------------------------------------------------------------

# R01 feeds R02 and nothing feeds back, so R01 integrated with R02 follows
# the trajectory it follows alone, to a few times the solvers' relative
# tolerance of 1e-6, relative to the largest value of each state. Measured:
# 4.5e-6 for the integral, 2.7e-8 for the species masses.
MEMBER_RTOL = 1e-5  # [-]


@pytest.mark.integration
def test_a_concurrent_vessel_member_keeps_its_controller_states():
    alone = _reactor(PILevel())
    alone.solve_unit(time_grid=GRID, verbose=False)

    pair = ConcurrentVessel(
        {'R01': _reactor(PILevel()), 'R02': _reactor(_proportional(),
                                                     fed=False)},
        [StreamLink('R01', 'R02')],
        integrator=ScipyBackend(options={'maxh': MAX_STEP}))
    pair.solve_unit(time_grid=GRID, verbose=False)

    assert StateKey("R01.level_integral") in pair.solver_state_collection.keys

    member = pair['R01']
    for name in ("level_integral", "mass_j_liquid0"):
        expected = np.asarray(getattr(alone.result, name))
        np.testing.assert_allclose(
            getattr(member.result, name), expected, rtol=0,
            atol=MEMBER_RTOL * np.max(np.abs(expected)), err_msg=name)

    assert (member.controller.level_integral
            == np.ravel(member.result.level_integral)[-1])


# ---------------------------------------------------------------------
# An algebraic controller state: an implicit control law
# ---------------------------------------------------------------------

def _mass_in(resolved_inlets):
    """Return the feed's mass flow [kg/s].

    Parameters
    ----------
    resolved_inlets : StreamConditions
        Inlets of the point.
    """
    return sum(transfer.stream_phase.mass_flow
               for connection in resolved_inlets
               for transfer in connection)


# Scale of the residual: the feed's mass flow, about 1e-5 m**3/s of a liquid
# of about 1000 kg/m**3, so that the residual is of order one.
MASS_FLOW_SCALE = FEED_VOLFLOW * 1000.0  # [kg/s]


class MassBalancedOutlet(Controller):
    """Hold the vessel's mass: what leaves equals what arrives, by mass.

    The outlet's volumetric flow is an algebraic solver state, scaled by the
    feed, defined by ``(rho Q_out - m_in) / m_ref = 0`` rather than
    computed as ``m_in / rho``.
    """

    solver_states = (
        StateVariable(name="outlet_flow_scaled", dim=1, units="-",
                      state_type="alg", limit_negative_inventory=False),
    )
    KEY = StateKey("outlet_flow_scaled")

    def initial_solver_state(self, state_key, unit=None):
        """Start consistent: the feed's mass over the liquid's density.

        Parameters
        ----------
        state_key : StateKey
            ``KEY``.
        unit : MultiPhaseVessel
            The vessel.

        Returns
        -------
        float
            Outlet flow over FEED_VOLFLOW [-].
        """
        mass_in = sum(phase.mass_flow
                      for connection in unit.inlet_connections
                      for phase in connection.stream)  # [kg/s]
        return mass_in / unit.Phases.Liquids[0].density / FEED_VOLFLOW

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Set the outlet from the state.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.
        """
        if resolved_inlets is None:
            return

        self.operating_conditions[OUTLET] = (
            completed_state[self.KEY] * FEED_VOLFLOW)  # [m**3/s]

    def get_solver_state_residuals(self, time, completed_state, unit,
                                   resolved_inlets=None,
                                   resolved_outlets=None,
                                   operating_conditions=None):
        """Return ``(rho Q_out - m_in) / m_ref`` [-].

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets, operating_conditions
            As ``Controller.get_solver_state_residuals``.

        Returns
        -------
        dict
        """
        mass_out = (unit.Phases.Liquids[0].density * completed_state[self.KEY]
                    * FEED_VOLFLOW)  # [kg/s]

        return {self.KEY: (mass_out - _mass_in(resolved_inlets))
                / MASS_FLOW_SCALE}


class ExplicitMassBalancedOutlet(Controller):
    """The same law solved for the outlet by hand: ``Q_out = m_in / rho``."""

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Set the outlet.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.
        """
        if resolved_inlets is None:
            return

        self.operating_conditions[OUTLET] = (
            _mass_in(resolved_inlets)
            / unit.Phases.Liquids[0].density)  # [m**3/s]


def _final_masses(unit):
    """Return the species masses at the end [kg]."""
    return np.asarray(unit.result.mass_j_liquid0)[-1]


# An implicit and an explicit form of one law, integrated by IDA (or IDAS)
# and by CVode (or LSODA) at their default relative tolerance of 1e-6: the
# final species masses agree to 1e-5 of the largest. Measured: 4.1e-7 (IDA),
# 5.1e-8 (IDA, in a ConcurrentVessel), 2.6e-9 (IDAS against SciPy).
FORMS_RTOL = 1e-5  # [-]
# The held mass stays at the charge's to the solver's relative tolerance.
# Measured: 8.9e-16, since the residual is linear in the state.
HELD_RTOL = 1e-6  # [-]


def _assimulo_backends():
    """Return CVode and IDA with ``MAX_STEP``, or skip without Assimulo.

    Returns
    -------
    tuple of IntegratorBackend
        AssimuloBackend and AssimuloDAEBackend.
    """
    pytest.importorskip("assimulo")
    from PharmaPy.IntegratorBackends import (AssimuloBackend,
                                             AssimuloDAEBackend)

    return (AssimuloBackend(options={'maxh': MAX_STEP}),
            AssimuloDAEBackend(options={'maxh': MAX_STEP}))


@pytest.mark.unit
def test_an_ode_backend_refuses_an_algebraic_controller_state():
    unit = _reactor(MassBalancedOutlet())

    with pytest.raises(NotImplementedError,
                       match=r"algebraic state\(s\) \[.*outlet_flow_scaled"):
        unit.solve_unit(time_grid=GRID, verbose=False)


@pytest.mark.assimulo
@pytest.mark.integration
def test_an_algebraic_controller_state_matches_its_explicit_form():
    cvode, ida = _assimulo_backends()
    explicit = _reactor(ExplicitMassBalancedOutlet(), integrator=cvode)
    explicit.solve_unit(time_grid=GRID, verbose=False)

    implicit = _reactor(MassBalancedOutlet(), integrator=ida)
    implicit.solve_unit(time_grid=GRID, verbose=False)

    assert implicit.has_algebraic_balance
    expected = _final_masses(explicit)  # [kg]
    np.testing.assert_allclose(_final_masses(implicit), expected, rtol=0,
                               atol=FORMS_RTOL * np.max(expected))

    held = np.ravel(implicit.result.Total_m_in_vessel)  # [kg]
    np.testing.assert_allclose(held, held[0], rtol=HELD_RTOL)


@pytest.mark.assimulo
@pytest.mark.integration
def test_an_algebraic_controller_state_inside_a_concurrent_vessel():
    pytest.importorskip("assimulo")
    from PharmaPy.IntegratorBackends import (AssimuloBackend,
                                             AssimuloDAEBackend)

    def pair(controller, integrator):
        """Solve R01, with ``controller``, feeding R02."""
        system = ConcurrentVessel(
            {'R01': _reactor(controller),
             'R02': _reactor(_proportional(), fed=False)},
            [StreamLink('R01', 'R02')], integrator=integrator)
        system.solve_unit(time_grid=GRID, verbose=False)
        return system

    implicit = pair(MassBalancedOutlet(),
                    AssimuloDAEBackend(options={'maxh': MAX_STEP}))
    explicit = pair(ExplicitMassBalancedOutlet(),
                    AssimuloBackend(options={'maxh': MAX_STEP}))

    assert implicit.has_algebraic_balance
    assert (StateKey("R01.outlet_flow_scaled")
            in implicit.solver_state_collection.algebraic_keys)

    for name in ('R01', 'R02'):
        expected = _final_masses(explicit[name])  # [kg]
        np.testing.assert_allclose(
            _final_masses(implicit[name]), expected, rtol=0,
            atol=FORMS_RTOL * np.max(expected), err_msg=name)


# ---------------------------------------------------------------------
# Compiled backends
# ---------------------------------------------------------------------

# Control steps: a first solve, then steps that each continue the last, as a
# real-time loop runs them. Tight tolerances, so that the compiled and the
# numeric model give one answer.
STEP_OPTIONS = {"rtol": 1e-8, "maxh": 10.0}  # [-], [s]
FIRST_SOLVE = 600.0  # [s]
STEP = 60.0  # [s]
STEPS = 3
# Allowed gap between the compiled and the numeric state at the end of each
# solve, relative to its largest value: the allowance of
# tests/test_jax_backends.py (GAP) for these options. Measured over the four
# solves: 9.8e-7 (JaxAssimuloBackend) and 3.2e-7 (CasadiBackend) for the
# integral, 1.6e-9 for the species masses.
STEP_GAP = 2e-6  # [-]


def _steps(unit):
    """Solve a first stretch and STEPS steps, each from where the last ended.

    Parameters
    ----------
    unit : ContinuousReactor
        Reactor with a PILevel controller.

    Returns
    -------
    list of DynamicResult
        One per solve.
    """
    results = []

    for runtime in [FIRST_SOLVE] + [STEP] * STEPS:
        unit.solve_unit(runtime=runtime, verbose=False)
        results.append(unit.result)

    return results


@pytest.mark.jax
@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.parametrize("backend", ["JaxAssimuloBackend", "CasadiBackend"])
def test_control_steps_continue_the_integral(backend):
    pytest.importorskip("jax")
    pytest.importorskip("assimulo")
    if backend == "CasadiBackend":
        pytest.importorskip("casadi")
    from PharmaPy import TracedBackends
    from PharmaPy.IntegratorBackends import AssimuloBackend

    compiled = _reactor(PILevel(), integrator=getattr(
        TracedBackends, backend)(STEP_OPTIONS))
    numeric = _reactor(PILevel(), integrator=AssimuloBackend(STEP_OPTIONS))
    results = _steps(compiled)

    for got, wanted in zip(results, _steps(numeric)):
        for name in ("level_integral", "mass_j_liquid0"):
            expected = np.asarray(getattr(wanted, name))[-1]
            np.testing.assert_allclose(
                np.asarray(getattr(got, name))[-1], expected, rtol=0,
                atol=STEP_GAP * np.max(np.abs(expected)), err_msg=name)

    for before, after in zip(results, results[1:]):
        assert (np.ravel(after.level_integral)[0]
                == np.ravel(before.level_integral)[-1])

    assert compiled.integrator.compilations == 1

    compiled.reset()
    assert compiled.controller.level_integral == 0.0
    compiled.solve_unit(runtime=STEP, verbose=False)
    assert np.ravel(compiled.result.level_integral)[0] == 0.0


@pytest.mark.jax
@pytest.mark.integration
def test_an_algebraic_controller_state_on_casadi_idas():
    pytest.importorskip("jax")
    pytest.importorskip("casadi")
    from PharmaPy.TracedBackends import CasadiBackend

    explicit = _reactor(ExplicitMassBalancedOutlet())
    explicit.solve_unit(time_grid=GRID, verbose=False)

    implicit = _reactor(MassBalancedOutlet(),
                        integrator=CasadiBackend(options={'maxh': MAX_STEP}))
    implicit.solve_unit(time_grid=GRID, verbose=False)

    expected = _final_masses(explicit)  # [kg]
    np.testing.assert_allclose(_final_masses(implicit), expected, rtol=0,
                               atol=FORMS_RTOL * np.max(expected))
