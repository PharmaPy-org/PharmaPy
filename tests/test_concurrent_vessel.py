"""Control across units in a ConcurrentVessel.

Two reactors in series, R01 -> R02, integrated as one system. The tests
check that a controller on the UPSTREAM unit can act on a measurement taken
in the DOWNSTREAM unit, directly or as the outer loop of a cascade, and that
the answer is a function of the state alone: evaluating the members in the
other order (which turns R01 -> R02 into a tear) must not change it, and the
results replay must report what the controller actually did. With a recycle
R02 -> R01 added, R02's controller sets the recycle's split, and the product
must follow it.

The set points are placed relative to what the pair reaches uncontrolled,
which a module fixture derives independently: the same two reactors solved
one after another by SimulationExec. Every solve but one runs on the SciPy
BDF backend: eight three-hour ConcurrentVessel solves and one sequential
flowsheet, about 40 s in all; the recycle torn as algebraic states runs on
IDA and needs Assimulo. The reactors are those of
``tests/Flowsheet/test_flowsheet_refactored.py``, on the five-species
``tests/Flowsheet/data`` database.

Units: vol [m**3], vol_flow [m**3/s], mole_conc [kmol/m**3], temp [K],
time [s].
"""

import os

import numpy as np
import pytest

from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink
from PharmaPy.DataClasses import OperatingKey, PhaseRef
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Kinetics import RxnKinetics
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.ProcessControl_Refactored import ContinuousVesselController
from PharmaPy.Reactors_Refactored import ContinuousReactor
from PharmaPy.SimExec import SimulationExec
from PharmaPy.Streams_Refactored import LiquidStream

pytestmark = pytest.mark.integration

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

# The reactors of tests/Flowsheet/test_flowsheet_refactored.py.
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

C_INDEX = 2  # species C, the downstream measurement
RUN = 3 * 3600.0  # [s], about two residence times
GRID = np.linspace(0.0, RUN, 31)  # [s]

# Step cap of every solve here, the one these tests were written with; the
# thresholds below were measured with it.
MAX_STEP = 60.0  # [s]

# The ConcurrentVessel and SimulationExec integrate the same open-loop pair,
# jointly and one unit after the other, each at the SciPy backend's default
# relative tolerance of 1e-6, so they may differ by that much. Measured:
# 3.7e-9, with R01's outlet recorded at every step for R02 to follow (2.96e-5
# when it is recorded on GRID only, from interpolating it between points).
OPEN_LOOP_RTOL = 1e-6  # [-]

# Results reached by different evaluation orders agree to integration
# tolerance; anything order-dependent shows up orders of magnitude above it.
# Measured: 1.9e-11 (feed control), 2.3e-11 (cascade), 1.2e-11 (a split set
# from the state).
ORDER_RTOL = 1e-6  # [-]

# What R01 reports discharging and what R02 received are the same numbers,
# one replayed and one recorded during the replay's joint evaluation; the
# bound leaves room for round-off only. Measured: identical.
REPLAY_RTOL = 1e-10  # [-]

# Feed control: R02's [C] is held 10 % above what the pair reaches
# uncontrolled. A design value: a target the loop can approach within RUN.
FEED_SET_POINT_FACTOR = 1.1  # [-]
# Proportional gain on R02's relative [C] error [-], a design value. A
# proportional loop keeps an offset, and with this gain R02 ends at 0.386 of
# its open-loop distance from the set point (measured).
FEED_GAIN = 8.0  # [-]
# Smallest feed the loop commands, as a share of FEED_VOLFLOW [-]: keeps the
# feed positive should [C] overshoot its set point by more than 1 / gain.
# Never engaged here: the smallest multiplier reached is 1.18 (measured).
FEED_FLOOR = 0.05  # [-]
# The loop must close at least half of the open-loop distance to the set
# point. Measured: it leaves 0.386 of it.
FEED_REMAINING_SHARE = 0.5  # [-]
# R01's feed, the manipulated variable, must move by more than a tenth of
# its nominal value to count as acting. Measured: 8.0, as it opens to nine
# times nominal while R02 holds no C at the start.
FEED_MOVE_SHARE = 0.1  # [-]

# Cascade: R02's [C] is held 2 % above its open-loop value through R01's
# residence time, a weaker lever than the feed. A design value; the cascade
# closes 36 % of that distance (measured).
CASCADE_SET_POINT_FACTOR = 1.02  # [-]
# The outer loop moves R01's level set point at most 30 % of VOLUME either
# way (a design value that keeps R01 well inside its vessel), and its tanh
# saturates at a relative [C] error of about 1 / 10: the full span far from
# the set point, proportional near it.
CASCADE_SPAN = 0.3  # [-]
CASCADE_GAIN = 10.0  # [-]
# The outer loop must move R01's set point by more than 1 % of VOLUME to
# count as acting. Measured: 30 % (the full span, at the C-free start).
EXCURSION_SHARE = 0.01  # [-]
# R01 can only fill as fast as it is fed, its outlet shut: the 0.02 m**3 its
# set point rises by during start-up takes 2000 s, 0.19 of RUN, at
# FEED_VOLFLOW. Tracking is judged after a quarter of the run.
SETTLED_SHARE = 0.25  # [-]
# After start-up R01's level must stay within 5 % of the set point's
# excursion. Measured: 0.87 % after 0.25 RUN (3.5 % after 0.20, 29 % after
# 0.15, while it is still filling).
TRACKING_SHARE = 0.05  # [-]


def _reactor(controller, fed=True, integrator=None,
             vessel_cls=ContinuousReactor):
    """Return a continuous reactor, fed or not, with the given controller.

    Parameters
    ----------
    controller : Controller
        The reactor's single controller.
    fed : bool, optional
        Give it a fresh feed of FEED_CONC at FEED_VOLFLOW. A reactor fed
        through a link has none of its own.
    integrator : IntegratorBackend, optional
        The reactor's own backend, used when it is solved on its own or by
        SimulationExec; a ConcurrentVessel integrates its members with its
        own backend. None leaves the vessel's default.
    vessel_cls : type, optional
        ContinuousReactor or a subclass of it.

    Returns
    -------
    ContinuousReactor
        0.06 m**3 of the initial charge at TEMP.
    """
    unit = vessel_cls(integrator=integrator, h_conv=H_CONV, diam=DIAMETER,
                      controller=controller)
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP, mole_conc=CONC_INIT.copy(),
                              vol=VOLUME, name_solv='solvent')
    unit.RxnKinetics = RxnKinetics(path=DATA_PATH, rxn_list=RXNS,
                                   k_params=K_VALS, ea_params=EA_VALS)

    if fed:
        unit.Inlet = LiquidStream(DATA_PATH, temp=TEMP,
                                  mole_conc=FEED_CONC.copy(),
                                  vol_flow=FEED_VOLFLOW, name_solv='solvent')

    return unit


def _level_and_temperature():
    """Return the controller a plain continuous reactor here runs.

    Returns
    -------
    ContinuousVesselController
        Level held by the outlet; temperature held at TEMP.
    """
    return ContinuousVesselController(temp_func=lambda t: TEMP)


def _backend():
    """Return the SciPy BDF backend every solve here uses.

    Returns
    -------
    ScipyBackend
        A fresh backend capped at MAX_STEP.
    """
    return ScipyBackend(options={'maxh': MAX_STEP})


def _pair(r01, r02, order=None):
    """Solve R01 -> R02 as one system and return the ConcurrentVessel.

    Parameters
    ----------
    r01, r02 : ContinuousReactor
        The upstream (fed) and downstream (unfed) reactors.
    order : sequence of str, optional
        Evaluation order; upstream first by default.

    Returns
    -------
    ConcurrentVessel
        Solved over GRID.
    """
    cv = ConcurrentVessel({'R01': r01, 'R02': r02},
                          [StreamLink('R01', 'R02')],
                          integrator=_backend(), order=order)
    cv.solve_unit(time_grid=GRID, verbose=False)

    return cv


def _final_c(unit):
    """Return a solved reactor's final [C] [kmol/m**3]."""
    return float(np.asarray(unit.result.mole_conc_liquid0)[-1, C_INDEX])


def _order_gap(cv, other):
    """Return how far two solves of one system end apart.

    Parameters
    ----------
    cv, other : ConcurrentVessel
        The same system, solved in different evaluation orders.

    Returns
    -------
    float
        Largest final species-mass difference over the members, relative
        to the largest final species mass of the member [-].
    """
    gaps = []

    for name in cv.members:
        ours = np.asarray(cv[name].result.mass_j_liquid0)[-1]  # [kg]
        theirs = np.asarray(other[name].result.mass_j_liquid0)[-1]  # [kg]
        gaps.append(float(np.max(np.abs(ours - theirs)
                                 / np.max(np.abs(theirs)))))

    return max(gaps)


@pytest.fixture(scope='module')
def c_open_loop():
    """R02's [C] after RUN with nothing controlled, solved sequentially.

    SimulationExec solves R01 over RUN and hands R02 R01's outlet
    trajectory, recorded at every integrator step, for R02 to follow.

    Returns
    -------
    float
        R02's final [C] [kmol/m**3].
    """
    flowsheet = SimulationExec(DATA_PATH, flowsheet='R01 --> R02')
    flowsheet.R01 = _reactor(_level_and_temperature(), integrator=_backend())
    flowsheet.R02 = _reactor(_level_and_temperature(), integrator=_backend())
    flowsheet.SolveFlowsheet(
        kwargs_run={'R01': {'runtime': RUN, 'verbose': False},
                    'R02': {'runtime': RUN, 'verbose': False}},
        verbose=False)

    return _final_c(flowsheet.R02)


def test_open_loop_matches_the_sequential_solve(c_open_loop):
    """Uncontrolled, the joint solve is the sequential one."""
    cv = _pair(_reactor(_level_and_temperature()),
               _reactor(_level_and_temperature(), fed=False))

    assert _final_c(cv.R02) == pytest.approx(c_open_loop, rel=OPEN_LOOP_RTOL)


# ---------------------------------------------------------------------
# An upstream feed set from a downstream measurement
# ---------------------------------------------------------------------
class FeedFromDownstream(ContinuousVesselController):
    """R01's controller: R01's feed from R02's [C]; R01's level as usual.

    It reads R02 while R01 is being evaluated. That is valid because a
    ConcurrentVessel brings every member to the evaluated state before any
    balance runs.
    """

    def __init__(self, downstream, c_set, gain=FEED_GAIN):
        """Control R01's feed from a downstream [C].

        Parameters
        ----------
        downstream : ContinuousReactor
            R02, whose [C] is measured.
        c_set : float
            Set point for R02's [C] [kmol/m**3].
        gain : float, optional
            Proportional gain on the relative error [-].
        """
        super().__init__(temp_func=lambda t: TEMP)

        self.downstream = downstream
        self.c_set = c_set  # [kmol/m**3]
        self.gain = gain  # [-]

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Set R01's feed before the inlets resolve; the level after.

        Parameters
        ----------
        time : float
            Time [s].
        completed_state : dict
            R01's state.
        unit : ContinuousReactor
            R01.
        resolved_inlets, resolved_outlets : StreamConditions, optional
            None on the first call of an evaluation, when the feed is set.
        """

        if resolved_inlets is None:
            measured = float(
                self.downstream.Phases.Liquids[0].mole_conc[C_INDEX])
            error = (self.c_set - measured) / self.c_set  # [-]

            key = OperatingKey('vol_flow', connection=0,
                               phaseref=PhaseRef('liquid', 0), port='inlet')
            self.operating_conditions[key] = (
                FEED_VOLFLOW * max(1.0 + self.gain * error, FEED_FLOOR))
            return

        super().actuate(time, completed_state, unit, resolved_inlets,
                        resolved_outlets)


def _feed_controlled(c_set, order=None):
    """Solve the pair with R01's feed controlled from R02's [C].

    Parameters
    ----------
    c_set : float
        Set point for R02's [C] [kmol/m**3].
    order : sequence of str, optional
        Evaluation order.

    Returns
    -------
    ConcurrentVessel
        The solved pair.
    """
    r02 = _reactor(_level_and_temperature(), fed=False)
    r01 = _reactor(FeedFromDownstream(r02, c_set=c_set))

    return _pair(r01, r02, order=order)


@pytest.fixture(scope='module')
def feed_controlled(c_open_loop):
    """The feed-controlled pair, solved upstream first."""
    return _feed_controlled(FEED_SET_POINT_FACTOR * c_open_loop)


def test_upstream_feed_moves_downstream_concentration(feed_controlled,
                                                      c_open_loop):
    """R02's [C] ends closer to its set point than it does uncontrolled."""
    c_set = FEED_SET_POINT_FACTOR * c_open_loop
    c_closed = _final_c(feed_controlled.R02)

    assert (abs(c_closed - c_set)
            < FEED_REMAINING_SHARE * abs(c_open_loop - c_set))

    # ...because R01's feed, the manipulated variable, actually moved.
    feed = np.ravel(feed_controlled.R01.result.outlet_vol_flow)
    assert np.max(np.abs(feed - FEED_VOLFLOW)) > FEED_MOVE_SHARE * FEED_VOLFLOW


def test_upstream_control_does_not_depend_on_evaluation_order(
        feed_controlled, c_open_loop):
    """Evaluating R02 first tears R01 -> R02 and must not change the answer."""
    reordered = _feed_controlled(FEED_SET_POINT_FACTOR * c_open_loop,
                                 order=['R02', 'R01'])

    assert [link.label for link in reordered.tears] == ['R01->R02']
    assert _order_gap(feed_controlled, reordered) < ORDER_RTOL


def test_replay_reports_what_the_upstream_controller_did(feed_controlled):
    """R01's reported outlet is what R02 received during the run.

    Replaying each member on its own handed R01's controller a frozen copy
    of R02, and R01's reported outlet came out up to 85% wrong.
    """
    reported = np.ravel(feed_controlled.R01.result.outlet_vol_flow)
    received = feed_controlled.result.couplings['R01->R02']['vol_flow']

    np.testing.assert_allclose(reported, received, rtol=REPLAY_RTOL)


# ---------------------------------------------------------------------
# Cascade: R02's controller sets the level R01's controller holds
# ---------------------------------------------------------------------
class QualityMaster(ContinuousVesselController):
    """R02's controller, and the outer loop of a cascade.

    It runs R02's own level and temperature, and on demand turns R02's [C]
    into the volume R01 should hold. It never writes into R01's controller.
    """

    def __init__(self, c_set, span=CASCADE_SPAN, gain=CASCADE_GAIN):
        """Hold R02's level and temperature; answer R01's set point.

        Parameters
        ----------
        c_set : float
            Set point for R02's [C] [kmol/m**3].
        span : float, optional
            Largest change of R01's set point, as a share of VOLUME [-].
        gain : float, optional
            Gain inside the tanh on the relative error [-].
        """
        super().__init__(temp_func=lambda t: TEMP)

        self.c_set = c_set  # [kmol/m**3]
        self.span = span  # [-]
        self.gain = gain  # [-]
        self.vessel = None

    def setpoint_for(self, measured):
        """Return the volume R01 should hold for a measured [C].

        Parameters
        ----------
        measured : float or array-like
            R02's [C] [kmol/m**3]; vectorised, so a recorded run can be fed
            in.

        Returns
        -------
        float or numpy.ndarray
            R01's level set point [m**3].
        """
        error = (self.c_set - np.asarray(measured, dtype=float)) / self.c_set

        # More residence time in R01 turns C on into D, so a shortfall of C
        # asks for less volume upstream.
        return VOLUME * (1.0 - self.span * np.tanh(self.gain * error))

    def level_setpoint(self):
        """Return the volume R01 should hold now [m**3]."""
        return self.setpoint_for(
            self.vessel.Phases.Liquids[0].mole_conc[C_INDEX])


class LevelFollower(ContinuousVesselController):
    """R01's controller: a level loop asking the master for its set point."""

    def __init__(self, master):
        """Follow the master's set point.

        Parameters
        ----------
        master : QualityMaster
            R02's controller.
        """
        self.master = master
        super().__init__(temp_func=lambda t: TEMP)

    @property
    def target_volume(self):
        """Return the master's set point for R01 [m**3]."""
        return self.master.level_setpoint()

    @target_volume.setter
    def target_volume(self, value):
        """Ignore a set point written by the base controller.

        Parameters
        ----------
        value : float
            Volume [m**3]; the master owns this set point.
        """


def _cascade(c_set, order=None):
    """Solve the pair with R02's controller setting R01's level.

    Parameters
    ----------
    c_set : float
        Set point for R02's [C] [kmol/m**3].
    order : sequence of str, optional
        Evaluation order.

    Returns
    -------
    ConcurrentVessel
        The solved pair.
    """
    master = QualityMaster(c_set=c_set)

    r02 = _reactor(master, fed=False)
    master.vessel = r02

    r01 = _reactor(LevelFollower(master))

    return _pair(r01, r02, order=order)


@pytest.fixture(scope='module')
def cascade(c_open_loop):
    """The cascade, solved upstream first."""
    return _cascade(CASCADE_SET_POINT_FACTOR * c_open_loop)


def test_cascade_inner_loop_follows_the_outer_set_point(cascade):
    """After start-up R01's level stays close to what R02's controller asks."""
    master = cascade.R02.controller

    requested = master.setpoint_for(
        np.asarray(cascade.R02.result.mole_conc_liquid0)[:, C_INDEX])
    held = np.ravel(cascade.R01.result.vessel_vol)

    excursion = np.max(np.abs(requested - VOLUME))  # [m**3]
    assert excursion > EXCURSION_SHARE * VOLUME  # the outer loop did move it

    # R01 can only fill as fast as it is fed, so it trails a rising set
    # point during start-up; after that it must keep up.
    settled = np.asarray(cascade.result.time) > SETTLED_SHARE * RUN
    assert (np.max(np.abs(held - requested)[settled])
            < TRACKING_SHARE * excursion)


def test_cascade_moves_downstream_concentration(cascade, c_open_loop):
    """R02's [C] ends closer to its set point than it does uncontrolled."""
    c_set = CASCADE_SET_POINT_FACTOR * c_open_loop

    assert abs(_final_c(cascade.R02) - c_set) < abs(c_open_loop - c_set)


def test_cascade_does_not_depend_on_evaluation_order(cascade, c_open_loop):
    """Evaluating R02 first must not change the cascade's answer."""
    reordered = _cascade(CASCADE_SET_POINT_FACTOR * c_open_loop,
                         order=['R02', 'R01'])

    assert _order_gap(cascade, reordered) < ORDER_RTOL


def test_cascade_replay_reports_what_the_inner_loop_did(cascade):
    """R01's reported outlet is what R02 received during the run."""
    reported = np.ravel(cascade.R01.result.outlet_vol_flow)
    received = cascade.result.couplings['R01->R02']['vol_flow']

    np.testing.assert_allclose(reported, received, rtol=REPLAY_RTOL)


# ---------------------------------------------------------------------
# A recycle whose split R02's controller sets
# ---------------------------------------------------------------------
RECYCLE_LABEL = 'R02->R01'

# The recycle's share while R02's controller ramps it: from RAMP_START over
# the middle fifth of the run to RAMP_START + RAMP_RISE.
RAMP_START = 0.2  # [-]
RAMP_RISE = 0.4  # [-]

# The state-dependent split: R02's [C] set point, relative to what the pair
# reaches uncontrolled, the share at the set point, the gain on the
# relative error, and the largest share. At a cap of 0.9 the iterated
# recycle of this pair stalls just above tear_tol, with a fixed fraction as
# much as with a controlled one.
SPLIT_SET_POINT_FACTOR = 1.05  # [-]
SPLIT_AT_SET_POINT = 0.3  # [-]
SPLIT_GAIN = 5.0  # [-]
SPLIT_CAP = 0.6  # [-]

# The split the controller moves through the run must move by more than
# this, or the order test would not be testing a controlled split.
# Measured: 0.24.
SPLIT_MOVE = 0.05  # [-]

# The recycle torn as algebraic states, on IDA, against the iterated tear
# on SciPy BDF: two integrators, each to a relative tolerance of 1e-6.
# Measured: 1.1e-8, with the same split at every point.
ALGEBRAIC_TEAR_RTOL = 1e-4  # [-]


def _ramped_split(time, unit):
    """Return the recycle's share: RAMP_START, ramped over the middle fifth.

    Parameters
    ----------
    time : float
        Time [s].
    unit : ContinuousReactor or None
        R02, unused.

    Returns
    -------
    float
        The share of R02's outlet sent back to R01 [-].
    """
    ramp = min(max((time - 0.4 * RUN) / (0.2 * RUN), 0.0), 1.0)  # [-]

    return RAMP_START + RAMP_RISE * ramp


def _split_from_c(c_set):
    """Return a split that recycles more while R02's [C] is short of c_set.

    Parameters
    ----------
    c_set : float
        Set point for R02's [C] [kmol/m**3].

    Returns
    -------
    callable
        ``split(time, unit)``: the share of R02's outlet sent back to R01
        [-], between 0 and SPLIT_CAP.
    """
    def split(time, unit):
        measured = float(unit.Phases.Liquids[0].mole_conc[C_INDEX])
        share = SPLIT_AT_SET_POINT + SPLIT_GAIN * (c_set - measured) / c_set

        return min(max(share, 0.0), SPLIT_CAP)

    return split


class RecycleSplit(ContinuousVesselController):
    """R02's controller: its level and temperature, and the recycle's share.

    The share is written to the link's split key at every evaluation, as a
    jacket controller writes the utility temperature.
    """

    def __init__(self, split, label=RECYCLE_LABEL):
        """Hold R02's level and temperature; set the recycle's share.

        Parameters
        ----------
        split : callable
            ``split(time, unit)``, the recycle's share of R02's outlet [-].
        label : str, optional
            The link whose share is set; the recycle by default.
        """
        super().__init__(temp_func=lambda t: TEMP)
        self.split = split
        self.label = label

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Request the outlet flow, then the recycle's share.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.
        """
        super().actuate(time, completed_state, unit, resolved_inlets,
                        resolved_outlets)

        key = StreamLink.split_key_for(self.label)
        self.operating_conditions[key] = self.split(time, unit)  # [-]


def _split_pair(split, order=None, integrator=None, tear_mode='iterate'):
    """Solve R01 -> R02 with a recycle whose split R02's controller sets.

    The recycle's own fraction is 0: until the controller opens it, the
    split is shut.

    Parameters
    ----------
    split : callable
        ``split(time, unit)``, the recycle's share of R02's outlet [-].
    order : sequence of str, optional
        Evaluation order; upstream first by default.
    integrator : IntegratorBackend, optional
        Backend of the system; SciPy BDF capped at MAX_STEP by default.
    tear_mode : str, optional
        How the recycle is torn.

    Returns
    -------
    ConcurrentVessel
        Solved over GRID.
    """
    r01 = _reactor(_level_and_temperature())
    r02 = _reactor(RecycleSplit(split), fed=False)

    cv = ConcurrentVessel({'R01': r01, 'R02': r02},
                          [StreamLink('R01', 'R02'),
                           StreamLink('R02', 'R01', fraction=0.0)],
                          integrator=integrator or _backend(), order=order,
                          tear_mode=tear_mode)
    cv.solve_unit(time_grid=GRID, verbose=False)

    return cv


@pytest.fixture(scope='module')
def ramped_split():
    """The pair with the recycle's split ramped by R02's controller."""
    return _split_pair(_ramped_split)


def test_controlled_split_is_applied_and_recorded(ramped_split):
    """The recycle takes the share R02's controller set, at every point."""
    time = np.asarray(ramped_split.result.time)
    recorded = ramped_split.result.couplings[RECYCLE_LABEL]

    asked = np.array([_ramped_split(t, None) for t in time])  # [-]
    np.testing.assert_allclose(recorded['fraction'], asked, rtol=1e-12)

    outlet = np.ravel(ramped_split.R02.result.outlet_vol_flow)  # [m**3/s]
    np.testing.assert_allclose(recorded['vol_flow'], asked * outlet,
                               rtol=REPLAY_RTOL)


def test_product_follows_controlled_split(ramped_split):
    """What leaves the system is the share the recycle did not take."""
    time = np.asarray(ramped_split.result.time)
    asked = np.array([_ramped_split(t, None) for t in time])  # [-]
    outlet = np.ravel(ramped_split.R02.result.outlet_vol_flow)  # [m**3/s]

    np.testing.assert_allclose(ramped_split.product_share_history(),
                               1.0 - asked, rtol=1e-12)
    np.testing.assert_allclose(ramped_split.outputs['vol_flow'],
                               (1.0 - asked) * outlet, rtol=REPLAY_RTOL)
    assert ramped_split.Outlet.vol_flow == pytest.approx(
        (1.0 - asked[-1]) * outlet[-1], rel=1e-8)


def test_fixed_split_is_recorded(feed_controlled):
    """A link nobody controls records its fixed share."""
    np.testing.assert_array_equal(
        feed_controlled.result.couplings['R01->R02']['fraction'], 1.0)
    np.testing.assert_array_equal(feed_controlled.product_share_history(),
                                  feed_controlled.product_fraction)


def test_state_controlled_split_does_not_depend_on_evaluation_order(
        c_open_loop):
    """A split set from R02's own state, with either link torn."""
    split = _split_from_c(SPLIT_SET_POINT_FACTOR * c_open_loop)
    cv = _split_pair(split)
    reordered = _split_pair(split, order=['R02', 'R01'])

    share = np.asarray(cv.result.couplings[RECYCLE_LABEL]['fraction'])
    assert np.ptp(share) > SPLIT_MOVE  # the controller did move the split

    assert [link.label for link in cv.tears] == [RECYCLE_LABEL]
    assert [link.label for link in reordered.tears] == ['R01->R02']
    assert _order_gap(cv, reordered) < ORDER_RTOL


@pytest.mark.assimulo
def test_controlled_split_as_algebraic_tear_matches_iterated(ramped_split):
    """With the recycle as algebraic states, the split is the same."""
    from PharmaPy.IntegratorBackends import AssimuloDAEBackend

    cv = _split_pair(_ramped_split,
                     integrator=AssimuloDAEBackend(
                         options={'maxh': MAX_STEP}),
                     tear_mode='algebraic')

    np.testing.assert_allclose(
        cv.result.couplings[RECYCLE_LABEL]['fraction'],
        ramped_split.result.couplings[RECYCLE_LABEL]['fraction'], rtol=1e-12)
    assert _order_gap(cv, ramped_split) < ALGEBRAIC_TEAR_RTOL


def test_a_link_fraction_outside_zero_to_one_is_refused():
    """0 is a shut split a controller may open; below 0 or above 1 is not."""
    for fraction in (-0.1, 1.1):
        with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
            ConcurrentVessel(
                {'R01': _reactor(_level_and_temperature()),
                 'R02': _reactor(_level_and_temperature(), fed=False)},
                [StreamLink('R01', 'R02', fraction=fraction)])


@pytest.mark.parametrize('asked, applied', [(1.5, 1.0), (-0.5, 0.0)])
def test_a_controlled_split_is_clipped_to_zero_and_one(asked, applied):
    """A share asked for outside [0, 1] is applied at the nearer bound.

    On R01 -> R02 rather than the recycle: a recycle taking R02's whole
    outlet has no converged tear to evaluate.
    """
    r01 = _reactor(RecycleSplit(lambda time, unit: asked, label='R01->R02'))
    cv = ConcurrentVessel(
        {'R01': r01, 'R02': _reactor(_level_and_temperature(), fed=False)},
        [StreamLink('R01', 'R02', fraction=0.5)], integrator=_backend())
    cv.compile_structure()
    cv.reset()
    cv.unit_model(0.0, np.asarray(cv.create_solver_init_states()))

    link, = cv.links
    assert link.coupling.share() == applied
    assert link.coupling.last_served['vol_flow'] == pytest.approx(
        applied * cv.R01.outlet_values()['vol_flow'], rel=1e-12)
