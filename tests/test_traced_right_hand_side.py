"""The compiled right-hand side computes what the unit's own code computes.

``PharmaPy.TracedBackends.TracedModel`` records a vessel's ``unit_model`` with
JAX and compiles it. This lane fails when an edit to a right-hand-side module
breaks the rules of ``AGENTS.md`` ("Traceable right-hand-side code"):

- for every vessel form, the compiled rates equal the numeric ones, at the
  start and away from it, before and after the time profiles switch, and the
  exact Jacobian agrees with differences of the numeric rates;
- what cannot be compiled yet is refused with an error that names it;
- a model that reads something a trace cannot follow is refused;
- a controller's memory kept as an attribute is refused, and the same memory
  kept as a solver state of the controller is compiled, also in the PI(D)
  loops of ``ProcessControl_Refactored`` and with the jacket temperature
  they set;
- the trace leaves the unit, and ``PharmaPy.xp``, as they were.

The expected values always come from the unit's own numeric ``unit_model``.
Compiling takes one to three seconds per form; nothing is integrated.

Units: volume [m**3], flow [m**3/s], mass concentration [kg/m**3], molar
concentration [kmol/m**3], temperature [K], time [s].
"""

import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from PharmaPy import xp  # noqa: E402
from PharmaPy.ConcurrentVessel import (  # noqa: E402
    ConcurrentVessel, StreamLink)
from PharmaPy.CrystallizationKernels import (  # noqa: E402
    BinaryFragmentation, ConstantKernel, ConstantSelection)
from PharmaPy.Crystallizers_Refactored import (  # noqa: E402
    BatchCrystallizer, ContinuousCrystallizer, SemiBatchCrystallizer)
from PharmaPy.DataClasses import (  # noqa: E402
    OperatingKey, PhaseRef, StateKey, StateVariable)
from PharmaPy.Errors import PharmaPyNonImplementedError  # noqa: E402
from PharmaPy.Interpolation import PiecewiseLagrange  # noqa: E402
from PharmaPy.Kinetics import CrystKinetics, RxnKinetics  # noqa: E402
from PharmaPy.Mechanisms import (  # noqa: E402
    MomentsPopulationBalance, OneDFVMMechanism, QMOMPopulationBalance)
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase  # noqa: E402
from PharmaPy.ProcessControl_Refactored import (  # noqa: E402
    ContinuousVesselController, JacketPIDContinuousVesselController,
    PIDContinuousVesselController,
    SimpleTemperatureController, TankLevelController)
from PharmaPy.Reactors_Refactored import (  # noqa: E402
    BatchReactor, ContinuousReactor, SemiBatchReactor)
from PharmaPy.Streams_Refactored import LiquidStream  # noqa: E402
from PharmaPy.TracedBackends import TracedModel  # noqa: E402
from PharmaPy.Utilities import CoolingWater  # noqa: E402
import test_pid_control as pid  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.unit]

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

# Vessel and chemistry of tests/Flowsheet/test_flowsheet_refactored.py.
# Species: A, B, C, D, solvent.
H_CONV = 10000.0  # [W/(m**2 K)]
DIAMETER = 0.4  # [m]
VOLUME = 0.06  # [m**3]
FEED_FLOW = 1e-5  # [m**3/s]

RXNS = ["A + B --> C", "C + A --> D"]
K_VALS = np.array([2.654e4, 5.3e2])  # [L/(mol s)], both second order
EA_VALS = np.array([4.0e4, 3.0e4])  # [J/mol]
KEQ_VALS = np.array([20.0, 5.0])  # [L/mol], arbitrary, of order one at CHARGE
REACTION_ENTHALPY = -5e4  # [J/mol], typical of a liquid-phase reaction
TEMP_RXN = 313.15  # [K]
CHARGE = np.array([0.33, 0.33, 0.0, 0.0, 0.0])  # [kmol/m**3]
FEED = np.array([0.5, 0.5, 0.0, 0.0, 0.0])  # [kmol/m**3]

SOLUBILITY = np.array([2.269e2, -1.88e0, 3.89e-3])  # [kg/m**3], in T [K]
NUCL_PRIM = (3e8, 0.0, 3.0)  # k [#/(m**3 s)], E [J/mol], order [-]
NUCL_SEC = (4.46e10, 0.0, 2.0, 1e-5)  # k, E, s_1 [-], s_2 [-]
GROWTH = (5.0, 0.0, 1.32)  # k [um/s], E [J/mol], order [-]
DISSOLUTION = (1.0, 0.0, 1.0)  # k [um/s], E [J/mol], order [-]
SIZE_FACTOR = (1.0, 0.02)  # alpha [-], beta [1/um]
CRYST_CHARGE = np.array([0.0, 0.0, 40.0, 0.0, 0.0])  # [kg/m**3], supersaturated
TEMP_START = 298.15  # [K]
TEMP_END = 278.15  # [K]
SIZES = np.geomspace(1.0, 1500.0, num=20)  # [um]

SWITCH_TIME = 1800.0  # [s], where the time profiles below change branch

# A suspension of crystals around one size, about 1 % of the volume.
SEED_SIZE = 50.0  # [um]
SEED_COUNT = 1e11  # [#/m**3 of slurry], if all have SEED_SIZE
SEED_THIRD_MOMENT = SEED_COUNT * SEED_SIZE ** 3  # [um**3/m**3], 0.0125 m**3/m**3

# Compiled and numeric rates differ by rounding: some thousand operations in
# double precision, relative to the terms that make up each rate.
ROUNDING_RTOL = 1e-11  # [-]
# A central difference with a relative step of 1e-6 has a truncation error of
# order 1e-12 and a rounding error of order 1e-16/1e-6 = 1e-10, relative to
# the terms. The steps of a size distribution's flux limiter leave less.
DIFFERENCE_STEP = 1e-6  # [-]
DIFFERENCE_RTOL = 1e-6  # [-]


def cooling(time):
    """Return linear cooling, then a hold, as plain Python.

    Parameters
    ----------
    time : float
        Time [s].

    Returns
    -------
    float
        Temperature [K]. A trace cannot follow the ``if``, so the value
        becomes an input of the compiled function.
    """
    if time < SWITCH_TIME:
        return TEMP_START + (TEMP_END - TEMP_START) * time / SWITCH_TIME

    return TEMP_END


class SteppedUtility:
    """A utility inlet whose temperature steps down at ``SWITCH_TIME``."""

    def __init__(self, warm=305.0, cold=290.0):
        """Store the two temperatures.

        Parameters
        ----------
        warm, cold : float, optional
            Utility inlet temperature before and after the step [K].
        """
        self.warm = warm  # [K]
        self.cold = cold  # [K]
        self.controllable = ()
        self.parent_instance = None

    def evaluate_inputs(self, time):
        """Return the controlled inputs.

        Parameters
        ----------
        time : float
            Time [s].

        Returns
        -------
        dict
            ``{'temp_in': temperature}`` [K].
        """
        return {"temp_in": self.warm if time < SWITCH_TIME else self.cold}


def reaction_feed(temp=TEMP_RXN, flow=FEED_FLOW):
    """Build the reactors' feed stream.

    Parameters
    ----------
    temp : float, optional
        Temperature [K].
    flow : float, optional
        Volumetric flow [m**3/s].

    Returns
    -------
    LiquidStream
    """
    return LiquidStream(DATA_PATH, temp=temp, mole_conc=FEED, vol_flow=flow,
                        name_solv="solvent")


def reactor(cls=ContinuousReactor, feed=None, controller=None, fed=True,
            **kinetics):
    """Build a reactor held at ``TEMP_RXN`` unless a controller says else.

    Parameters
    ----------
    cls : type, optional
        Reactor class.
    feed : LiquidStream, optional
        Feed; ``reaction_feed()`` by default, none for a batch reactor.
    controller : Controller, optional
        The vessel's controller; a constant temperature profile by default,
        with level control for a continuous reactor.
    fed : bool, optional
        False leaves a continuous reactor without a feed, for a link.
    **kinetics
        Passed to ``RxnKinetics`` besides the reactions and constants.

    Returns
    -------
    MultiPhaseVessel
    """
    if controller is None:
        controller = (ContinuousVesselController(lambda time: TEMP_RXN)
                      if cls is ContinuousReactor
                      else SimpleTemperatureController(lambda time: TEMP_RXN))

    unit = cls(h_conv=H_CONV, diam=DIAMETER, controller=controller)
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP_RXN, mole_conc=CHARGE,
                              vol=VOLUME, name_solv="solvent")
    unit.RxnKinetics = RxnKinetics(path=DATA_PATH, rxn_list=RXNS,
                                   k_params=K_VALS, ea_params=EA_VALS,
                                   **kinetics)

    if fed and cls is not BatchReactor:
        unit.Inlet = reaction_feed() if feed is None else feed

    return unit


def jacketed_reactor(cooling_profile=None, controller=None):
    """Build a continuous reactor with an energy balance and a jacket.

    Parameters
    ----------
    cooling_profile : object, optional
        ``DynamicInlet`` of the utility; a constant inlet temperature by
        default.
    controller : Controller, optional
        The reactor's controller; ``DefaultContinuousVesselVolume`` by
        default.

    Returns
    -------
    ContinuousReactor
        Fed 10 K colder than its charge, so every term of the energy balance
        acts.
    """
    unit = ContinuousReactor(h_conv=H_CONV, diam=DIAMETER,
                             controller=controller)
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP_RXN, mole_conc=CHARGE,
                              vol=VOLUME, name_solv="solvent")
    unit.RxnKinetics = RxnKinetics(path=DATA_PATH, rxn_list=RXNS,
                                   k_params=K_VALS, ea_params=EA_VALS,
                                   delta_hrxn=REACTION_ENTHALPY)
    unit.Inlet = reaction_feed(temp=TEMP_RXN - 10.0)  # [K]
    unit.Utility = CoolingWater(mass_flow=1.0, temp_in=300.0)  # [kg/s], [K]

    if cooling_profile is not None:
        unit.Utility.DynamicInlet = cooling_profile

    return unit


def reactor_on_a_recorded_feed():
    """Build a continuous reactor fed from an upstream unit's history.

    Returns
    -------
    ContinuousReactor
        Its feed carries the recorded concentration [kmol/m**3] and flow
        [m**3/s] the way ``PharmaPy.Connections`` leaves them on a stream.
    """
    feed = reaction_feed()
    times = np.linspace(0.0, 2 * SWITCH_TIME, 40)  # [s]
    swing = 1.0 + 0.2 * np.sin(times / 300.0)  # [-]
    history = {"mole_conc": np.outer(swing, FEED),  # [kmol/m**3]
               "vol_flow": FEED_FLOW * swing}  # [m**3/s]
    feed.time_upstream = times
    feed.y_upstream = history
    feed.y_inlet = history

    return reactor(feed=feed)


def square_root_in_b(conc, exponent):
    """Return a custom rate law with a square root of B.

    Parameters
    ----------
    conc : array-like
        Concentrations of A, B, C, D and the solvent [mol/L].
    exponent : numpy.ndarray
        The power of B, one entry [-].

    Returns
    -------
    array-like
        ``A B**exponent`` and ``C A``, one term per reaction
        [(mol/L)**order]. At B = 0 the first has an infinite slope.
    """
    return xp.stack([conc[0] * conc[1] ** exponent[0], conc[2] * conc[0]])


def reactor_without_b():
    """Build a batch reactor on ``square_root_in_b`` with no B.

    Returns
    -------
    BatchReactor
        Charged with A alone, so B stays at zero, and the exact Jacobian is
        not finite at any point of a solve.
    """
    unit = reactor(BatchReactor, kinetic_model=square_root_in_b,
                   params_f=np.array([0.5]))  # [-]
    charge = CHARGE * np.array([1.0, 0.0, 0.0, 0.0, 0.0])  # [kmol/m**3]
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP_RXN, mole_conc=charge,
                              vol=VOLUME, name_solv="solvent")

    return unit


def on_off_reactor():
    """Build a continuous reactor whose outlet opens above a target volume.

    Returns
    -------
    ContinuousReactor
        Isothermal, with the target [m**3] between the volume of the start
        state and that of a 5 % larger holdup.
    """
    unit = ContinuousReactor(
        isothermal=True,
        controller=TankLevelController(target_volume=1.02 * VOLUME))
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP_RXN, mole_conc=CHARGE,
                              vol=VOLUME, name_solv="solvent")
    unit.RxnKinetics = RxnKinetics(path=DATA_PATH, rxn_list=RXNS,
                                   k_params=K_VALS, ea_params=EA_VALS)
    unit.Inlet = reaction_feed()

    return unit


# Starting values of the PI(D) loops' integrals, away from zero so that the
# points compared, which scale the start state, hold integral action: I / Ti
# of about the proportional level offset (5.7e-6 m**3 over Ti = 240 s), of
# 0.3 K (Ti = m cp / (U A) = 170 s), and of a tenth of the relative error.
PID_LEVEL_INTEGRAL = 1.4e-3  # [m**3 s]
PID_TEMPERATURE_INTEGRAL = 50.0  # [K s]
PID_FEED_INTEGRAL = 360.0  # [s], of a relative error
# The jacket's range [K]: it may bind at the points compared, where the
# derivative of a temperature moved by 1 % acts.
JACKET_LIMITS = (273.15, 373.15)
# Absolute tolerances of the level loop's states (the controllers' abs_tol),
# which the solvers' default of 1e-6 would resolve to a thousandth of the
# integral (1e-3 m**3 s) and to 2e-5 of the filtered volume: 1e-10 resolves
# both about as well as 1e-6 kg resolves the species masses of 1 to 50 kg, as
# the backends' trajectory comparisons need. PI_LEVEL_ABS_TOL for a loop
# without derivative action, which has no filtered volume.
PI_LEVEL_ABS_TOL = {"level_integral": 1e-10}  # [m**3 s]
PID_LEVEL_ABS_TOL = {**PI_LEVEL_ABS_TOL,
                     "level_filtered": 1e-10}  # [m**3]


def stepped_set_point(time):
    """Return the jacket loop's set point, 10 K lower from ``SWITCH_TIME``.

    Parameters
    ----------
    time : float
        Time [s].

    Returns
    -------
    float
        Temperature [K]. A trace cannot follow the ``if``, so it becomes an
        input of the compiled function.
    """
    return TEMP_RXN if time < SWITCH_TIME else TEMP_RXN - 10.0


def pid_volume_reactor():
    """Build a continuous reactor whose volume a PI loop holds.

    Returns
    -------
    ContinuousReactor
        At ``TEMP_RXN``, with the integral starting at ``PID_LEVEL_INTEGRAL``
        and resolved to ``PI_LEVEL_ABS_TOL``.
    """
    controller = PIDContinuousVesselController(
        lambda time: TEMP_RXN, abs_tol=PI_LEVEL_ABS_TOL)
    controller.level_integral = PID_LEVEL_INTEGRAL  # [m**3 s]

    return reactor(controller=controller)


def jacket_pid_reactor(set_point=stepped_set_point):
    """Build the jacketed reactor with PID loops on its volume and jacket.

    Parameters
    ----------
    set_point : callable, optional
        Temperature set point [K] as a function of time [s].

    Returns
    -------
    ContinuousReactor
        Derivative action on both loops, the jacket within ``JACKET_LIMITS``,
        the integrals starting at ``PID_LEVEL_INTEGRAL`` and
        ``PID_TEMPERATURE_INTEGRAL``, and the level loop's states resolved to
        ``PID_LEVEL_ABS_TOL``.
    """
    controller = JacketPIDContinuousVesselController(
        set_point, derivative_time=60.0,  # [s]
        temperature={"jacket_limits": JACKET_LIMITS,
                     "derivative_time": 30.0},  # [s]
        abs_tol=PID_LEVEL_ABS_TOL)
    controller.level_integral = PID_LEVEL_INTEGRAL  # [m**3 s]
    controller.temperature_integral = PID_TEMPERATURE_INTEGRAL  # [K s]

    return jacketed_reactor(controller=controller)


def pi_controlled_pair():
    """Build ``test_pid_control``'s pair, R02's volume held by a PI loop.

    R01's feed follows R02's [A] through a PI loop
    (``test_pid_control.PIFeedFromDownstream``), and R02 holds its volume
    with ``PIDContinuousVesselController`` on the feed it gets from R01,
    which a trace carries as a traced value.

    Returns
    -------
    ConcurrentVessel
        With R01's integral starting at ``PID_FEED_INTEGRAL`` and R02's at
        ``PID_LEVEL_INTEGRAL``.
    """
    second = pid._reactor(PIDContinuousVesselController(
        lambda time: TEMP_RXN, abs_tol=PI_LEVEL_ABS_TOL), fed=False)
    first = pid._reactor(pid.PIFeedFromDownstream(second))
    first.controller.feed_integral = PID_FEED_INTEGRAL  # [s]
    second.controller.level_integral = PID_LEVEL_INTEGRAL  # [m**3 s]

    return ConcurrentVessel({"R01": first, "R02": second},
                            [StreamLink("R01", "R02")])


def crystallizer(cls=ContinuousCrystallizer, form="fvm", controller=None,
                 growth=GROWTH, nucl_sec=NUCL_SEC, **balance):
    """Build a cooling crystallizer without crystals.

    Parameters
    ----------
    cls : type, optional
        Crystallizer class.
    form : {'fvm', 'moments', 'qmom'}, optional
        Population balance.
    controller : Controller, optional
        The vessel's controller; the profile ``cooling`` by default, with
        level control for a continuous crystallizer.
    growth : tuple of float, optional
        Growth parameters of ``CrystKinetics``.
    nucl_sec : tuple of float or None, optional
        Secondary nucleation parameters; None for none.
    **balance
        Passed to the population balance, such as ``agglomeration``.

    Returns
    -------
    MultiPhaseVessel
    """
    if controller is None:
        controller = (ContinuousVesselController(cooling)
                      if cls is ContinuousCrystallizer
                      else SimpleTemperatureController(cooling))

    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=[0, 0, 1, 0, 0])

    if form == "fvm":
        solid.mechanisms = OneDFVMMechanism(
            solid, target_components="C", solvent_name="solvent",
            x_grid=SIZES, distrib_init=np.zeros_like(SIZES), **balance)
    elif form == "moments":
        solid.mechanisms = MomentsPopulationBalance(
            owning_phase=solid, target_components="C",
            solvent_name="solvent", moments_init=np.zeros(4), **balance)
    else:
        solid.mechanisms = QMOMPopulationBalance(
            owning_phase=solid, target_components="C",
            solvent_name="solvent",
            moments_init=SEED_COUNT * SEED_SIZE ** np.arange(6.0), **balance)

    unit = cls(h_conv=H_CONV, diam=DIAMETER, controller=controller)
    unit.Phases = [LiquidPhase(DATA_PATH, temp=TEMP_START,
                               mass_conc=CRYST_CHARGE, vol=VOLUME,
                               name_solv="solvent"), solid]
    unit.CrystKinetics = CrystKinetics(
        SOLUBILITY, nucl_prim=NUCL_PRIM, nucl_sec=nucl_sec, growth=growth,
        dissolution=DISSOLUTION)

    if cls is not BatchCrystallizer:
        unit.Inlet = LiquidStream(DATA_PATH, temp=TEMP_START,
                                  mass_conc=CRYST_CHARGE, vol_flow=FEED_FLOW,
                                  name_solv="solvent")

    return unit


class FeedFromDownstream(ContinuousVesselController):
    """Set a reactor's feed from the product measured one vessel downstream."""

    SET_POINT = 0.13  # [kmol/m**3] of C, near the pair's steady state
    GAIN = 8.0  # [-], relative flow change per relative error
    FLOOR = 0.05  # [-], smallest share of the nominal feed

    def __init__(self, downstream):
        """Follow a vessel.

        Parameters
        ----------
        downstream : MultiPhaseVessel
            Vessel whose concentration of C is measured.
        """
        super().__init__(lambda time: TEMP_RXN)
        self.downstream = downstream

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Set the feed flow on the first pass and the outlet on the second.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.
        """
        if resolved_inlets is not None:
            super().actuate(time, completed_state, unit, resolved_inlets,
                            resolved_outlets)
            return

        measured = self.downstream.Phases.Liquids[0].mole_conc[2]
        error = (self.SET_POINT - measured) / self.SET_POINT  # [-]
        key = OperatingKey("vol_flow", connection=0,
                           phaseref=PhaseRef("liquid", 0), port="inlet")
        self.operating_conditions[key] = FEED_FLOW * xp.maximum(
            1.0 + self.GAIN * error, self.FLOOR)  # [m**3/s]


def reactor_pair(controlled=False, recycle=False, tear_mode="algebraic"):
    """Build two reactors in series as one system.

    Parameters
    ----------
    controlled : bool, optional
        Set the first reactor's feed from the second's product.
    recycle : bool, optional
        Return half of the second reactor's outlet to the first.
    tear_mode : str, optional
        How the recycle is solved.

    Returns
    -------
    ConcurrentVessel
    """
    second = reactor(fed=False)
    first = reactor(controller=FeedFromDownstream(second) if controlled
                    else None)
    links = [StreamLink("R01", "R02")]

    if recycle:
        links.append(StreamLink("R02", "R01", fraction=0.5))

    return ConcurrentVessel({"R01": first, "R02": second}, links,
                            tear_mode=tear_mode)


def crystallizer_train():
    """Build two continuous crystallizers joined by a slurry stream.

    Returns
    -------
    ConcurrentVessel
    """
    return ConcurrentVessel({"CR01": crystallizer(), "CR02": crystallizer()},
                            [StreamLink("CR01", "CR02")])


class SplitOnTheProduct(ContinuousVesselController):
    """Send on a share of the outlet that rises with the vessel's own C.

    The share is written to the link's split key, as a jacket controller
    writes the utility temperature. It is smooth in the state and stays
    inside (LOW, LOW + SPAN), so the clip to [0, 1] never acts and the
    Jacobian carries the split's own derivative.
    """

    LABEL = "R01->R02"
    LOW = 0.2  # [-]
    SPAN = 0.6  # [-]
    HALF = 0.1  # [kmol/m**3] of C, where the share is half-way

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Hold the level, then set the link's share.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.
        """
        super().actuate(time, completed_state, unit, resolved_inlets,
                        resolved_outlets)

        product = unit.Phases.Liquids[0].mole_conc[2]  # [kmol/m**3]
        self.operating_conditions[StreamLink.split_key_for(self.LABEL)] = (
            self.LOW + self.SPAN * product / (product + self.HALF))  # [-]


def controlled_split_pair():
    """Build two reactors whose link's share the first one's controller sets.

    The link's own fraction is 0, so every share it takes is the
    controller's; what it does not take leaves as a purge.

    Returns
    -------
    ConcurrentVessel
    """
    first = reactor(controller=SplitOnTheProduct(lambda time: TEMP_RXN))

    return ConcurrentVessel({"R01": first, "R02": reactor(fed=False)},
                            [StreamLink("R01", "R02", fraction=0.0)])


FORMS = {
    "reactor_batch": lambda: reactor(BatchReactor),
    "reactor_semibatch": lambda: reactor(SemiBatchReactor),
    "reactor_continuous": reactor,
    # On a profile, so that the equilibrium constant is traced too.
    "reactor_reversible": lambda: reactor(
        controller=ContinuousVesselController(cooling),
        keq_params=KEQ_VALS, delta_hrxn=REACTION_ENTHALPY),
    "reactor_recorded_feed": reactor_on_a_recorded_feed,
    "reactor_on_off_outlet": on_off_reactor,
    # A controller with a solver state of its own (an integral).
    "reactor_controller_state": lambda: reactor(
        controller=FeedOnTheIntegratedErrorInC()),
    "reactor_jacket": jacketed_reactor,
    "reactor_jacket_dynamic_utility": lambda: jacketed_reactor(
        SteppedUtility()),
    # The PI(D) loops: the volume, the volume and the jacket temperature
    # (which overrides the utility's), and a loop across members.
    "reactor_pid_volume": pid_volume_reactor,
    "reactor_jacket_pid": jacket_pid_reactor,
    "crystallizer_batch_fvm": lambda: crystallizer(
        BatchCrystallizer,
        controller=SimpleTemperatureController(PiecewiseLagrange(
            3600.0, [TEMP_START, 290.0, 290.0, TEMP_END]).evaluate_poly)),
    "crystallizer_batch_size_dependent_growth": lambda: crystallizer(
        BatchCrystallizer, growth=GROWTH + SIZE_FACTOR),
    "crystallizer_semibatch_fvm": lambda: crystallizer(SemiBatchCrystallizer),
    "crystallizer_continuous_fvm": crystallizer,
    "crystallizer_continuous_moments": lambda: crystallizer(form="moments"),
    "crystallizer_batch_qmom": lambda: crystallizer(BatchCrystallizer,
                                                    form="qmom"),
    "reactor_pair": reactor_pair,
    "reactor_pair_controlled": lambda: reactor_pair(controlled=True),
    "reactor_pair_pi_controlled": pi_controlled_pair,
    "reactor_pair_recycle": lambda: reactor_pair(recycle=True),
    # A link whose share the source's controller sets from its state.
    "reactor_pair_controlled_split": controlled_split_pair,
    "crystallizer_train": crystallizer_train,
}


def start(unit):
    """Lay a unit out as a backend does before integrating.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit to prepare.

    Returns
    -------
    time : float
        Start time [s].
    states : numpy.ndarray
        Solver states at the start, each in its own units.
    """
    unit.compile_structure()
    unit.reset()

    return (float(unit.elapsed_time),
            np.asarray(unit.create_solver_init_states(), dtype=float))


def with_crystals(unit, states):
    """Put crystals around ``SEED_SIZE`` into every population.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit the states belong to.
    states : numpy.ndarray
        Solver states, each in its own units.

    Returns
    -------
    numpy.ndarray
        A copy with ``SEED_THIRD_MOMENT`` in every population: the moments
        [um**k/m**3 of slurry] of crystals of ``SEED_SIZE``, or a number
        density [#/(um m**3 of slurry)] that is bell-shaped in ln(size). The
        bell is wide enough that every size class holds crystals, because
        the flux limiter of an empty one has no smooth derivative.
    """
    states = states.copy()
    collection = unit.solver_state_collection

    for key, block in collection.slices.items():
        name = key.name.split(".")[-1]

        if name == "mu_n":
            orders = np.arange(block.stop - block.start)
            states[block] = SEED_COUNT * SEED_SIZE ** orders
        elif name == "distrib":
            bell = np.exp(-np.log(SIZES / SEED_SIZE) ** 2)  # [-]
            third_moment = np.sum(
                bell * SIZES ** 3 * np.gradient(SIZES))  # [um**4]
            states[block] = SEED_THIRD_MOMENT * bell / third_moment

    return states


def with_every_species(states):
    """Add 5 % of the largest species mass to every species.

    Parameters
    ----------
    states : numpy.ndarray
        Species masses of a reactor [kg].

    Returns
    -------
    numpy.ndarray
        Species masses [kg], none of them zero.
    """
    return states + 0.05 * np.max(states)


def points_of(unit, time, states):
    """Return points on both sides of the profiles' switch.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit the states belong to.
    time : float
        Start time [s].
    states : numpy.ndarray
        Solver states at the start, each in its own units.

    Returns
    -------
    list of (float, numpy.ndarray)
        Time [s] and states: the start; a state moved by about 1 % per entry
        and holding crystals, before and after the switch; and the same state
        with 5 % more of everything.
    """
    moved = with_crystals(unit, states)
    moves = np.random.default_rng(1).standard_normal(states.size)
    moved = moved * (1.0 + 1e-2 * moves)

    return [(time, states), (time + 0.5 * SWITCH_TIME, moved),
            (time + 1.5 * SWITCH_TIME, moved),
            (time + 1.5 * SWITCH_TIME, 1.05 * moved)]


def numeric_rates(unit, time, states):
    """Evaluate the unit's own right-hand side.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit to evaluate.
    time : float
        Time [s].
    states : numpy.ndarray
        Solver states, each in its own units.

    Returns
    -------
    numpy.ndarray
        Rates in the states' units per second, copied from the unit's buffer.
    """
    return np.array(unit.unit_model(time, states), dtype=float)


def rounding_allowance(model, time, states, rates):
    """Return how far rounding may move each rate.

    Parameters
    ----------
    model : TracedModel
        Compiled model, whose Jacobian sizes the terms of each rate.
    time : float
        Time [s].
    states : numpy.ndarray
        Solver states, each in its own units.
    rates : numpy.ndarray
        Rates at the point, in the states' units per second.

    Returns
    -------
    numpy.ndarray
        ``ROUNDING_RTOL`` times the rate and the terms that cancel in it, in
        the states' units per second.
    """
    terms = (np.abs(model.jac(time, states)) @ np.abs(states)
             + np.abs(rates))

    return ROUNDING_RTOL * terms


def assert_reproduces(model, unit, points):
    """Assert that compiled and numeric rates agree to rounding.

    Parameters
    ----------
    model : TracedModel
        Compiled model.
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit whose own rates are expected.
    points : list of (float, numpy.ndarray)
        Times [s] and states.
    """
    for time, states in points:
        expected = numeric_rates(unit, time, states)
        assert np.isfinite(expected).all()

        gap = np.abs(model.rhs(time, states) - expected)
        allowed = rounding_allowance(model, time, states, expected)
        bad = np.flatnonzero(gap > allowed)

        assert not bad.size, (time, bad, gap[bad], allowed[bad],
                              expected[bad])


# ---------------------------------------------------------------------
# Every vessel form
# ---------------------------------------------------------------------

@pytest.mark.parametrize("name", list(FORMS))
def test_compiled_model_matches_the_unit(name):
    """Rates to rounding, and the Jacobian along three random directions."""
    unit = FORMS[name]()
    time, states = start(unit)
    points = points_of(unit, time, states)

    model = TracedModel(unit, time, states)
    assert_reproduces(model, unit, points)

    when, at = points[1]
    jacobian = model.jac(when, at)
    assert np.isfinite(jacobian).all()

    for seed in range(3):
        direction = at * np.random.default_rng(10 + seed).uniform(
            -1.0, 1.0, at.size)  # [state units]
        ahead = numeric_rates(unit, when, at + DIFFERENCE_STEP * direction)
        behind = numeric_rates(unit, when, at - DIFFERENCE_STEP * direction)
        slope = (ahead - behind) / (2 * DIFFERENCE_STEP)
        terms = np.abs(jacobian) @ np.abs(at)

        np.testing.assert_array_less(
            np.abs(jacobian @ direction - slope),
            DIFFERENCE_RTOL * terms + np.finfo(float).tiny)

    assert model.traces == 1


def test_every_jacobian_column_matches_a_central_difference():
    """Element by element, in a reactor with every species present."""
    unit = reactor()
    time, states = start(unit)
    states = with_every_species(states)
    model = TracedModel(unit, time, states)

    exact = model.jac(time, states)
    differences = np.empty_like(exact)

    for column in range(states.size):
        step = DIFFERENCE_STEP * states[column]  # [kg]
        ahead, behind = states.copy(), states.copy()
        ahead[column] += step
        behind[column] -= step
        differences[:, column] = (
            numeric_rates(unit, time, ahead)
            - numeric_rates(unit, time, behind)) / (2 * step)

    # Every rate here is of the order of the largest, so one scale serves.
    np.testing.assert_allclose(
        exact, differences, rtol=0,
        atol=DIFFERENCE_RTOL * np.max(np.abs(differences)))
    assert model.patched_columns == 0


def test_the_positivity_limiter_is_compiled():
    """At a crowded state the limiter throttles the growth, traced as well.

    Thirty times the crystals of ``with_crystals``, three eighths of the
    volume, would take up the dissolved C in less than the vessel's horizon,
    so the limiter holds its rate at the mass present over that horizon.
    """
    unit = crystallizer(BatchCrystallizer)
    time, states = start(unit)
    crowded = states + 30 * (with_crystals(unit, states) - states)

    solute = 2  # species C, first block
    assert numeric_rates(unit, time, crowded)[solute] == pytest.approx(
        -states[solute] / unit.positivity_horizon, rel=1e-9)  # [kg/s]

    assert_reproduces(TracedModel(unit, time, states), unit,
                      [(time, crowded)])


def test_a_jacobian_without_crystals_is_finite():
    """Secondary nucleation goes as mu_3 to the power 1e-5.

    Its exact slope at mu_3 = 0 is infinite, and used to turn every column
    of the moments into NaN before the first crystal.
    """
    unit = crystallizer(form="moments")
    time, states = start(unit)
    collection = unit.solver_state_collection
    moments = next(block for key, block in collection.slices.items()
                   if key.name == "mu_n")
    assert not states[moments].any()

    model = TracedModel(unit, time, states)

    assert np.isfinite(model.jac(time, states)).all()
    assert model.patched_columns == 0


# ---------------------------------------------------------------------
# Derivative with respect to time
# ---------------------------------------------------------------------

@pytest.mark.parametrize("profile", ["traced", "plain"])
def test_jac_time_follows_the_profile(profile):
    """d(rhs)/dt, exact through arithmetic and by difference through an if.

    The chain rule gives it from the numeric unit alone: only the temperature
    depends on time, so it is the slope of the profile times the change of
    the rates with temperature.
    """
    slope = (TEMP_END - TEMP_START) / SWITCH_TIME  # [K/s]
    profiles = {"traced": lambda time: TEMP_START + slope * time,
                "plain": cooling}

    unit = reactor(BatchReactor, controller=SimpleTemperatureController(
        profiles[profile]))
    time, states = start(unit)
    when = time + 600.0  # [s]
    model = TracedModel(unit, time, states)

    def rates_at(temp):
        """Return the numeric rates [kg/s] of a reactor held at temp [K]."""
        held = reactor(BatchReactor, controller=SimpleTemperatureController(
            lambda time: temp))
        start(held)
        return numeric_rates(held, when, states)

    warmth = 1e-3  # [K], step of the reference difference
    expected = (rates_at(cooling(when) + warmth)
                - rates_at(cooling(when) - warmth)) / (2 * warmth) * slope

    # The forward difference in time has a step of sqrt(eps) * 600 s = 9e-6 s,
    # so the rates' rounding of 1e-16 relative leaves 1e-11/s of each rate;
    # the slope relative to the rate is about 5e-4/s.
    np.testing.assert_allclose(model.jac_time(when, states), expected,
                               rtol=1e-5,
                               atol=1e-6 * np.max(np.abs(expected)))


@pytest.mark.parametrize("profile", ["traced", "plain"])
def test_jac_time_follows_a_jacket_set_point(profile):
    """d(rhs)/dt of the jacket loop: its set point alone depends on time.

    So it is the slope of the set point times the change of the rates with
    a constant set point, from the numeric unit.
    """
    slope = -10.0 / SWITCH_TIME  # [K/s]
    profiles = {"traced": lambda time: TEMP_RXN + slope * time,
                "plain": lambda time: (TEMP_RXN + slope * time
                                       if time < SWITCH_TIME
                                       else TEMP_RXN - 10.0)}

    unit = jacket_pid_reactor(profiles[profile])
    time, states = start(unit)
    when = time + 600.0  # [s]
    model = TracedModel(unit, time, states)

    def rates_at(temp):
        """Return the numeric rates of the reactor held at temp [K]."""
        held = jacket_pid_reactor(lambda time: temp)
        start(held)
        return numeric_rates(held, when, states)

    warmth = 1e-3  # [K], step of the reference difference
    set_point = TEMP_RXN + slope * when  # [K]
    expected = (rates_at(set_point + warmth)
                - rates_at(set_point - warmth)) / (2 * warmth) * slope

    # As test_jac_time_follows_the_profile: a forward difference in time of
    # 9e-6 s leaves 1e-11/s of each rate to rounding, against slopes of
    # some 1e-3/s of the rates here.
    np.testing.assert_allclose(model.jac_time(when, states), expected,
                               rtol=1e-5,
                               atol=1e-6 * np.max(np.abs(expected)))


# ---------------------------------------------------------------------
# What cannot be compiled is refused by name
# ---------------------------------------------------------------------

REFUSED = {
    "qmom_size_dependent_growth": (
        lambda: crystallizer(BatchCrystallizer, form="qmom",
                             growth=GROWTH + SIZE_FACTOR),
        "size-dependent growth.*issues/603"),
    "qmom_agglomeration": (
        lambda: crystallizer(BatchCrystallizer, form="qmom",
                             agglomeration=ConstantKernel(1e-15)),
        "Agglomeration and breakage.*issues/603"),
    "fvm_agglomeration": (
        lambda: crystallizer(BatchCrystallizer,
                             agglomeration=ConstantKernel(1e-15)),
        "Agglomeration and breakage.*issues/603"),
    "fvm_breakage": (
        lambda: crystallizer(BatchCrystallizer,
                             breakage=ConstantSelection(1e-3),
                             fragments=BinaryFragmentation()),
        "Agglomeration and breakage.*issues/603"),
    "iterated_recycle": (
        lambda: reactor_pair(recycle=True, tear_mode="iterate"),
        "tear_mode='algebraic'"),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_code_that_cannot_be_compiled_is_refused_by_name(name):
    build, message = REFUSED[name]
    unit = build()
    time, states = start(unit)

    # The unit itself evaluates, so the refusal is about compiling.
    assert np.isfinite(numeric_rates(unit, time, states)).all()

    with pytest.raises(PharmaPyNonImplementedError, match=message):
        TracedModel(unit, time, states)


class ReadsALiveVessel(ContinuousVesselController):
    """A controller that reaches its vessel through a plain function."""

    def __init__(self, vessel_of):
        """Keep the function.

        Parameters
        ----------
        vessel_of : callable
            Returns the live vessel. A copied controller keeps the same
            function, so its copy still reads the original vessel.
        """
        super().__init__(lambda time: TEMP_RXN)
        self.vessel_of = vessel_of

    def update_state(self, time, completed_state, unit):
        """Add 5 K per kmol/m**3 of C in the live vessel.

        Parameters
        ----------
        time, completed_state, unit
            As ``Controller.update_state``.
        """
        super().update_state(time, completed_state, unit)
        product = self.vessel_of().Phases.Liquids[0].mole_conc[2]
        for key in self.states:
            self.states[key] = self.states[key] + 5.0 * product  # [K]


def test_a_live_object_behind_a_function_is_caught():
    """It traces without an error and would compute with a frozen state.

    Its rates follow the last point the vessel was evaluated at, which the
    comparison sees before it compares with the compiled model.
    """
    vessels = []
    unit = reactor(controller=ReadsALiveVessel(lambda: vessels[0]))
    vessels.append(unit)
    time, states = start(unit)
    states = with_every_species(states)

    with pytest.raises(PharmaPyNonImplementedError,
                       match="keeps memory.*live vessel"):
        TracedModel(unit, time, states)


class BranchesOnTheTimeType(ContinuousVesselController):
    """Run 5 K hotter when the time is a number, which a trace never is."""

    def update_state(self, time, completed_state, unit):
        """Add 5 K to the profile for a numeric time.

        Parameters
        ----------
        time, completed_state, unit
            As ``Controller.update_state``.
        """
        super().update_state(time, completed_state, unit)

        if isinstance(time, float):
            for key in self.states:
                self.states[key] = self.states[key] + 5.0  # [K]


def test_a_branch_on_the_time_type_is_caught():
    """No memory, but the compiled rates are not the unit's."""
    unit = reactor(controller=BranchesOnTheTimeType(lambda time: TEMP_RXN))
    time, states = start(unit)
    states = with_every_species(states)

    with pytest.raises(RuntimeError, match="does not reproduce the unit"):
        TracedModel(unit, time, states)


class FeedOnTheErrorInC(ContinuousVesselController):
    """Set the feed from the error in C, with or without an integral term.

    The integral is a Python attribute that every evaluation adds to: memory
    that a trace freezes. Without it the controller is proportional.
    """

    SET_POINT = 0.5  # [kg] of C in the reactor
    GAIN = 2.0  # [1/kg], relative flow change per kg of error
    INTEGRAL_TIME = 30.0  # [s]
    FLOOR = 0.05  # [-], smallest share of the nominal feed

    def __init__(self, integral):
        """Choose the form.

        Parameters
        ----------
        integral : bool
            Keep an integral term as an attribute.
        """
        super().__init__(lambda time: TEMP_RXN)
        self.integral = integral
        self.accumulated = 0.0  # [kg s]
        self.last_time = None  # [s]

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Set the feed flow on the first pass and the outlet on the second.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.
        """
        if resolved_inlets is not None:
            super().actuate(time, completed_state, unit, resolved_inlets,
                            resolved_outlets)
            return

        masses = completed_state[StateKey("mass_j", PhaseRef("liquid", 0))]
        error = self.SET_POINT - masses[2]  # [kg]

        if self.integral:
            if self.last_time is not None:
                self.accumulated = self.accumulated + error * (
                    time - self.last_time)  # [kg s]

            self.last_time = time  # [s]

        action = error + self.accumulated / self.INTEGRAL_TIME  # [kg]
        key = OperatingKey("vol_flow", connection=0,
                           phaseref=PhaseRef("liquid", 0), port="inlet")
        self.operating_conditions[key] = FEED_FLOW * xp.maximum(
            1.0 + self.GAIN * action, self.FLOOR)  # [m**3/s]


class FeedOnTheIntegratedErrorInC(ContinuousVesselController):
    """``FeedOnTheErrorInC(integral=True)`` with its integral a solver state.

    The same law, ``1 + gain (e + I / Ti)`` times the nominal feed, but the
    integral ``I`` [kg s] of the error ``e`` in C is in the solver vector,
    whose rate the controller gives, so the compiled model receives it.
    """

    SET_POINT = FeedOnTheErrorInC.SET_POINT  # [kg]
    GAIN = FeedOnTheErrorInC.GAIN  # [1/kg]
    INTEGRAL_TIME = FeedOnTheErrorInC.INTEGRAL_TIME  # [s]
    FLOOR = FeedOnTheErrorInC.FLOOR  # [-]
    # Starts away from zero, I / Ti = 0.1 kg, so that the points compared,
    # which scale the start state, hold an integral that acts.
    START = 3.0  # [kg s]

    solver_states = (
        StateVariable(name="feed_integral", dim=1, units="kg s",
                      state_type="diff"),
    )
    INTEGRAL = StateKey("feed_integral")

    def __init__(self):
        """Start the integral at ``START``."""
        super().__init__(lambda time: TEMP_RXN)
        self.feed_integral = self.START  # [kg s]

    def error(self, completed_state):
        """Return the error in C [kg].

        Parameters
        ----------
        completed_state : dict
            States of the point.
        """
        masses = completed_state[StateKey("mass_j", PhaseRef("liquid", 0))]
        return self.SET_POINT - masses[2]

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """Set the feed flow on the first pass and the outlet on the second.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.
        """
        if resolved_inlets is not None:
            super().actuate(time, completed_state, unit, resolved_inlets,
                            resolved_outlets)
            return

        action = (self.error(completed_state)
                  + completed_state[self.INTEGRAL] / self.INTEGRAL_TIME)
        key = OperatingKey("vol_flow", connection=0,
                           phaseref=PhaseRef("liquid", 0), port="inlet")
        self.operating_conditions[key] = FEED_FLOW * xp.maximum(
            1.0 + self.GAIN * action, self.FLOOR)  # [m**3/s]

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
            ``{feed_integral: e}`` [kg].
        """
        return {self.INTEGRAL: self.error(completed_state)}


@pytest.mark.parametrize("integral", [False, True])
def test_a_controller_with_memory_is_refused(integral):
    """Its rates at the start move once it has seen later points.

    The comparison runs the unit at the start, at a nudged state and at 16
    times up to ``end_time``, then at the start again.
    """
    unit = reactor(controller=FeedOnTheErrorInC(integral))
    time, states = start(unit)
    end_time = 60.0  # [s]

    if not integral:
        TracedModel(unit, time, states, end_time=end_time)
        return

    with pytest.raises(PharmaPyNonImplementedError,
                       match=r"keeps memory.*Controller\.solver_states"):
        TracedModel(unit, time, states, end_time=end_time)


def test_memory_kept_as_a_solver_state_is_compiled():
    """The refused law above, with its integral a solver state.

    The same comparison passes, and the compiled rates are the unit's at the
    start and at the points away from it, where the integral differs. The
    trace copies the integral onto the copied controller only.
    """
    unit = reactor(controller=FeedOnTheIntegratedErrorInC())
    time, states = start(unit)

    model = TracedModel(unit, time, states, end_time=60.0)  # [s]

    assert_reproduces(model, unit, points_of(unit, time, states))
    assert traced_values_in(unit, set()) == 0


# ---------------------------------------------------------------------
# What a trace leaves behind
# ---------------------------------------------------------------------

def traced_values_in(value, seen):
    """Count the traced values reachable from an object.

    Parameters
    ----------
    value : object
        Object to search: containers and the attributes of PharmaPy objects.
    seen : set of int
        Ids already visited, updated.

    Returns
    -------
    int
        How many traced arrays were found.
    """
    if id(value) in seen:
        return 0

    seen.add(id(value))

    if isinstance(value, jax.core.Tracer):
        return 1

    if isinstance(value, dict):
        items = list(value.values())
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    elif type(value).__module__.startswith("PharmaPy"):
        items = list(getattr(value, "__dict__", {}).values())
    else:
        items = []

    return sum(traced_values_in(item, seen) for item in items)


@pytest.mark.parametrize("name", [
    "crystallizer_continuous_fvm", "reactor_pid_volume", "reactor_jacket_pid",
    "reactor_pair_pi_controlled"])
def test_the_unit_keeps_numbers(name):
    """Also the controllers, whose solver states the trace writes back."""
    unit = FORMS[name]()
    time, states = start(unit)
    TracedModel(unit, time, states)

    assert traced_values_in(unit, set()) == 0


def test_xp_is_numpy_again_after_a_trace_and_after_a_failed_one():
    refused = REFUSED["fvm_agglomeration"][0]()
    time, states = start(refused)

    with pytest.raises(PharmaPyNonImplementedError):
        TracedModel(refused, time, states)

    assert xp.where is np.where
    assert xp.maximum is np.maximum

    unit = reactor()
    TracedModel(unit, *start(unit))

    assert xp.where is np.where
    assert xp.maximum is np.maximum


def test_a_second_trace_is_refused():
    """Another argument type would record the copy again, on used objects."""
    unit = reactor()
    time, states = start(unit)
    model = TracedModel(unit, time, states)

    with pytest.raises(RuntimeError, match="traced a second time"):
        model._rhs(np.float32(time), states.astype(np.float32), [],
                   model.parameter_values)


def test_a_profile_that_changes_shape_is_reported():
    """The compiled function takes one number for the temperature."""
    def widening(time):
        """Return one temperature, then two [K]."""
        if time < SWITCH_TIME:
            return TEMP_RXN
        return np.array([TEMP_RXN, TEMP_RXN])

    unit = reactor(BatchReactor,
                   controller=SimpleTemperatureController(widening))
    time, states = start(unit)
    model = TracedModel(unit, time, states)

    with pytest.raises(RuntimeError, match="functions of time"):
        model.rhs(time + 1.5 * SWITCH_TIME, states)
