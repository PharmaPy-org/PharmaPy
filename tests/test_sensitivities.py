"""Parameter sensitivities: ``solve_unit(eval_sens=True)``.

``result.sensitivities[field]`` is d(field)/d(free parameter) along a solve,
for solver states and output states alike, with ``result.param_names``
naming the free parameters. What is pinned here, and where each expected
value comes from:

- On ``JaxAssimuloBackend`` (exact sensitivity right-hand side,
  ``TracedModel.sens_rhs``) the sensitivities of a CSTR, a batch FVM
  crystallizer and a ConcurrentVessel pair, and on ``AssimuloBackend``
  (CVODES difference quotients) those of the CSTR, of a seeded crystallizer
  whose supersaturation crosses zero and of a reactor whose outlet floor
  opens during the run, agree with central differences of whole plain
  solves at tight tolerance. The differences share nothing with the
  sensitivity code; those of the FVM crystallizer are solves on one compiled
  model, which the ``jax`` lane checks against the unit's own code.
  ``AssimuloBackend`` refuses a ConcurrentVessel, whose memo of the last
  point made every difference quotient zero.
- CVode restarts the sensitivities from ``yS0`` at every event, zero unless
  carried: an Assimulo-level problem with the closed form dy/da = -5 exp(-5a)
  at t = 5 for dy/dt = -a y.
- At an event whose rates jump (``TankLevelController``'s ``tank_level``),
  JaxAssimuloBackend adds the analytic jump s+ = s- + (f- - f+) dtau/dp. An
  inert tank filled with its own composition has the closed form
  d(volume)/d(target) = 0 before the event and 1 after, and
  d(mass_j)/d(target) = rho w_j, the initial mass of j over the initial
  volume; a reacting tank is checked against whole-solve differences.
- The events declared ``continuous_rates`` really have continuous rates at
  their located crossing, and ``tank_level`` really does not.
- What cannot be done is refused by name, before anything is integrated
  where it can be known then.
- Switching ``eval_sens`` or the ``free`` mask between solves rebuilds only
  the solver: no compilation, no reset.
- On ``CasadiBackend`` (CasADi's forward sensitivities) the reactor's agree
  with the same whole-solve differences, and with JaxAssimuloBackend's on
  the reactor, the FVM crystallizer and the pair, solver and output states
  alike. By default CasADi takes no second derivatives;
  ``second_order_correction=True`` asks them, agrees too, and warns once.
  The second derivatives CasADi then asks of the Jacobian callback are
  checked against central differences of the compiled Jacobians, and where
  JAX gives them as not finite (a square root of a species at zero) they
  are such differences. New values over twenty solves and switching
  ``eval_sens`` compile nothing. An event whose rates jump and algebraic
  states are refused there.

Lanes: the refusals that need neither Assimulo nor JAX are ``unit``; the
``AssimuloBackend`` cases are ``assimulo``; the ``JaxAssimuloBackend`` cases
are ``jax`` and ``assimulo``; the ``CasadiBackend`` cases are ``jax`` (they
skip without CasADi), and ``assimulo`` where JaxAssimuloBackend or whole
AssimuloBackend solves give their reference. Builders follow
``tests/test_traced_right_hand_side.py``, without importing it, which needs
JAX; the FVM crystallizer is the fork's, with its milder nucleation. Each
case takes a few seconds, the FVM crystallizer about 13 s, and its CasADi
agreement about 10 s: horizons are short, and whole-solve references are
few.

Units: volume [m**3], flow [m**3/s], mass [kg], molar concentration
[kmol/m**3], temperature [K], time [s].
"""

import os
import warnings

import numpy as np
import pytest

from PharmaPy import xp
from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink
from PharmaPy.Crystallizers_Refactored import BatchCrystallizer
from PharmaPy.DataClasses import StateEvent
from PharmaPy.Errors import PharmaPyNonImplementedError, PharmaPyValueError
from PharmaPy.IntegratorBackends import (AssimuloBackend, AssimuloDAEBackend,
                                         DiffeqpyBackend, ScipyBackend,
                                         attach_assimulo_events)
from PharmaPy.Kinetics import CrystKinetics, RxnKinetics
from PharmaPy.Mechanisms import (MomentsPopulationBalance, OneDFVMMechanism,
                                 QMOMPopulationBalance)
from PharmaPy.Parameters import Parameters, find_kinetics
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ProcessControl_Refactored import (
    ContinuousVesselController, DefaultContinuousVesselVolume,
    SimpleTemperatureController, TankLevelController)
from PharmaPy.Reactors_Refactored import ContinuousReactor

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

# Vessel and chemistry of tests/test_traced_right_hand_side.py. Species: A,
# B, C, D, solvent.
H_CONV = 10000.0  # [W/(m**2 K)]
DIAMETER = 0.4  # [m]
VOLUME = 0.06  # [m**3]
FEED_FLOW = 1e-5  # [m**3/s]
RXNS = ["A + B --> C", "C + A --> D"]
K_VALS = np.array([2.654e4, 5.3e2])  # [L/(mol s)], both second order
EA_VALS = np.array([4.0e4, 3.0e4])  # [J/mol]
TEMP_RXN = 313.15  # [K]
CHARGE = np.array([0.33, 0.33, 0.0, 0.0, 0.0])  # [kmol/m**3]
FEED = np.array([0.5, 0.5, 0.0, 0.0, 0.0])  # [kmol/m**3]

SOLUBILITY = np.array([2.269e2, -1.88e0, 3.89e-3])  # [kg/m**3], in T [K]
# Nucleation of the fork's crystallizer tests: the constants of
# tests/test_traced_right_hand_side.py times the vessel volume. With the
# unscaled ones, whole-solve differences of the nucleation burst did not
# settle: references at rtol 1e-10 and 1e-11 were 30 % apart.
NUCL_PRIM = (3e8 * VOLUME, 0.0, 3.0)  # k [#/(m**3 s)], E [J/mol], order [-]
NUCL_SEC = (4.46e10 * VOLUME, 0.0, 2.0, 1e-5)  # k, E, s_1 [-], s_2 [-]
GROWTH = (5.0, 0.0, 1.32)  # k [um/s], E [J/mol], order [-]
DISSOLUTION = (1.0, 0.0, 1.0)  # k [um/s], E [J/mol], order [-]
CRYST_CHARGE = np.array([0.0, 0.0, 40.0, 0.0, 0.0])  # [kg/m**3]
TEMP_START = 298.15  # [K], where CRYST_CHARGE is supersaturated
SIZES = np.geomspace(1.0, 1500.0, num=20)  # [um]

# The tank fills at FEED_FLOW from VOLUME to its target in some 120 s and
# then lets out what comes in (TankLevelController).
TANK_TARGET = 1.02 * VOLUME  # [m**3]
TANK_GRID = np.linspace(0.0, 600.0, 7)  # [s]

# The fork's FVM crystallizer: supersaturated at TEMP_START and cooled by
# 20 K in COOLING_TIME, then held; it nucleates and grows throughout.
COOLING_TIME = 1800.0  # [s]
COOLING_RATE = 20.0 / COOLING_TIME  # [K/s]
CRYST_GRID = np.linspace(0.0, 600.0, 7)  # [s]
# k_g and g of CrystKinetics.concat_params: primary nucleation (3), secondary
# nucleation (4), growth (3), dissolution (3).
CRYST_FREE = [7, 9]

# The seeded crystallizer starts just undersaturated (solubility 41.3 kg/m**3
# at SEEDED_START), so its seeds dissolve, and is cooled, so that its
# supersaturation crosses zero some 21 s in (supersaturation_sign) and the
# seeds then grow. Nothing nucleates. k_g and k_d are free: the event time
# moves with k_d, and the carried sensitivities are not zero.
SEEDED_START = 345.15  # [K]
SEEDED_COOLING_RATE = 20.0 / 300.0  # [K/s]
SEED_MOMENTS = 1e11 * 50.0 ** np.arange(6.0)  # [um**k/m**3], 50 um seeds
SEEDED_GRID = np.linspace(0.0, 120.0, 7)  # [s]
SEEDED_FREE = [7, 10]

# The level loop of the floored reactor holds a target above its start
# volume with an explicit gain, so its outlet stays shut until
# F + K (V - V_target) reaches zero, some 900 s in (outlet_flow_sign).
FLOOR_START_VOLUME = 0.05  # [m**3]
FLOOR_GAIN = 1e-2  # [1/s]
FLOOR_GRID = np.linspace(0.0, 1500.0, 6)  # [s]

REACTOR_GRID = np.linspace(0.0, 1800.0, 7)  # [s]

# A solve that continues another starts from the vessel's phases, which hold
# the last state converted to masses and fractions and back: some ten
# operations in double precision [-].
CONTINUATION_RTOL = 1e-14

# Solver options. maxh 60 s: the reactors change over minutes, and the
# backends' default 1 s cap would make every solve take thousands of steps.
SENSITIVITY_OPTIONS = {"rtol": 1e-10, "atol": 1e-10, "maxh": 60.0}
# Whole solves for central differences, tighter: their error over the step
# (STEP_RATIO of the parameter) is what limits the reference.
REFERENCE_OPTIONS = {"rtol": 1e-12, "atol": 1e-12, "maxh": 60.0}
# Central-difference step of whole solves relative to the parameter [-]:
# the cube root of their tolerance of 1e-12, which balances the truncation
# error, of order 1e-8, with the solves' error over the step, 1e-12 / 1e-4.
# With 1e-6 the small sensitivity of the tank's volume to k_1 was off by
# 1.5e-5 from the solves' error alone.
STEP_RATIO = 1e-4
# Step of the central differences of the compiled rates [-]: rounding
# 1e-16 / 1e-6 and truncation 1e-12, relative, as in
# tests/test_traced_right_hand_side.py.
JACOBIAN_STEP_RATIO = 1e-6
# Agreement of exact sensitivities with the differences [-]: a decade above
# the differences' own error.
DIFFERENCE_RTOL = 1e-5


# ---------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------

def reaction_feed(conc=FEED):
    """Build the reactors' feed stream.

    Parameters
    ----------
    conc : numpy.ndarray, optional
        Molar concentrations [kmol/m**3].

    Returns
    -------
    LiquidStream
        ``FEED_FLOW`` [m**3/s] at ``TEMP_RXN`` [K].
    """
    from PharmaPy.Streams_Refactored import LiquidStream

    return LiquidStream(DATA_PATH, temp=TEMP_RXN, mole_conc=conc,
                        vol_flow=FEED_FLOW, name_solv="solvent")


def reactor(integrator, controller=None, fed=True):
    """Build the CSTR of tests/test_traced_right_hand_side.py.

    Parameters
    ----------
    integrator : IntegratorBackend
        Backend to solve it.
    controller : Controller, optional
        Its controller; by default ``ContinuousVesselController`` at
        ``TEMP_RXN`` holding the start volume as its target, which is then a
        number that can be declared.
    fed : bool, optional
        False leaves it without a feed, for a link.

    Returns
    -------
    ContinuousReactor
    """
    if controller is None:
        controller = ContinuousVesselController(lambda time: TEMP_RXN,
                                                target_volume=VOLUME)

    unit = ContinuousReactor(h_conv=H_CONV, diam=DIAMETER,
                             controller=controller)
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP_RXN, mole_conc=CHARGE,
                              vol=VOLUME, name_solv="solvent")
    unit.RxnKinetics = RxnKinetics(path=DATA_PATH, rxn_list=RXNS,
                                   k_params=K_VALS, ea_params=EA_VALS)

    if fed:
        unit.Inlet = reaction_feed()

    unit.integrator = integrator

    return unit


def tank(integrator, inert=False):
    """Build the on/off tank of ``reactor_on_off_outlet``.

    Parameters
    ----------
    integrator : IntegratorBackend
        Backend to solve it.
    inert : bool, optional
        No reaction and a feed of the charge's composition, so its density
        never changes.

    Returns
    -------
    ContinuousReactor
        Isothermal at ``TEMP_RXN``; its outlet opens at ``TANK_TARGET``.
    """
    unit = ContinuousReactor(
        isothermal=True,
        controller=TankLevelController(target_volume=TANK_TARGET))
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP_RXN, mole_conc=CHARGE,
                              vol=VOLUME, name_solv="solvent")
    unit.RxnKinetics = RxnKinetics(
        path=DATA_PATH, rxn_list=RXNS,
        k_params=np.zeros(2) if inert else K_VALS,  # [L/(mol s)]
        ea_params=EA_VALS)
    unit.Inlet = reaction_feed(CHARGE if inert else FEED)
    unit.integrator = integrator

    return unit


def declare_tank(unit):
    """Declare the tank's target and kinetics, the target and k_1 free.

    Parameters
    ----------
    unit : ContinuousReactor
        A ``tank``.

    Returns
    -------
    Parameters
        target [m**3], k_1, k_2 [L/(mol s)], E_1, E_2 [J/mol].
    """
    parameters = Parameters().add("target", unit.controller, "target_volume")
    parameters.add_kinetics(find_kinetics(unit)[0])
    parameters.free = [True, True, False, False, False]

    return parameters


def floored_reactor(integrator):
    """Build a reacting tank whose outlet floor opens during the run.

    Parameters
    ----------
    integrator : IntegratorBackend
        Backend to solve it.

    Returns
    -------
    ContinuousReactor
        Isothermal, starting at ``FLOOR_START_VOLUME`` below its target
        ``VOLUME`` with gain ``FLOOR_GAIN``, as in
        tests/test_outlet_floor_event_feed.py.
    """
    controller = DefaultContinuousVesselVolume(target_volume=VOLUME,
                                               K=FLOOR_GAIN)
    unit = ContinuousReactor(isothermal=True, controller=controller)
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP_RXN, mole_conc=CHARGE,
                              vol=FLOOR_START_VOLUME, name_solv="solvent")
    unit.RxnKinetics = RxnKinetics(path=DATA_PATH, rxn_list=RXNS,
                                   k_params=K_VALS, ea_params=EA_VALS)
    unit.Inlet = reaction_feed()
    unit.integrator = integrator

    return unit


def declare_floor(unit):
    """Declare the floored reactor's kinetics and target, k_1 and target free.

    Parameters
    ----------
    unit : ContinuousReactor
        A ``floored_reactor``.

    Returns
    -------
    Parameters
        k_1, k_2 [L/(mol s)], E_1, E_2 [J/mol], target [m**3].
    """
    parameters = Parameters.kinetics(unit).add("target", unit.controller,
                                               "target_volume")
    parameters.free = [True, False, False, False, True]

    return parameters


def cooling(time):
    """Return the FVM crystallizer's temperature, as plain Python.

    Parameters
    ----------
    time : float
        Time [s].

    Returns
    -------
    float
        Falling at ``COOLING_RATE`` from ``TEMP_START`` until
        ``COOLING_TIME``, then held [K]. A trace cannot follow the ``if``, so
        it becomes an input of the compiled functions.
    """
    if time < COOLING_TIME:
        return TEMP_START - COOLING_RATE * time

    return TEMP_START - COOLING_RATE * COOLING_TIME


def seeded_cooling(time):
    """Return the seeded crystallizer's temperature.

    Parameters
    ----------
    time : float
        Time [s].

    Returns
    -------
    float
        Falling at ``SEEDED_COOLING_RATE`` from ``SEEDED_START`` [K].
    """
    return SEEDED_START - SEEDED_COOLING_RATE * time


def crystallizer(integrator):
    """Build the fork's batch FVM crystallizer, without crystals.

    Parameters
    ----------
    integrator : IntegratorBackend
        Backend to solve it.

    Returns
    -------
    BatchCrystallizer
        On ``cooling``.
    """
    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=[0, 0, 1, 0, 0])
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components="C", solvent_name="solvent",
        x_grid=SIZES, distrib_init=np.zeros_like(SIZES))

    unit = BatchCrystallizer(
        h_conv=H_CONV, diam=DIAMETER,
        controller=SimpleTemperatureController(cooling))
    unit.Phases = [LiquidPhase(DATA_PATH, temp=TEMP_START,
                               mass_conc=CRYST_CHARGE, vol=VOLUME,
                               name_solv="solvent"), solid]
    unit.CrystKinetics = CrystKinetics(
        SOLUBILITY, nucl_prim=NUCL_PRIM, nucl_sec=NUCL_SEC, growth=GROWTH,
        dissolution=DISSOLUTION)
    unit.integrator = integrator

    return unit


def seeded_crystallizer(integrator, form="moments"):
    """Build a batch crystallizer of seeds that dissolve, then grow.

    Parameters
    ----------
    integrator : IntegratorBackend
        Backend to solve it.
    form : {'moments', 'qmom'}, optional
        Population balance.

    Returns
    -------
    BatchCrystallizer
        On ``seeded_cooling``, without nucleation.
    """
    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=[0, 0, 1, 0, 0])

    if form == "moments":
        solid.mechanisms = MomentsPopulationBalance(
            owning_phase=solid, target_components="C",
            solvent_name="solvent", moments_init=SEED_MOMENTS[:4])
    else:
        solid.mechanisms = QMOMPopulationBalance(
            owning_phase=solid, target_components="C",
            solvent_name="solvent", moments_init=SEED_MOMENTS)

    unit = BatchCrystallizer(
        h_conv=H_CONV, diam=DIAMETER,
        controller=SimpleTemperatureController(seeded_cooling))
    unit.Phases = [LiquidPhase(DATA_PATH, temp=SEEDED_START,
                               mass_conc=CRYST_CHARGE, vol=VOLUME,
                               name_solv="solvent"), solid]
    unit.CrystKinetics = CrystKinetics(SOLUBILITY, nucl_prim=None,
                                       nucl_sec=None, growth=GROWTH,
                                       dissolution=DISSOLUTION)
    unit.integrator = integrator

    return unit


def declare_crystallizer(unit):
    """Declare the FVM crystallizer's kinetics, k_g and g free.

    Parameters
    ----------
    unit : BatchCrystallizer
        A ``crystallizer``.

    Returns
    -------
    Parameters
    """
    parameters = Parameters.kinetics(unit)
    mask = np.zeros(parameters.size, dtype=bool)
    mask[CRYST_FREE] = True
    parameters.free = mask

    return parameters


def declare_seeded(unit):
    """Declare the seeded crystallizer's kinetics, k_g and k_d free.

    Parameters
    ----------
    unit : BatchCrystallizer
        A ``seeded_crystallizer``.

    Returns
    -------
    Parameters
    """
    parameters = Parameters.kinetics(unit)
    mask = np.zeros(parameters.size, dtype=bool)
    mask[SEEDED_FREE] = True
    parameters.free = mask

    return parameters


def crystallizer_options(rtol):
    """Return CVode options for a crystallizer.

    Parameters
    ----------
    rtol : float
        Relative tolerance [-], also the absolute one of every state.

    Returns
    -------
    dict
        One absolute tolerance for every state, the number densities [#/(um
        m**3)] included: with their own, looser one (the default) whole-solve
        differences did not settle, and the fork's tests set one for all.
    """
    return {"rtol": rtol, "atol": rtol}


def reactor_pair(integrator):
    """Build two CSTRs in series as one system.

    Parameters
    ----------
    integrator : IntegratorBackend
        Backend to solve it.

    Returns
    -------
    ConcurrentVessel
        R01, fed, drains into R02.
    """
    second = reactor(None, fed=False)
    first = reactor(None)
    unit = ConcurrentVessel({"R01": first, "R02": second},
                            [StreamLink("R01", "R02")])
    unit.integrator = integrator

    return unit


def kinetics_only(unit):
    """Declare every kinetics object of a unit.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit to declare.

    Returns
    -------
    Parameters
    """
    return Parameters.kinetics(unit)


def reactor_with_level(unit):
    """Declare a ``reactor``'s kinetics and its level target, all free.

    Parameters
    ----------
    unit : ContinuousReactor
        A ``reactor``.

    Returns
    -------
    Parameters
        k_1, k_2 [L/(mol s)], E_1, E_2 [J/mol], level [m**3]. The level
        target acts on the outlet flow directly, so the output
        ``outlet_vol_flow`` depends on it beside the states.
    """
    return Parameters.kinetics(unit).add("level", unit.controller,
                                         "target_volume")


# ---------------------------------------------------------------------
# References
# ---------------------------------------------------------------------

def rows_at(result, grid):
    """Return the last reported row at each grid time.

    Parameters
    ----------
    result : DynamicResult
        A solve's result; an event repeats its time.
    grid : numpy.ndarray
        Times asked for [s].

    Returns
    -------
    list of int
    """
    time = np.ravel(result.time)  # [s]

    return [int(np.flatnonzero(np.abs(time - when)
                               <= 1e-9 * max(1.0, abs(when)))[-1])
            for when in grid]


def max_rel(computed, reference):
    """Return the largest difference relative to the largest reference.

    Parameters
    ----------
    computed, reference : numpy.ndarray
        Same shape, same units.

    Returns
    -------
    float
        ``max|computed - reference| / max|reference|`` [-]; the absolute
        difference when the reference is zero throughout.
    """
    scale = np.max(np.abs(reference))
    gap = np.max(np.abs(np.asarray(computed) - np.asarray(reference)))

    return gap / scale if scale > 0 else gap


def whole_solve_differences(build, declare, grid, fields, options,
                            backend=AssimuloBackend):
    """Differentiate whole plain solves by central differences.

    Parameters
    ----------
    build : callable
        ``build(integrator)`` returns a fresh unit.
    declare : callable
        ``declare(unit)`` returns its Parameters, with the free mask.
    grid : numpy.ndarray
        Output times [s].
    fields : sequence of str
        Result fields to differentiate; ``'R01.mass_j_liquid0'`` for a
        member's.
    options : dict
        Solver options.
    backend : type, optional
        Backend of the plain solves; ``AssimuloBackend`` by default. A
        backend that compiles is built once: each solve after the first
        resets the unit, takes the new values as declared parameters and
        compiles nothing.

    Returns
    -------
    dict
        ``{field: d(field)/d(parameter)}`` at ``grid``, shaped like the field
        with one more axis for the free parameters, in their order.
    """
    compiled = backend is not AssimuloBackend
    shared = build(backend(options=dict(options))) if compiled else None
    nominal = declare(build(None))
    values = nominal.values()
    columns = {field: [] for field in fields}

    for index in nominal.free_index:
        step = STEP_RATIO * abs(values[index]) if values[index] else 1.0
        ends = []

        for sign in (1.0, -1.0):
            moved = values.copy()
            moved[index] += sign * step

            if compiled:
                unit = shared
                unit.reset()
                declared = declare(unit)
                declared.assign(moved)
                unit.solve_unit(time_grid=grid, verbose=False,
                                parameters=declared)
            else:
                unit = build(backend(options=dict(options)))
                declare(unit).assign(moved)
                unit.solve_unit(time_grid=grid, verbose=False)

            ends.append({field: field_at(unit, field, grid)
                         for field in fields})

        for field in fields:
            high, low = (end[field] for end in ends)
            columns[field].append((high - low) / (2 * step))

    return {field: np.stack(columns[field], axis=-1) for field in fields}


def field_at(unit, field, grid):
    """Return a result field at the grid times.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        A solved unit.
    field : str
        Field name, ``'member.field'`` for a member of a ConcurrentVessel.
    grid : numpy.ndarray
        Times [s].

    Returns
    -------
    numpy.ndarray
    """
    if "." in field:
        member, field = field.split(".")
        result = unit.members[member].result
    else:
        result = unit.result

    return np.asarray(getattr(result, field), dtype=float)[
        rows_at(result, grid)]


def sensitivity_at(unit, field, grid):
    """Return a sensitivity field at the grid times.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        A unit solved with ``eval_sens=True``.
    field : str
        As ``field_at``.
    grid : numpy.ndarray
        Times [s].

    Returns
    -------
    numpy.ndarray
    """
    if "." in field:
        member, field = field.split(".")
        result = unit.members[member].result
    else:
        result = unit.result

    return np.asarray(result.sensitivities[field])[rows_at(result, grid)]


def assert_sensitivities_match(unit, grid, expected, rtol):
    """Compare every field and parameter with the reference.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        A unit solved with ``eval_sens=True``.
    grid : numpy.ndarray
        Times [s].
    expected : dict
        As ``whole_solve_differences`` returns it.
    rtol : float
        Largest ``max_rel`` per field and parameter [-].
    """
    for field, reference in expected.items():
        computed = sensitivity_at(unit, field, grid)
        assert computed.shape == reference.shape, field

        for column in range(reference.shape[-1]):
            gap = max_rel(computed[..., column], reference[..., column])
            assert gap < rtol, (field, column, gap)


def sensitivity_solve(unit, grid, declare, **kwargs):
    """Solve a unit with its sensitivities.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit with its backend.
    grid : numpy.ndarray
        Output times [s].
    declare : callable
        ``declare(unit)`` returns the Parameters.
    **kwargs
        Passed to ``solve_unit``.

    Returns
    -------
    MultiPhaseVessel or ConcurrentVessel
        The unit, solved.
    """
    unit.solve_unit(time_grid=grid, verbose=False, parameters=declare(unit),
                    eval_sens=True, **kwargs)

    return unit


def jax_assimulo(options=None, **kwargs):
    """Return a JaxAssimuloBackend, skipping without JAX or Assimulo.

    Parameters
    ----------
    options : dict, optional
        CVode options; ``SENSITIVITY_OPTIONS`` by default.
    **kwargs
        Other arguments of the backend.

    Returns
    -------
    JaxAssimuloBackend
    """
    pytest.importorskip("jax")
    pytest.importorskip("assimulo")
    from PharmaPy.TracedBackends import JaxAssimuloBackend

    return JaxAssimuloBackend(
        options=dict(SENSITIVITY_OPTIONS if options is None else options),
        **kwargs)


def casadi_backend(options=None, **kwargs):
    """Return a CasadiBackend, skipping without JAX or CasADi.

    Parameters
    ----------
    options : dict, optional
        Solver options; ``SENSITIVITY_OPTIONS`` by default.
    **kwargs
        Other arguments of the backend.

    Returns
    -------
    CasadiBackend
    """
    pytest.importorskip("jax")
    pytest.importorskip("casadi")
    from PharmaPy.TracedBackends import CasadiBackend

    return CasadiBackend(
        options=dict(SENSITIVITY_OPTIONS if options is None else options),
        **kwargs)


# The backends that take exact sensitivities, by the fork's test ids.
SENSITIVITY_BACKENDS = {"jax_cvode": jax_assimulo, "casadi": casadi_backend}

needs_jax = [pytest.mark.jax, pytest.mark.assimulo]


# ---------------------------------------------------------------------
# Refused without integrating: no Assimulo, no JAX
# ---------------------------------------------------------------------

@pytest.mark.unit
@pytest.mark.parametrize("backend", [ScipyBackend, AssimuloDAEBackend,
                                     DiffeqpyBackend])
def test_backends_without_sensitivities_refuse(backend):
    unit = reactor(backend())

    with pytest.raises(NotImplementedError,
                       match="sensitivities.*JaxAssimuloBackend.*"
                             "AssimuloBackend"):
        unit.solve_unit(time_grid=REACTOR_GRID, verbose=False,
                        eval_sens=True)


@pytest.mark.unit
def test_assimulo_backend_refuses_an_event_whose_rates_jump():
    """CVODES's difference quotients would step across the switch, and no
    traced event function gives the jump: refused before the unit is
    touched, naming the event and the backend that can. The horizon ends
    before the switch, at 120 s: unrefused, a solve across it had not ended
    after five minutes."""
    unit = tank(AssimuloBackend(options=SENSITIVITY_OPTIONS))

    with pytest.raises(PharmaPyNonImplementedError,
                       match=r"tank_level.*JaxAssimuloBackend"):
        sensitivity_solve(unit, np.linspace(0.0, 60.0, 3), declare_tank)

    assert unit.elapsed_time == 0.0
    assert not unit.integrator._compiled


@pytest.mark.unit
def test_sensitivities_with_nothing_free_are_refused():
    unit = reactor(AssimuloBackend(options=SENSITIVITY_OPTIONS))
    parameters = Parameters.kinetics(unit, free=[False] * 4)

    with pytest.raises(PharmaPyValueError, match="free"):
        unit.solve_unit(time_grid=REACTOR_GRID, verbose=False,
                        parameters=parameters, eval_sens=True)


# ---------------------------------------------------------------------
# Assimulo: the carry across an event
# ---------------------------------------------------------------------

class _Threshold:
    """The event surface y - 0.5 of dy/dt = -a y, as a vessel shows it.

    A hand-written stand-in for a vessel at the Assimulo boundary:
    ``attach_assimulo_events`` asks a unit for nothing but
    ``evaluate_events`` and ``handle_event``, and a vessel cannot give the
    closed form this test needs. It verifies the hand-off from Assimulo's
    event to the carried sensitivities; the vessel cases below exercise the
    same code with real units.
    """

    def evaluate_events(self, time, states):
        """Return y - 0.5 [-]."""
        return np.array([states[0] - 0.5])

    def handle_event(self, time, indices):
        """Go on after the event."""
        return False


@pytest.mark.assimulo
@pytest.mark.parametrize("carry", [False, True])
def test_sensitivities_are_carried_across_an_event(carry):
    """dy/da of dy/dt = -a y at t = 5 is -5 exp(-5 a). CVode restarts at
    the event at y = 0.5 and, uncarried, from yS0 = 0: -0.297, not -0.410."""
    pytest.importorskip("assimulo")
    from assimulo.problem import Explicit_Problem
    from assimulo.solvers import CVode

    a = 0.5

    problem = Explicit_Problem(lambda t, y, p=None, sw=None: -p * y,
                               np.array([1.0]), t0=0.0, p0=np.array([a]),
                               sw0=[True])
    problem.rhs_sens = lambda t, y, s, p, sw=None: -p[0] * s - y[:, None]
    attach_assimulo_events(problem, _Threshold(), carry_sensitivities=carry)

    solver = CVode(problem)
    solver.sensmethod = "SIMULTANEOUS"
    solver.report_continuously = True
    solver.verbosity = 50
    solver.atol = solver.rtol = 1e-10
    solver.simulate(5.0)

    exact = -5.0 * np.exp(-5.0 * a)
    final = np.asarray(solver.p_sol)[0, -1, 0]

    if carry:
        assert final == pytest.approx(exact, rel=1e-6)
    else:
        assert final != pytest.approx(exact, rel=1e-2)


# ---------------------------------------------------------------------
# AssimuloBackend: CVODES difference quotients
# ---------------------------------------------------------------------

NUMERIC_OPTIONS = {"rtol": 1e-8, "atol": 1e-8, "maxh": 60.0}
# CVODES's difference quotients and the output states' central differences
# on a copy are good to about the square root of the tolerance.
NUMERIC_RTOL = 1e-4
# Where the outlet floor bends the rates, difference quotients that straddle
# it are good to about the square root of the tolerance only in the free
# parameter that moves the bend: against the differences, the level target's
# column came within 5.7e-3 at rtol 1e-6 and 5.1e-4 at 1e-8 (k_1's within
# 2.7e-6; JaxAssimuloBackend's within 3.9e-6).
FLOOR_NUMERIC_RTOL = 1e-3


@pytest.mark.assimulo
def test_assimulo_backend_sensitivities_match_differences():
    """The fork's test, on a 1800 s horizon with a 60 s step cap (it took
    20 s with the default 1 s cap over 3600 s): the same CSTR, all four
    kinetic parameters, solver and output fields."""
    pytest.importorskip("assimulo")
    fields = ("mass_j_liquid0", "mole_conc_liquid0", "vessel_vol")
    expected = whole_solve_differences(reactor, kinetics_only, REACTOR_GRID,
                                       fields, REFERENCE_OPTIONS)

    with pytest.warns(RuntimeWarning, match="difference quotients"):
        unit = sensitivity_solve(
            reactor(AssimuloBackend(options=NUMERIC_OPTIONS)), REACTOR_GRID,
            kinetics_only)

    assert unit.result.param_names == ["k_1", "k_2", "E_{a, 1}", "E_{a, 2}"]
    assert unit.result.sensitivities["mole_conc_liquid0"].shape == (
        np.size(unit.result.time), 5, 4)
    assert_sensitivities_match(unit, REACTOR_GRID, expected, NUMERIC_RTOL)


@pytest.mark.assimulo
def test_the_unit_keeps_its_nominal_parameters():
    """CVODES's difference quotients evaluate the model at perturbed
    parameters; the unit has to be left at the nominal ones."""
    pytest.importorskip("assimulo")

    unit = reactor(AssimuloBackend(options=NUMERIC_OPTIONS))
    parameters = Parameters.kinetics(unit)
    before = parameters.values()

    with pytest.warns(RuntimeWarning, match="difference quotients"):
        unit.solve_unit(time_grid=REACTOR_GRID, verbose=False,
                        parameters=parameters, eval_sens=True)

    assert np.array_equal(parameters.values(), before)


@pytest.mark.assimulo
def test_assimulo_backend_warns_once_per_backend():
    pytest.importorskip("assimulo")
    unit = reactor(AssimuloBackend(options=NUMERIC_OPTIONS))
    grid = np.linspace(0.0, 300.0, 3)  # [s]
    counts = []

    for _ in range(2):
        unit.reset()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            unit.solve_unit(time_grid=grid, verbose=False, eval_sens=True)

        counts.append(sum(
            issubclass(warning.category, RuntimeWarning)
            and "difference quotients" in str(warning.message)
            for warning in caught))

    assert counts == [1, 0]

    unit.integrator = AssimuloBackend(options=NUMERIC_OPTIONS)

    with pytest.warns(RuntimeWarning, match=(
            r"difference quotients.*much slower.*JaxAssimuloBackend.*"
            r"measured: about [1-9][0-9]*x on .*Install JAX")):
        unit.solve_unit(time_grid=grid, verbose=False, eval_sens=True)


@pytest.mark.assimulo
def test_assimulo_backend_carries_across_a_supersaturation_crossing():
    """Case (b): seeds dissolve, then grow; the supersaturation event is
    located between, its rates are continuous, and the sensitivities to k_g
    and k_d are carried across it. A moments balance over 120 s: on an FVM
    one over 600 s the difference quotients took minutes."""
    pytest.importorskip("assimulo")
    fields = ("mass_j_liquid0", "mu_n_solid0", "supersat")
    expected = whole_solve_differences(seeded_crystallizer, declare_seeded,
                                       SEEDED_GRID, fields,
                                       crystallizer_options(1e-12))
    unit = seeded_crystallizer(AssimuloBackend(
        options=crystallizer_options(1e-8)))

    with pytest.warns(RuntimeWarning, match="difference quotients"):
        sensitivity_solve(unit, SEEDED_GRID, declare_seeded)

    assert event_rows(unit, SEEDED_GRID).size, "no event was located"
    assert unit.result.param_names == ["k_{g}", "k_{d}"]
    assert_sensitivities_match(unit, SEEDED_GRID, expected, NUMERIC_RTOL)


@pytest.mark.assimulo
def test_assimulo_backend_carries_across_the_outlet_floor():
    """Case (c): outlet_flow_sign is located when the outlet opens."""
    pytest.importorskip("assimulo")
    fields = ("mass_j_liquid0", "vessel_vol", "outlet_vol_flow")
    expected = whole_solve_differences(floored_reactor, declare_floor,
                                       FLOOR_GRID, fields, REFERENCE_OPTIONS)

    with pytest.warns(RuntimeWarning, match="difference quotients"):
        unit = sensitivity_solve(
            floored_reactor(AssimuloBackend(options=NUMERIC_OPTIONS)),
            FLOOR_GRID, declare_floor)

    assert event_rows(unit, FLOOR_GRID).size, "no event was located"
    assert_sensitivities_match(unit, FLOOR_GRID, expected, FLOOR_NUMERIC_RTOL)


@pytest.mark.unit
def test_assimulo_backend_refuses_a_concurrent_vessel():
    """Case (d): a ConcurrentVessel gives the rates of the last point it
    evaluated again for the same time and states, and difference quotients
    change the parameters at a fixed point: ported as the fork has it, every
    sensitivity of the pair came out zero. Refused before the unit is
    touched; JaxAssimuloBackend gives them (below)."""
    unit = reactor_pair(AssimuloBackend(options=NUMERIC_OPTIONS))

    with pytest.raises(PharmaPyNonImplementedError,
                       match="ConcurrentVessel.*zero.*JaxAssimuloBackend"):
        sensitivity_solve(unit, REACTOR_GRID, kinetics_only)

    assert unit.elapsed_time == 0.0
    assert not unit.integrator._compiled


@pytest.mark.assimulo
def test_switching_sensitivities_on_and_off_continues_the_solve():
    """No reset: each solve starts where the last ended (Q6). The
    sensitivities of a solve are those of its own trajectory, from its own
    start."""
    pytest.importorskip("assimulo")
    unit = reactor(AssimuloBackend(options=NUMERIC_OPTIONS))
    parameters = Parameters.kinetics(unit)
    starts, ends = [], []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        for eval_sens in (False, True, False):
            unit.solve_unit(runtime=300.0, verbose=False,
                            parameters=parameters, eval_sens=eval_sens)
            starts.append(np.asarray(unit.result.mass_j_liquid0)[0])
            ends.append(np.asarray(unit.result.mass_j_liquid0)[-1])

            assert hasattr(unit.result, "sensitivities") == eval_sens

            if eval_sens:
                assert np.all(unit.result.sensitivities[
                    "mass_j_liquid0"][0] == 0.0)

    assert np.ravel(unit.result.time)[0] == 600.0
    # A solve starts from the vessel's phases, which hold the last state
    # converted to their own variables: equal to rounding.
    np.testing.assert_allclose(starts[1], ends[0], rtol=CONTINUATION_RTOL)
    np.testing.assert_allclose(starts[2], ends[1], rtol=CONTINUATION_RTOL)


# ---------------------------------------------------------------------
# JaxAssimuloBackend: exact sensitivities
# ---------------------------------------------------------------------

@pytest.mark.jax
@pytest.mark.assimulo
def test_backends_on_jax_without_sensitivities_refuse():
    pytest.importorskip("jax")
    from PharmaPy.TracedBackends import JaxBackend

    unit = reactor(JaxBackend())

    with pytest.raises(NotImplementedError,
                       match="sensitivities.*JaxAssimuloBackend.*"
                             "AssimuloBackend"):
        unit.solve_unit(time_grid=REACTOR_GRID, verbose=False,
                        eval_sens=True)


@pytest.mark.jax
@pytest.mark.assimulo
def test_exact_parameter_jacobian_matches_central_differences():
    pytest.importorskip("jax")
    from PharmaPy.TracedBackends import TracedModel

    unit = reactor(None)
    unit.compile_structure()
    unit.reset()
    states = np.asarray(unit.create_solver_init_states(), dtype=float)
    states = states + 0.05 * np.max(states)  # [kg], every species present
    parameters = reactor_with_level(unit)
    values = parameters.values()

    model = TracedModel(unit, 0.0, states, parameters)
    exact = model.jac_params(0.0, states)
    differences = np.empty_like(exact)

    for column in range(values.size):
        step = JACOBIAN_STEP_RATIO * abs(values[column])
        up, down = values.copy(), values.copy()
        up[column] += step
        down[column] -= step
        differences[:, column] = (model.rhs(0.0, states, up)
                                  - model.rhs(0.0, states, down)) / (2 * step)

    assert max_rel(exact, differences) < 1e-7


@pytest.mark.jax
@pytest.mark.assimulo
@pytest.mark.parametrize("backend", sorted(SENSITIVITY_BACKENDS))
def test_reactor_sensitivities_match_differences(backend):
    """Solver and output fields; the level target acts on the outlet flow
    directly, so dh/dp counts in ``outlet_vol_flow``. On JaxAssimuloBackend
    (``jax_cvode``) and on CasadiBackend's forward sensitivities."""
    fields = ("mass_j_liquid0", "mole_conc_liquid0", "vessel_vol",
              "outlet_vol_flow", "Total_m_in_vessel")
    expected = whole_solve_differences(reactor, reactor_with_level,
                                       REACTOR_GRID, fields,
                                       REFERENCE_OPTIONS)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        unit = sensitivity_solve(reactor(SENSITIVITY_BACKENDS[backend]()),
                                 REACTOR_GRID, reactor_with_level)

    assert unit.result.param_names == reactor_with_level(unit).names
    assert_sensitivities_match(unit, REACTOR_GRID, expected,
                               DIFFERENCE_RTOL)


@pytest.mark.jax
@pytest.mark.assimulo
def test_nothing_declared_means_every_kinetic_parameter():
    unit = reactor(jax_assimulo())
    unit.solve_unit(time_grid=REACTOR_GRID[:3], verbose=False,
                    eval_sens=True)

    names = ["k_1", "k_2", "E_{a, 1}", "E_{a, 2}"]
    assert unit.result.param_names == names
    assert unit.integrator.parameters.names == names


@pytest.mark.jax
@pytest.mark.assimulo
def test_crystallizer_sensitivities_match_differences():
    """The fork's FVM test, reshaped: its fixture took 141 s, with four free
    parameters over 1200 s and references from numeric solves. Here two
    free parameters (k_g, g) over 600 s, and the references are whole plain
    solves on one compiled model at 1e-11 (numeric ones take 15 s each).
    Solver states (liquid masses, the distribution) and output states
    (supersaturation, moments)."""
    fields = ("mass_j_liquid0", "distrib_solid0", "supersat", "mu_n")
    expected = whole_solve_differences(
        crystallizer, declare_crystallizer, CRYST_GRID, fields,
        crystallizer_options(1e-11), backend=type(jax_assimulo()))

    unit = crystallizer(jax_assimulo(crystallizer_options(1e-10)))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sensitivity_solve(unit, CRYST_GRID, declare_crystallizer)

    assert unit.result.param_names == ["k_{g}", "g"]
    # The differences, not the sensitivities, set this: numeric references
    # at 1e-10 made them good to 1.1e-3, at 1e-11 to 1.1e-4.
    assert_sensitivities_match(unit, CRYST_GRID, expected, 5e-4)


@pytest.mark.jax
@pytest.mark.assimulo
def test_new_parameters_between_sensitivity_solves_need_no_new_trace():
    """New values go into CVODES's p, scales and start sensitivities at
    every solve: the second solve equals a fresh unit's bit for bit."""
    unit = sensitivity_solve(reactor(jax_assimulo()), REACTOR_GRID,
                             kinetics_only)
    model = unit.integrator.model
    parameters = unit.integrator.parameters
    parameters.assign(parameters.values() * 1.2)
    unit.reset()
    unit.solve_unit(time_grid=REACTOR_GRID, verbose=False,
                    parameters=parameters, eval_sens=True)

    fresh = reactor(jax_assimulo())
    fresh_parameters = Parameters.kinetics(fresh)
    fresh_parameters.assign(parameters.values())
    fresh.solve_unit(time_grid=REACTOR_GRID, verbose=False,
                     parameters=fresh_parameters, eval_sens=True)

    assert unit.integrator.model is model and model.traces == 1
    assert unit.integrator.compilations == 1

    for field in ("mass_j_liquid0", "mole_conc_liquid0"):
        np.testing.assert_array_equal(unit.result.sensitivities[field],
                                      fresh.result.sensitivities[field])


@pytest.mark.jax
@pytest.mark.assimulo
def test_a_concurrent_vessel_gives_each_member_its_sensitivities():
    fields = ("R01.mass_j_liquid0", "R02.mass_j_liquid0")

    def declare(unit):
        """Declare both members' kinetics, R01's k_1 and k_2 free."""
        parameters = Parameters.kinetics(unit)
        parameters.free = [True, True] + [False] * 6  # R01's k_1, k_2

        return parameters

    expected = whole_solve_differences(reactor_pair, declare, REACTOR_GRID,
                                       fields, REFERENCE_OPTIONS)
    unit = reactor_pair(jax_assimulo())

    with pytest.warns(RuntimeWarning, match="output states"):
        sensitivity_solve(unit, REACTOR_GRID, declare)

    assert_sensitivities_match(unit, REACTOR_GRID, expected, DIFFERENCE_RTOL)
    assert unit.result.sensitivities["R02"] is (
        unit.members["R02"].result.sensitivities)


@pytest.mark.jax
@pytest.mark.assimulo
def test_qmom_gives_solver_state_sensitivities_only():
    """QMOM's output states do not trace yet (#603)."""
    unit = seeded_crystallizer(jax_assimulo(crystallizer_options(1e-8)),
                               form="qmom")

    with pytest.warns(RuntimeWarning, match="output states.*603"):
        sensitivity_solve(unit, SEEDED_GRID, declare_seeded)

    collection = unit.solver_state_collection
    assert set(unit.result.sensitivities) == {
        collection.format_key(key) for key in collection.keys}


@pytest.mark.jax
@pytest.mark.assimulo
def test_switching_sensitivities_compiles_nothing_and_continues():
    """Q6: eval_sens off, on, off, then another free mask: one compilation,
    and each solve starts where the last ended."""
    unit = reactor(jax_assimulo())
    parameters = Parameters.kinetics(unit)
    starts, ends = [], []

    for eval_sens in (False, True, False):
        unit.solve_unit(runtime=300.0, verbose=False, parameters=parameters,
                        eval_sens=eval_sens)
        starts.append(np.asarray(unit.result.mass_j_liquid0)[0])
        ends.append(np.asarray(unit.result.mass_j_liquid0)[-1])

        assert hasattr(unit.result, "sensitivities") == eval_sens

    # A solve starts from the vessel's phases, which hold the last state
    # converted to their own variables: equal to rounding.
    np.testing.assert_allclose(starts[1], ends[0], rtol=CONTINUATION_RTOL)
    np.testing.assert_allclose(starts[2], ends[1], rtol=CONTINUATION_RTOL)

    parameters.free = [True, False, True, False]
    unit.solve_unit(runtime=300.0, verbose=False, eval_sens=True)

    assert unit.result.param_names == ["k_1", "E_{a, 1}"]
    assert unit.result.sensitivities["mass_j_liquid0"].shape[-1] == 2
    assert np.ravel(unit.result.time)[0] == 900.0
    assert unit.integrator.compilations == 1


@pytest.mark.jax
@pytest.mark.assimulo
def test_a_stale_compiled_replay_is_found_and_rebuilt():
    """A9: with ``check_undeclared=False`` an undeclared change goes
    unnoticed by the right-hand side, by the user's choice. The compiled
    replay of the output states still compares its values with the
    numeric replay, warns and is rebuilt."""
    unit = reactor(jax_assimulo(check_undeclared=False))
    sensitivity_solve(unit, REACTOR_GRID[:3], kinetics_only)
    outputs = unit.integrator.outputs

    feed = unit.inlet_connections[0].stream.Phases[0]
    feed.updatePhase(vol_flow=2 * FEED_FLOW)  # [m**3/s], undeclared
    unit.reset()

    with pytest.warns(RuntimeWarning, match="output states.*compiled again"):
        sensitivity_solve(unit, REACTOR_GRID[:3], kinetics_only)

    assert unit.integrator.outputs is not outputs
    assert unit.integrator.compilations == 1


# ---------------------------------------------------------------------
# JaxAssimuloBackend: events
# ---------------------------------------------------------------------

def event_rows(unit, grid):
    """Return the rows of a result that are not on the grid.

    Parameters
    ----------
    unit : MultiPhaseVessel
        A solved unit.
    grid : numpy.ndarray
        Times asked for [s].

    Returns
    -------
    numpy.ndarray
        Row indices of the located events, each reported more than once.
    """
    time = np.ravel(unit.result.time)  # [s]

    return np.flatnonzero(~np.isin(time, grid))


@pytest.mark.jax
@pytest.mark.assimulo
def test_an_inert_tank_jumps_by_its_closed_form():
    """Before the outlet opens nothing depends on the target; at the event
    dtau/dtarget = 1 / F, and the masses jump by (f- - f+) / F = rho w_j:
    the volume follows the target one to one after the event."""
    unit = tank(jax_assimulo(), inert=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sensitivity_solve(unit, TANK_GRID, declare_tank)

    result = unit.result
    time = np.ravel(result.time)  # [s]
    rows = rows_at(result, TANK_GRID)
    # The outlet opens at (TANK_TARGET - VOLUME) / FEED_FLOW = 120 s.
    before = [row for row in rows if time[row] < 110.0]
    after = [row for row in rows if time[row] > 150.0]
    density_fractions = (np.asarray(result.mass_j_liquid0)[0]
                         / VOLUME)  # [kg/m**3], rho w_j at the start

    volume = np.asarray(result.sensitivities["vessel_vol"])[..., 0]
    masses = np.asarray(result.sensitivities["mass_j_liquid0"])[..., 0]

    assert event_rows(unit, TANK_GRID).size
    np.testing.assert_array_equal(volume[before], 0.0)
    np.testing.assert_array_equal(masses[before], 0.0)
    np.testing.assert_allclose(volume[after], 1.0, rtol=1e-8)
    np.testing.assert_allclose(masses[after],
                               np.tile(density_fractions, (len(after), 1)),
                               rtol=1e-8, atol=1e-8 * density_fractions.max())


@pytest.mark.jax
@pytest.mark.assimulo
def test_a_reacting_tank_matches_whole_solve_differences():
    """The density drifts as the reaction proceeds, so d(volume)/d(target)
    after the event is not 1 (some 0.998 here; 0.972 on the fork's tank over
    1800 s); k_1 moves the event time too. Without the jump it would be 0,
    as the fork gave."""
    fields = ("mass_j_liquid0", "vessel_vol", "mole_conc_liquid0")
    expected = whole_solve_differences(tank, declare_tank, TANK_GRID, fields,
                                       REFERENCE_OPTIONS)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        unit = sensitivity_solve(tank(jax_assimulo()), TANK_GRID,
                                 declare_tank)

    assert event_rows(unit, TANK_GRID).size
    after = sensitivity_at(unit, "vessel_vol", TANK_GRID)[-1, 0]
    assert 0.9 < after < 1.0 - 1e-4
    assert_sensitivities_match(unit, TANK_GRID, expected, DIFFERENCE_RTOL)


def rates_across(model, time, states, position, shift):
    """Evaluate the compiled rates on both sides of an event surface.

    Parameters
    ----------
    model : TracedModel
        The compiled model of the solve.
    time : float
        Time of the located event [s].
    states : numpy.ndarray
        Solver states there.
    position : int or None
        Position of the declared number that sets where the surface lies,
        moved by ``shift`` of itself; None moves the time by ``shift``
        seconds instead.
    shift : float
        Relative move of the number [-], or the move in time [s].

    Returns
    -------
    numpy.ndarray
        The rates on one side minus those on the other, in each state's
        units per second.
    """
    sides = []

    for sign in (1.0, -1.0):
        if position is None:
            sides.append(model.rhs(time + sign * shift, states))
        else:
            moved = model.parameter_values.copy()
            moved[position] *= 1.0 + sign * shift
            sides.append(model.rhs(time, states, moved))

    return sides[0] - sides[1]


@pytest.mark.jax
@pytest.mark.assimulo
@pytest.mark.parametrize("case", ["floor", "crystallizer", "tank"])
def test_the_rates_are_continuous_where_declared(case):
    """At the located crossing, the surface is moved by far more than the
    root's error and far less than anything else changes: by 1e-13 of the
    level target, or by 1e-9 s of the cooling profile. The rates then agree
    to 1e-9 of their size along the solve at an event declared
    ``continuous_rates``, and differ by about their size at tank_level,
    which shows that the check can see a jump."""
    if case == "floor":
        unit = floored_reactor(jax_assimulo())
        grid, declare, position, shift = FLOOR_GRID, declare_floor, 4, 1e-13
    elif case == "crystallizer":
        unit = seeded_crystallizer(jax_assimulo(crystallizer_options(1e-8)))
        grid, declare, position, shift = (SEEDED_GRID, declare_seeded, None,
                                          1e-9)
    else:
        unit = tank(jax_assimulo())
        grid, declare, position, shift = TANK_GRID, declare_tank, 0, 1e-13

    time, states = unit.solve_unit(time_grid=grid, verbose=False,
                                   parameters=declare(unit), eval_sens=True)
    model = unit.integrator.model
    row = event_rows(unit, grid)[0]

    jump = rates_across(model, time[row], states[row], position, shift)
    size = max(np.max(np.abs(model.rhs(when, at)))
               for when, at in zip(time, states))  # [state units/s]
    gap = np.max(np.abs(jump)) / size  # [-]

    if case == "tank":
        assert gap > 0.1
    else:
        assert gap < 1e-9


@pytest.mark.jax
@pytest.mark.assimulo
def test_simultaneous_jumps_are_refused():
    unit = tank(jax_assimulo(), inert=True)
    unit.state_event_list = [StateEvent(
        name="same_level",
        function=lambda time, state, vessel: (
            xp.as_float(vessel.Phases.vol)
            - vessel.controller.target_volume))]

    with pytest.raises(PharmaPyNonImplementedError,
                       match=r"tank_level.*same_level.*at once"):
        sensitivity_solve(unit, TANK_GRID, declare_tank)


@pytest.mark.jax
@pytest.mark.assimulo
def test_a_crossing_without_a_slope_is_refused():
    """A switch in time written as a step has no derivative: the event time
    cannot move with the parameters, so the jump is undefined."""
    unit = reactor(jax_assimulo())
    unit.state_event_list = [StateEvent(
        name="step_at_100_s",
        function=lambda time, state, vessel: xp.where(time < 100.0, -1.0,
                                                      1.0))]

    with pytest.raises(PharmaPyNonImplementedError,
                       match=r"step_at_100_s.*crosses.*continuous_rates"):
        sensitivity_solve(unit, REACTOR_GRID, kinetics_only)


def switch_at_100_s(time):
    """Return -1 before 100 s and 1 after, as plain Python.

    Parameters
    ----------
    time : float
        Time [s].

    Returns
    -------
    float
        A trace cannot follow the ``if``.
    """
    return 1.0 if time >= 100.0 else -1.0


@pytest.mark.jax
@pytest.mark.assimulo
def test_a_jump_on_an_untraceable_function_of_time_is_refused():
    """A7: the event time's derivative needs dg/dt, which a function of
    time evaluated outside the compiled function does not give."""
    unit = reactor(jax_assimulo())
    unit.state_event_list = [StateEvent(
        name="profile_switch",
        function=lambda time, state, vessel: xp.of_time(switch_at_100_s,
                                                        time))]

    with pytest.raises(PharmaPyNonImplementedError,
                       match=r"profile_switch.*function of time"):
        sensitivity_solve(unit, REACTOR_GRID, kinetics_only)


@pytest.mark.jax
@pytest.mark.assimulo
def test_a_jump_inside_a_concurrent_vessel_is_refused():
    """A6: refused before anything is compiled or integrated."""
    unit = reactor_pair(jax_assimulo())
    unit.members["R02"].state_event_list = [StateEvent(
        name="half_full",
        function=lambda time, state, vessel: (
            xp.as_float(vessel.Phases.vol) - 0.5 * VOLUME))]

    with pytest.raises(PharmaPyNonImplementedError,
                       match=r"half_full.*ConcurrentVessel"):
        sensitivity_solve(unit, REACTOR_GRID, kinetics_only)

    assert unit.integrator.model is None
    assert unit.elapsed_time == 0.0


class StagedReactor(ContinuousReactor):
    """A reactor that moves its level target at every event."""

    def handle_event(self, time, event_indices):
        """Raise the target by 1 %, and go on."""
        self.controller.target_volume *= 1.01

        return False


@pytest.mark.jax
@pytest.mark.assimulo
def test_an_event_handler_of_its_own_is_refused():
    """A5: a handler may change a free parameter in the middle of a solve,
    where CVODES keeps its own copy of the parameters."""
    pytest.importorskip("jax")
    unit = StagedReactor(
        isothermal=True,
        controller=ContinuousVesselController(lambda time: TEMP_RXN,
                                              target_volume=VOLUME))
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP_RXN, mole_conc=CHARGE,
                              vol=VOLUME, name_solv="solvent")
    unit.RxnKinetics = RxnKinetics(path=DATA_PATH, rxn_list=RXNS,
                                   k_params=K_VALS, ea_params=EA_VALS)
    unit.Inlet = reaction_feed()
    unit.integrator = jax_assimulo(allow_hidden_state=True)

    with pytest.raises(PharmaPyNonImplementedError,
                       match=r"StagedReactor.handle_event.*sensitivities"):
        sensitivity_solve(unit, REACTOR_GRID, reactor_with_level)


# ---------------------------------------------------------------------
# CasadiBackend: CasADi's forward sensitivities
# ---------------------------------------------------------------------

# Agreement of CasadiBackend's and JaxAssimuloBackend's sensitivities [-]:
# two integrators that share nothing but the compiled model, each to its own
# tolerance; the fork's bound. Measured 2.7e-9 on the reactor at 1e-10 and
# 1.7e-7 on the FVM crystallizer at 1e-8.
AGREEMENT_RTOL = 1e-6
# A traceable temperature ramp, so that the rates depend on the time [K/s].
RAMP_RATE = 0.01
# One absolute tolerance per species mass of the reactor [kg], A to the
# solvent: CasADi integrates each state divided by its tolerance over the
# largest (``_CasadiIntegrator._solver_settings``), 1 down to 1e-4 here.
ATOL_PER_STATE = 1e-10 * np.logspace(0.0, -4.0, 5)


@pytest.mark.jax
@pytest.mark.assimulo
@pytest.mark.parametrize("form", ["reactor", "crystallizer"])
def test_casadi_and_cvode_sensitivities_agree(form):
    """Two integrators that share nothing but the compiled model: CVODES
    under Assimulo with the exact sensitivity right-hand side, and CasADi's
    own forward sensitivities on the exact first and second derivatives.
    The same fields on both, and solver and output states alike agree, so
    the output states' sensitivities on CasADi are those of the compiled
    replay. The fork's test is the reactor's; the FVM crystallizer is
    solved at 1e-8, where 1e-10 took 40 s on CasADi. Its total mass and
    volume are left out: they hold in a batch, so their sensitivities are
    rounding, some 1e-5 of nothing apart."""
    if form == "reactor":
        build, declare, grid = reactor, reactor_with_level, REACTOR_GRID
        options = SENSITIVITY_OPTIONS
        fields = ("mass_j_liquid0", "mole_conc_liquid0", "vessel_vol",
                  "outlet_vol_flow", "Total_m_in_vessel")
    else:
        build, declare, grid = (crystallizer, declare_crystallizer,
                                CRYST_GRID)
        options = crystallizer_options(1e-8)
        fields = ("mass_j_liquid0", "distrib_solid0", "supersat", "mu_n")

    solved = {}

    for name, backend in (("cvode", jax_assimulo),
                          ("casadi", casadi_backend)):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            solved[name] = sensitivity_solve(build(backend(options)), grid,
                                             declare)

    cvode, casadi = solved["cvode"], solved["casadi"]

    assert casadi.result.param_names == cvode.result.param_names
    assert set(casadi.result.sensitivities) == set(
        cvode.result.sensitivities)

    for field in fields:
        reference = sensitivity_at(cvode, field, grid)
        computed = sensitivity_at(casadi, field, grid)

        for column in range(reference.shape[-1]):
            gap = max_rel(computed[..., column], reference[..., column])
            assert gap < AGREEMENT_RTOL, (field, column, gap)


@pytest.mark.jax
@pytest.mark.assimulo
def test_casadi_sensitivities_of_scaled_states_are_unscaled():
    """With a tolerance per state CasADi integrates scaled states, and so
    differentiates those; multiplied back by each state's scale, they agree
    with JaxAssimuloBackend's under the same tolerances."""
    options = dict(SENSITIVITY_OPTIONS, atol=ATOL_PER_STATE)
    grid = REACTOR_GRID[:3]  # [s]
    solved = [sensitivity_solve(reactor(backend(options)), grid,
                                kinetics_only)
              for backend in (jax_assimulo, casadi_backend)]

    assert not np.all(solved[1].integrator._scales == 1.0)

    for field in ("mass_j_liquid0", "mole_conc_liquid0", "vessel_vol"):
        reference, computed = (sensitivity_at(unit, field, grid)
                               for unit in solved)
        assert max_rel(computed, reference) < AGREEMENT_RTOL, field


@pytest.mark.jax
@pytest.mark.assimulo
def test_casadi_gives_a_concurrent_vessel_each_members_sensitivities():
    """The members' solver states of 6a's pair, against JaxAssimuloBackend,
    with the same warning that the output states get none."""
    def declare(unit):
        """Declare both members' kinetics, R01's k_1 and k_2 free."""
        parameters = Parameters.kinetics(unit)
        parameters.free = [True, True] + [False] * 6  # R01's k_1, k_2

        return parameters

    solved = {}

    for name, backend in (("cvode", jax_assimulo),
                          ("casadi", casadi_backend)):
        unit = reactor_pair(backend())

        with pytest.warns(RuntimeWarning, match="output states"):
            solved[name] = sensitivity_solve(unit, REACTOR_GRID, declare)

    for field in ("R01.mass_j_liquid0", "R02.mass_j_liquid0"):
        reference = sensitivity_at(solved["cvode"], field, REACTOR_GRID)
        computed = sensitivity_at(solved["casadi"], field, REACTOR_GRID)
        assert max_rel(computed, reference) < AGREEMENT_RTOL, field

    unit = solved["casadi"]
    assert unit.result.sensitivities["R02"] is (
        unit.members["R02"].result.sensitivities)


@pytest.mark.jax
def test_casadi_new_values_compile_nothing_over_twenty_solves():
    """New values reach CasADi as its input p: twenty sensitivity solves,
    one compilation and one sensitivity integrator, and the last solve
    equals a fresh unit's at its values bit for bit."""
    unit = reactor(casadi_backend())
    parameters = Parameters.kinetics(unit)
    nominal = parameters.values()
    grid = REACTOR_GRID[:3]  # [s]

    for step in range(20):
        parameters.assign(nominal * (1.0 + 0.01 * step))
        unit.reset()
        unit.solve_unit(time_grid=grid, verbose=False, parameters=parameters,
                        eval_sens=True)

        if step == 0:
            model = unit.integrator.model
            built = unit.integrator._built_sensitivities["sensitivities"]

    assert unit.integrator.compilations == 1
    assert unit.integrator.model is model and model.traces == 1
    assert unit.integrator._built_sensitivities["sensitivities"] is built

    fresh = reactor(casadi_backend())
    fresh_parameters = Parameters.kinetics(fresh)
    fresh_parameters.assign(parameters.values())
    fresh.solve_unit(time_grid=grid, verbose=False,
                     parameters=fresh_parameters, eval_sens=True)

    for field in ("mass_j_liquid0", "mole_conc_liquid0", "vessel_vol"):
        np.testing.assert_array_equal(unit.result.sensitivities[field],
                                      fresh.result.sensitivities[field])


@pytest.mark.jax
def test_casadi_switches_sensitivities_without_compiling_and_continues():
    """Q6 on CasADi: eval_sens off, on, off, then another free mask. One
    compilation, each solve starts where the last ended, and the plain
    solves keep the plain integrator: the sensitivity one is another."""
    unit = reactor(casadi_backend())
    parameters = Parameters.kinetics(unit)
    starts, ends, plain = [], [], []

    for eval_sens in (False, True, False):
        unit.solve_unit(runtime=300.0, verbose=False, parameters=parameters,
                        eval_sens=eval_sens)
        starts.append(np.asarray(unit.result.mass_j_liquid0)[0])
        ends.append(np.asarray(unit.result.mass_j_liquid0)[-1])

        assert hasattr(unit.result, "sensitivities") == eval_sens

        if not eval_sens:
            plain.append(unit.integrator._built["integrator"])

    np.testing.assert_allclose(starts[1], ends[0], rtol=CONTINUATION_RTOL)
    np.testing.assert_allclose(starts[2], ends[1], rtol=CONTINUATION_RTOL)
    assert plain[0] is plain[1]
    assert unit.integrator._built_sensitivities["integrator"] is not plain[0]

    parameters.free = [True, False, True, False]
    unit.solve_unit(runtime=300.0, verbose=False, eval_sens=True)

    assert unit.result.param_names == ["k_1", "E_{a, 1}"]
    assert unit.result.sensitivities["mass_j_liquid0"].shape[-1] == 2
    assert np.ravel(unit.result.time)[0] == 900.0
    assert unit.integrator.compilations == 1


@pytest.mark.jax
def test_casadi_takes_no_second_derivatives_by_default():
    """The default leaves Sundials' second-order correction out of the
    Newton matrix of CasADi's sensitivity equations, as CVODES does under
    JaxAssimuloBackend: CasADi never asks the Jacobian callback for second
    derivatives, and nothing warns. The agreement tests above run on this
    default."""
    unit = reactor(casadi_backend())

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sensitivity_solve(unit, REACTOR_GRID[:3], kinetics_only)

    model = unit.integrator.model
    assert model.counts["jac"] > 0
    assert model.counts["second"] == 0


@pytest.mark.jax
@pytest.mark.assimulo
def test_the_second_order_correction_is_an_opt_in_that_warns_once():
    """``second_order_correction=True`` puts the exact second derivatives
    into the Newton matrix: CasADi asks them of the Jacobian callback, the
    sensitivities are JaxAssimuloBackend's, and the backend says once, at
    its first sensitivity solve, that it is usually slower."""
    grid = REACTOR_GRID[:3]  # [s]
    unit = reactor(casadi_backend(dict(SENSITIVITY_OPTIONS,
                                       second_order_correction=True)))

    with pytest.warns(RuntimeWarning, match=(
            r"second_order_correction=True.*not the sensitivities.*"
            r"slower.*measured.*set it False")):
        sensitivity_solve(unit, grid, reactor_with_level)

    assert unit.integrator.model.counts["second"] > 0
    reference = sensitivity_solve(reactor(jax_assimulo()), grid,
                                  reactor_with_level)

    for field in ("mass_j_liquid0", "vessel_vol", "outlet_vol_flow"):
        assert max_rel(sensitivity_at(unit, field, grid),
                       sensitivity_at(reference, field, grid)) < (
            AGREEMENT_RTOL), field

    unit.reset()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sensitivity_solve(unit, grid, reactor_with_level)

    assert not [warning for warning in caught
                if "second_order_correction" in str(warning.message)]


@pytest.mark.jax
def test_the_second_order_correction_changes_no_plain_solve():
    """The option reaches the plain integrator as given, where it does
    nothing: there are no sensitivities to correct. Bit for bit, and no
    warning."""
    solved = []

    for extra in ({}, {"second_order_correction": True}):
        unit = reactor(casadi_backend(dict(SENSITIVITY_OPTIONS, **extra)))

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            solved.append(unit.solve_unit(time_grid=REACTOR_GRID[:3],
                                          verbose=False))

    np.testing.assert_array_equal(solved[0][1], solved[1][1])


@pytest.mark.jax
def test_casadi_refuses_an_event_whose_rates_jump():
    """CasADi steps through events: the jump of the sensitivities at the
    tank's switch would be left out. Refused before the unit is touched,
    naming the event and the backend that applies the jump."""
    unit = tank(casadi_backend())

    with pytest.raises(PharmaPyNonImplementedError,
                       match=r"steps through.*\['tank_level'\].*"
                             r"JaxAssimuloBackend"):
        sensitivity_solve(unit, TANK_GRID, declare_tank)

    assert unit.integrator.model is None
    assert unit.elapsed_time == 0.0


@pytest.mark.jax
def test_casadi_refuses_algebraic_states():
    """The tear states of an algebraic recycle are solved by IDAS, whose
    sensitivities are not taken. Refused before anything is compiled."""
    pytest.importorskip("jax")
    import test_traced_right_hand_side as forms

    unit = forms.reactor_pair(recycle=True)
    unit.integrator = casadi_backend()

    with pytest.raises(PharmaPyNonImplementedError,
                       match=r"differential states only.*algebraic.*IDAS"):
        sensitivity_solve(unit, REACTOR_GRID, kinetics_only)

    assert unit.integrator.model is None


@pytest.mark.jax
def test_casadi_refuses_sensitivities_with_nothing_free():
    unit = reactor(casadi_backend())
    parameters = Parameters.kinetics(unit, free=[False] * 4)

    with pytest.raises(PharmaPyValueError, match="free"):
        unit.solve_unit(time_grid=REACTOR_GRID, verbose=False,
                        parameters=parameters, eval_sens=True)

    assert unit.integrator.model is None


def ramped_reactor(integrator):
    """Build the CSTR on a temperature ramp a trace can follow.

    Parameters
    ----------
    integrator : IntegratorBackend or None
        Backend to solve it.

    Returns
    -------
    ContinuousReactor
        Its temperature rises at ``RAMP_RATE`` from ``TEMP_RXN``, so its
        rates depend on the time.
    """
    return reactor(integrator, controller=ContinuousVesselController(
        lambda time: TEMP_RXN + RAMP_RATE * time, target_volume=VOLUME))


@pytest.mark.jax
def test_casadi_second_derivatives_are_the_jacobians_derivatives():
    """What CasADi's sensitivity Newton matrix asks of the Jacobian
    callback, its forward derivatives, taken through CasADi itself, against
    central differences of ``model.jac``, ``model.jac_params`` and
    ``model.jac_time`` along the same direction of time, states and free
    parameters; and the callback's first derivatives against those."""
    casadi = pytest.importorskip("casadi")
    pytest.importorskip("jax")
    from PharmaPy.TracedBackends import TracedModel

    unit = ramped_reactor(None)
    unit.compile_structure()
    unit.reset()
    states = np.asarray(unit.create_solver_init_states(), dtype=float)
    states = states + 0.05 * np.max(states)  # [kg], every species present
    parameters = reactor_with_level(unit)
    parameters.free = [True, False, False, True, True]  # k_1, E_2, level
    free = parameters.free_index
    model = TracedModel(unit, 0.0, states, parameters)
    function = model.casadi_function(free_index=free)

    time = casadi.MX.sym("t")
    x = casadi.MX.sym("x", states.size)
    p = casadi.MX.sym("p", free.size)
    rates = function(time, x, p)
    blocks = [casadi.jacobian(rates, argument) for argument in (time, x, p)]
    seed = casadi.MX.sym("seed", 1 + states.size + free.size)
    second = casadi.jtimes(casadi.vertcat(*map(casadi.vec, blocks)),
                           casadi.vertcat(time, x, p), seed)
    evaluate = casadi.Function("second", [time, x, p, seed],
                               blocks + [second])

    when = 30.0  # [s]
    values = parameters.free_values()
    # An asymmetric direction: every state and free parameter moves by its
    # own share of itself, the time by 1 s per unit.
    moves = np.linspace(0.3, -0.2, 1 + states.size + free.size)
    direction = moves * np.concatenate(([1.0], states, values))
    *first, derivative = (np.asarray(block.full()) for block in
                          evaluate(when, states, values, direction))

    def jacobians(shift):
        """Return the three blocks, stacked, ``shift`` along the direction."""
        moved = model.parameter_values.copy()
        moved[free] += shift * direction[1 + states.size:]
        at = (when + shift * direction[0],
              states + shift * direction[1:1 + states.size], moved)

        return np.concatenate([model.jac_time(*at).ravel(order="F"),
                               model.jac(*at).ravel(order="F"),
                               model.jac_params(*at)[:, free].ravel(
                                   order="F")])

    expected = (jacobians(JACOBIAN_STEP_RATIO)
                - jacobians(-JACOBIAN_STEP_RATIO)) / (2 * JACOBIAN_STEP_RATIO)

    np.testing.assert_array_equal(first[0].ravel(),
                                  model.jac_time(when, states))
    np.testing.assert_array_equal(first[1], model.jac(when, states))
    np.testing.assert_array_equal(first[2],
                                  model.jac_params(when, states)[:, free])
    assert np.any(first[0] != 0)
    assert max_rel(derivative.ravel(), expected) < 1e-7
    assert model.counts["second"] > 0 and model.patched_directions == 0


@pytest.mark.jax
def test_non_finite_second_derivatives_are_central_differences():
    """A square root of B in a custom rate law, with B at zero, has an
    infinite slope there (``jac`` patches that column); JAX's derivative
    of the Jacobian along a direction that leaves B alone is 0 times
    infinity in that column. Those entries are central differences of the
    patched Jacobian, the direction is counted, and every entry agrees with
    central differences of ``model.jac`` taken here."""
    pytest.importorskip("jax")
    import test_traced_right_hand_side as forms
    from PharmaPy.TracedBackends import TracedModel

    unit = forms.reactor_without_b()
    time, states = forms.start(unit)
    model = TracedModel(unit, time, states, Parameters.kinetics(unit))
    direction = np.zeros_like(states)
    direction[0] = 0.01 * states[0]  # [kg] of A per unit; B stays at zero

    derivative = model.jac_tangents(
        time, states, np.zeros(1), direction[:, None],
        np.zeros((1, model.parameter_values.size)),
        blocks=("states",))["states"][..., 0]

    step = 1e-4  # [-] of the direction; the Jacobian is linear in A here
    expected = (model.jac(time, states + step * direction)
                - model.jac(time, states - step * direction)) / (2 * step)

    assert model.patched_directions == 1
    assert np.isfinite(derivative).all()
    assert max_rel(derivative, expected) < 1e-7


@pytest.mark.jax
def test_second_derivatives_along_the_time_need_a_traceable_profile():
    """JAX cannot differentiate a function of time it evaluates outside the
    compiled function, so a direction that moves the time is refused there;
    one that does not is taken exactly."""
    pytest.importorskip("jax")
    from PharmaPy.TracedBackends import TracedModel

    unit = reactor(None, controller=ContinuousVesselController(
        cooling, target_volume=VOLUME))
    unit.compile_structure()
    unit.reset()
    states = np.asarray(unit.create_solver_init_states(), dtype=float)
    model = TracedModel(unit, 0.0, states, Parameters.kinetics(unit))
    no_parameters = np.zeros((1, model.parameter_values.size))

    with pytest.raises(PharmaPyNonImplementedError, match="along the time"):
        model.jac_tangents(0.0, states, np.ones(1), np.zeros((states.size, 1)),
                           no_parameters)

    moved = model.jac_tangents(0.0, states, np.zeros(1), states[:, None],
                               no_parameters, blocks=("states",))
    assert np.isfinite(moved["states"]).all()
