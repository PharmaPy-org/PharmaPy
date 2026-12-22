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

Lanes: the refusals that need neither Assimulo nor JAX are ``unit``; the
``AssimuloBackend`` cases are ``assimulo``; the ``JaxAssimuloBackend`` cases
are ``jax`` and ``assimulo``. Builders follow
``tests/test_traced_right_hand_side.py``, without importing it, which needs
JAX; the FVM crystallizer is the fork's, with its milder nucleation. Each
case takes a few seconds, the FVM crystallizer about 13 s: horizons are
short, and whole-solve references are few.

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
    from PharmaPy.TracedBackends import CasadiBackend, JaxBackend

    backends = [JaxBackend]

    try:
        import casadi  # noqa: F401
        backends.append(CasadiBackend)
    except ImportError:
        pass

    for backend in backends:
        unit = reactor(backend())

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
def test_reactor_sensitivities_match_differences():
    """Solver and output fields; the level target acts on the outlet flow
    directly, so dh/dp counts in ``outlet_vol_flow``."""
    fields = ("mass_j_liquid0", "mole_conc_liquid0", "vessel_vol",
              "outlet_vol_flow", "Total_m_in_vessel")
    expected = whole_solve_differences(reactor, reactor_with_level,
                                       REACTOR_GRID, fields,
                                       REFERENCE_OPTIONS)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        unit = sensitivity_solve(reactor(jax_assimulo()), REACTOR_GRID,
                                 reactor_with_level)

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
