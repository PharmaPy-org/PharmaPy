"""Reactive crystallizers (PharmaPy.Reactive_Crystallizers).

Scope: the batch, semibatch and continuous reactive crystallizers, each a
refactored reactor and a refactored crystallizer at once.

- Each form is a reactor and a crystallizer: both convenience initializers,
  the crystallizer's dilution and solver configuration, the continuous one's
  default level controller.
- Its right-hand side is exactly that of the crystallizer with a
  ReactionMechanism added by hand, the construction the classes replace,
  whichever kinetics is set first, with and without crystals present.
- A continuous one integrates: the fed B reacts with the charged A into C,
  which crystallizes.

Expected values: the hand-built crystallizer's right-hand side at the same
states. Fixtures: A + B --> C in the solvent of
``tests/Flowsheet/data/compound_database.json``, with C crystallizing on the
case-study kinetics of ``tests/Flowsheet/test_flowsheet_refactored.py``. The
right-hand-side tests are unit tests; the run is an integration test on the
SciPy backend, without Assimulo.

Units: vol [m**3], vol_flow [m**3/s], mass_conc [kg/m**3], temp [K],
time [s], x_grid [um].
"""

import os

import numpy as np
import pytest

from PharmaPy.Crystallizers_Refactored import (BatchCrystallizer,
                                               ContinuousCrystallizer,
                                               SemiBatchCrystallizer,
                                               _BaseCrystallizer)
from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Kinetics import CrystKinetics, RxnKinetics
from PharmaPy.Mechanisms import OneDFVMMechanism, ReactionMechanism
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ProcessControl_Refactored import (ContinuousVesselController,
                                                DefaultContinuousVesselVolume,
                                                SimpleTemperatureController)
from PharmaPy.Reactive_Crystallizers import (BatchReactiveCrystallizer,
                                             ContinuousReactiveCrystallizer,
                                             SemiBatchReactiveCrystallizer)
from PharmaPy.Reactors_Refactored import _BaseReactor
from PharmaPy.Streams_Refactored import LiquidStream

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

VOLUME = 0.06  # [m**3]
FEED_VOLFLOW = 1e-5  # [m**3/s]

# A + B --> C, second order overall.
RXN = ['A + B --> C']
K_RXN = np.array([5e-2])  # [L/(mol s)]
EA_RXN = np.array([1e4])  # [J/mol]
CONC_AB = np.array([60.0, 60.0, 0.0, 0.0, 0.0])  # [kg/m**3], reactants only
FEED_B = np.array([0.0, 80.0, 0.0, 0.0, 0.0])  # [kg/m**3]

# The case-study crystallization of C.
# [kg/m**3], [kg/(m**3 K)], [kg/(m**3 K**2)]: polynomial solubility of C.
SOLUB = np.array([2.269e2, -1.88e0, 3.89e-3])
PRIM = (3e8, 0, 3)  # [k, E, n] with k [#/(m**3 s)], E [J/mol], n [-]
# [k, E, n, s_2] with k [#/(m**3 s)] per volume moment to the power s_2,
# E [J/mol], n and s_2 [-].
SEC = (4.46e10, 0, 2, 1e-5)
GROWTH = (5, 0, 1.32)  # [k, E, n] with k [um/s], E [J/mol], n [-]
DISSOL = (1, 0, 1)  # [k, E, n] with k [um/s], E [J/mol], n [-]
X_GRID = np.geomspace(1, 1500, num=20)  # [um]

# Linear cooling, then a hold.
TEMP_START = 298.15  # [K]
TEMP_END = 278.15  # [K]
COOLING_TIME = 1800.0  # [s]

# A crystal size distribution to evaluate the right-hand side with: a
# Gaussian bump over the size cells.
CRYSTAL_PEAK = 1e6  # [#/(um m**3)], number density at the bump's centre
PEAK_CELL = 6  # [-], index of the bump's centre
PEAK_WIDTH = 3.0  # [-], width of the bump in cells

# The two constructions evaluate the same arithmetic in the same order.
RHS_RTOL = 1e-14  # [-]

# The integration run.
RUN_TIME = 1800.0  # [s]
RUN_MAX_STEP = 60.0  # [s]

FORMS = {
    "batch": (BatchReactiveCrystallizer, BatchCrystallizer),
    "semibatch": (SemiBatchReactiveCrystallizer, SemiBatchCrystallizer),
    "continuous": (ContinuousReactiveCrystallizer, ContinuousCrystallizer),
}


def cooling(time):
    """Return the temperature set point of the cooling profile.

    Parameters
    ----------
    time : float
        Time [s].

    Returns
    -------
    float
        Set point [K]: linear from TEMP_START to TEMP_END over COOLING_TIME,
        then held at TEMP_END.
    """
    if time < COOLING_TIME:
        return TEMP_START + (TEMP_END - TEMP_START) * time / COOLING_TIME

    return TEMP_END


def _rxn():
    """Return the A + B --> C kinetics."""
    return RxnKinetics(path=DATA_PATH, rxn_list=RXN, k_params=K_RXN,
                       ea_params=EA_RXN)


def _cryst():
    """Return the case-study crystallization kinetics of C."""
    return CrystKinetics(SOLUB, nucl_prim=PRIM, nucl_sec=SEC, growth=GROWTH,
                         dissolution=DISSOL)


def _controller(form):
    """Return the controller of one form.

    Parameters
    ----------
    form : str
        'batch', 'semibatch' or 'continuous'.

    Returns
    -------
    Controller
        The cooling profile, with the level loop for the continuous form.
    """
    if form == "continuous":
        return ContinuousVesselController(temp_func=cooling)
    return SimpleTemperatureController(temp_func=cooling)


def _phases():
    """Return a liquid charged with A and B and a crystal-free solid.

    Returns
    -------
    list
        [LiquidPhase, SolidPhase], the solid carrying a finite-volume
        population balance for C on X_GRID.
    """
    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=[0, 0, 1, 0, 0])
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components='C', solvent_name='solvent', x_grid=X_GRID,
        distrib_init=np.zeros_like(X_GRID))
    liquid = LiquidPhase(DATA_PATH, temp=TEMP_START, mass_conc=CONC_AB,
                         vol=VOLUME, name_solv='solvent')
    return [liquid, solid]


def _feed(unit, form):
    """Feed B to the semibatch and continuous forms.

    Parameters
    ----------
    unit : MultiPhaseVessel
        The vessel to feed.
    form : str
        'batch', 'semibatch' or 'continuous'; a batch vessel is not fed.
    """
    if form != "batch":
        unit.Inlet = LiquidStream(DATA_PATH, temp=TEMP_START,
                                  mass_conc=FEED_B, vol_flow=FEED_VOLFLOW,
                                  name_solv='solvent')


def _reactive(form, reaction_first=True, integrator=None):
    """Return a reactive crystallizer built with both convenience setters.

    Parameters
    ----------
    form : str
        'batch', 'semibatch' or 'continuous'.
    reaction_first : bool, optional
        Set RxnKinetics before CrystKinetics. Default True.
    integrator : IntegratorBackend, optional
        Backend; the vessel's default when None.

    Returns
    -------
    MultiPhaseVessel
        The reactive crystallizer of that form.
    """
    cls = FORMS[form][0]
    unit = cls(integrator=integrator, controller=_controller(form))
    unit.Phases = _phases()
    if reaction_first:
        unit.RxnKinetics = _rxn()
        unit.CrystKinetics = _cryst()
    else:
        unit.CrystKinetics = _cryst()
        unit.RxnKinetics = _rxn()
    _feed(unit, form)
    return unit


def _by_hand(form):
    """Return the crystallizer with the reaction added by hand.

    Parameters
    ----------
    form : str
        'batch', 'semibatch' or 'continuous'.

    Returns
    -------
    MultiPhaseVessel
        The plain crystallizer of that form, with a ReactionMechanism on its
        liquid as an intraphase process.
    """
    unit = FORMS[form][1](controller=_controller(form))
    unit.Phases = _phases()
    unit.CrystKinetics = _cryst()
    unit.intraphase_processes = [IntraPhaseProcess(
        phaseref=PhaseRef("liquid", 0),
        mechanism=ReactionMechanism(_rxn(), unit.Phases.Liquids[0]))]
    _feed(unit, form)
    return unit


def _start(unit):
    """Lay the unit out as its backend sees it before integrating.

    Parameters
    ----------
    unit : MultiPhaseVessel
        A configured vessel.

    Returns
    -------
    tuple
        (time [s], solver state vector) at the start.
    """
    unit.compile_structure()
    unit.reset()
    states = np.asarray(unit.create_solver_init_states(), dtype=float)
    return float(unit.elapsed_time), states


def _numeric_rhs(unit, time, states):
    """Return the unit's right-hand side at one point.

    Parameters
    ----------
    unit : MultiPhaseVessel
        A vessel laid out by ``_start``.
    time : float
        Time [s].
    states : numpy.ndarray
        Solver state vector.

    Returns
    -------
    numpy.ndarray
        Time derivatives of the solver states.
    """
    return np.array(unit.unit_model(time, states), dtype=float)


def _max_rel(actual, expected):
    """Return the largest difference relative to the largest expected value.

    Parameters
    ----------
    actual, expected : numpy.ndarray
        Arrays of the same shape.

    Returns
    -------
    float
        max|actual - expected| / max|expected| [-].
    """
    return np.max(np.abs(actual - expected)) / np.max(np.abs(expected))


def _with_crystals(unit, states):
    """Return the states with a crystal population in the solid.

    Parameters
    ----------
    unit : MultiPhaseVessel
        A vessel laid out by ``_start``.
    states : numpy.ndarray
        Solver state vector.

    Returns
    -------
    numpy.ndarray
        A copy with the size distribution set to a Gaussian bump of height
        CRYSTAL_PEAK [#/(um m**3)] centred on cell PEAK_CELL.
    """
    collection = unit.solver_state_collection
    distrib = collection.slices[next(key for key in collection.keys
                                     if key.name == "distrib")]
    cells = np.arange(distrib.stop - distrib.start)
    states = states.copy()
    states[distrib] = CRYSTAL_PEAK * np.exp(
        -((cells - PEAK_CELL) / PEAK_WIDTH) ** 2)
    return states


@pytest.mark.unit
@pytest.mark.parametrize("form", sorted(FORMS))
def test_each_form_is_a_reactor_and_a_crystallizer(form):
    """The reaction is placed, the crystallization wired, and the
    crystallizer's dilution and solver configuration are kept."""
    unit = _reactive(form)

    assert isinstance(unit, _BaseReactor)
    assert isinstance(unit, FORMS[form][1])
    assert unit.oper_mode == FORMS[form][1].oper_mode
    assert unit.dilutes_intensive_states
    # The dense linear solver and the step cap through nucleation.
    assert type(unit).configure_solver is _BaseCrystallizer.configure_solver
    assert len(unit.intraphase_processes) == 1
    assert len(unit.phase_connections) >= 1


@pytest.mark.unit
def test_the_continuous_one_holds_its_level_by_default():
    """Without a controller, the continuous form gets the level loop."""
    unit = ContinuousReactiveCrystallizer()
    assert isinstance(unit.controller, DefaultContinuousVesselVolume)


@pytest.mark.unit
@pytest.mark.parametrize("form", sorted(FORMS))
@pytest.mark.parametrize("reaction_first", [True, False])
def test_the_right_hand_side_is_the_hand_built_ones(form, reaction_first):
    """Same right-hand side as the hand-built crystallizer, with and
    without crystals, whichever kinetics is set first."""
    unit, reference = _reactive(form, reaction_first), _by_hand(form)
    time, states = _start(unit)
    _start(reference)

    for at in (states, _with_crystals(unit, states)):
        expected = _numeric_rhs(reference, time, at)
        assert np.any(expected != 0)
        assert _max_rel(_numeric_rhs(unit, time, at), expected) < RHS_RTOL


@pytest.mark.integration
def test_a_continuous_reactive_crystallizer_runs():
    """The feed's B reacts with the charge's A into C, which crystallizes."""
    unit = _reactive("continuous", integrator=ScipyBackend(
        options={'maxh': RUN_MAX_STEP}))
    unit.solve_unit(runtime=RUN_TIME, verbose=False)

    mass = np.asarray(unit.result.mass_j_liquid0)  # [kg]
    assert mass[-1, 0] < mass[0, 0]  # A consumed
    distrib = np.asarray(unit.result.distrib_solid0)  # [#/(um m**3)]
    assert np.max(distrib[-1]) > 0  # crystals
