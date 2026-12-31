"""Output acceptance budgets on native metadata and real SciPy trajectories.

Synthetic signed outputs test the checker directly, not a substitute solver.
The solved case uses unchanged native reaction kinetics and an analytical decay.
"""

from pathlib import Path

import numpy as np
import pytest

from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef, StateCollection, StateKey, StateVariable
from PharmaPy.IntegratorBackends import ScipyBackend, check_inventory
from PharmaPy.Kinetics import RxnKinetics
from PharmaPy.Mechanisms import ReactionMechanism
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import LiquidPhase


# Unequal dimensions and budgets expose state/component mapping mistakes.
MASS_KEY = StateKey('mass_j', PhaseRef('liquid', 0))
OTHER_KEY = StateKey('mass_j', PhaseRef('liquid', 1))
FREE_KEY = StateKey('diagnostic')
BUDGETS = np.array([1.e-8, 3.e-8])  # [kg], explicit synthetic reporting requirements
TIMES = np.array([0., 2., 5.])  # [s], asymmetric reporting grid
# Synthetic verification requirements, not theoretical global solver bounds:
# one part per million for the resolved decay and ten times tighter than the
# 1e-10 kg reporting budget for absolute error and closed-system mass balance.
DECAY_RTOL = 1.e-6  # [-], declared one-part-per-million accuracy target
MASS_ATOL = 1.e-11  # [kg], one tenth of the explicit output acceptance budget


def acceptance_vessel():
    """Construct the real vessel's native state metadata.

    Returns
    -------
    MultiPhaseVessel
        Two constrained mass states (two and one components [kg]) and an
        nonmaterial diagnostic [-], without replacing native collaborators.
    """
    unit = MultiPhaseVessel(isothermal=True)
    collection = StateCollection()
    collection.add(StateVariable('mass_j', 2, 'kg', state_type='diff', phaseref=MASS_KEY.phaseref,
                                 index=['substrate', 'product']))
    collection.add(StateVariable('mass_j', 1, 'kg', state_type='diff', phaseref=OTHER_KEY.phaseref,
                                 index=['carrier']))
    collection.add(StateVariable('diagnostic', 1, '-', state_type='diff'))
    unit.solver_state_collection = collection
    return unit


def reaction_vessel(limits):
    """Build a real first-order native reaction with explicit reporting limits.

    Parameters
    ----------
    limits : dict
        Native state keys mapped to absolute mass error budgets [kg].

    Returns
    -------
    tuple
        Native vessel, initial glucose mass [kg], and rate constant [1/s].
    """
    thermo = Path(__file__).parent / 'fixtures/native_four_species.json'
    initial_mass = .1 * 180.156 / 1000.  # [kg], 0.1 mol glucose and fixture MW [g/mol]
    phase = LiquidPhase(thermo, mass=1.,  # [kg], one-kilogram synthetic charge
        mass_frac=[initial_mass, 0., 0., 1.-initial_mass], verbose=False)
    rate = .8  # [1/s], synthetic exponential decay with a resolved 1.25 s timescale
    kinetics = RxnKinetics(str(thermo), k_params=[rate], ea_params=[0.],
        stoich_matrix=[[-1., 3.]], partic_species=['glucose', 'acetate'])
    mechanism = ReactionMechanism(kinetics, phase)
    # Local controls are respectively 1000 and 100 times tighter than the
    # independent trajectory targets; comparison to the oracle tests global error.
    backend = ScipyBackend({'rtol': 1.e-9, 'atol': 1.e-13},  # [-], [kg]
                           inventory_boundaries=True, inventory_limits=limits)
    unit = MultiPhaseVessel(isothermal=True, integrator=backend)
    unit.Phases = phase
    unit.intraphase_processes = [IntraPhaseProcess(MASS_KEY.phaseref, mechanism)]
    return unit, initial_mass, rate



# Public acceptance checks: values, boundaries, diagnostics, and immutability.
@pytest.mark.unit
def test_component_budgets_preserve_signed_output_and_exact_boundary():
    """Accept each declared boundary without clipping or checking free states."""
    unit = acceptance_vessel()
    states = np.array([[1., 2., 4., -9.],
                       [-1.e-8, -3.e-8, 0., -9.],
                       [0., 1., 4., -9.]])  # [kg] in columns 0:3, [-] in column 3, exact declared endpoints
    original = states.copy()  # [kg] in columns 0:3, [-] in column 3
    limits = {MASS_KEY: BUDGETS.copy(), OTHER_KEY: 0.}  # [kg]
    check_inventory(unit, TIMES, states, limits)
    np.testing.assert_array_equal(states, original)
    np.testing.assert_array_equal(limits[MASS_KEY], BUDGETS)


@pytest.mark.unit
@pytest.mark.parametrize('component,value', [(0, -2.e-8), (1, -4.e-8),
                                             (1, np.nan), (1, np.inf), (1, -np.inf)])
def test_invalid_inventory_identifies_component_and_time(component, value):
    """Reject an actual violation at its native named coordinate.

    Parameters
    ----------
    component : int
        Native mass-component index [-].
    value : float
        Invalid reported mass [kg], outside its budget or nonfinite.
    """
    unit = acceptance_vessel()
    states = np.ones((3, 4))  # [kg] in columns 0:3, [-] in column 3; initially feasible
    states[1, component] = value  # [kg]
    original = states.copy()  # [kg] in columns 0:3, [-] in column 3
    name = ['substrate', 'product'][component]
    with pytest.raises(RuntimeError, match=f'component {name}, time 2 s') as caught:
        check_inventory(unit, TIMES, states, {MASS_KEY: BUDGETS})
    assert str(MASS_KEY) in str(caught.value)
    assert 'kg, limit' in str(caught.value)
    np.testing.assert_array_equal(states, original)


@pytest.mark.unit
@pytest.mark.parametrize('budget', [-1.e-8, np.nan, np.inf, [1.e-8], [[1.e-8, 3.e-8]]])
def test_invalid_budget_is_rejected(budget):
    """Reject invalid scalar/vector budget declarations.

    Parameters
    ----------
    budget : float or array_like
        Malformed absolute mass error budget [kg].
    """
    unit = acceptance_vessel()
    states = np.ones((3, 4))  # [kg] in columns 0:3, [-] in column 3
    with pytest.raises(ValueError, match='inventory limit for'):
        check_inventory(unit, TIMES, states, {MASS_KEY: budget})


@pytest.mark.unit
@pytest.mark.parametrize('key', [FREE_KEY, StateKey('unknown')])
def test_budget_requires_known_constrained_state(key):
    """Only declared constrained states may have inventory error budgets.

    Parameters
    ----------
    key : StateKey
        Unconstrained or nonexistent native coordinate.
    """
    with pytest.raises(ValueError, match='requires a constrained solver state'):
        check_inventory(acceptance_vessel(), TIMES, np.ones((3, 4)), {key: 0.})


@pytest.mark.unit
def test_scalar_budget_and_unspecified_state_default_are_independent():
    """A permissive first-phase budget cannot relax the second phase's limit."""
    states = np.ones((3, 4))  # [kg] in columns 0:3, [-] in column 3
    states[1, :2] = -1.e-8  # [kg], scalar budget applies to both components
    unit = acceptance_vessel()
    check_inventory(unit, TIMES, states, {MASS_KEY: 1.e-8})
    states[1, 2] = -2.e-12  # [kg], twice the synthetic carrier tolerance
    atol = np.array([0., 0., 1.e-12, 0.])  # [kg, kg, kg, -], independent carrier limit
    with pytest.raises(RuntimeError, match='component carrier, time 2 s'):
        check_inventory(unit, TIMES, states, {MASS_KEY: 1.e-8}, atol=atol)
    states[1, 2] = -atol[2]  # [kg], inclusive acceptance boundary
    check_inventory(unit, TIMES, states, {MASS_KEY: 1.e-8}, atol=atol)




@pytest.mark.integration
def test_explicit_budgets_follow_native_scipy_reaction_solution():
    """Explicit acceptance retains native kinetics and physical mass closure."""
    limits = {MASS_KEY: np.full(4, 1.e-10)}  # [kg], reporting requirement independent of solver atol
    unit, initial_mass, rate = reaction_vessel(limits)  # [kg], [1/s] for returned physical quantities
    times, states = unit.solve_unit(time_grid=TIMES, verbose=False)  # [s], [kg]
    np.testing.assert_array_equal(times, TIMES)
    mass_slice = unit.solver_state_collection.slices[MASS_KEY]
    masses = states[:, mass_slice]  # [kg], native component ordering
    expected = initial_mass * np.exp(-rate * TIMES)  # [kg], independent first-order solution
    np.testing.assert_allclose(masses[:, 0], expected, rtol=DECAY_RTOL, atol=MASS_ATOL)
    # Atom-balanced glucose -> three acetate molecules preserves their mass.
    np.testing.assert_allclose(masses[:, 0] + masses[:, 1], initial_mass,
                               rtol=0., atol=MASS_ATOL)
    np.testing.assert_allclose(masses.sum(axis=1), 1., rtol=0., atol=MASS_ATOL)
    original = states.copy()  # [kg], actual solver output; no synthetic perturbation
    check_inventory(unit, times, states, limits)
    np.testing.assert_array_equal(states, original)


@pytest.mark.integration
def test_public_solve_validates_configured_component_budgets():
    """A real solve must hand configured limits to the acceptance checker."""
    limits = {MASS_KEY: np.full(3, 1.e-10)}  # [kg], deliberately three budgets for four species
    unit, _, _ = reaction_vessel(limits)
    with pytest.raises(ValueError, match='must be scalar or have 4 components'):
        unit.solve_unit(time_grid=TIMES, verbose=False)
