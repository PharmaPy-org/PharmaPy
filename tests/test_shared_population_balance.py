"""The two views of a reversible transfer share one evaluation.

A crystallizer whose kinetics crystallize and dissolve asks its population
balance for rates twice per right-hand-side evaluation, once for each phase
connection, and keeps one answer. ``ReversibleTransferMechanism.evaluate``
computes it once (issue #596). These tests compare the vessel with one whose
views each evaluate the balance themselves, which must agree bitwise.

Fixture: an isothermal batch crystallizer at 298.15 K holding 0.06 m**3 of
liquid and seeded with crystals 100 um across, against a constant solubility
of 20 kg/m**3. Each case is one or two right-hand-side evaluations, without a
solve.

Units: concentration [kg/m**3], volume [m**3], temperature [K], sizes [um],
moments [um**k/m**3 of slurry].
"""

import os
import sys

import numpy as np
import pytest

from PharmaPy.Crystallizers_Refactored import BatchCrystallizer
from PharmaPy.Kinetics import CrystKinetics
from PharmaPy.Mechanisms import MomentsPopulationBalance
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase

pytestmark = pytest.mark.unit

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json")

TEMP = 298.15  # [K]
LIQUID_VOLUME = 0.06  # [m**3]
CRYSTAL_MASS_FRAC = [0.0, 0.0, 1.0, 0.0, 0.0]  # [-], pure C of A, B, C, D, solvent
SOLUBILITY = 20.0  # [kg/m**3], constant
SUPERSATURATED = 40.0  # [kg/m**3] of C
UNDERSATURATED = 10.0  # [kg/m**3] of C
SEEDS = 1e9 * 100.0 ** np.arange(4)  # [um**k/m**3], 1e9 crystals of 100 um

NUCL_PRIM = (1e8, 0.0, 2.0)  # k_p [#/(m**3 s)], E_p [J/mol], p [-]
GROWTH = (0.1, 0.0, 1.0)  # k_g [um/s], E_g [J/mol], g [-]
DISSOLUTION = (0.1, 0.0, 1.0)  # k_d [um/s], E_d [J/mol], d [-]
# Uses up the dissolved C within the limiter's horizon, so it is throttled.
FAST_GROWTH = (1e4, 0.0, 1.0)  # k_g [um/s], E_g [J/mol], g [-]


def _vessel(conc, growth=GROWTH, shared=True):
    """Build a seeded batch crystallizer.

    Parameters
    ----------
    conc : float
        Dissolved C [kg/m**3].
    growth : tuple
        Growth law, as ``GROWTH``.
    shared : bool
        False makes each view evaluate the population balance itself.
    """
    liquid = LiquidPhase(DATA_PATH, temp=TEMP, vol=LIQUID_VOLUME,
                         mass_conc=[0.0, 0.0, conc, 0.0, 0.0],
                         name_solv="solvent")
    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=CRYSTAL_MASS_FRAC,
                       temp=TEMP)
    solid.mechanisms = MomentsPopulationBalance(
        owning_phase=solid, target_components="C", solvent_name="solvent",
        moments_init=SEEDS)

    vessel = BatchCrystallizer(isothermal=True)
    vessel.Phases = [liquid, solid]
    vessel.CrystKinetics = CrystKinetics(
        coeff_solub=[SOLUBILITY], nucl_prim=NUCL_PRIM, growth=growth,
        dissolution=DISSOLUTION)
    vessel.compile_structure()

    if not shared:
        for connection in vessel.phase_connections:
            connection.mechanism.pair = None

    return vessel


def _rates(vessel, states):
    return np.array(vessel.unit_model(0.0, states), dtype=float)


def _balances_solved(evaluate):
    """Count the population balances solved while ``evaluate`` runs."""
    counted = MomentsPopulationBalance.solve_population_balance.__code__
    calls = 0

    def count(frame, event, _):
        nonlocal calls
        calls += event == "call" and frame.f_code is counted

    previous = sys.getprofile()
    sys.setprofile(count)
    try:
        evaluate()
    finally:
        sys.setprofile(previous)

    return calls


@pytest.mark.parametrize("conc, growth", [
    (SUPERSATURATED, GROWTH), (UNDERSATURATED, GROWTH),
    (SUPERSATURATED, FAST_GROWTH)],
    ids=["crystallizing", "dissolving", "throttled"])
def test_one_balance_gives_the_rates_of_two(conc, growth):
    """The limiter scales a transfer through what its view recorded, so a
    record shared by both views would leave it unthrottled."""
    vessel = _vessel(conc, growth)
    separate = _vessel(conc, growth, shared=False)
    states = np.array(vessel.create_solver_init_states(), dtype=float)

    rates = _rates(vessel, states)

    np.testing.assert_array_equal(rates, _rates(separate, states))
    assert np.any(rates)
    assert _balances_solved(lambda: _rates(vessel, states)) == 1
    assert _balances_solved(lambda: _rates(separate, states)) == 2


def _completed(vessel):
    """The vessel's completed states at its start."""
    states = np.array(vessel.create_solver_init_states(), dtype=float)

    return vessel.complete_state(
        vessel.solver_state_collection.unpack(states), 0.0)


def _ask(vessel, connection, completed):
    """Ask one connection's view, as the vessel does."""
    return connection.mechanism.get_solver_state_rates(
        source_phase=vessel.phase_states.get_phase(connection.source_phaseref),
        sink_phase=vessel.phase_states.get_phase(connection.sink_phaseref),
        connection=connection, completed_state=completed, time=0.0)


def test_each_view_records_its_own_connection():
    """The energy balance asks the recorded connection for the heat."""
    vessel = _vessel(UNDERSATURATED)
    completed = _completed(vessel)

    recorded = [_ask(vessel, connection, completed).aux["connection"]
                for connection in vessel.phase_connections]

    assert len(recorded) == 2
    assert recorded[0] is vessel.phase_connections[0]
    assert recorded[1] is vessel.phase_connections[1]


def test_a_result_is_not_handed_to_another_state():
    """The vessel skips a connection that is not active, so the other view
    may be asked at the next state instead."""
    vessel = _vessel(UNDERSATURATED)
    forward, reverse = vessel.phase_connections
    completed = _completed(vessel)
    later = dict(completed)

    _ask(vessel, forward, completed)

    assert _balances_solved(lambda: _ask(vessel, reverse, later)) == 1


def test_no_result_outlives_its_evaluation():
    """New states, new kinetics and a copy are all evaluated afresh."""
    vessel = _vessel(SUPERSATURATED)
    states = np.array(vessel.create_solver_init_states(), dtype=float)
    first = _rates(vessel, states)

    grown = states.copy()
    grown[vessel.solver_state_collection.slices[next(
        key for key in vessel.solver_state_collection.states
        if key.name == "mu_n")]] *= 2.0
    np.testing.assert_array_equal(
        _rates(vessel, grown),
        _rates(_vessel(SUPERSATURATED, shared=False), grown))
    np.testing.assert_array_equal(_rates(vessel, states), first)

    copied = vessel.create_pseudo()
    copied.compile_structure()
    faster = (2.0 * GROWTH[0], *GROWTH[1:])
    vessel.phase_connections[0].kinetics.params["growth"] = np.array(faster)
    np.testing.assert_array_equal(
        _rates(vessel, states),
        _rates(_vessel(SUPERSATURATED, faster, shared=False), states))
    np.testing.assert_array_equal(_rates(copied, states), first)
    assert _balances_solved(lambda: _rates(copied, states)) == 1
