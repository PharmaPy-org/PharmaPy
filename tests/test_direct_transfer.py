"""DirectTransfer, and phase connections that take no kinetics.

A ``PhaseConnection`` names two phases of one vessel; its mechanism says how
material moves between them and owns the rate law that takes.
``DirectTransfer`` is the simplest such mechanism: a rate given as a callable
or a constant, with an optional heat of transfer.

Fixture: a batch vessel holding two liquid phases of the tests/Flowsheet
database, a source of 1 kg (30 % C in solvent) and a sink of 0.5 kg of pure
solvent, both at 298.15 K. With no reaction and no flow, the transfer is the
only thing that moves, so every expected value follows by hand from the rate
law: an exponential, a product or a ratio. The solves use ScipyBackend (BDF)
with tight tolerances, and one repeats on CVode (Assimulo lane); the energy
balance tests evaluate ``unit_model`` once at t = 0 and need no integrator.
Each test takes a second or less (CVode about one, SciPy less).

Units: mass [kg], rate [kg/s], time [s], temp [K], heat [J/kg].
"""

import importlib.util
import os

import numpy as np
import pytest

from PharmaPy.Crystallizers_Refactored import BatchCrystallizer
from PharmaPy.DataClasses import PhaseConnection, PhaseRef, StateKey
from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.IntegratorBackends import AssimuloBackend, ScipyBackend
from PharmaPy.Kinetics import CrystKinetics
from PharmaPy.Mechanisms import DirectTransfer, OneDFVMMechanism
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ProcessControl_Refactored import SimpleTemperatureController
from PharmaPy.Reactors_Refactored import BatchReactor
from PharmaPy.Utilities import CoolingWater

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

SPECIES = ("A", "B", "C", "D", "solvent")  # database order
C_INDEX = SPECIES.index("C")
SOLVENT_INDEX = SPECIES.index("solvent")
MOLAR_MASS = {"C": 150.0, "solvent": 72.107}  # [g/mol] = [kg/kmol], database
# The database's liquid heat capacity of C and of the solvent (the same
# coefficients): cp = a0 + a1*T + a2*T**2 + a3*T**3 + a4*T**4 [J/mol/K].
CP_LIQ_COEFFS = (63.393, 0.40257, -0.0012686, 0.0000018275, 0.0)
G_PER_KG = 1e3  # [g/kg], exact

MASS_SOURCE, MASS_SINK = 1.0, 0.5  # [kg]
FRAC_SOURCE = [0.0, 0.0, 0.3, 0.0, 0.7]  # [-], C in solvent
FRAC_SINK = [0.0, 0.0, 0.0, 0.0, 1.0]  # [-], solvent only
C_SOURCE = FRAC_SOURCE[C_INDEX] * MASS_SOURCE  # [kg] of C in the source
TEMP = 298.15  # [K]

SOURCE, SINK = PhaseRef("liquid", 0), PhaseRef("liquid", 1)

# Solver tolerances far below the checks, so only the transfer is tested:
# absolute on masses of order 0.1 kg, relative per step.
TIGHT = {"atol": 1e-12, "rtol": 1e-10}  # [kg], [-]
GRID = np.linspace(0.0, 3600.0, 61)  # [s], one hour every minute
# A BDF solve at rtol 1e-10 accumulates a global error a few hundred times
# its local tolerance over 60 output points; 1e-7 of the initial mass of C
# leaves that margin and is still decades below any wrong rate law.
SOLVE_RTOL = 1e-7  # [-]
# Totals that the transfer must conserve exactly, up to round-off on sums of
# ten masses of order 1 kg.
CLOSURE_ATOL = 1e-12  # [kg]
# Values that follow from the inputs by one product or ratio, evaluated in a
# different order than the vessel does it.
ALGEBRAIC_RTOL = 1e-10  # [-]

# The vessel's positivity limiter looks this far ahead (MultiPhaseVessel's
# default positivity_horizon).
LIMITER_HORIZON = 1.0  # [s]
# Below 1 - width (0.9) the limiter's soft_saturate returns its argument, so
# a transfer that asks for more than the source holds over the horizon runs
# at exactly inventory / (rate * horizon).
SOFT_SATURATION_LOWER = 0.9  # [-]

# Jacket of the non-isothermal vessel. Its coolant enters at TEMP, so at the
# initial state it exchanges no heat and these values do not enter any
# expected number; they only have to describe a valid jacket.
HEAT_TRANSFER_COEFF = 1000.0  # [W/m**2/K]
VESSEL_DIAMETER = 0.1  # [m]
COOLANT_MASS_FLOW = 1.0  # [kg/s]

# Crystallizer for the message test: only the identity of the kinetics
# object matters, so any valid Apelblat solubility and power laws will do.
APELBLAT_COEFFS = np.array([-28.1, 1e-3, 5.9])  # [-, K, -]
NUCL_PRIM = (1.0, 0.0, 1.0)  # k_p [#/m**3/s], E [J/mol], order [-]
GROWTH = (1.0, 0.0, 1.0)  # k_g [um/s], E [J/mol], order [-]
SIZE_GRID = np.linspace(1.0, 100.0, 10)  # [um]
CRYSTAL_FRAC = [0.0, 0.0, 1.0, 0.0, 0.0]  # [-], pure C


def _vessel(mechanism, integrator=None, isothermal=True, weights=None):
    """Build the two-liquid batch vessel with one connection, source to sink.

    Parameters
    ----------
    mechanism : CrossPhaseTransferMechanism or None
        Mechanism of the connection.
    integrator : IntegratorBackend, optional
        Defaults to ScipyBackend (BDF) at ``TIGHT`` tolerances.
    isothermal : bool, optional
        False adds the energy balance and a jacket whose coolant enters at
        ``TEMP``, so it exchanges no heat at the initial state.
    weights : numpy.ndarray, optional
        The connection's ``species_weights`` [-], shape ``(5,)``.

    Returns
    -------
    BatchReactor
        The vessel, not yet solved.
    """
    unit = BatchReactor(
        integrator=integrator or ScipyBackend(options=dict(TIGHT)),
        isothermal=isothermal, h_conv=HEAT_TRANSFER_COEFF,
        diam=VESSEL_DIAMETER)
    unit.Phases = [
        LiquidPhase(DATA_PATH, temp=TEMP, mass_frac=FRAC_SOURCE,
                    mass=MASS_SOURCE, name_solv="solvent"),
        LiquidPhase(DATA_PATH, temp=TEMP, mass_frac=FRAC_SINK,
                    mass=MASS_SINK, name_solv="solvent"),
    ]
    unit.phase_connections = [
        PhaseConnection(SOURCE, SINK, species_weights=weights,
                        mechanism=mechanism)]

    if not isothermal:
        unit.Utility = CoolingWater(mass_flow=COOLANT_MASS_FLOW, temp_in=TEMP)

    return unit


def _masses(unit):
    """Return the solved species masses [kg] of source and sink, (61, 5) each."""
    return (np.asarray(unit.result.mass_j_liquid0),
            np.asarray(unit.result.mass_j_liquid1))


def _initial_rates(unit):
    """Evaluate the vessel's right-hand side once, at its initial state.

    Returns
    -------
    dict
        ``'source'`` and ``'sink'``: d(mass_j)/dt [kg/s], shape ``(5,)``;
        ``'temp'``: dT/dt [K/s], present when the vessel has an energy
        balance.
    """
    unit.compile_structure()
    unit.reset()
    states = np.asarray(unit.create_solver_init_states(), dtype=float)
    rates = np.asarray(unit.unit_model(0.0, states), dtype=float)
    slices = unit.solver_state_collection.slices

    result = {
        "source": rates[slices[StateKey("mass_j", SOURCE)]],
        "sink": rates[slices[StateKey("mass_j", SINK)]],
    }
    if StateKey("global_temp") in slices:
        result["temp"] = rates[slices[StateKey("global_temp")]][0]

    return result


def _hand_heat_capacity():
    """Total heat capacity of the fixture at ``TEMP`` [J/K], by hand.

    Each species contributes its mass times its molar heat capacity from the
    database polynomial divided by its molar mass: 0.3 kg of C and
    0.7 + 0.5 kg of solvent.
    """
    cp_molar = sum(coeff * TEMP**power
                   for power, coeff in enumerate(CP_LIQ_COEFFS))  # [J/mol/K]
    mass_solvent = (FRAC_SOURCE[SOLVENT_INDEX] * MASS_SOURCE
                    + FRAC_SINK[SOLVENT_INDEX] * MASS_SINK)  # [kg]
    moles = G_PER_KG * (C_SOURCE / MOLAR_MASS["C"]
                        + mass_solvent / MOLAR_MASS["solvent"])  # [mol]
    return cp_molar * moles  # [J/K]


# --------------------------------------------------------------------------
# The connection
# --------------------------------------------------------------------------

@pytest.mark.unit
def test_a_phase_connection_takes_no_kinetics():
    connection = PhaseConnection(SOURCE, SINK, mechanism=DirectTransfer(0.0))

    assert not hasattr(connection, "kinetics")
    assert connection.source_phaseref == SOURCE
    assert connection.sink_phaseref == SINK


@pytest.mark.unit
@pytest.mark.parametrize("kinetics", [None, object()], ids=["none", "object"])
def test_passing_kinetics_names_the_removal_and_the_fix(kinetics):
    with pytest.raises(TypeError) as caught:
        PhaseConnection(SOURCE, SINK, kinetics=kinetics,
                        mechanism=DirectTransfer(0.0))

    message = str(caught.value)
    assert "kinetics" in message and "removed" in message
    assert "mechanism" in message and "DirectTransfer" in message


@pytest.mark.unit
def test_kinetics_in_the_old_positional_slot_is_refused():
    # The third positional argument used to be the kinetics; it is now
    # species_weights, which must not silently receive a kinetics object.
    kinetics = CrystKinetics(APELBLAT_COEFFS, nucl_prim=NUCL_PRIM,
                             growth=GROWTH, solubility_type="apelblat")

    with pytest.raises(TypeError, match="removed"):
        PhaseConnection(SOURCE, SINK, kinetics)


@pytest.mark.unit
def test_a_connection_without_a_mechanism_is_refused():
    unit = _vessel(mechanism=None)

    with pytest.raises(PharmaPyValueError, match="has no mechanism") as caught:
        unit.solve_unit(time_grid=GRID, verbose=False)

    message = str(caught.value)
    assert str(SOURCE) in message and str(SINK) in message
    assert "DirectTransfer" in message


@pytest.mark.unit
def test_the_crystallizer_points_at_the_kinetics_of_its_population_balance():
    vessel = BatchCrystallizer(
        integrator=None, h_conv=HEAT_TRANSFER_COEFF, diam=VESSEL_DIAMETER,
        controller=SimpleTemperatureController(temp_func=lambda time: TEMP))
    solid = SolidPhase(DATA_PATH, mass=0, mass_frac=CRYSTAL_FRAC, temp=TEMP)
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components="C", solvent_name="solvent",
        x_grid=SIZE_GRID, distrib_init=np.zeros(SIZE_GRID.size))
    vessel.Phases = [
        LiquidPhase(DATA_PATH, mass=MASS_SOURCE, mass_frac=FRAC_SOURCE,
                    temp=TEMP),
        solid,
    ]
    kinetics = CrystKinetics(APELBLAT_COEFFS, nucl_prim=NUCL_PRIM,
                             growth=GROWTH, solubility_type="apelblat")
    vessel.CrystKinetics = kinetics

    with pytest.raises(AttributeError,
                       match=r"phase_connections\[ind\]\.mechanism\."
                             r"mechanism_kinetics"):
        vessel.CrystKinetics

    # ...and the path the message names leads to the kinetics.
    assert vessel.phase_connections[0].mechanism.mechanism_kinetics is kinetics


# --------------------------------------------------------------------------
# The rate law, solved
# --------------------------------------------------------------------------

@pytest.mark.integration
def test_first_order_transfer_matches_the_exact_solution():
    rate_constant = 1e-3  # [1/s]
    unit = _vessel(DirectTransfer.first_order(rate_constant, species=["C"]))
    unit.solve_unit(time_grid=GRID, verbose=False)

    source, sink = _masses(unit)
    exact = C_SOURCE * np.exp(-rate_constant * GRID)  # [kg]

    np.testing.assert_allclose(source[:, C_INDEX], exact,
                               rtol=0, atol=SOLVE_RTOL * C_SOURCE)
    np.testing.assert_allclose(sink[:, C_INDEX], C_SOURCE - exact,
                               rtol=0, atol=SOLVE_RTOL * C_SOURCE)

    # Only C moves; the solvent stays where it was, and nothing is lost.
    np.testing.assert_allclose(
        source[:, SOLVENT_INDEX], FRAC_SOURCE[SOLVENT_INDEX] * MASS_SOURCE,
        rtol=0, atol=CLOSURE_ATOL)
    np.testing.assert_allclose(sink[:, SOLVENT_INDEX], MASS_SINK,
                               rtol=0, atol=CLOSURE_ATOL)
    total = source.sum(axis=1) + sink.sum(axis=1)  # [kg]
    np.testing.assert_allclose(total, MASS_SOURCE + MASS_SINK,
                               rtol=0, atol=CLOSURE_ATOL)


@pytest.mark.integration
def test_a_scalar_rate_moves_the_source_as_it_is():
    rate = 1e-5  # [kg/s], total
    unit = _vessel(DirectTransfer(rate))
    unit.solve_unit(time_grid=GRID, verbose=False)

    source, sink = _masses(unit)

    # Each species leaves in its share of the source, so the source keeps its
    # composition and the material moved is 30 % C, 70 % solvent.
    moved = sink[-1] - sink[0]  # [kg]
    assert moved.sum() == pytest.approx(rate * GRID[-1], rel=SOLVE_RTOL)
    assert moved[C_INDEX] == pytest.approx(
        FRAC_SOURCE[C_INDEX] * rate * GRID[-1], rel=SOLVE_RTOL)
    np.testing.assert_allclose(source[-1] / source[-1].sum(), FRAC_SOURCE,
                               rtol=0, atol=SOLVE_RTOL)


@pytest.mark.integration
def test_species_weights_split_a_scalar_rate():
    rate = 1e-5  # [kg/s]
    weights = np.zeros(len(SPECIES))  # [-]
    weights[C_INDEX] = 1.0
    unit = _vessel(DirectTransfer(rate), weights=weights)
    unit.solve_unit(time_grid=GRID, verbose=False)

    _, sink = _masses(unit)
    moved = sink[-1] - sink[0]  # [kg]

    assert moved[C_INDEX] == pytest.approx(rate * GRID[-1], rel=SOLVE_RTOL)
    assert moved[SOLVENT_INDEX] == pytest.approx(0.0, abs=CLOSURE_ATOL)


@pytest.mark.integration
def test_a_negative_rate_flows_back():
    backflow = 2e-5  # [kg/s] of solvent, from sink to source
    flows = np.zeros(len(SPECIES))  # [kg/s]
    flows[SOLVENT_INDEX] = -backflow
    unit = _vessel(DirectTransfer(flows))
    unit.solve_unit(time_grid=GRID, verbose=False)

    source, sink = _masses(unit)

    gained = source[-1, SOLVENT_INDEX] - source[0, SOLVENT_INDEX]  # [kg]
    assert gained == pytest.approx(backflow * GRID[-1], rel=SOLVE_RTOL)
    assert sink[-1, SOLVENT_INDEX] == pytest.approx(
        MASS_SINK - backflow * GRID[-1], rel=SOLVE_RTOL)


@pytest.mark.integration
def test_a_transfer_cannot_drain_a_phase_below_zero():
    # Enough to remove all of C in a fifth of the run.
    flows = np.zeros(len(SPECIES))  # [kg/s]
    flows[C_INDEX] = C_SOURCE / (0.2 * GRID[-1])
    unit = _vessel(DirectTransfer(flows))
    unit.solve_unit(time_grid=GRID, verbose=False)

    source, sink = _masses(unit)

    # The positivity limiter throttles the transfer as C runs out, so the
    # source keeps no negative C and the sink ends with all of it.
    assert source[:, C_INDEX].min() > -CLOSURE_ATOL
    assert sink[-1, C_INDEX] == pytest.approx(C_SOURCE, rel=SOLVE_RTOL)


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("assimulo") is None,
                    reason="assimulo is not installed; CVode test skipped")
def test_first_order_transfer_on_cvode():
    rate_constant = 1e-3  # [1/s]
    unit = _vessel(DirectTransfer.first_order(rate_constant, species=["C"]),
                   integrator=AssimuloBackend(options=dict(TIGHT)))
    unit.solve_unit(time_grid=GRID, verbose=False)

    source, sink = _masses(unit)
    exact = C_SOURCE * np.exp(-rate_constant * GRID)  # [kg]

    np.testing.assert_allclose(source[:, C_INDEX], exact,
                               rtol=0, atol=SOLVE_RTOL * C_SOURCE)
    np.testing.assert_allclose(sink[:, C_INDEX], C_SOURCE - exact,
                               rtol=0, atol=SOLVE_RTOL * C_SOURCE)


# --------------------------------------------------------------------------
# The rate law, one evaluation
# --------------------------------------------------------------------------

@pytest.mark.unit
def test_first_order_reads_its_rate_constant_and_species_when_it_runs():
    rate_constant = 1e-3  # [1/s]
    transfer = DirectTransfer.first_order(rate_constant, species=["C"])

    assert transfer.rate_constant == rate_constant
    assert tuple(transfer.species) == ("C",)

    unit = _vessel(transfer)
    sink = _initial_rates(unit)["sink"]
    assert sink[C_INDEX] == pytest.approx(rate_constant * C_SOURCE,
                                          rel=ALGEBRAIC_RTOL)

    # Both are attributes the rate reads on every evaluation, so a value set
    # later (a fit, a control step) takes effect without a new mechanism.
    transfer.rate_constant = 2 * rate_constant
    transfer.species = ("solvent",)
    sink = _initial_rates(unit)["sink"]

    assert sink[C_INDEX] == 0.0
    assert sink[SOLVENT_INDEX] == pytest.approx(
        2 * rate_constant * FRAC_SOURCE[SOLVENT_INDEX] * MASS_SOURCE,
        rel=ALGEBRAIC_RTOL)


@pytest.mark.unit
def test_first_order_takes_a_single_species_by_name():
    # A bare string is one species, not a set of characters.
    rate_constant = 1e-3  # [1/s]
    transfer = DirectTransfer.first_order(rate_constant, species="solvent")

    assert transfer.species == ("solvent",)

    sink = _initial_rates(_vessel(transfer))["sink"]
    assert sink[C_INDEX] == 0.0
    assert sink[SOLVENT_INDEX] == pytest.approx(
        rate_constant * FRAC_SOURCE[SOLVENT_INDEX] * MASS_SOURCE,
        rel=ALGEBRAIC_RTOL)


@pytest.mark.unit
def test_direct_transfer_needs_species_masses():
    transfer = DirectTransfer(1e-5)
    connection = PhaseConnection(SOURCE, SINK, mechanism=transfer)
    source = LiquidPhase(DATA_PATH, temp=TEMP, mass_frac=FRAC_SOURCE,
                         mass=MASS_SOURCE, name_solv="solvent")
    sink = LiquidPhase(DATA_PATH, temp=TEMP, mass_frac=FRAC_SINK,
                       mass=MASS_SINK, name_solv="solvent")

    # A completed state without the phases' mass_j, as in a vessel whose
    # material states are on another basis.
    with pytest.raises(PharmaPyValueError, match="mass_j"):
        transfer.get_solver_state_rates(
            source_phase=source, sink_phase=sink, connection=connection,
            completed_state={}, time=0.0)


@pytest.mark.unit
def test_first_order_refuses_a_species_the_source_does_not_have():
    unit = _vessel(DirectTransfer.first_order(1e-3, species=["C", "water"]))

    with pytest.raises(PharmaPyValueError, match="water"):
        _initial_rates(unit)


@pytest.mark.unit
def test_a_rate_array_of_the_wrong_length_is_refused():
    # One entry would otherwise broadcast onto every species.
    unit = _vessel(DirectTransfer(np.array([1e-5])))

    with pytest.raises(PharmaPyValueError, match="5 species"):
        _initial_rates(unit)


@pytest.mark.unit
def test_the_heat_of_transfer_enters_the_energy_balance():
    rate = 1e-4  # [kg/s]
    heat = -2e5  # [J/kg], exothermic

    with_heat = _initial_rates(
        _vessel(DirectTransfer(rate, heat_of_transfer=heat),
                isothermal=False))["temp"]  # [K/s]
    without = _initial_rates(
        _vessel(DirectTransfer(rate), isothermal=False))["temp"]  # [K/s]

    # Energy balance: C dT/dt gains -heat * rate.
    expected = -heat * rate / _hand_heat_capacity()  # [K/s]
    assert with_heat - without == pytest.approx(expected, rel=ALGEBRAIC_RTOL)


@pytest.mark.unit
def test_the_heat_follows_the_mass_the_limiter_lets_through():
    heat = -2e5  # [J/kg]
    # Asks for more C over the limiter's horizon than the source holds.
    throttled_rate = 1.0  # [kg/s]
    # Asks for so little that the limiter stays out of it.
    free_rate = 1e-4  # [kg/s]

    def heating(rate):
        """dT/dt [K/s] from the heat term alone, and the sink's rates."""
        flows = np.zeros(len(SPECIES))  # [kg/s]
        flows[C_INDEX] = rate
        with_heat = _initial_rates(_vessel(
            DirectTransfer(flows, heat_of_transfer=heat), isothermal=False))
        without = _initial_rates(_vessel(
            DirectTransfer(flows), isothermal=False))
        return with_heat["temp"] - without["temp"], with_heat["sink"]

    throttled_heating, throttled_sink = heating(throttled_rate)
    free_heating, free_sink = heating(free_rate)

    # Hand: the limiter lets inventory / (rate * horizon) of the transfer
    # through, here 0.3, below the soft saturation band.
    factor = C_SOURCE / (throttled_rate * LIMITER_HORIZON)  # [-]
    assert factor < SOFT_SATURATION_LOWER
    assert throttled_sink[C_INDEX] == pytest.approx(factor * throttled_rate,
                                                    rel=ALGEBRAIC_RTOL)
    assert free_sink[C_INDEX] == pytest.approx(free_rate, rel=ALGEBRAIC_RTOL)

    # Both vessels start in the same state, so they have the same heat
    # capacity, and the heat must scale with the mass that actually moved.
    assert throttled_heating / free_heating == pytest.approx(
        factor * throttled_rate / free_rate, rel=ALGEBRAIC_RTOL)
    assert throttled_heating == pytest.approx(
        -heat * factor * throttled_rate / _hand_heat_capacity(),
        rel=ALGEBRAIC_RTOL)
