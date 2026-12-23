"""Flux limiters of the FVM population balance, ``OneDFVMMechanism(limiter=...)``.

What is pinned here:

- van Leer's stays the default, and an unknown limiter is refused.
- Both limiters are second order on a smooth profile (phi(1) = 1) and drop
  the reconstruction where a profile is flat on one side (phi(0) = 0).
- Why van Albada's is offered: its limited slope is smooth across a sign
  change of the neighbouring differences, where van Leer's has a kink.
- At an empty start the two give the same rates; with crystals they differ,
  and the default gives van Leer's bit for bit.
- With JAX, the compiled right-hand side with van Albada's is the unit's own.
- A solve with van Albada's conserves mass and lands close to van Leer's.

The batch cooling crystallizer is built as ``crystallizer`` builds it in
``tests/test_traced_right_hand_side.py``, without needing JAX.

Units: volume [m**3], mass [kg], mass concentration [kg/m**3],
temperature [K], time [s], size [um].
"""

import os

import numpy as np
import pytest

from PharmaPy.Crystallizers_Refactored import BatchCrystallizer
from PharmaPy.Kinetics import CrystKinetics
from PharmaPy.Mechanisms import (FLUX_LIMITERS, OneDFVMMechanism,
                                 van_albada_limiter, van_leer_limiter)
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ProcessControl_Refactored import SimpleTemperatureController

pytestmark = pytest.mark.unit

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json")

H_CONV = 10000.0  # [W/(m**2 K)]
DIAMETER = 0.4  # [m]
VOLUME = 0.06  # [m**3]
SOLUBILITY = np.array([2.269e2, -1.88e0, 3.89e-3])  # [kg/m**3], in T [K]
NUCL_PRIM = (3e8, 0.0, 3.0)  # k [#/(m**3 s)], E [J/mol], order [-]
NUCL_SEC = (4.46e10, 0.0, 2.0, 1e-5)  # k, E, s_1 [-], s_2 [-]
GROWTH = (5.0, 0.0, 1.32)  # k [um/s], E [J/mol], order [-]
DISSOLUTION = (1.0, 0.0, 1.0)  # k [um/s], E [J/mol], order [-]
CRYST_CHARGE = np.array([0.0, 0.0, 40.0, 0.0, 0.0])  # [kg/m**3]
TEMP_START = 298.15  # [K]
TEMP_END = 278.15  # [K]
SWITCH_TIME = 1800.0  # [s]
SIZES = np.geomspace(1.0, 1500.0, num=20)  # [um]
# The FVM assumes cells of one width; the solve below uses such a grid.
UNIFORM_SIZES = np.arange(1.0, 400.0, 2.0)  # [um]


def cooling(time):
    """Return linear cooling to ``TEMP_END`` at ``SWITCH_TIME``, then a hold.

    Parameters
    ----------
    time : float
        Time [s].

    Returns
    -------
    float
        Temperature [K].
    """
    if time < SWITCH_TIME:
        return TEMP_START + (TEMP_END - TEMP_START) * time / SWITCH_TIME

    return TEMP_END


def batch(limiter=None, integrator=None, x_grid=SIZES):
    """Build the FVM batch cooling crystallizer without crystals.

    Parameters
    ----------
    limiter : str, optional
        Flux limiter; None leaves the mechanism's default.
    integrator : IntegratorBackend, optional
        Backend of the unit.
    x_grid : numpy.ndarray, optional
        Size grid [um].

    Returns
    -------
    BatchCrystallizer
    """
    options = {} if limiter is None else {"limiter": limiter}
    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=[0, 0, 1, 0, 0])
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components="C", solvent_name="solvent",
        x_grid=x_grid, distrib_init=np.zeros_like(x_grid), **options)

    unit = BatchCrystallizer(integrator=integrator, h_conv=H_CONV,
                             diam=DIAMETER,
                             controller=SimpleTemperatureController(cooling))
    unit.Phases = [LiquidPhase(DATA_PATH, temp=TEMP_START,
                               mass_conc=CRYST_CHARGE, vol=VOLUME,
                               name_solv="solvent"), solid]
    unit.CrystKinetics = CrystKinetics(
        SOLUBILITY, nucl_prim=NUCL_PRIM, nucl_sec=NUCL_SEC, growth=GROWTH,
        dissolution=DISSOLUTION)

    return unit


def mechanism(unit):
    """Return the unit's ``OneDFVMMechanism``."""
    return next(found for found in unit.iter_mechanisms()
                if isinstance(found, OneDFVMMechanism))


def start(unit):
    """Lay a unit out as a backend does; return the start time and states."""
    unit.compile_structure()
    unit.reset()

    return (float(unit.elapsed_time),
            np.asarray(unit.create_solver_init_states(), dtype=float))


def rates(unit, time, states):
    """Return the unit's own right-hand side, copied from its buffer."""
    return np.array(unit.unit_model(time, states), dtype=float)


def with_a_humped_population(unit, states):
    """Put a population with a peak into the states.

    The neighbouring differences change sign at the peak, so both branches
    of each limiter are used. It is small enough that growth does not drain
    the solute within the vessel's positivity horizon.

    Parameters
    ----------
    unit : BatchCrystallizer
        Unit the states belong to.
    states : numpy.ndarray
        Solver states, each in its own units.

    Returns
    -------
    numpy.ndarray
        A copy with the number density [#/(um m**3 of slurry)] set.
    """
    collection = unit.solver_state_collection
    distrib = collection.slices[next(key for key in collection.keys
                                     if key.name == "distrib")]
    cells = np.arange(distrib.stop - distrib.start)
    states = states.copy()
    states[distrib] = 1e6 * np.exp(-((cells - 6) / 3.0) ** 2)

    return states


def max_rel(value, reference):
    """Return the largest difference relative to the largest reference."""
    value, reference = np.asarray(value), np.asarray(reference)

    return np.max(np.abs(value - reference)) / np.max(np.abs(reference))


# ---------------------------------------------------------------------
# The limiters
# ---------------------------------------------------------------------

def test_van_leer_is_the_default_and_unknown_limiters_are_refused():
    assert mechanism(batch()).limiter == "van_leer"
    assert mechanism(batch("van_albada")).limiter == "van_albada"

    with pytest.raises(ValueError, match="not one of"):
        batch("superbee")


@pytest.mark.parametrize("name", sorted(FLUX_LIMITERS))
def test_limiters_are_second_order_and_switch_off_at_a_flat_side(name):
    phi = FLUX_LIMITERS[name]

    assert phi(np.array(1.0)) == pytest.approx(1.0)
    assert phi(np.array(0.0)) == 0.0


def test_van_albada_is_smooth_where_van_leer_kinks():
    """The limited slope s(a, b) = phi(a/b) * b, across a = 0, where the
    left difference changes sign: the one-sided derivatives agree for van
    Albada's (both 1) and jump for van Leer's (0 on the left, 2 on the
    right)."""
    b, h = 1.0, 1e-7

    def one_sided(phi):
        def slope(a):
            return phi(np.array(a / b)) * b

        return ((slope(0.0) - slope(-h)) / h, (slope(h) - slope(0.0)) / h)

    left, right = one_sided(van_albada_limiter)
    assert left == pytest.approx(right, abs=1e-6)

    left, right = one_sided(van_leer_limiter)
    assert left == pytest.approx(0.0, abs=1e-6)
    assert right == pytest.approx(2.0, abs=1e-6)


def test_the_limiter_changes_the_rates_only_with_crystals():
    """At an empty start both reconstructions are zero; with a population
    they differ, and the default is van Leer's, bit for bit."""
    default, leer, albada = batch(), batch("van_leer"), batch("van_albada")
    time, states = start(default)

    for unit in (leer, albada):
        start(unit)

    assert np.array_equal(rates(leer, time, states),
                          rates(albada, time, states))

    crystals = with_a_humped_population(default, states)
    assert np.array_equal(rates(default, time, crystals),
                          rates(leer, time, crystals))
    assert max_rel(rates(albada, time, crystals),
                   rates(leer, time, crystals)) > 1e-6


# ---------------------------------------------------------------------
# Compiled and solved
# ---------------------------------------------------------------------

@pytest.mark.jax
def test_van_albada_compiles_to_the_units_right_hand_side():
    pytest.importorskip("jax")
    from PharmaPy.TracedBackends import TracedModel

    unit = batch("van_albada")
    time, states = start(unit)
    crystals = with_a_humped_population(unit, states)

    model = TracedModel(unit, time, crystals)

    assert max_rel(model.rhs(time, crystals),
                   rates(unit, time, crystals)) < 1e-12


@pytest.mark.assimulo
def test_van_albada_conserves_mass_and_tracks_van_leer():
    """On a grid of equal cells, as the FVM assumes, both limiters hold the
    vessel's mass to 1e-3 and agree to 1 % on the moments and to 1e-5 on
    the liquid. Measured: drifts of 2.5e-4 (van Leer) and 3.5e-4 (van
    Albada), moments within 0.27 %, liquid within 1e-8. The number density
    goes negative only within the solver's absolute tolerance on it
    (``OneDFVMMechanism.DEFAULT_ABS_TOL``): down to -1e3 with van Leer's
    and -1e-4 with van Albada's, against a peak of 1.6e10."""
    pytest.importorskip("assimulo")
    from PharmaPy.IntegratorBackends import AssimuloBackend

    finals = {}

    for name in ("van_leer", "van_albada"):
        unit = batch(name, AssimuloBackend(options={"maxh": 60.0}),
                     x_grid=UNIFORM_SIZES)
        unit.solve_unit(runtime=1200.0, verbose=False)
        result = unit.result

        total = np.asarray(result.Total_m_in_vessel, dtype=float)  # [kg]
        assert max_rel(total, np.full_like(total, total[0])) < 1e-3, name
        assert (np.min(result.distrib_solid0)
                > -OneDFVMMechanism.DEFAULT_ABS_TOL), name

        finals[name] = (np.asarray(result.mass_j_liquid0)[-1],
                        np.asarray(result.mu_n)[-1])

    (liquid_va, mu_va), (liquid_vl, mu_vl) = (finals["van_albada"],
                                              finals["van_leer"])
    assert max_rel(liquid_va, liquid_vl) < 1e-5

    for order in range(4):
        assert mu_va[order] == pytest.approx(mu_vl[order], rel=1e-2), order
