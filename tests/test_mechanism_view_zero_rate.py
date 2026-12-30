"""A population balance at a net mass rate of exactly zero is counted once.

When the kinetics both crystallize and dissolve, a crystallizer puts its
population balance on two phase connections, the forward and reverse views
of one ``ReversibleTransferMechanism``. Each view keeps the balance only on
its own side of a zero net mass rate, and the vessel adds what both return,
so a net rate of exactly zero must belong to one view; the forward view owns
it. Both used to keep it. Nuclei born at zero size, the default of the
moment and QMOM forms (``rad`` = 0), make zero common: they carry no mass,
so such a crystallizer started from zero moments has a net mass rate of
exactly zero while it nucleates, and mu_0 grew at twice the nucleation rate
there.

Fixture: an unseeded, isothermal batch crystallizer at 298.15 K holding
0.06 m**3 of liquid with 40 kg/m**3 of C, against a constant solubility of
20 kg/m**3. The relative supersaturation (c - c_sat)/c_sat is then exactly 1,
so the primary nucleation rate equals its prefactor whatever its order.
Growth is linear. Dissolution is given only so that the vessel builds the
reverse view; it does not act while the liquid is supersaturated. Each case
evaluates the material balance twice, at the start and a moment later,
without a solve.

Units: concentration [kg/m**3], volume [m**3], temperature [K], sizes [um],
moments [um**k/m**3 of slurry], rates per second.
"""

import os

import numpy as np
import pytest

from PharmaPy.Crystallizers_Refactored import BatchCrystallizer
from PharmaPy.Kinetics import CrystKinetics
from PharmaPy.Mechanisms import MomentsPopulationBalance, QMOMPopulationBalance
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase

pytestmark = pytest.mark.unit

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

TEMP = 298.15  # [K]
LIQUID_VOLUME = 0.06  # [m**3]
# Species A, B, C, D, solvent of the database; the solvent fills the volume.
CHARGE_CONC = [0.0, 0.0, 40.0, 0.0, 0.0]  # [kg/m**3]
CRYSTAL_MASS_FRAC = [0.0, 0.0, 1.0, 0.0, 0.0]  # [-], pure C
# Half the charged concentration of C, so (c - c_sat)/c_sat = 1 [-].
SOLUBILITY = 20.0  # [kg/m**3], constant

NUCLEATION_RATE = 1e8  # [#/(m**3 s)], prefactor k_p of primary nucleation
NUCL_PRIM = (NUCLEATION_RATE, 0.0, 2.0)  # k_p [#/(m**3 s)], E_p [J/mol], p [-]
GROWTH = (1.0, 0.0, 1.0)  # k_g [um/s], E_g [J/mol], g [-]
DISSOLUTION = (1.0, 0.0, 1.0)  # k_d [um/s], E_d [J/mol], d [-]

NUM_MOM = 4  # [-], mu_0..mu_3; two QMOM nodes
# A population just past the start: one crystal per m**3 of slurry, 1 nm
# across. Its mu_2 > 0 makes the net mass rate positive, so the forward view
# alone keeps the balance, as it does for the rest of a run.
LATER_COUNT = 1.0  # [#/m**3 of slurry]
LATER_SIZE = 1e-3  # [um]

# One right-hand side: only rounding separates a rate from its closed form.
ALGEBRAIC_RTOL = 1e-10  # [-]


def _unseeded_batch(mechanism_cls):
    """Build the unseeded batch crystallizer.

    Parameters
    ----------
    mechanism_cls : type
        ``MomentsPopulationBalance`` or ``QMOMPopulationBalance``.

    Returns
    -------
    BatchCrystallizer
        The compiled vessel, with zero moments [um**k/m**3 of slurry] and
        nuclei born at zero size.
    """
    liquid = LiquidPhase(DATA_PATH, temp=TEMP, mass_conc=CHARGE_CONC,
                         vol=LIQUID_VOLUME, name_solv="solvent")
    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=CRYSTAL_MASS_FRAC,
                       temp=TEMP)
    solid.mechanisms = mechanism_cls(
        owning_phase=solid, target_components="C", solvent_name="solvent",
        moments_init=np.zeros(NUM_MOM))

    vessel = BatchCrystallizer(isothermal=True)
    vessel.Phases = [liquid, solid]
    vessel.CrystKinetics = CrystKinetics(
        coeff_solub=[SOLUBILITY], nucl_prim=NUCL_PRIM, growth=GROWTH,
        dissolution=DISSOLUTION)
    vessel.compile_structure()

    return vessel


def _moments_slice(vessel):
    """Locate the moments among the vessel's solver states.

    Parameters
    ----------
    vessel : BatchCrystallizer
        Compiled vessel.

    Returns
    -------
    slice
        Positions of mu_0..mu_3 in the solver state vector.
    """
    collection = vessel.solver_state_collection
    moments_key = next(key for key in collection.states if key.name == "mu_n")
    return collection.slices[moments_key]


def _moment_rates(vessel, states):
    """Evaluate the material balance once at t = 0 and return the moment rates.

    Parameters
    ----------
    vessel : BatchCrystallizer
        Compiled vessel.
    states : numpy.ndarray
        Solver states, laid out as ``create_solver_init_states`` returns them.

    Returns
    -------
    numpy.ndarray
        d(mu_k)/dt [um**k/(m**3 s)], shape ``(NUM_MOM,)``.
    """
    rates = np.asarray(vessel.unit_model(0.0, states, mat_bce=True),
                       dtype=float)
    return rates[_moments_slice(vessel)].copy()


@pytest.mark.parametrize(
    "mechanism_cls", [MomentsPopulationBalance, QMOMPopulationBalance],
    ids=["moments", "qmom"])
def test_a_zero_net_rate_counts_the_population_balance_once(mechanism_cls):
    """mu_0 grows at the nucleation rate from zero moments, as a moment later.

    Both views used to keep the balance at the start, where mu_0 grew at
    2e8 #/(m**3 s), twice the rate it has a moment later.
    """
    vessel = _unseeded_batch(mechanism_cls)
    moments = _moments_slice(vessel)
    start = np.asarray(vessel.create_solver_init_states(), dtype=float)
    later = start.copy()
    later[moments] = (LATER_COUNT
                      * LATER_SIZE ** np.arange(NUM_MOM))  # [um**k/m**3]

    # The premise: both views are connected, and nothing has formed yet.
    assert sorted(connection.mechanism.direction
                  for connection in vessel.phase_connections) == [
                      "forward", "reverse"]
    assert not np.any(start[moments])

    # At zero moments dmu_0/dt = B, and dmu_k/dt = k G mu_(k-1) + B rad**k
    # vanishes for k >= 1.
    np.testing.assert_allclose(_moment_rates(vessel, start),
                               [NUCLEATION_RATE, 0.0, 0.0, 0.0],
                               rtol=ALGEBRAIC_RTOL)
    assert _moment_rates(vessel, later)[0] == pytest.approx(
        NUCLEATION_RATE, rel=ALGEBRAIC_RTOL)
