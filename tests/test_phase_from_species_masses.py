"""Building a refactored phase from its species masses, ``mass_j``.

The constructor of ``Phases_Refactored`` phases documents ``mass_j`` as an
input that gives the amount and the composition at once. The expected values
are the sum of the masses and each mass over that sum. All tests take
milliseconds once the property database is read.
"""

from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase, VaporPhase

pytestmark = pytest.mark.unit

DATA = str(Path(__file__).parent / 'Flowsheet' / 'data'
           / 'compound_database.json')
SPECIES_MASSES = [1.0, 3.0, 0.0, 0.0, 0.0]  # [kg]
TOTAL_MASS = 4.0  # [kg]
MASS_FRAC = [0.25, 0.75, 0.0, 0.0, 0.0]  # [-]
PHASES = [LiquidPhase, SolidPhase, VaporPhase]


@pytest.mark.parametrize('phase_class', PHASES)
def test_species_masses_build_a_phase(phase_class):
    phase = phase_class(DATA, mass_j=SPECIES_MASSES)

    assert phase.mass == TOTAL_MASS
    np.testing.assert_array_equal(phase.mass_frac, MASS_FRAC)
    np.testing.assert_array_equal(phase.mass_j, SPECIES_MASSES)


@pytest.mark.parametrize('phase_class', PHASES)
def test_zero_species_masses_without_a_composition_name_mass_j(phase_class):
    with pytest.raises(RuntimeError, match='zero mass_j'):
        phase_class(DATA, mass_j=np.zeros(5))


def test_zero_species_masses_keep_the_last_composition():
    liquid = LiquidPhase(DATA, mass_j=SPECIES_MASSES)

    liquid.mass_j = np.zeros(5)

    assert liquid.mass == 0.0
    np.testing.assert_array_equal(liquid.mass_frac, MASS_FRAC)
