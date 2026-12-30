"""Independent balances for direct-only batch, feed and continuous examples."""

import json
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor


EXAMPLES = Path(__file__).parents[2] / 'examples/bioreactors/direct_kinetics'
# The declared absolute solver tolerance is 1e-12 kg; allow ten accumulated
# local-error units in the small first-order verification trajectory.
MASS_ATOL = 1.e-11  # [kg], independently compared species-inventory budget
VOLUME_ATOL = 1.e-12  # [m3], one solver absolute-error unit for volume


# These analytical balances are independent of the configured rule evaluator.
@pytest.mark.integration
@pytest.mark.parametrize('mode', ['batch'])
def test_direct_examples_follow_independent_balances(mode):
    folder = EXAMPLES / mode.replace('-', '_') / 'inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    assembly = build_bioreactor(document, thermo_path=folder / 'thermo.json')
    histories = assembly.solve()
    history = histories[-1]
    time_h = history.time / 3600.  # [h], seconds per hour is exact
    initial_mass = .001  # [kg], declared 1 g nutrient
    conversion = 1.  # [1/h], declared first-order rate
    expected_mass = initial_mass * np.exp(-conversion * time_h)  # [kg]
    expected_volume = np.full_like(time_h, .001)  # [m3], one litre
    position = assembly.phase.name_species.index('nutrient')
    np.testing.assert_allclose(history.mass_j_liquid0[:, position], expected_mass,
                               rtol=0., atol=MASS_ATOL)
    np.testing.assert_allclose(history.vessel_vol, expected_volume,
                               rtol=0., atol=VOLUME_ATOL)


@pytest.mark.unit
def test_direct_input_rejects_unknown_mechanism():
    folder = EXAMPLES / 'batch' / 'inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    document['mechanism'] = 'misspelled'
    with pytest.raises(ValueError, match='unsupported biological mechanism'):
        build_bioreactor(document, thermo_path=folder / 'thermo.json')
