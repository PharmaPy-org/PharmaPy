"""Independent balances for direct-only batch, feed and continuous examples."""

import json
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.DataClasses import StateEvent


EXAMPLES = Path(__file__).parents[2] / 'examples/bioreactors/direct_kinetics'
# The declared absolute solver tolerance is 1e-12 kg; allow ten accumulated
# local-error units in the small first-order verification trajectory.
MASS_ATOL = 1.e-11  # [kg], independently compared species-inventory budget
VOLUME_ATOL = 1.e-12  # [m3], one solver absolute-error unit for volume


# These analytical balances are independent of the configured rule evaluator.
@pytest.mark.integration
@pytest.mark.parametrize('mode', ['batch', 'fed-batch', 'continuous'])
def test_direct_examples_follow_independent_balances(mode):
    document = json.loads((EXAMPLES / (mode + '.json')).read_text())
    assembly = build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')
    histories = assembly.solve()
    history = histories[-1]
    time_h = history.time / 3600.  # [h], seconds per hour is exact
    initial_mass = .001  # [kg], declared 1 g nutrient
    conversion = 1.  # [1/h], declared first-order rate
    feed_rate = .0001  # [kg/h], 0.1 L/h times 1 g/L
    initial_volume = .001  # [m3], declared one-litre inventory
    volume_flow = .0001  # [m3/h], declared 0.1 L/h
    if mode == 'batch':
        expected_mass = initial_mass * np.exp(-conversion * time_h)  # [kg]
        expected_volume = np.full_like(time_h, initial_volume)  # [m3]
    else:
        dilution = volume_flow / initial_volume if mode == 'continuous' else 0.  # [1/h]
        effective_rate = conversion + dilution  # [1/h]
        stationary_mass = feed_rate / effective_rate  # [kg]
        expected_mass = stationary_mass + (initial_mass - stationary_mass) * np.exp(-effective_rate * time_h)  # [kg]
        expected_volume = initial_volume + (volume_flow * time_h if mode == 'fed-batch' else np.zeros_like(time_h))  # [m3]
    position = assembly.phase.name_species.index('nutrient')
    np.testing.assert_allclose(history.mass_j_liquid0[:, position], expected_mass,
                               rtol=0., atol=MASS_ATOL)
    np.testing.assert_allclose(history.vessel_vol, expected_volume,
                               rtol=0., atol=VOLUME_ATOL)


@pytest.mark.unit
def test_direct_input_rejects_unknown_mechanism():
    document = json.loads((EXAMPLES / 'batch.json').read_text())
    document['mechanism'] = 'misspelled'
    with pytest.raises(ValueError, match='unsupported biological mechanism'):
        build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')


# Fixed steps support scheduled feeds, but cannot locate state-event roots.
@pytest.fixture
def fixed_continuous():
    """Build the continuous example on its declared fixed time grid.

    Returns
    -------
    NativeBioreactorAssembly
        Unsolved vessel with the example's feed and volume controller.
    """
    document = json.loads((EXAMPLES / 'continuous.json').read_text())
    numerics = document['numerical']
    document['numerical'] = dict.fromkeys(numerics)
    document['numerical'].update(backend='fixed-step', step=numerics['step'])
    return build_bioreactor(document, thermo_path=EXAMPLES / 'thermo.json')


def stop_surface(time, state, unit):
    """Locate the end of the second step in the half-hour example.

    Parameters
    ----------
    time : float
        Elapsed time [s].
    state, unit : object
        Native state and vessel, unused for a time-only surface.

    Returns
    -------
    float
        Signed time from the stop [s].
    """
    return time - 720.  # [s], two 360 s steps


@pytest.mark.integration
def test_fixed_step_continuous_rejects_user_event(fixed_continuous):
    """A caller's terminal event must reach the native fixed-step guard."""
    event = StateEvent('stop', stop_surface, terminal=True)
    fixed_continuous.unit.state_event_list = [event]
    with pytest.raises(NotImplementedError, match='FixedStepBackend cannot locate state events'):
        fixed_continuous.solve()


@pytest.mark.integration
def test_fixed_step_continuous_balance(fixed_continuous):
    """A controlled outlet removes solute while the scheduled feed replenishes it."""
    assembly = fixed_continuous
    history = assembly.solve()[-1]
    # Feed adds 0.0001 kg/h. Conversion and dilution remove 1.1/h,
    # so each 0.1 h Euler step retains 89% of the deviation from equilibrium.
    steady_mass = .0001 / 1.1  # [kg]
    steps = np.arange(6)  # five steps over the example's half hour
    expected = steady_mass + (.001 - steady_mass) * .89**steps  # [kg], initially 1 g
    nutrient = assembly.phase.name_species.index('nutrient')
    np.testing.assert_array_equal(history.time, 360 * steps)  # [s], exact grid
    np.testing.assert_allclose(history.mass_j_liquid0[:, nutrient], expected,
                               rtol=0., atol=MASS_ATOL)
    np.testing.assert_allclose(history.vessel_vol, .001, rtol=0., atol=VOLUME_ATOL)
