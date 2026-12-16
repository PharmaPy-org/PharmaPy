"""Factors behind the traced branches of the population balances.

Under a trace a population balance cannot branch on a value, so its flow
terms divide by the slurry volume through ``_per_volume``, and setting a
crystal mass rescales the population by ``_rescale_factor`` (``AGENTS.md``,
"Traceable right-hand-side code"). Both are plain array expressions, so
their values are pinned here on numbers, without JAX: a volume of zero gives
no rate, and NaN stands exactly where the numeric branches raise. All tests
take milliseconds.
"""

import math
import warnings

import pytest

from PharmaPy.Mechanisms import PopulationBalanceMechanism

pytestmark = pytest.mark.unit

VOL_FLOW = 3.0e-4  # [m**3/s], a feed of about 1 m**3/h
SLURRY_VOLUME = 1.5  # [m**3]
DILUTION_RATE = 2.0e-4  # [1/s], VOL_FLOW over SLURRY_VOLUME by hand

THIRD_MOMENT = 4.0e16  # [um**3/m3 slurry], a solid fraction of 4 % at kv = 1


@pytest.fixture(autouse=True)
def floating_point_warnings_are_errors():
    """Turn a division by zero in the discarded branch into a failure."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        yield


def test_a_flow_is_divided_by_the_volume_held():
    per_volume = PopulationBalanceMechanism._per_volume

    assert per_volume(VOL_FLOW, SLURRY_VOLUME) == pytest.approx(DILUTION_RATE)
    assert per_volume(-VOL_FLOW, SLURRY_VOLUME) == pytest.approx(
        -DILUTION_RATE)


@pytest.mark.parametrize('volume', [0.0, -SLURRY_VOLUME])
def test_no_volume_gives_no_rate(volume):
    assert PopulationBalanceMechanism._per_volume(VOL_FLOW, volume) == 0.0


@pytest.mark.parametrize(
    'target, current, known, factor',
    [(2.0 * THIRD_MOMENT, THIRD_MOMENT, True, 2.0),
     (0.0, THIRD_MOMENT, True, 0.0),
     # A just-nucleating population can hold a slightly negative moment.
     (0.0, 0.0, True, 0.0),
     (0.0, -THIRD_MOMENT, True, 0.0),
     # No shape to rescale: the numeric branch raises.
     (THIRD_MOMENT, 0.0, True, math.nan),
     (THIRD_MOMENT, -THIRD_MOMENT, True, math.nan),
     # No slurry volume: only a zero mass is accepted, and changes nothing.
     (0.0, THIRD_MOMENT, False, 1.0),
     (THIRD_MOMENT, THIRD_MOMENT, False, math.nan)],
    ids=['rescales', 'empties', 'empties_an_empty_one',
         'empties_a_negative_one', 'nothing_to_rescale',
         'negative_to_rescale', 'unknown_volume_zero_mass',
         'unknown_volume_with_mass'])
def test_rescale_factor(target, current, known, factor):
    found = PopulationBalanceMechanism._rescale_factor(
        target, current, known)  # [-]

    assert found == pytest.approx(factor, nan_ok=True)
