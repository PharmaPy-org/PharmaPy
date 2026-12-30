"""A phase's derived amounts read its mass once.

A population balance computes a crystal phase's mass on every access, which
takes a third moment, a slurry volume and densities. ``mass_j``, ``moles`` and
``vol`` are read many times per right-hand-side evaluation, so each takes the
mass into a local variable rather than computing it twice (issue #596).
"""

import os
import sys

import numpy as np
import pytest

from PharmaPy.Mechanisms import MomentsPopulationBalance
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase

pytestmark = pytest.mark.unit

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json")

CRYSTAL_MASS_FRAC = [0.0, 0.0, 1.0, 0.0, 0.0]  # [-], pure C of A, B, C, D, solvent
CRYSTAL_DENSITY = 1200.0  # [kg/m**3]
LIQUID_VOLUME = 0.9  # [m**3]
# 1e9 crystals of 464 um per m**3 of slurry at kv = 1: a solid fraction of
# 0.1, so 1 m**3 of slurry around 0.9 m**3 of liquid.
MOMENTS = np.array([1e9, 4.64e11, 2.15e14, 1e17])  # [um**k/m**3 slurry]
CRYSTAL_VOLUME = 0.1  # [m**3]
CRYSTAL_MASS = 120.0  # [kg], CRYSTAL_VOLUME * CRYSTAL_DENSITY


def _mass_computations(evaluate):
    """Return a call's value and how often it computed the crystal mass."""
    counted = MomentsPopulationBalance.get_mass.__code__
    calls = 0

    def count(frame, event, _):
        nonlocal calls
        calls += event == "call" and frame.f_code is counted

    previous = sys.getprofile()
    sys.setprofile(count)
    try:
        value = evaluate()
    finally:
        sys.setprofile(previous)

    return value, calls


def _crystals():
    """Return 120 kg of crystals suspended in 0.9 m**3 of liquid."""
    liquid = LiquidPhase(DATA_PATH, vol=LIQUID_VOLUME,
                         mass_frac=[0.0, 0.0, 0.0, 0.0, 1.0])
    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=CRYSTAL_MASS_FRAC)
    balance = MomentsPopulationBalance(
        solid, target_components="C", solvent_name="solvent",
        moments_init=MOMENTS, density=CRYSTAL_DENSITY, kv=1.0)
    balance.liquid_phase = liquid
    solid.mechanisms = balance

    return solid


@pytest.mark.parametrize("amount, expected", [
    ("mass_j", CRYSTAL_MASS * np.array(CRYSTAL_MASS_FRAC)),  # [kg]
    ("vol", None),  # [m**3], over the phase's own density
    ("moles", None),  # [mol]
])
def test_an_amount_computes_the_crystal_mass_once(amount, expected):
    solid = _crystals()
    if amount == "vol":
        expected = CRYSTAL_MASS / solid.density  # [m**3]
    elif amount == "moles":
        expected = CRYSTAL_MASS * 1000.0 / solid.mw[2]  # [mol], mw in [g/mol]

    value, computations = _mass_computations(lambda: getattr(solid, amount))

    assert computations == 1
    np.testing.assert_allclose(value, expected, rtol=1e-12)
