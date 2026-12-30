"""Slurry volume change of crystallization, and the cost of asking for it.

Crystallizing solute leaves the liquid at its liquid density and arrives at
the crystal density, so the slurry volume changes by
``m_dot * (1/rho_crystal - 1/rho_liquid)``. The population balances evaluate
this at every right-hand-side call (issue #596).
"""

import json
import os
import sys

import numpy as np
import pytest

from PharmaPy.Mechanisms import MomentsPopulationBalance
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ThermoModule import MissingPropertyError, ThermoPhysicalManager

pytestmark = pytest.mark.unit

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json")

MASS_FRAC = [0.0, 0.0, 0.2, 0.0, 0.8]  # [-], A, B, C, D, solvent
CRYSTAL_MASS_FRAC = [0.0, 0.0, 1.0, 0.0, 0.0]  # [-], pure C
LIQUID_DENSITY = 1200.0  # [kg/m**3], of C in compound_database.json
CRYSTAL_DENSITY = 1500.0  # [kg/m**3], not the liquid's, so the volume changes
CRYSTAL_MASS_RATE = 0.06  # [kg/s] from the liquid into the crystals
# 0.06/1500 - 0.06/1200 = 4e-5 - 5e-5
VOLUME_RATE = -1.0e-5  # [m**3/s]


def _calls(function, evaluate):
    """Count the calls of a function while ``evaluate`` runs."""
    counted = function.__code__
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


@pytest.mark.parametrize("rate", [CRYSTAL_MASS_RATE, -CRYSTAL_MASS_RATE],
                         ids=["crystallizing", "dissolving"])
def test_the_slurry_volume_follows_the_two_densities(rate):
    """The same rate with the crystal density given or read."""
    liquid = LiquidPhase(DATA_PATH, vol=1.0, mass_frac=MASS_FRAC)
    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=CRYSTAL_MASS_FRAC)
    balance = MomentsPopulationBalance(
        solid, target_components="C", solvent_name="solvent",
        moments_init=np.zeros(4), density=CRYSTAL_DENSITY, kv=1.0)
    solid.mechanisms = balance
    species_rates = np.array([0.0, 0.0, -rate, 0.0, 0.0])  # [kg/s]
    expected = np.sign(rate) * VOLUME_RATE  # [m**3/s]

    read = balance.transfer_volume_rate(rate, species_rates, liquid)
    given = balance.transfer_volume_rate(rate, species_rates, liquid,
                                         CRYSTAL_DENSITY)

    assert liquid.rho_liq[2] == LIQUID_DENSITY
    assert read == pytest.approx(expected, rel=1e-12)
    assert given == read


def test_complete_data_skips_the_check_for_a_missing_pure_density(tmp_path):
    """Only a missing density can be refused (issue #596)."""
    with open(DATA_PATH, encoding="utf-8") as handle:
        database = json.load(handle)
    del database["A"]["rho_liq"]
    gap = tmp_path / "gap.json"
    gap.write_text(json.dumps(database), encoding="utf-8")
    complete = ThermoPhysicalManager(DATA_PATH)
    lacking = ThermoPhysicalManager(str(gap))
    crystallizing = np.array([0.0, 0.0, 1.0, 0.0, 0.0])  # [-], only C moves
    check = ThermoPhysicalManager._check_species_rows

    assert _calls(check, complete.getDensityPure) == 0
    assert _calls(check, lambda: complete.getDensityPure(
        weights=crystallizing)) == 0
    assert _calls(check, lambda: lacking.getDensityPure(
        weights=crystallizing)) == 1
    with pytest.raises(MissingPropertyError, match=r"\['A'\].*'rho_liq'"):
        lacking.getDensityPure()
