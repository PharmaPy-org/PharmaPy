"""Native limiter selection independent of mechanism data requests.

Both two- and four-species native phases retain the original policy cases.
Only the substrate component has inventory or withdrawal.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.DataClasses import (IntraPhaseProcess, PhaseRef, StateKey,
                                  MaterialContributionBuffer)
from PharmaPy.Mechanisms import Mechanism
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import LiquidPhase


THERMO = Path(__file__).parent / 'fixtures/native_four_species.json'


# Explicit limiter selection is independent of a mechanism's data requests.
@pytest.mark.unit
@pytest.mark.parametrize('thermo', [
    THERMO,
    Path(__file__).parents[1] / 'examples/bioreactors/generic_batch/inputs/thermo.json',
], ids=['native-four-species', 'biological-two-species'])
@pytest.mark.parametrize('ratio', [.5, 1., 1.05, 2.])
@pytest.mark.parametrize('requests_outlets', [False, True])
def test_native_limiter_policy_is_independent_of_data_request(ratio, requests_outlets, thermo):
    """Hard limiting preserves feasible flow; smooth remains the native default.

    Parameters
    ----------
    thermo : pathlib.Path
        Original two- or four-species property fixture; only the first carries material.
    ratio : float
        Available inventory divided by one-second demand [-].
    requests_outlets : bool
        Whether the real mechanism requests outlet data.
    """
    species_count = len(json.loads(thermo.read_text()))
    fractions = np.zeros(species_count)  # [-], pure first-species inventory.
    fractions[0] = 1.  # [-]
    factors = {}
    for policy in ('smooth', 'hard'):
        phase = LiquidPhase(thermo, mass=ratio,
                            mass_frac=fractions, verbose=False)  # [kg], all available mass is substrate
        unit = MultiPhaseVessel(isothermal=True, limiter_policy=policy)
        unit.Phases = phase
        mechanism = Mechanism()
        mechanism.requires_outlet_rates = requests_outlets
        unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), mechanism)]
        unit.compile_structure()
        state = {StateKey('mass_j', PhaseRef('liquid', 0)): ratio * fractions}  # [kg]
        buffer = MaterialContributionBuffer(unit.solver_state_collection.material_dim)
        buffer.contributions[buffer.OUTLET] = -fractions  # [kg/s], one-second demand of 1 kg
        scales = unit.calculate_scale(buffer, state)
        factors[policy] = 1. if scales is None else scales[0]  # [-]
    assert factors['hard'] == pytest.approx(min(ratio, 1.))
    # Known native smoothing polynomial, independently evaluated at the boundary.
    if ratio == 1.:
        assert factors['smooth'] == pytest.approx(.975)
    if ratio == 1.05:
        assert factors['smooth'] == pytest.approx(.99375)


@pytest.mark.unit
def test_native_limiter_option_rejects_unknown_policy():
    """An unknown finite choice must not select plausible alternative physics."""
    assert MultiPhaseVessel().limiter_policy == 'smooth'
    assert MultiPhaseVessel(limiter_policy='hard').limiter_policy == 'hard'
    with pytest.raises(ValueError, match='limiter_policy must be smooth or hard'):
        MultiPhaseVessel(limiter_policy='typo')
