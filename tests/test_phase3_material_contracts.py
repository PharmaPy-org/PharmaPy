"""Independent tests for the capabilities introduced at this stack head."""

import json
from pathlib import Path
import numpy as np
import pytest
from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.Bioreactors.mechanisms import biological_volume
from PharmaPy.Phases_Refactored import LiquidPhase
EXAMPLES = Path(__file__).parents[1] / 'examples/bioreactors'


BATCH = EXAMPLES / 'generic_batch/inputs'


KINETICS = EXAMPLES / 'generic_chemostat/inputs/kinetics'


MASS_ATOL = 2.e-8  # [kg], one part per million of the 0.02 kg converted substrate


VOLUME_ATOL = 1.e-14  # [m3], 10 pL bookkeeping budget for the fixed 1 L volume


MONOD_RTOL = 2.e-5  # [-], declared 20-ppm trajectory/time target, independent of solver controls


def culture_case(configured=False):
    """Declare concentration-dependent assimilation on one working-volume basis.

    Parameters
    ----------
    configured : bool
        Represent biomass as a liquid species rather than an auxiliary mass.

    Returns
    -------
    tuple
        Canonical input and thermodynamic path, with 1 L working volume,
        0.02 kg substrate and 0.0001 kg biomass.
    """
    folder = KINETICS if configured else BATCH
    document = json.loads((folder / 'mechanism.json').read_text())
    document['operation'].update(mode='batch', volume_policy='working-volume')
    document['operation']['runtime'] = {'unit': 'h', 'value': 30.}  # [h], reaches near-complete conversion
    document['numerical']['step'] = {'unit': 'h', 'value': .5}  # [h], reporting only
    document['recipes'] = {'batch': []}
    document['state']['species']['amounts']['nutrient'] = .2  # [mol], MW 100 g/mol gives 0.02 kg
    if configured:
        document['parameters']['rates'].update(growth=.2, uptake=2.)  # [1/h], [mol/(kgDW h)]
        document['model']['kinetics']['constants']['half_saturation'] = 1.  # [mmol/L], equal to mol/m3
        document['operation']['initial_mass_kg'] = 1.0001  # [kg], liquid plus explicitly represented biomass
        document['operation']['density'] = {'mode': 'constant-mixture', 'value': 1.0001, 'unit': 'kg/L'}
    else:
        rule = document['model']['pathways']['uptake_constraints'][0]
        rule.update(type='monod', half_saturation_parameter='affinities.nutrient')
        document['parameters']['affinities']['nutrient'] = 1.  # [mol/m3], same half-saturation
    return document, folder / 'thermo.json'


@pytest.mark.integration
@pytest.mark.parametrize('solver_rtol', [1.e-7, 1.e-9])
def test_monod_routes_agree_through_complete_batch_conversion(solver_rtol):
    """Use the integrated Monod equation across a hundredfold tolerance refinement.

    Parameters
    ----------
    solver_rtol : float
        Adaptive relative tolerance [-]; both runs must satisfy the same
        independent material, volume and concentration accuracy requirements.
    """
    trajectories = []
    for configured in (False, True):
        document, thermo = culture_case(configured)
        document['numerical']['relative_tolerance'] = solver_rtol  # [-]
        assembly = build_bioreactor(document, thermo_path=thermo)
        history, = assembly.solve()
        masses = history.mass_j_liquid0  # [kg], native phase species order
        names = list(assembly.phase.name_species)
        nutrient = masses[:, names.index('nutrient')]  # [kg]
        biomass = (masses[:, names.index('biomass')] if configured
                   else np.asarray(history.biomass_kg_liquid0).reshape(-1))  # [kgDW]
        volume = np.asarray(history.vessel_vol).reshape(-1)  # [m3]
        np.testing.assert_allclose(volume, .001, rtol=0., atol=VOLUME_ATOL)
        np.testing.assert_allclose(nutrient + biomass, .0201, rtol=0., atol=MASS_ATOL)
        total = masses.sum(axis=1) + (0. if configured else biomass)  # [kg], explicit represented ledger
        np.testing.assert_allclose(total, 1.0001, rtol=0., atol=MASS_ATOL)
        assert nutrient[-1] < MASS_ATOL
        assert biomass[-1] == pytest.approx(.0201, abs=MASS_ATOL)
        # Integrating dS/dt=-mu_max*(B-S)*S/(K+S) gives this exact implicit time.
        resolved = (nutrient > 1.e-6) & (nutrient < .019)  # [kg], avoid logarithms near endpoints
        assert resolved.any()
        total_reactive = .0201  # [kg], initial S+X
        half_mass = .0001  # [kg], K=1 mol/m3 times 1 L times 0.1 kg/mol
        predicted_h = (half_mass / total_reactive * np.log(.02 / nutrient[resolved])
            + (1. + half_mass / total_reactive) * np.log(biomass[resolved] / .0001)) / .2  # [h]
        np.testing.assert_allclose(predicted_h, history.time[resolved] / 3600., rtol=MONOD_RTOL, atol=0.)
        trajectories.append((nutrient / volume, biomass / volume))  # [kg/m3]
    np.testing.assert_allclose(trajectories[0], trajectories[1], rtol=MONOD_RTOL, atol=MASS_ATOL/.001)


@pytest.mark.unit
@pytest.mark.parametrize('policy', [None, 'native'])
def test_auxiliary_population_rejects_implicit_or_native_volume(policy):
    """Reject unsupported volume rather than silently changing its meaning.

    Parameters
    ----------
    policy : str or None
        Unsupported explicit policy or omitted policy.
    """
    document, thermo = culture_case()
    if policy is None:
        document['operation'].pop('volume_policy', None)
    else:
        document['operation']['volume_policy'] = policy
    with pytest.raises(ValueError, match='require volume_policy=working-volume'):
        build_bioreactor(document, thermo_path=thermo)


@pytest.mark.unit
def test_direct_auxiliary_volume_requires_real_working_volume():
    """Direct construction obeys the same physical basis as the JSON builder."""
    phase = LiquidPhase(BATCH/'thermo.json', mass=1., mass_frac=[.02, .98], verbose=False)
    with pytest.raises(ValueError, match='require WorkingVolume'):
        biological_volume(phase)
