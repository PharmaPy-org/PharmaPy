"""Independent volume, density and transfer-policy contracts on native objects.

A one-nutrient Monod culture closes represented liquid-plus-biomass mass;
cell mass and heat capacity are never inferred from cell counts.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.Bioreactors.construction_checks import density_contract
from PharmaPy.Bioreactors.mechanisms import biological_volume
from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef, StateKey, MaterialContributionBuffer
from PharmaPy.Mechanisms import Mechanism
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import LiquidPhase


EXAMPLES = Path(__file__).parents[1] / 'examples/bioreactors'
BATCH = EXAMPLES / 'generic_batch/inputs'
KINETICS = EXAMPLES / 'generic_chemostat/inputs/kinetics'
MASS_ATOL = 2.e-8  # [kg], one part per million of the 0.02 kg converted substrate
VOLUME_ATOL = 1.e-14  # [m3], 10 pL bookkeeping budget for the fixed 1 L volume
MONOD_RTOL = 2.e-5  # [-], declared 20-ppm trajectory/time target, independent of solver controls


# Build explicit, equal-yield models using maintained native input declarations.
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
        # Select the direct native Monod law independently of the maintained
        # example's later provider-based capacity declarations.
        document['model']['pathways']['uptake_constraints'] = [{
            'identifier': 'nutrient_uptake', 'type': 'monod', 'species': 'nutrient',
            'maximum_parameter': 'rates.uptake.nutrient',
            'half_saturation_parameter': 'affinities.nutrient',
            'mass_transfer_parameter': None, 'saturation_parameter': None}]
        document['rate_provider'] = None
        document['parameters']['rates']['uptake']['nutrient'] = 2.  # [mol/(kgDW h)], gives mu_max=0.2/h at the declared yield
        document['parameters']['affinities']['nutrient'] = 1.  # [mol/m3], same half-saturation
    return document, folder / 'thermo.json'


# Physical basis and independent population/material closure.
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


@pytest.mark.unit
@pytest.mark.parametrize('mass', [1.e-9, 1., 20140.])
def test_density_roundoff_scales_with_inventory(mass):
    """Accept redundant arithmetic and reject a genuine discrepancy at all scales.

    Parameters
    ----------
    mass : float
        Small, laboratory or industrial initial mass [kg].
    """
    density = 1.007  # [kg/L], explicit synthetic constant-mixture assumption
    phase = LiquidPhase(BATCH/'thermo.json', mass=mass, mass_frac=[.02, .98], verbose=False)
    operation = {'initial_volume': {'unit': 'L', 'value': 20000. if mass == 20140. else mass/density},
                 'carrier_density_kg_l': 1., 'density': {
                     'mode': 'constant-mixture', 'unit': 'kg/L', 'value': density}}
    mechanism, report = density_contract(operation, phase)
    assert mechanism is not None and report['mode'] == 'constant-mixture'
    operation['initial_volume']['value'] *= 1.000001  # [-], one-ppm disagreement is not roundoff
    with pytest.raises(ValueError, match='initial_mass_kg must agree'):
        density_contract(operation, phase)


@pytest.mark.unit
def test_omitted_density_uses_native_mixture_not_carrier(tmp_path):
    """A dense solute changes native volume despite an unchanged carrier density.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Disposable explicit thermodynamic input directory.
    """
    thermo = json.loads((BATCH/'thermo.json').read_text())
    thermo['nutrient']['rho_liq'] = 2000.  # [kg/m3], synthetic dense solute
    path = tmp_path/'density.json'
    path.write_text(json.dumps(thermo))
    phase = LiquidPhase(path, mass=1., mass_frac=[.1, .9], verbose=False)  # [kg], [-]
    operation = {'initial_volume': {'unit': 'L', 'value': 1.},
                 'carrier_density_kg_l': 1.}  # [L], [kg/L]
    with pytest.raises(ValueError, match='initial_mass_kg must agree'):
        density_contract(operation, phase)
    operation['initial_volume']['value'] = .95  # [L], 0.1/2 + 0.9/1
    mechanism, report = density_contract(operation, phase)
    assert mechanism is None
    assert report['mode'] == 'native-phase'
    assert phase.vol == pytest.approx(.00095)


# Explicit limiter selection is independent of a mechanism's data requests.
@pytest.mark.unit
@pytest.mark.parametrize('ratio', [.5, 1., 1.05, 2.])
@pytest.mark.parametrize('requests_outlets', [False, True])
def test_native_limiter_policy_is_independent_of_data_request(ratio, requests_outlets):
    """Hard limiting preserves feasible flow; smooth remains the native default.

    Parameters
    ----------
    ratio : float
        Available inventory divided by one-second demand [-].
    requests_outlets : bool
        Whether the real mechanism requests outlet data.
    """
    factors = {}
    for policy in ('smooth', 'hard'):
        phase = LiquidPhase(BATCH/'thermo.json', mass=ratio,
                            mass_frac=[1., 0.], verbose=False)  # [kg], all available mass is substrate
        unit = MultiPhaseVessel(isothermal=True, limiter_policy=policy)
        unit.Phases = phase
        mechanism = Mechanism()
        mechanism.requires_outlet_rates = requests_outlets
        unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), mechanism)]
        unit.compile_structure()
        state = {StateKey('mass_j', PhaseRef('liquid', 0)): np.array([ratio, 0.])}  # [kg]
        buffer = MaterialContributionBuffer(unit.solver_state_collection.material_dim)
        buffer.contributions[buffer.OUTLET] = [-1., 0.]  # [kg/s], one-second demand of 1 kg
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
