"""Independent tests for the capabilities introduced at this stack head."""

from pathlib import Path
import numpy as np
from PharmaPy.Bioreactors import PathwayMetabolism
from PharmaPy.Bioreactors.mechanisms import WorkingVolume
from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef, StateKey
from PharmaPy.IntegratorBackends import AssimuloBackend, ScipyBackend
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import LiquidPhase
def _definition():
    """Declare the synthetic model used by this module's real collaborators.

    Returns
    -------
    dict
        Model declaration; scientific units and bases follow the explicit fixture fields.
    """
    return {
        "state_ids": ["glucose", "acetate", "oxygen"],
        "pathway_ids": ["v1", "v2", "v3", "v4"],
        "exchange_matrix": [
            [0, -9.46, -9.84, -19.23],
            [-39.43, 0, 1.24, 12.12],
            [-35, -12.92, -12.73, 0],
        ],
        "growth_coefficients": [1, 1, 1, 1],
        "objective_coefficients": [1, 1, 1, 1],
        "parameters": {
            "glucose_half_saturation": 0.015,
            "glucose_uptake_max": 10,
            "oxygen_mass_transfer": 7.5,
            "oxygen_saturation": 0.21,
            "oxygen_uptake_max": 15,
        },
        "uptake_constraints": [
            {
                "identifier": "glucose_uptake",
                "type": "monod",
                "species": "glucose",
                "maximum_parameter": "glucose_uptake_max",
                "half_saturation_parameter": "glucose_half_saturation",
            },
            {
                "identifier": "oxygen_uptake",
                "type": "transfer-cap",
                "species": "oxygen",
                "maximum_parameter": "oxygen_uptake_max",
                "mass_transfer_parameter": "oxygen_mass_transfer",
                "saturation_parameter": "oxygen_saturation",
            },
        ],
        "pathway_bound_rules": [
            {
                "type": "disable-at-depletion",
                "species": "acetate",
                "pathways": ["v1"],
            }
        ],
        "depletion_tolerance": 1e-8,
        "problem_name": "test pathway allocation"
    }


def test_pathway_mechanism_is_dimension_independent():
    payload = _definition()
    payload["pathway_ids"] = ["growth"]
    payload["exchange_matrix"] = [[-1], [0], [-1]]
    payload["growth_coefficients"] = [1]
    payload["objective_coefficients"] = [1]
    payload["pathway_bound_rules"] = []
    mechanism = PathwayMetabolism(payload, 1e-6)
    assert mechanism.model.pathway_ids == ("growth",)


def test_pathway_mechanism_runs_inside_native_multiphase_vessel():
    thermo = (
        Path(__file__).parents[2]
        / "tests/fixtures/native_four_species.json"
    )
    molecular_weights = np.array([180.156, 60.052, 31.998])
    species_moles = np.array([0.0108, 0.0004, 0.00021])
    solute_mass = species_moles * molecular_weights / 1000.0
    mass_j = np.r_[solute_mass, 1.0 - solute_mass.sum()]
    phase = LiquidPhase(thermo, mass=1.0, mass_frac=mass_j, verbose=False)
    mechanism = PathwayMetabolism(_definition(), 1e-6)
    volume = WorkingVolume(phase, phase.vol)  # [m3], explicitly fixed broth volume
    phase.mechanisms = [mechanism, volume]

    vessel = MultiPhaseVessel(integrator=AssimuloBackend({"maxh": 1.0}), isothermal=True)
    vessel.Phases = phase
    phase_ref = PhaseRef("liquid", 0)
    vessel.intraphase_processes = [IntraPhaseProcess(phase_ref, mechanism), IntraPhaseProcess(phase_ref, volume)]
    vessel.compile_structure()

    state = vessel.create_solver_init_states()
    rates = vessel.unit_model(0.0, state)
    assert rates.shape == state.shape
    assert np.isfinite(rates).all()
    biomass_slice = vessel.solver_state_collection.slices[StateKey("biomass_kg", phase_ref)]
    assert rates[biomass_slice][0] > 0.0
    assert mechanism.last_provider_result.provider_id == "pathway-optimization"
    assert mechanism.last_provider_result.units["growth_rate"] == "1/h"


def test_adaptive_backend_enforces_depletion_as_a_hard_boundary():
    thermo = Path(__file__).parents[2] / "tests/fixtures/native_four_species.json"
    payload = _definition()
    payload["pathway_ids"] = ["growth"]
    payload["exchange_matrix"] = [[-1.0], [0.0], [0.0]]
    payload["growth_coefficients"] = [1.0]
    payload["objective_coefficients"] = [1.0]
    payload["uptake_constraints"] = [
        {
            "identifier": "glucose_uptake",
            "type": "constant",
            "species": "glucose",
            "maximum_parameter": "glucose_uptake_max",
        }
    ]
    payload["pathway_bound_rules"] = []
    solute_mass = np.array([1e-9, 0.0, 0.0])
    phase = LiquidPhase(thermo, mass=1.0,
                        mass_frac=np.r_[solute_mass, 1.0 - solute_mass.sum()],
                        verbose=False)
    mechanism = PathwayMetabolism(payload, 1e-6, flux_time_unit="1/s")
    volume = WorkingVolume(phase, phase.vol)  # [m3], explicitly fixed broth volume
    phase.mechanisms = [mechanism, volume]
    # rtol/atol are scipy's own defaults, which this case used before consolidation.
    unit = MultiPhaseVessel(integrator=ScipyBackend({"max_step": 0.1, "rtol": 1e-3, "atol": 1e-6},
                                                    inventory_boundaries=True), isothermal=True)
    unit.Phases = phase
    ref = PhaseRef("liquid", 0)
    unit.intraphase_processes = [IntraPhaseProcess(ref, mechanism), IntraPhaseProcess(ref, volume)]
    unit.solve_unit(time_grid=np.linspace(0.0, 2.0, 21), verbose=False)
    glucose = np.asarray(unit.result.mass_j_liquid0)[:, 0]
    assert np.all(glucose >= 0.0)
    assert glucose[-1] == 0.0


def test_pathway_policy_annotation_resolves_on_supported_python():
    """Resolve the optional policy on real supported interpreters, including 3.9."""
    from collections.abc import Mapping
    from typing import get_args, get_type_hints
    from PharmaPy.Metabolic.pathways import PathwayModelDefinition

    annotation = get_type_hints(PathwayModelDefinition)["secondary_optimization"]
    assert set(get_args(annotation)) == {Mapping, type(None)}
