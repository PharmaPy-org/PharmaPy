# WP3 delivery: capabilities and verification

This table maps WP3.1/WP3.2 implementation and tests to the saved criteria for
[#361](https://github.com/PharmaPy-org/PharmaPy/issues/361),
[#364](https://github.com/PharmaPy-org/PharmaPy/issues/364) and
[#365](https://github.com/PharmaPy-org/PharmaPy/issues/365), captured November 1–2,
2026. “Covered” denotes implemented and tested functionality.

## Selected case and responsibility

| Item | Recorded selection |
|---|---|
| Baseline case | E. Coli Yeast-Extract Fed-Batch Process; source runs F10/F11 |
| Organism and mode | *Escherichia coli*, fed-batch; biomass, glucose and acetate observations |
| Data and assumptions | [Source audit, recipes and limitations](../../../examples/bioreactors/ecoli_ye_fed_batch/README.md); [source identity, transformations and sharing conditions](../../../examples/bioreactors/ecoli_ye_fed_batch/reference/provenance.json) |
| Implementation/reconciliation owner | QHuckaba |
| Designated domain reviewer | andres9403 |
| Optional network case | [Reduced E. coli batch dFBA demonstration](../../../examples/bioreactors/batch_ecoli_dfba/README.md#scientific-source), attributed to Mahadevan et al. (2002) |
| Hybrid/estimation demonstration | [Doyle synthetic training and held-out workflow](../../../examples/bioreactors/Doyle_Exercise_4_15/README.md) |

## Requirement-by-requirement evidence

Test paths below are relative to `tests/Bioreactor/`, except where stated.
Each test exercises real PharmaPy objects or an explicitly independent numerical
reference.

| Requirement | Implementation and verification | Assessment |
|---|---|---|
| **361.1:** Record organism/system, mode, shareable data, reviewer and owner | Selection above; provenance retains source revisions, hashes, transformations and sharing restrictions. [test_bioreactor_provenance.py](../../../tests/Bioreactor/test_bioreactor_provenance.py), [test_bioreactor_source_records.py](../../../tests/Bioreactor/test_bioreactor_source_records.py). | **Recorded.** |
| **361.2:** Biomass, substrate, product and relevant oxygen states; kinetics, yields, feeds, units and defensible assumptions | Maintained reconciliation inputs and frozen direct reference; explicit unit conversion, feed-density/composition audit, optional oxygen-demand outputs in both routes and [explicit feed/initial-biomass scenarios](../../../examples/bioreactors/ecoli_ye_fed_batch/verify_scenarios.py). [test_bioreactor_ecoli_reconciliation.py](../../../tests/Bioreactor/test_bioreactor_ecoli_reconciliation.py), [test_bioreactor_oxygen.py](../../../tests/Bioreactor/test_bioreactor_oxygen.py), [test_construction_contracts.py](../../../tests/Bioreactor/test_construction_contracts.py). | **Implemented:** carbon/biomass/byproduct equations, nominal recipes and oxygen-demand outputs. The case audit specifies feed ambiguity and the quasi-steady kLa*C* calculation; dissolved-oxygen/control dynamics are not modeled. |
| **361.3:** Conservation and nominal/boundary behavior through public solve and measurement outputs | Native material/energy balances, declared-invariant and independent-ledger audits, infeasibility propagation, explicit inventory error budgets. [test_bioreactor_known_answer.py](../../../tests/Bioreactor/test_bioreactor_known_answer.py), [test_bioreactor_shared_physics.py](../../../tests/Bioreactor/test_bioreactor_shared_physics.py), [test_bioreactor_volume.py](../../../tests/Bioreactor/test_bioreactor_volume.py), [test_forward_audit.py](../../../tests/Bioreactor/test_forward_audit.py), [test_inventory_acceptance.py](../../../tests/Bioreactor/test_inventory_acceptance.py), [test_bioreactor_observations.py](../../../tests/Bioreactor/test_bioreactor_observations.py); native [tests/test_material_rate_limiting.py](../../../tests/test_material_rate_limiting.py). | **Implemented:** inventory and balance audits, including explicit reporting of omitted pool data. |
| **361.4:** Documented kinetics substitution boundary | [rate_providers.py](../../../PharmaPy/Bioreactors/rate_providers.py), [mechanisms.py](../../../PharmaPy/Bioreactors/mechanisms.py) and the [user guide](USER_GUIDE.md). [test_bioreactor_rate_providers.py](../../../tests/Bioreactor/test_bioreactor_rate_providers.py), [test_bioreactor_mechanism_interchange.py](../../../tests/Bioreactor/test_bioreactor_mechanism_interchange.py). | **Covered.** Replacement rates share the native reactor contract. |
| **361.5:** Repeatable simulation and measured-field predictions suitable for calibration | [construction.py](../../../PharmaPy/Bioreactors/construction.py), [observations.py](../../../PharmaPy/Bioreactors/observations.py); exact-time/event-side sampling, named fields, explicit units and independent replay. [test_bioreactor_observations.py](../../../tests/Bioreactor/test_bioreactor_observations.py), [test_bioreactor_workflow_notebooks.py](../../../tests/Bioreactor/test_bioreactor_workflow_notebooks.py), [test_bioreactor_estimation_handoff.py](../../../tests/Bioreactor/test_bioreactor_estimation_handoff.py). | **Covered:** forward simulation and estimation handoff. |
| **364.1:** Cited network/case, uptake bounds, objective, coupling, units and validity assumptions | Reduced-network case above; [Metabolic/pathways.py](../../../PharmaPy/Metabolic/pathways.py), network declarations and source documentation. [test_bioreactor_dae.py](../../../tests/Bioreactor/test_bioreactor_dae.py), [test_bioreactor_known_answer.py](../../../tests/Bioreactor/test_bioreactor_known_answer.py), [test_pathway_objective_scaling.py](../../../tests/Bioreactor/test_pathway_objective_scaling.py). | **Covered:** reduced-network, instantaneous flux optimization. |
| **364.2:** Flux-solve/ODE handoff, infeasibility and reproducible backend configuration | `PathwayMetabolism`, `ConfiguredPathwayModel`, shared inventory availability and native integrators. [test_bioreactor_provider_routes.py](../../../tests/Bioreactor/test_bioreactor_provider_routes.py), [test_bioreactor_shared_physics.py](../../../tests/Bioreactor/test_bioreactor_shared_physics.py), [test_bioreactor_adaptive_inventory.py](../../../tests/Bioreactor/test_bioreactor_adaptive_inventory.py). | **Covered.** Infeasible solves raise errors while preserving stoichiometry. |
| **364.3:** Conservation and independently checkable flux/dynamic case before empirical use | Analytical constrained fluxes, independent piecewise balances, objective-coordinate invariance and default primary-optimal-face source ranges. [test_bioreactor_known_answer.py](../../../tests/Bioreactor/test_bioreactor_known_answer.py), [test_bioreactor_objective_units.py](../../../tests/Bioreactor/test_bioreactor_objective_units.py), [test_forward_audit.py](../../../tests/Bioreactor/test_forward_audit.py). | **Implemented and tested.** Primary-optimal-face ranges expose nonunique source predictions. |
| **364.4:** Interchangeable mechanistic and dFBA kinetics | Same builder, phases, reactor balances and observation interface. [test_bioreactor_mechanism_interchange.py](../../../tests/Bioreactor/test_bioreactor_mechanism_interchange.py), [test_bioreactor_pathway_corrections.py](../../../tests/Bioreactor/test_bioreactor_pathway_corrections.py). | **Implemented and tested.** |
| **364.5:** Executable documentation, optional-backend tests and usable baseline without dFBA dependencies | Maintained batch workbook; SciPy/HiGHS route; marked Assimulo tests; isolated missing-Assimulo import tests. [test_bioreactor_workflow_notebooks.py](../../../tests/Bioreactor/test_bioreactor_workflow_notebooks.py), [test_bioreactor_dae.py](../../../tests/Bioreactor/test_bioreactor_dae.py), [test_bioreactor_qualification.py](../../../tests/Bioreactor/test_bioreactor_qualification.py); [tests/test_optional_assimulo_imports.py](../../../tests/test_optional_assimulo_imports.py). | **Covered.** Reduced pathways run with SciPy/HiGHS. |
| **365.1:** Rate inputs/outputs, units, ordering, domain and derivative availability | Named-provider contracts, validated named kinetic unit declarations, explicit parameter bindings and native numerical differentiation. [test_bioreactor_named_kinetics.py](../../../tests/Bioreactor/test_bioreactor_named_kinetics.py), [test_kinetic_unit_contracts.py](../../../tests/Bioreactor/test_kinetic_unit_contracts.py), [test_bioreactor_estimation_handoff.py](../../../tests/Bioreactor/test_bioreactor_estimation_handoff.py). | **Covered.** Named forms check declared units; custom graphs require user-specified dimensions. Sensitivities use numerical differentiation. |
| **365.2:** Mechanistic and representative hybrid/surrogate on the same reactor contract | Named mechanistic forms, affine/hybrid providers and optional bounded positive multiplicative corrections. [test_bioreactor_example_selection.py](../../../tests/Bioreactor/test_bioreactor_example_selection.py), [test_bioreactor_example_corrections.py](../../../tests/Bioreactor/test_bioreactor_example_corrections.py), [test_bioreactor_hybrid_correction.py](../../../tests/Bioreactor/test_bioreactor_hybrid_correction.py). | **Implemented and tested.** Neutral corrections preserve the mechanistic trajectory. The [structural-mismatch comparison](../../../examples/bioreactors/Doyle_Exercise_4_15/README.md#structural-mismatch-and-a-fitted-interpolation-provider) adds a fitted interpolation provider through the same native reactor contract; [independent provider and balance checks](../../../tests/Bioreactor/test_bioreactor_mismatch.py) cover units, ordering and domain rejection. |
| **365.3:** Positivity/conservation and actionable unsupported-domain behavior | Provider validity policy, unchanged native balances, coupled inventory feasibility and explicit numerical acceptance. [test_bioreactor_rate_providers.py](../../../tests/Bioreactor/test_bioreactor_rate_providers.py), [test_bioreactor_pathway_corrections.py](../../../tests/Bioreactor/test_bioreactor_pathway_corrections.py), [test_inventory_acceptance.py](../../../tests/Bioreactor/test_inventory_acceptance.py). | **Implemented:** rate-sign preservation, inventory feasibility and declared-balance checks. |
| **365.4:** Reproducible simulation/estimation, provenance and training/validation limits | Doyle training-only native fit, untouched held-out condition, native `CalibrationRecord` export/load, tamper checks and relocated replay/refitting. [test_bioreactor_calibration_workflow.py](../../../tests/Bioreactor/test_bioreactor_calibration_workflow.py), [test_bioreactor_estimation_stress.py](../../../tests/Bioreactor/test_bioreactor_estimation_stress.py). | **Implemented and tested.** A separate Andrews-truth dataset compares Monod, hybrid and fitted table kinetics, retaining interpolative and extrapolative holdouts, training-only fits and failed starts. Existing record replay remains unchanged. |

## Additional delivered capability

Batch, fed-batch and continuous/chemostat operation use the native reactor classes;
[test_bioreactor_continuous.py](../../../tests/Bioreactor/test_bioreactor_continuous.py) checks dilution, washout and known equilibria.
Non-isothermal operation reuses native energy accounting, utilities, mixing and
temperature controllers. [test_bioreactor_thermal.py](../../../tests/Bioreactor/test_bioreactor_thermal.py) checks analytic heating and
cooling, temperature-dependent kinetics and heat capacity, feed/event enthalpy,
state ordering and agreement with direct native construction.

The numerical qualification separates physical assumptions from solver settings.
Independent conservation budgets, explicit tolerance sweeps, different estimation
seeds and derivative refinement are required evidence; failed coarse trials remain
reported. Source-range diagnostics describe mathematical nonuniqueness on an LP
optimal face, not a probability distribution for biological fluxes.

## Related work

Shared-record adoption by other processes (#351), WP3.3 experiment design and
perfusion are outside this delivery.
