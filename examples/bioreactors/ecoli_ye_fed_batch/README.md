# E. Coli Yeast-Extract Fed-Batch Process

Run `direct/workflow.ipynb` from the repository to load the two source runs,
build native reactors, solve, plot and export CSV/PNG/SVG trajectories.
The standalone inputs are `direct/inputs/mechanism.json` and
`direct/inputs/F11/mechanism.json`, sharing `inputs/thermo.json`.
Source run identifiers F10 and F11 distinguish the experiments.

`ConfiguredRates` evaluates the JSON equations through the native vessel mass
balances. `WorkingVolume` tracks liquid volume; native streams supply feeds and
scheduled additions and samples update inventories between solves.

Select `mechanism: "configured-kinetics"` using the same top-level input layout as the metabolic models. Fill `model.kinetics.rule_graph`, `species_mass_rates`, and `rate_unit`; inactive sections and `flux_time_unit` remain empty/null. The generic shared capabilities support batch and fed-batch, with named piecewise-constant inlets, additions, and sampling. A flow event replaces its named inlet; zero flow stops it. No organism-specific equations are embedded in the architecture.

`BioreactorUnitConverter` handles input quantities, kinetic source conversion, and output reporting. Initial amounts may use supported mass or molecular units; volume, runtime, output step and maximum solver step use their declared `unit`/`value`. Molecular conversions use the configured species molecular weights. The existing example values and equations are unchanged.

Recipe events also accept explicit quantities, for example:

```json
{
  "event_type": "flow",
  "time": {"value": 60, "unit": "min"},
  "volume_flow": {"value": 1, "unit": "mL/min"},
  "concentrations": {"unit": "g/L", "values": {"glucose": 600}},
  "density": {"value": 1336, "unit": "kg/m3"}
}
```

Use optional `inlet` identifiers for multiple concurrent feeds. `recipe.time_unit` declares the default for numeric event times (hours here); explicit time quantities override it. For additions and samples use `volume: {"value": 10, "unit": "mL"}`. Additions in this example declare `volume_basis: "solution"` to preserve the complete-solution volume basis. Numeric event times use the explicitly declared hours. Runtime inputs require unit-bearing `volume_flow`, `volume`, `concentrations` and `density` quantities; migrate the former unit-suffixed spellings before construction. Absent feed density uses the configured carrier density (1 kg/L here); declare a density for a different stock.

`model.kinetics.rate_unit` declares the rule outputs, such as `g/(L h)` or `mol/(m3 min)`. The converter maps them to kg/(m3 s), then the mechanism multiplies by native volume to obtain kg/s. Rule-graph concentration inputs remain mmol/L, as expected by the existing rule evaluator. Changing a rate-unit label requires expressing the equations and coefficients in that basis; conversion cannot infer the dimensions inside an arbitrary expression. Native inventories remain kg, volume m3, and solver time seconds; exported tables retain h, L, g/L and g. Biomass and lumped yeast fractions use formal 1 g/mol bookkeeping units, not molecular identities. Glucose and acetate use molecular weights of 180.156 and 60.052 g/mol. The isothermal, prescribed-volume inputs use placeholder thermal properties; supply applicable properties before enabling an energy balance.

## Source and corrections

Source: Schröder-Kleeberg et al. (2025), [Modelling of Escherichia coli Batch and Fed-Batch Processes in Semi-Defined Yeast Extract Media](https://doi.org/10.3390/bioengineering12101081). Parameters come from [supplement S3](https://mdpi-res.com/d_attachment/bioengineering/bioengineering-12-01081/article_deploy/bioengineering-12-01081-s001.zip), sheet `3L`, column `GSF_YE_Paper_FedBatch`. Initial states, processed measurements, and operating histories come from the authors' [saved F10/F11 simulations](https://git.tu-berlin.de/bvt-htbd/public/schroeder-kleeberg_2024_ye_model). The reference files retain those processed measurements, including their 0.37 biomass conversion, rather than mixing them with the differently processed supplementary figure spreadsheet.

- Acetate production uses the positive net-production sign. The publisher’s [Correction Statement](https://www.mdpi.com/2306-5354/12/10/1081) explicitly identifies the Equation 16 correction; the republished equation agrees with this implementation. The citation is also recorded in `inputs/provenance.json`.
- Scheduled feed adds 0.1725 L containing 103.5 g glucose per run. The saved source volume history is consistent with also applying most logged glucose-feed volumes as nutrient-free dilution. That second volume contribution is excluded here.
- Base additions and samples remain separate. Final volumes are 1.1061 L (F10) and 1.1008 L (F11).
- Stock density 1.336 kg/L is the authors' feed-logging mass-to-volume factor (recorded in `inputs/provenance.json`), not a documented stock density; with base density 1 kg/L it affects carrier mass, not prescribed feed volume or glucose dose. Base is modeled as a nutrient-free addition, without ionic chemistry. Evaporation is omitted.
- The configured BDF Jacobian perturbations avoid a failure near depletion. Absolute tolerance is 1e-15 in native solver units because the initial biomass inventory is only 7.4e-8 kg; relative tolerance is 1e-10. These are numerical settings, not fitted biological coefficients.

## Verification

Run `MPLBACKEND=Agg python -m pytest tests/Bioreactor/test_bioreactor_ecoli_ye.py tests/Bioreactor/test_bioreactor_oxygen.py tests/Bioreactor/test_bioreactor_source_records.py`.
The tests compare both runs with independent concentration-based Radau balances,
check event inventories and final volumes, and verify equivalent units, renamed
species and Eq. 19 oxygen-demand outputs. Source observations, operating records
and citations are retained in `reference/` and `inputs/provenance.json`.
For optional sampling, `inputs/observations.json` maps the workbook concentrations
to `read_observations` and `predict_measurements` at pre-event times.

Oxygen demand is diagnostic: no dissolved-oxygen feedback or transfer-capacity
constraint is imposed. The source coefficients are used without refitting.
