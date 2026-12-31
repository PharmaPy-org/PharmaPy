# E. Coli Yeast-Extract Fed-Batch Process — source and assumptions

Open `direct/workflow.ipynb` and run all cells. Each nominal case reads
`mechanism.json` and `thermo.json` from its own folder under `direct/inputs/`.
The workbook plots the trajectories and exports CSV, PNG and SVG files under
`outputs/nominal/`. No source checkout or measurement files are required.

The folder names F10 and F11 identify the corresponding source runs. The
default schedules are illustrative. Both start with 1 L, 15 g/L glucose,
0.15 g/L acetate and 0.0001 g/L biomass. To compare feed timing at similar
doses, F10 delivers 15 mL/h from 16 h to 26.5 h. F11 delivers 10 mL/h for
5 h then 20 mL/h for 5.5 h. Both include two 10 mL samples and one 5 mL
nutrient-free addition.

## Native execution

`ConfiguredRates` evaluates the direct rule graph; `RateReconciledCulture`
reconciles kinetic targets against the declared network constraints. Both use
`build_bioreactor`, `assembly.solve()` and native mass balances.
All species, equations, coefficients, initial amounts, feed compositions and
event schedules come from JSON. `WorkingVolume` integrates declared inlet
flows; native streams supply feed mass. Additions and well-mixed withdrawals
update inventories between ordinary native solves.

Select `mechanism: "configured-kinetics"` using the same top-level input layout as the metabolic models. Fill `model.kinetics.rule_graph`, `species_mass_rates`, and `rate_unit`; inactive sections and `flux_time_unit` remain empty/null. The generic shared capabilities support batch and fed-batch, with named piecewise-constant inlets, additions, and sampling. A flow event replaces its named inlet; zero flow stops it. No organism-specific equations are embedded in the architecture.

`BioreactorUnitConverter` handles input quantities, kinetic source conversion, and output reporting. Initial amounts may use supported mass or molecular units; volume, runtime, output step and maximum solver step use their declared `unit`/`value`. Molecular conversions use the configured species molecular weights.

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

Source: Schröder-Kleeberg et al. (2025), [Modelling of Escherichia coli Batch and Fed-Batch Processes in Semi-Defined Yeast Extract Media](https://doi.org/10.3390/bioengineering12101081). Parameters come from [supplement S3](https://mdpi-res.com/d_attachment/bioengineering/bioengineering-12-01081/article_deploy/bioengineering-12-01081-s001.zip), sheet `3L`, column `GSF_YE_Paper_FedBatch`. Optional reference inputs use the authors’ [pinned TU Berlin records](https://git.tu-berlin.de/bvt-htbd/public/schroeder-kleeberg_2024_ye_model/-/tree/c8d18b53105f695af0d99ee0126544a623b6ff65).

- Acetate production uses the positive net-production sign. The publisher’s [Correction Statement](https://www.mdpi.com/2306-5354/12/10/1081) explicitly identifies the Equation 16 correction; the republished equation agrees with this implementation. The citation is also recorded in `reference/provenance.json`.
- Equation 19 uses biomass carbon content divided by the carbon content of each substrate. Multiplying growth by this ratio converts biomass mass to assimilated substrate mass. This gives `Cx/Ca` and `Cx/Cye` for acetate and yeast extract, using a carbon balance in place of the printed ratios.
- In the reference runs the scheduled feed adds 0.1725 L containing 103.5 g glucose per run. The saved source volume history is consistent with also applying most logged glucose-feed volumes as nutrient-free dilution. That second volume contribution is excluded here.
- Base additions and samples remain separate. Reference volumes before the 0.001 L induction addition at 26.5 h are 1.1061 L (F10) and 1.1008 L (F11). Both runs hold temperature at 303.15 K despite variations in the recorded temperatures.
- The model uses the authors’ feed-logging factor of 1.336 kg/L as an assumed stock density (see `reference/provenance.json`). Stock and base density (1 kg/L for base) affect carrier mass. The recipe specifies feed volume and glucose dose independently. Base is modeled as a nutrient-free addition, without ionic chemistry. Evaporation is omitted.
- The configured BDF Jacobian perturbations avoid a failure near depletion. Absolute tolerance is 1e-15 in native solver units because the initial biomass inventory is of order 1e-7 kg; relative tolerance is 1e-10. These are numerical settings, not fitted biological coefficients.

## Results and limits

Run `MPLBACKEND=Agg python -m pytest tests/Bioreactor/test_bioreactor_ecoli_ye.py tests/Bioreactor/test_bioreactor_oxygen.py tests/Bioreactor/test_bioreactor_source_records.py`.
The tests compare both nominal runs with independent concentration-based Radau balances,
check event inventories and final volumes, and verify equivalent units, renamed
species and Eq. 19 oxygen-demand outputs.

## Optional source replay

From the repository root, point the preparation command at an authorized
checkout of the linked TU Berlin repository at revision
`c8d18b53105f695af0d99ee0126544a623b6ff65`. Use the original JSON and
workbook bytes. The utility verifies the source files, both local property tables,
the extracted records and the reconstructed mechanisms against SHA-256 digests.
It preserves the existing biomass conversion and excludes upstream simulations.

```sh
python examples/bioreactors/ecoli_ye_fed_batch/prepare_reference.py /path/to/checkout
python -m pytest -s tests/Bioreactor/verify_bioreactor_source_records.py
```

In the first notebook cell containing code, set
`INPUT_ROOT = EXAMPLE / 'reference/inputs'` and rerun all cells. Outputs go to
`outputs/reference/`. Keep generated records and inputs local.
`reference/observations.json` maps measured concentrations to
`read_observations` and `predict_measurements` at pre-event times.

### Direct replay against measurements

Each cell gives **RMSE / signed bias** in g/L (prediction minus measurement).
Each sample has equal weight. The audit excludes initial conditions and assigns
the pre-feed sample at 16.5 h to batch. It prints each residual, sample count,
mean absolute error and maximum absolute error.

| Run | Phase | Biomass | Glucose | Acetate |
| --- | --- | ---: | ---: | ---: |
| F10 | Batch | 1.5997 / −1.1178 | 1.8228 / +1.5979 | 0.0592 / −0.0097 |
| F10 | Fed-batch | 2.1225 / +1.3122 | 2.1005 / +1.8725 | 0.1772 / +0.1545 |
| F11 | Batch | 1.5264 / −1.0592 | 0.7522 / +0.0682 | 0.0866 / −0.0583 |
| F11 | Fed-batch | 1.9097 / +1.2276 | 2.6493 / +1.7263 | 0.1314 / +0.0512 |

The audit freezes each RMSE at commit `4b97f77e`, rounded **up** to the next
0.001 g/L from full precision. This limits regression to less than one reporting
increment (1 mg/L). The source supplies no validated assay uncertainty for
deriving experimental acceptance limits.

Oxygen demand is diagnostic. The model omits dissolved-oxygen feedback and
transfer limits and uses the published coefficients without refitting.

### Rate reconciliation

Run `reconciliation/workflow.ipynb` for the same nominal cases with flux
constraints. After source preparation, `verify_scenarios.py` compares stock
and initial biomass assumptions and reports oxygen demand from both kinetic
targets and accepted fluxes. See [the workflow](reconciliation/README.md).
