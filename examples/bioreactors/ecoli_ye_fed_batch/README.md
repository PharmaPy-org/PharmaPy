# E. Coli Yeast-Extract Fed-Batch Process — source and assumptions

Run [direct/workflow.ipynb](direct/workflow.ipynb) for configured kinetics or
[reconciliation/workflow.ipynb](reconciliation/workflow.ipynb) for rate reconciliation.
Both load inputs, build native reactors, solve, plot and export.
Each route has standalone F10 and F11 configurations in its `inputs/` and
`inputs/F11/` folders, sharing `inputs/thermo.json` and the source records here.
Tests compare both routes with independently implemented concentration balances.
Neither route is refitted to improve agreement.

## Native execution

`ConfiguredRates` evaluates the direct rule graph; `RateReconciledCulture`
reconciles kinetic targets against the declared network constraints. Both use
`build_bioreactor`, `assembly.solve()` and native mass balances.
All species, equations, coefficients, initial amounts, feed compositions and
event schedules come from JSON. `WorkingVolume` integrates declared inlet
flows; native streams supply feed mass. Additions and well-mixed withdrawals
update inventories between ordinary native solves.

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
- Stock density 1.336 kg/L is the authors' feed-logging mass-to-volume factor (see the feed record basis below), not a documented stock density; with base density 1 kg/L it affects carrier mass, not prescribed feed volume or glucose dose. Base is modeled as a nutrient-free addition, without ionic chemistry. Evaporation is omitted.
- The configured BDF Jacobian perturbations avoid a failure near depletion. Absolute tolerance is 1e-15 in native solver units because the initial biomass inventory is only 7.4e-8 kg; relative tolerance is 1e-10. These are numerical settings, not fitted biological coefficients.

## Results and limits

The notebooks generate forward CSV and PNG/SVG exports under their configured output folders. Outputs are excluded from Git. Tests generate validation evidence
in temporary directories and compare against the source observations and an
independent concentration-based Radau calculation. Measurement-only RMSE appears in the feed-scenario table below;
the source-supplied initial biomass is excluded from those scores.
For optional sampling, `inputs/observations.json` maps the workbook concentrations
to `read_observations` and `predict_measurements` at pre-event times.

Native trajectories are checked against independently implemented balances away from event discontinuities. Tests also check event conservation, multiple inlets and stopping, sampling of biological inventories, final volume, equivalent units, and renamed species with a different recipe.

The reproduction uses the authors' calibrated coefficients. Final biomass is
about 44 g/L versus about 40 g/L in the saved source simulation; the simulated
late acetate trajectories also differ. These are comparisons between model
outputs, separate from the timestamp-matched experimental comparison below.
The following audit examines feed accounting, initial biomass
and oxygen demand without refitting those coefficients.

Run the independent numerical checks with:

```sh
MPLBACKEND=Agg python -m pytest tests/Bioreactor/test_bioreactor_ecoli_ye.py -q
```

## Feed-volume source audit

The authors' repository at revision `c8d18b53105f695af0d99ee0126544a623b6ff65`
identifies `Feed` as `Cumulated_feed_volume_glucose`. Its original
`ExpData/3L_cultivation/Generic_Excel_Sheet_GSF_F10F11.xlsx` labels the two
channels **Glu (Feed [V])** and **Glu (Profile)**. Base and samples occupy
separate columns; the saved acid and medium additions are empty. The extracted
[operating records](reference/operating_records.json) preserve these original
observations and their source identity.

This evidence identifies two descriptions of the same glucose feed, rather than
a documented second liquid addition. The current inputs already count the
nominal glucose profile's solution volume once. No feed or carbon-kinetics
parameters were changed by this audit.

| Quantity over the modeled 26.5 h | F10 | F11 |
| --- | ---: | ---: |
| Nominal profile integral, glucose [g] | 103.5 | 103.5 |
| Nominal solution volume at 600 g/L [L] | 0.1725 | 0.1725 |
| Sum of logged glucose-feed additions [L] (balance mass / 1336 g/L) | 0.125374 | 0.125524 |
| Separate base additions [L] | 0.0696 | 0.0643 |
| Samples removed [L] | 0.136 | 0.136 |
| Current final liquid volume [L] | 1.1061 | 1.1008 |
| Historical saved simulation final volume [L] | 1.217926 | 1.216519 |

The historical final-volume excess is consistent with including most logged
feed additions a second time. The actual source simulator is an external
`ecoli_sim_and_pe` submodule whose code was unavailable for this audit; this is
an inference from input identities and saved volume histories, not a source-code
trace. The recorded induction addition occurs at the endpoint of this
pre-induction model and is not added to improve agreement.

The retained inputs reproduce the nominal 103.5 g glucose profile with its
solution volume counted once. The logged mass implies a different delivered
dose, quantified below.

### Feed record basis and glucose-dose uncertainty

The logged glucose-feed channel is gravimetric. Every `Feed` value multiplied by
1336 is an exact multiple of 0.1 g in both runs, while base and sample volumes are
exact multiples of 0.1 mL. The logged "volumes" are therefore balance masses
divided by 1336 g/L, and the 1.336 kg/L used for the configured stock is that
processing factor, not a documented stock density. The logs fix the delivered
solution mass, 167.5 g (F10) and 167.7 g (F11). They do not fix the delivered
glucose (mass fraction x mass) or volume (mass / true density).

The `Profile` channel is read here as the glucose mass-rate setpoint [g/h]
(4.8 g/h / 600 g/L = 0.008 L/h, the configured first flow). Over the logged
window it integrates to 102.53 g, about 0.61 of the logged solution mass. On the
21.6 g/h plateau (23.675-25.675 h) the setpoint glucose is 0.59-0.61 of the
logged solution mass in every half hour, consistent with a dosing controller
that assumed a 60 % w/w stock. Logged mass in the ramp intervals is 1-10 % above
that relationship, and the first and last
intervals deviate strongly, consistent with transitions shifted from the nominal
schedule. With otherwise nominal rates, the last interval implies the final
reduction at about 25.80-25.81 h instead of 26 h. Half-hour logging cannot
resolve the other transition times.

The nominal 172.5 mL would require about 230 g solution at 1.336 kg/L, exceeding
the logged mass. The sensitivity scenarios instead use the logged mass with
20 °C aqueous-glucose reference densities: approximately 1.28 kg/L for 60% w/w
and 1.22 kg/L for 600 g/L. These are graph readings rounded to 0.01 kg/L from
[Nordic Sugar, page 18, Figure 1](https://www.nordzucker.com/en/wp-content/uploads/2020/08/Functional_prop_on_tech_level_uk_2020.pdf#page=18),
using the **glucose** curve, not the sucrose table or glucose-syrup curves.
The second corresponds to mass fraction 600/(1000 × 1.22) ≈ 0.492.
These reference scenarios do not establish experimental stock temperature,
composition or solution stability. They replace the uncited 1.27/1.217 values;
the nominal process inputs and source data are unchanged.

The reproducible scenarios below use the exact logged solution masses, 167.5 g
(F10) and 167.7 g (F11), while retaining nominal feed-transition times. They
supersede the earlier approximate 101.5/83.4 g scenario totals: 60% of the logged
mass is 100.5/100.62 g. No timing correction or refitting is folded into these
composition/volume scenarios.

| Scenario | F10 glucose [g] | F11 glucose [g] | F10 final volume [L] | F11 final volume [L] |
| --- | ---: | ---: | ---: | ---: |
| Retained nominal, 600 g/L | 103.5 | 103.5 | 1.106100 | 1.100800 |
| Logged mass, stock 60% w/w at 1.28 kg/L | 100.5 | 100.62 | 1.064459 | 1.059316 |
| Logged mass, stock 600 g/L at 1.22 kg/L | 82.377 | 82.475 | 1.070895 | 1.065759 |

Run `python examples/bioreactors/ecoli_ye_fed_batch/applicability.py --output <folder>`
to save configurations, trajectories, scenario ranges, measurement-time RMSE,
oxygen diagnostics and content hashes. [provenance.json](inputs/provenance.json)
records the physical assumptions. The source-supplied time-zero biomass is
retained as an initial condition and excluded from measurement RMSE. The plotted
envelope spans the declared scenarios; it is not a confidence interval.

| Run / scenario | Biomass RMSE [g/L] | Glucose RMSE [g/L] | Acetate RMSE [g/L] |
| --- | ---: | ---: | ---: |
| F10 nominal | 1.85937 | 1.87115 | 0.10722 |
| F10 60% stock | 1.98239 | 1.73096 | 0.10564 |
| F10 600 g/L stock | 1.71340 | 2.96815 | 0.19713 |
| F11 nominal | 1.71400 | 1.63870 | 0.10170 |
| F11 60% stock | 1.84198 | 1.52317 | 0.11533 |
| F11 600 g/L stock | 1.75190 | 3.02505 | 0.24610 |

Initial-biomass sensitivity uses 7.4e-5 g/L multiplied by 1/1.1 and 1.1.
Final acetate spans 0.02162–0.12453 g/L for F10 (nominal 0.04512 g/L) and
0.02305–0.10359 g/L for F11 (nominal 0.04534 g/L). Auxiliary and liquid
biomass change together. The factors are −9.09% and +10% changes, symmetric
on a logarithmic scale. The severalfold endpoint change shows strong relative
sensitivity near depletion; this sweep is not a fitted uncertainty interval.

### Acetate observations and the late depletion prediction

Compare observations at their timestamps, not against the later 26.5 h endpoint:

| Source experiment | Last measured time [h] | Measured acetate [g/L] | Predicted at that time [g/L] | Predicted at 26.5 h [g/L] |
| --- | ---: | ---: | ---: | ---: |
| F10 | 24.0 | 0.83 | 1.01592 | 0.04512 |
| F11 | 25.5 | 1.00 | 1.04763 | 0.04534 |

The supplied records contain no acetate measurement at 26.5 h, so they do not
establish a 1 g/L endpoint error. After the final feed reduction,
predicted glucose falls to about 0.0057 g/L. The configured glucose inhibition
of acetate uptake then weakens, allowing rapid acetate consumption. The
biomass sweep changes the timing and extent of that predicted depletion.

F10's low measured oxygen overlaps the late feed period. Oxygen limitation
could reduce respiratory acetate consumption, but these observations do not
identify that mechanism, and F10 oxygen observations do not establish the
cause of F11 behavior.
The endpoint prediction therefore remains a sensitive extrapolation beyond the
acetate observations, rather than an observed late-acetate discrepancy.

## Oxygen uptake and its limits

Both direct and reconciliation mechanisms for source experiments F10 and F11 report the paper's Eq. 19 oxygen demand using
native algebraic outputs: `specific_oxygen_uptake_liquid0` [g O2/(gDW h)] and
`oxygen_uptake_liquid0` [g O2/(L h)]. The latter is specific demand multiplied
by biomass concentration. Eq. 19 is evaluated as printed. The direct workflow checks these outputs alongside carbon
trajectories. The reconciliation reports are kinetic predictions, not necessarily accepted network fluxes when constraints change the kinetic targets.

The oxygen yields come from S3, sheet `3L`, column `GSF_YE_Paper_FedBatch`:
1.067, 1.067 and 1.163 g O2/g substrate for glucose, acetate and yeast extract.
Carbon contents come from S3 `Constants`, `LabScale`: biomass 0.041,
glucose/acetate 1/30 and yeast extract 0.0364 C-mol/g. Equations, coefficients,
units and output bases are explicit mechanism inputs. Reported rates add no
integrated state and do not change the carbon balances.

The [oxygen observations](reference/oxygen_observations.json) reach 2% and
5.1% air saturation in F10/F11, below the 30% control target. The model
calculates demand without dissolved-oxygen feedback, so growth may be
overpredicted during oxygen-limited periods.

Transfer-coefficient, agitation, aeration-control and sensor-response inputs
for source Eqs. 20–21 are missing. The calculation below therefore reports
the required transfer product, rather than a dissolved-oxygen trajectory.

At the minimum recorded DOT:

| Run | Time [h] | Measured DOT [% air saturation] | Demand [g O2/(L h)] | Required kLa times C* [g O2/(L h)] |
| --- | ---: | ---: | ---: | ---: |
| F10 | 25.90056 | 2.0 | 12.81119 | 13.07264 |
| F11 | 17.76417 | 5.1 | 2.62536 | 2.76645 |

The consecutive sampled readings below the nominal 30% control target that
contain these minima span 23.31056–26.07972 h (F10) and 17.74333–17.86833 h
(F11). These groups are obtained directly from the ordered oxygen records by
splitting whenever a reading reaches or exceeds 30%; other below-target groups
also occur. They identify sampled periods for caution, not exact continuous
crossing times or a biological critical-oxygen threshold. The complete timestamped
observations and demands remain in the diagnostic CSVs.

At each sensor timestamp the workflow computes `OUR/(1 - DOT/100)` from native
reported demand. Interpreting this as `kLa*C*` assumes a quasi-steady oxygen
balance, negligible storage and liquid-flow oxygen terms, and a sensor
saturation basis matching `C*`. Probe dynamics are omitted. For a freshwater
reference at 30 °C, moist air at 760 mmHg and zero salinity,
[FAO section 4, Table I (EIFAC 1986)](https://www.fao.org/4/ac183e/ac183e04.htm)
gives `C* = 7.54 mg/L = 0.00754 g/L`. Dividing the required transfer products
by this reference gives **1734 h⁻¹ for F10 and 367 h⁻¹ for F11**. These are
required coefficients under the stated reference, not measured vessel values.
F10's late demand requires substantial transfer capacity; vessel feasibility
cannot be inferred from the 3 L size alone. Broth solubility, gas enrichment,
pressure and actual transfer performance determine the comparison. Eight F10
and three F11 readings have
undefined/nonpositive driving force; their diagnostic values are flagged NaN
and the raw observations are retained.

The reconciliation configuration also reports `accepted_oxygen_uptake_liquid0`:
the same oxygen accounting equation evaluated from accepted oxidative, acetate,
yeast-fraction and maintenance fluxes. The original `oxygen_uptake_liquid0`
remains the kinetic target. At the two nominal minima both agree to numerical
precision; active constraints can separate them. Both demands, transfer products
and water-reference coefficients are exported. An accepted flux is not itself
proof of oxygen-transfer feasibility.

The [tests](../../../tests/Bioreactor/test_bioreactor_feed_scenarios.py) check
percent conversion, exact-time/event-side alignment and invalid driving forces,
plus both nominal workflows against ordinary native solves.

## Forward provenance

[inputs/provenance.json](inputs/provenance.json) records source revisions,
transformation history, sharing conditions, parameter units/bases and reported
source bounds. It explicitly distinguishes the authors' fitted coefficients
from this unfitted forward reproduction. Source estimation settings are retained
as metadata, not silently converted into statistical weights.

The [forward-record guide](../../../doc/online_docs/bioreactors/USER_GUIDE.md#5-save-and-reload-forward-provenance)
shows how to snapshot inputs, observations, predictions and native fields and
reload them for another solve. Generated records belong in temporary or ignored
output directories. This uses the native Experiment/Measurement API from #346 and native
CalibrationRecord serialization.
