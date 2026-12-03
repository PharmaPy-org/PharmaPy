# Configuring a native bioreactor

## 1. Choose the biological model

| Input mechanism | Choose when | Starting example |
| --- | --- | --- |
| `configured-kinetics` | You have explicit volumetric biological source equations or fitted source-rate models. | `Doyle_Exercise_4_15` |
| `pathway-lp` | A reduced pathway map and objective determine feasible activity under uptake capacities. | `generic_batch` |
| `rate-reconciled-culture` | Predicted/observed rate targets need reconciliation with a metabolic network. | `tests/Bioreactor/fixtures/reconciliation/analytic_balances` |

These are model choices, not organism restrictions. Supply a defensible model,
units and parameters for your process; the simulator does not infer missing biology.

## 2. Configure and run

Copy an example's two inputs. `mechanism.json` includes `operation` for physical
setup, conditions and recipe selection, and `numerical` for solver settings.
It also declares initial
species/populations, equations or network, parameters and feed/sample recipe.
`thermo.json` supplies the native phase properties needed by that run. Blank
properties are not zero; populate them before using additional thermal/phase physics.

```python
import json
from pathlib import Path
from PharmaPy.Bioreactors import build_bioreactor

folder = Path('examples/bioreactors/generic_batch/inputs')
model = json.loads((folder / 'mechanism.json').read_text())
assembly = build_bioreactor(model, thermo_path=folder / 'thermo.json')
histories = assembly.solve(verbose=False)
```

The example notebooks show CSV/PNG/SVG exports from native DynamicResult histories.
Use the shared [input templates](templates/README.md) for complete schemas. The
following fragments show the active choices, not complete runnable input documents.
Only schema version 3 is accepted; separate case/mechanism and unversioned inputs
require migration. Declare scalar event units with `operation.recipe.time_unit`,
or use explicit `time: {unit, value}` quantities. `volume`, `volume_flow`, `density`
and `target_concentration` use `{unit, value}`; `concentrations` uses `{unit, values}`.
Output-step units do not define recipe time. Events beyond runtime are errors.

Direct kinetics select `mechanism: "configured-kinetics"` with
`model.kinetics.rule_graph`, `species_mass_rates` (species → output rule), and
`rate_unit`, e.g. `g/(L day)`. Unmapped species have no biological source.
dFBA selects `mechanism: "pathway-lp"` and supplies `model.pathways` with state/pathway
IDs, exchange/growth/objective coefficients and uptake constraints. Reconciliation
selects `mechanism: "rate-reconciled-culture"` with `network`, kinetic output maps,
explicit flux bases and a reconciliation policy. Keep inactive sections empty.

### Optional pathway selection among primary optima

In `model.pathways`, add this optional configuration, replacing the identifiers
and scales with those of your declared pathways:

```json
"secondary_optimization": {
  "policy": "scaled-minimum-norm",
  "reference_scales": {"pathway_a": 1.0, "pathway_b": 2.0}
}
```

The primary objective and constraints remain unchanged. On that optimal face,
the solver minimizes `sum((v_j / reference_scales[j])**2)`. Every pathway needs
one finite positive scale, in the same units and normalization as its flux.
Scales define a modeling preference, not fitted trajectory corrections or an
inferred enzyme cost. Rename or reorder scales with their associated pathways;
convert them with the flux coordinates when changing units.

The result reports `closure_policy_id = highs:pathway-lp:scaled-minimum-norm`
and the negative squared norm as `secondary_objective` (maximization convention).
Failed feasibility or optimality checks raise an error. Omitting the field, or
setting it to `null`, retains a deterministic numerical selection. Primary-optimum
exchange and growth intervals are reported by default, including when a secondary
policy selects one flux vector. Distinct admissible source rates remain visible;
a unique numerical allocation is not a biologically validated prediction.

### Non-isothermal operation in the same input file

Omitting `operation.thermal`, or selecting `{"mode": "isothermal"}`, preserves
the existing fixed-temperature calculation. `operation.temperature_k` is the
initial liquid temperature [K]. To integrate temperature, add to the **existing**
`operation` object:

```json
"thermal": {
  "mode": "adiabatic",
  "heat_generation_w": {
    "op": "multiply",
    "args": [{"parameter": "coefficients.substrate_enthalpy_j_kg"},
             {"source_rate": "substrate"}]
  }
}
```

Define that coefficient in the existing `parameters.coefficients` group, with
its source, physical basis and valid temperature range documented. In this
example it is reaction enthalpy per kg of substrate **consumed** [J/kg]: a
negative exothermic value times a negative substrate source [kg/s] gives
positive heat generation [W]. The example is a configuration pattern, not a
universal biological heat yield. Do not sum enthalpy-per-conversion estimates
for both a substrate and its product and thereby count the same heat twice.

`heat_generation_w` is a declarative expression in watts, positive into the
liquid. Explicit `0.0` means intentionally neglecting biological heat. The
expression uses the existing arithmetic, parameter and constant leaves;
`source_rate` reads the current mechanism's **accepted** species source [kg/s]
after optimization/reconciliation, never its unconstrained kinetic target.
These sources exclude inlet/outlet withdrawal but include any physical transfer
represented inside that mechanism. Choose the heat basis accordingly. These
are net biological heat models: account explicitly for temperature-dependent
reaction enthalpy and untracked biomass/gas streams if relevant. Formation
enthalpies and heats of mixing are not inferred from reduced metabolic maps.

All three biological formulations expose live `{"state": "temperature_k"}`
[K] to their kinetic providers. Use it in an explicitly parameterized Arrhenius
or other justified biological relationship; no temperature law is applied
automatically. `conditions.temperature_k`, if supplied, remains static metadata
and is not a substitute for the live state. Existing provider validity-domain
rules can bound a graph node exposing temperature and reject extrapolation.
The heat expression additionally exposes `{"state": "time_s"}` [s].

For heating/cooling, select `"mode": "heat-transfer"` and add `heat_transfer`
inside the same thermal object. Use the actual native constructor names:

```json
"heat_transfer": {
  "h_conv": 100.0,
  "diam": 0.1,
  "area_base": 0.0,
  "utility": {"temp_in": 290.0, "mass_flow": 0.1, "h_conv": 100.0}
}
```

These numbers are a **synthetic configuration example**, not recommended design
coefficients. They construct an overall coefficient of 50 W/(m2 K) from two
100 W/(m2 K) film coefficients. Supply values appropriate to your equipment.

| Native key | Meaning |
| --- | --- |
| `h_conv` | Vessel-side film coefficient [W/(m2 K)], positive. |
| `diam` | Vessel diameter [m], positive. |
| `area_base` | Additional wetted base area [m2], nonnegative; omitted uses the native zero default. |
| `ht_mode` | Optional native `jacket` (default) or `bath`; native coil geometry remains unsupported. |
| `utility.temp_in` | Fixed utility inlet temperature [K], positive. |
| `utility.h_conv` | Utility-side film coefficient [W/(m2 K)], positive. |
| `utility.mass_flow` or `utility.vol_flow` | Exactly one positive flow, [kg/s] or [m3/s], passed to `CoolingWater`. |

The earlier local flat spellings (`vessel_coefficient_w_m2_k`,
`utility_coefficient_w_m2_k`, `diameter_m`, `base_area_m2`,
`utility_temperature_k`, `utility_mass_flow_kg_s`) remain accepted as a complete
legacy declaration; mixed naming schemes are rejected.

This uses the existing water utility, its documented constant properties,
`1/U = 1/h_vessel + 1/h_utility`, and native wetted area `A = 4V/diameter +
base_area`. The vessel receives `-UA(T-T_utility)` [W]. It is the native
constant-inlet utility model, not a finite-capacity dynamic jacket or coil.
Adiabatic means no utility heat exchange; feeds may still carry enthalpy.

For an imposed temperature ramp, select the existing native controller rather
than solving a second temperature equation:

```json
"thermal": {
  "mode": "prescribed-temperature",
  "temperature_profile": {"temp_zero": 300.0, "rate": 0.02}
}
```

This synthetic example requests 300 K at zero time, increasing by 0.02 K/s.
The profile passes the native `Commons.temp_ufun` parameters unchanged:
`T(t) = temp_zero + rate * (t - t_zero)`, with optional `t_zero` [s] defaulting
to the native zero. Time is always seconds, independently of recipe/runtime
units. Set `operation.temperature_k` to the profile's value at time zero;
inconsistent initial conditions or nonpositive temperatures during the run
are rejected. A zero rate specifies a constant prescribed temperature.
`SimpleTemperatureController` handles batch/fed-batch; the existing
`ContinuousVesselController` combines the same temperature profile with native
level control for continuous culture. Reset restores the controller's seed.

As in native PharmaPy, prescribed temperature **replaces** the energy balance
and assumes adequate external temperature control. This mode does not require
unused Cp correlations, accepts neither a heat-generation expression nor a
utility declaration, and does not calculate required control duty or prove
cooling capacity. Physical boluses are brought to the prescribed temperature
by that ideal-control assumption. Use the energy-balanced modes to predict
thermal excursions. General control schedules beyond the exposed native linear
ramp and dynamic utility models remain separate parity work.

Populate actual applicable `cp_liq` correlations in the **existing**
`thermo.json`; the shipped isothermal examples intentionally leave them blank.
Native coefficients use the native database's molar polynomial convention,
not mass-specific Cp. Missing properties raise an error rather than acquiring
fabricated values. Positive heat capacity and the liquid-phase property model's
validity over the simulated range are scientific prerequisites. The native
balance is `sum(m_i Cp_i) dT/dt = Q_biology + Q_utility + Q_flows`.
The thermal holdup is the native liquid phase: auxiliary cell-count or dry-
biomass bookkeeping states do not automatically add a separate heat capacity.
The chosen liquid property model must represent the intended culture holdup.

`flow`, `feed`, and `stock_to_target` recipe entries may specify `temperature_k`.
Omission means the liquid temperature when that feed is started/added; a
continuous inlet then retains that inlet temperature until changed. Bolus
additions conserve integrated sensible enthalpy, including temperature-dependent
Cp, through the unchanged native `Containers.Mixer.solve_unit` and its
no-heat-of-mixing assumption. Sampling leaves temperature
unchanged. Isothermal operation continues to hold the specified temperature.

Native histories report `global_temp` [K] and, with a utility, `q_ht` [W], positive
out of the vessel. An existing observation declaration can select a temperature
field using `"quantity": "temperature", "species": null, "unit": "K"` (or
`"degC"`); its usual time columns, field ordering and pre/post-event selection
are unchanged. No new user input file or solver is required.

Prefer the adaptive SciPy backend for coupled thermal kinetics and qualify its
tolerances against independent balances. The existing fixed-step backend also
integrates temperature, with first-order accuracy requiring step refinement;
an exact population update does not make the coupled thermal step exact.
`tests/Bioreactor/test_bioreactor_thermal.py` verifies analytical adiabatic
conversion, bath cooling, continuous/fed-batch sensible heating, bolus mixing,
temperature feedback, Kirchhoff heat with changing mixture Cp, all twelve
mode/process combinations against directly constructed native `RxnKinetics`
reactors, prescribed control/reset, missing-Assimulo operation, and native
optimization-to-heat handoffs. These synthetic
cases establish numerical contracts, not organism-specific thermal validation.

## 3. Replace kinetics without replacing the reactor

### Select a named relationship

Use the [runnable kinetics-selection template](templates/README.md#kinetics-selection)
to start with `"relationship": "monod"`. Its graph already contains explicit
species conversions and growth/consumption mappings. `monod` resolves to
`saturating-uptake`; `haldane` and `andrews` resolve to
`substrate-inhibited-growth`; `pirt` resolves to `maintenance-uptake`.
All original names remain supported. Each selection must supply its required
inputs; changing a name does not invent missing parameters or change the rate's
physical role. `PharmaPy.Bioreactors.relationship_catalog()` returns the complete
current catalog with fill-in expressions and unit contracts.

The [relationship catalog](../../../PharmaPy/Bioreactors/TECHNICAL_SUMMARY.md#biological-relationships)
defines the supported equations, slots, units, domains and boundary behavior.
It includes Monod, Haldane–Andrews substrate inhibition, Pirt maintenance,
Luedeking–Piret composition and first-order death. These are mathematical
choices; they do not infer a metabolic network or activate biological processes.
Named relationships normalize into the existing rule graph within the single
combined schema-3 input. Explicit and named expressions may coexist.

For example, use the introducing synthetic kinetics fixture, retaining its
mass-concentration conversion and replacing only its mechanistic growth expression:

```python
folder = Path('tests/Bioreactor/fixtures/wp32_kinetics/inputs')
model = json.loads((folder / 'hybrid.json').read_text())
graph = model['model']['kinetics']['rule_graph']
growth_rule = next(rule for rule in graph if rule['identifier'] == 'mu_mechanistic')
growth_rule['expression'] = {
    'relationship': 'saturating-uptake',
    'inputs': {
        'maximum': {'parameter': 'rates.mu_max'},
        'substrate': {'ref': 'substrate_g_l'},
        'half_saturation': {'parameter': 'affinities.Ks'},
    },
}
assembly = build_bioreactor(model, thermo_path=folder / 'thermo.json')
histories = assembly.solve(verbose=False)
```

`mu_mechanistic` is gross specific growth [1/h]; `substrate_g_l` is already
converted from the snapshot's mmol/L using that species' formal molecular
weight. Keep `growth=mu*biomass` and its consistent substrate consumption mapping.
For substrate inhibition select `substrate-inhibited-growth` and add the slot
`inhibition_constant: {"parameter": "affinities.Ki"}`, with an explicitly supplied
positive Ki [g/L]. This changes the scientific model; the Doyle textbook does not
supply or validate Ki. Reassess its biological domain and uncertainty accordingly.

For death, `first-order-death` takes `coefficient` [1/time] and `population` in
the chosen viable amount/concentration basis. It returns a positive loss
magnitude; explicitly subtract it from viable growth and declare any dead-pool
destination. For maintenance or product formation use the catalog's existing
`maintenance-uptake` and `yield-sum` recipes. Neither net dX/dt nor a rate already
including dilution or death is a substitute for gross synthesis.

### Provider substitution


The built-in `rule-graph` provider evaluates declared kinetic expressions and
returns `RateProviderResult`: named finite rates, matching units, provider identity,
version, validity status and diagnostics. Declare `output_units` for every output.
Optional `validity_domain` bounds refer to named rules; explicitly choose
`extrapolation: "error"` or `"allow"` when bounds are supplied.

For a custom model, call `register_rate_provider(name, factory)` before construction.
The factory receives the declaration, model definition and expected output names.
Its instance implements `evaluate(snapshot, conditions)`. Concentrations in the
snapshot use mmol/L; population and other state fields retain their declared bases.
Direct kinetics outputs match `species_mass_rates` and `rate_unit`. Reconciliation
outputs match the configured flux bases. Pathway uptake providers return
nonnegative capacities in mol/(kgDW time), with time matching `flux_time_unit`.
Replace coupled outputs consistently to preserve the declared balances.

Whole mechanisms are interchangeable for one case through the same
`build_bioreactor` call. `tests/Bioreactor/test_bioreactor_mechanism_interchange.py`
solves `generic_batch` and `generic_fed_batch` with their `pathway-lp` mechanism
and with `configured-kinetics` rules that encode the LP optimum; both routes match
the closed-form biomass and nutrient solution. Configured kinetics have no
population state, so biomass is declared as a phase species in an extended
thermo file. Those runs end before nutrient depletion, so they do not compare
the LP's depletion switching.

The optional correction below reuses this rule-graph provider. Other registered
providers must implement the same explicit rate and validity contract.

## 4. Predict measured fields

A measurement declaration (for example
`examples/bioreactors/ecoli_ye_fed_batch/inputs/observations.json`) names each
measured field, the phase species it measures, `quantity: "concentration"`, the
reported unit (such as `g/L` or `mmol/L`), the source-file `time_key` and
`value_key`, and `event_side`. At a scheduled event time the solution holds the
state before and after the event; `pre` selects the first, `post` the last after all events at that instant.

```python
from PharmaPy.Bioreactors import read_observations, sampling_times, predict_measurements

observations = read_observations(declaration, reference["measurements"])
histories = assembly.solve(report_times=sampling_times(observations))
prediction = predict_measurements(assembly, histories, declaration, observations)
```

Each field keeps its own sampling grid; paired samples are stably sorted by time. Times are in seconds and
values use the declared unit; concentrations are species inventory divided by the
recorded liquid volume. `report_times` adds the sampling times to the native
grid, so predictions come from accepted solver states rather than interpolation.
Adaptive SciPy steps are unchanged by reporting. Fixed-step grids define the
numerical method, so their sampling times must already lie on the grid.
Missing observations are omitted from the source, never encoded as NaN.

`prediction.measurements[field].x` contains sorted times [s] and
`.values` contains the corresponding concentrations. Both
observations and predictions are native `Experiment` objects containing native
`Measurement` objects, including explicit `event_side` metadata. The importer
stably sorts paired samples to satisfy the shared API; repeated times keep their
relative order. Original source rows remain in `observations.kwargs["source_data"]`.
Invert `np.argsort(source_times, kind="stable")` to recover their original order.

## 5. Save and reload forward provenance

Forward and fitted records share PharmaPy's `CalibrationRecord`, `DataSource`,
`ParameterRecord`, `Transformation` and `FieldRecord` contracts. There is no
bioreactor-specific JSON schema. This replaces the unreleased `make_record`,
`write_record`, `read_record` and `record_observations` dictionary API: use native
record construction, `.save()`, `CalibrationRecord.load()` and `.experiments`.

The maintained example helper constructs these native objects and checks input
snapshot identity before replay. From the repository root, with a canonical
combined process input and existing metadata loaded:

```python
from PharmaPy.Records import CalibrationRecord
from examples.bioreactors._shared.records import (
    forward_record, native_fields, replay_forward,
)

record = forward_record(
    "F10", case, thermo, declaration, reference["measurements"],
    provenance=dict(manifest["provenance"], origin="literature"),  # This source is published literature.
    parameter_metadata=manifest["parameter_metadata"],
    revision=revision,  # Actual code revision; identify local changes explicitly.
    predictions=prediction,
    fields=native_fields(assembly.unit, histories, "F10"),
)
record.save(output_dir / "forward-record.json")
loaded = CalibrationRecord.load(output_dir / "forward-record.json")
replay, histories, prediction = replay_forward(loaded, output_dir / "replay")
```

The record stores canonical process, thermo, declaration and original observation
snapshots in native experiment callback inputs. Replay reconstructs the existing
thermo input at the new destination, verifies SHA-256 content identities, and
calls the public builder. Hashes detect changed content; they are not
authentication. Native `CalibrationRecord.load()` alone validates its own record
contract; the example replay boundary additionally checks snapshot hashes,
complete parameter coverage and prediction grids.

Native ordered records survive JSON key sorting. Every parameter retains its
unit, basis and source bounds or explanation for unspecified bounds. Source
search bounds are provenance, not new forward solver constraints. Native fields
retain units, component columns and state/algebraic identity; names identify
segments, preserving discontinuous boundary samples. No quality attribute is
invented. Unfitted records have `ParameterRecord.fitted is None` and no optimizer
execution. Published source weighting settings remain documented transformations;
they do not become statistically justified uncertainties or fitted results.

## 6. Report algebraic kinetic quantities

Configured kinetics accept optional `model.kinetics.reported_rates` entries;
reconciled kinetics place these under `model.kinetics.kinetic_outputs.reported_rates`:

```json
"reported_rates": {
  "oxygen_uptake": {
    "rule": "oxygen_uptake",
    "unit": "g/(L h)",
    "basis": "g oxygen per litre of liquid per hour"
  }
}
```

The named rule must exist and any replacement rate provider must return it with
its declared unit. This registers a native postprocessed field (for example
`oxygen_uptake_liquid0`); it does not add a material source or solver state.
Values use the declared reporting unit without implicit conversion. Equations
must therefore match their units and basis, just as for other rule expressions.
A `rule` reports a kinetic target. Reconciled reports can instead declare an
`expression`, for example `{"accepted_flux": "growth"}`, with its `unit` and
`basis`. Such expressions use the accepted instantaneous network fluxes at each
reported state, with native inlet/withdrawal supply included. Flux leaves retain
the original reaction coordinates: expressions must explicitly convert amount,
population and time bases. They do not reconstruct historical fixed-step averages.

The E. Coli Yeast-Extract Fed-Batch Process retains `oxygen_uptake_liquid0` for
kinetic demand and adds `accepted_oxygen_uptake_liquid0` for the accepted network.
Neither output adds dissolved-oxygen balances or control dynamics.

## 7. Verify before scientific use

Run `python -m pytest -q -p no:cacheprovider -o pythonpath=. tests/Bioreactor` in
the documented Python 3.11 environment. Tests select headless plotting themselves.
For a new process, assess inventory/constraint residuals, time-step/tolerance
refinement, rate-provider domain coverage and independent measurements. Numerical
verification, approximation accuracy and biological validation are different claims.

## Continuous culture

Set `operation.mode` to `continuous` to build the native `ContinuousReactor`.
Existing named flow events specify sterile or nutrient-containing inlets, in the
same units used for fed-batch. The native volume controller targets the initial
liquid volume, with a well-mixed outlet. At that target, total outlet flow equals
total inlet flow. With no flow, there is no imposed dilution.

Phase species and separate biomass, cells and product inventories leave with the
liquid. Exposure integrals do not. For pathway and reconciliation mechanisms,
finite-step feasibility includes signed outlet withdrawals before accepting
metabolic fluxes. `operation.material_limiter` explicitly selects `smooth` (the unchanged native
default) or `hard` (exact feasible transfer limit). Requesting outlet rates never
changes that choice. Hard limiting has a derivative kink at the availability
boundary; qualify adaptive behavior for the selected model. Infeasible fluxes and failed
integration remain errors; this does not implement cell retention or perfusion.

`working-volume` enables additive inlet/outlet volume accounting and explicit
solution-density hooks on native streams. `native` retains native mass/density
volume. Samples and boluses change volume immediately; the native controller
then relaxes toward its initial target when inlet flow permits. Constant-volume analytical chemostat
formulas apply at the target with balanced continuous flows.

See [generic chemostat](../../../examples/bioreactors/generic_chemostat/README.md)
for source inputs and a notebook. Its configured and pathway models encode the
same Monod law and are checked against analytical dilution, yield balance,
positive equilibrium and washout. Reconciliation receives the same transport
contract; this is not experimental validation of a continuous biological model.

## Optional configurable kinetic correction

Any named relationship can include an optional `correction`. For example, with
an earlier `substrate_g_l` rule explicitly converting the species concentration
to g/L, the following expression selects Monod and a supplied log correction:

```json
{
  "relationship": "monod",
  "inputs": {
    "maximum": {"parameter": "rates.mu_max"},
    "substrate": {"ref": "substrate_g_l"},
    "half_saturation": {"parameter": "affinities.Ks"}
  },
  "correction": {
    "type": "exponential-saturation",
    "parameters": {"theta": 0.15, "reference_concentration": 1.0},
    "concentration_unit": "g/L",
    "input": "substrate_g_l"
  }
}
```

Here 0.15 [-] and 1 g/L are illustrative user choices, not fitted coefficients
or biological defaults. The result is `base * exp(theta*x/(x+reference_concentration))`.
Theta must be finite and may be positive, negative or zero. The reference
concentration must be finite and strictly positive. Theta zero recovers the base
for valid finite inputs; a positive multiplier preserves its sign and zeros.
All nine relationship families, aliases, and nested compositions are supported.

`input` as a string names an earlier graph rule, **not automatically a species**.
An ordinary graph expression is also accepted. `concentration_unit` declares the
common basis of the input and reference concentration; it does not convert an
arbitrary expression. Supported units are the existing mass/volume and
molar/volume units. Concentration nodes still read mmol/L; perform any mass-basis
conversion explicitly. Keep input concentrations in the declared physical domain
(normally nonnegative), using the existing provider validity configuration.
No extrapolation policy, biological validity interval or correction strength is
inferred. Nonfinite evaluated rates remain errors.

Correction parameters also accept `{"parameter": "corrections.theta"}` or a
`{"constant": "feature_scale_g_l"}` reference. Parameter bindings stay live
through native estimation: parameters are replaced before graph expansion.
Unknown fields/types/units, missing bindings and invalid scalar values are errors.
`relationship_catalog()` includes correction descriptions and fill-in templates.


## Shared estimation callback

`simulate_measurements(parameters, time_s, case=..., parameter_names=...,
declaration=..., thermo_path=...)` builds a fresh native process for each
parameter trial and returns an array of shape `(n_times, n_fields)`. Times are
seconds; requested order and duplicates are preserved. Columns follow the
observation declaration, in each field's declared concentration or temperature
unit. Parameter names are existing dotted scalar paths in the original JSON
parameter groups, in vector order; no parameter or physical basis is inferred.

Use the existing `Experiment`, `Measurement` and `ParameterEstimation` APIs for
observation identity, missing data, weighting, residual ordering and fitting.
This callback supplies predictions; it does not implement a second estimator or
analytic parameter sensitivities. The current shared estimator's default
finite-difference steps remain nonzero at zero-valued parameters. Use its
existing options for model-scaled increments and qualify them by refinement.
Native input, validity-domain, infeasibility and solver failures propagate; a
failed trial does not modify the original inputs or a subsequent trial.

The feature tests carry their own small synthetic fixtures, so this interface
can be tested without the later demonstration/workbook slice. Numerical tests
are not biological calibration or evidence of unique parameter recovery.

## Construction assumptions and physical-basis checks

`assembly.input_audit()` includes a `construction` record: native reactor and
mechanism, thermodynamic species order, initial mass/volume/temperature, density
and thermal choices, defaults, auxiliary material states, numerical settings,
and conservation/unit-check scope. It is a snapshot of construction; mutating
native objects afterward does not rewrite that record. The existing feed audit
still identifies unknown compositions before a strict-input solve.

### Carrier, feed and mixture densities

`carrier_density_kg_l` describes the carrier. A feed's explicit `density: {unit, value}` describes
that feed. Neither should be silently interpreted as a measured reactor mixture
density. The optional `operation.density` makes the initial mixture contract
explicit, without another input file:

```json
"density": {"mode": "constant-mixture", "value": 1.05, "unit": "kg/L"}
```

This is an illustrative density, not a recommended biological value. It defines
the initial mass/volume consistency check. With native-volume configured kinetics,
it also defines the mixture density used to obtain volume from liquid mass.
Working-volume models instead retain their explicitly prescribed volume dynamics;
an initial density declaration does not replace that volume contract. Alternatively:

```json
"density": {"mode": "native-phase"}
```

uses native mixture properties at the declared composition and temperature.
The current native pure-liquid density implementation is temperature independent;
mixture density can change with composition. This option does not supply a new
temperature-density correlation. Initial mass must agree with declared volume
times the selected initial mixture density, using scale-dependent arithmetic
roundoff rather than a fixed physical mass allowance. The builder does not
rescale inventories to force agreement.

Omitting `density` selects actual native mixture properties for the initial
consistency check. Carrier density remains a separate feed/carrier declaration;
it is never silently substituted for the initial mixture density. Pathway and
reconciled population/product models require `volume_policy: "working-volume"`
because their auxiliary inventories are outside the native liquid species.
Configured kinetics may use native volume when the relevant material pools are
represented in the native phase. See the [material/volume contract](../../../PharmaPy/Bioreactors/README.md#material-volume-and-withdrawal).

### Scheduled operations at the endpoint

Events at time zero apply before integration. Interior events retain the preceding
segment's pre-event endpoint and the next segment's post-event initial point.
Events at the final time now apply exactly once, followed by a one-point native
result holding their post-event state. No integration occurs beyond the requested
runtime. A final flow change updates the inlet configuration but transports no
material after that endpoint. At equal times, recipe order is physical order:
sampling before a feed generally differs from sampling after it.

Auditing and solving use the same declared-unit event-time conversion. Distinct
representable instants remain distinct; nearby requested times are not snapped
to events or endpoints. Call `assembly.reset()` before replaying the
recipe. Observations selecting the post-event side can use the final one-point
result. Consumers iterating histories must allow a one-point final segment.
The JSON Assimulo path enables the existing native continuous-reporting option
to retain requested times near the last solver step; it does not interpolate
missing rows afterward or silently retry with different tolerances.

### Optional units for named kinetic forms

A named relationship may declare `units` for every input and its `output`:

```json
{
  "relationship": "maintenance-uptake",
  "inputs": {
    "growth": {"parameter": "rates.growth"},
    "yield": {"parameter": "yields.biomass"},
    "maintenance": {"parameter": "maintenance.substrate"}
  },
  "units": {
    "growth": "1/h", "yield": "gDW/g",
    "maintenance": "g/(gDW day)", "output": "g/(gDW h)"
  }
}
```

The named equation is checked dimensionally and its explicit unit conversions
become ordinary rule-graph multiplications. Parameter references remain live;
conversion does not freeze parameters or create a second evaluator. In this
example, maintenance is converted from per day to per hour before addition.
Dry biomass (`gDW`), wet biomass (`gWet`), ordinary mass, molecular amount and cell
count are distinct bases. A mass yield cannot be replaced by a cell yield without
an explicit, justified relationship between them.

Supported units use existing mass, molar, volume, time and cell conversion tokens,
plus mass tokens suffixed `DW` or `Wet`. Examples include `mmol/L`, `1/s`,
`gDW/L`, `g/(gDW h)`, and `10^6 cell/(L h)`. List-valued inputs (`terms` and
`inhibitors`) require matching lists of unit mappings. Unsupported unit syntax
fails explicitly; arbitrary powers and symbolic unit expressions are not parsed.
Direct `concentration` leaves return mmol/L and cannot merely be relabeled g/L.
Perform any molecular-weight conversion explicitly in the expression.

For a typed relationship directly mapped by `species_mass_rates`, its output
must match the configured `rate_unit` in physical basis and numerical scale.
Choose that output unit explicitly; the existing native source-rate converter
then handles conversion to solver units. This preserves a rule's declared units
for other graph consumers and reported outputs. A specific uptake rate cannot
enter a volumetric mass balance without its population multiplier. Existing untyped expressions remain
supported. Arbitrary operator graphs and reference chains are **not** subject to
general dimensional inference: their declared units and biological meaning remain
the model author's responsibility. The construction audit records this limit.

### Declared conservation versus trajectory accounting

Optional `operation.conservation` accepts exactly `basis`, `reactions`, and
`invariants`. `basis` is `kg/extent` or `mol/extent`. Each named reaction maps
species to signed coefficients; omitted reaction species mean zero. Molar
coefficients are converted using the native molecular weights. Each invariant
requires a `unit`, complete species `coefficients` in that unit/kg, and an
`absolute_tolerance` in that unit/extent. A complete declaration checks the
invariant-weighted reaction matrix against that explicit tolerance. Unknown
species, invalid numbers and violated complete invariants fail construction.
Missing species coefficients yield `not_assessable`, rather than invented
elemental compositions or a claimed conservation pass.

This structural check concerns the **declared matrix only**. It does not prove
that a custom kinetic graph implements that matrix, or account automatically for
separately tracked biomass, cells, products or omitted species. The native
mechanism's existing conservation audit is reported separately.

`assembly.balance_report(histories, **evidence)` delegates to the existing
`diagnostics.inventory_report`. Supply independently justified inlet, outlet,
transfer and biological ledgers [kg/s], event jumps [kg], residual budgets and
quadrature-error bounds. Never derive an expected source ledger from observed
state differences. Missing evidence remains `not_assessable`; unresolved
quadrature remains distinct from passed or failed accounting. Structural and
trajectory checks establish numerical/physical contracts, not experimental
validation of an organism or process.
