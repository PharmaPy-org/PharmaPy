# Input-configured native bioreactors: direct kinetics and pathway metabolism

`build_bioreactor(document, thermo_path=...)` constructs an ordinary native
`BatchReactor`, `SemiBatchReactor` or `ContinuousReactor`. A canonical schema-3
process JSON declares the initial inventory, recipe, numerical settings and
`configured-kinetics` rule graph. The existing thermodynamic JSON supplies native
species properties. Direct kinetics does not require a metabolic solve.

`ConfiguredRates` evaluates named volumetric species source rates, converts their
declared mass or molar units, and returns native `TransferResult` mass rates in
kg/s. Native vessel balances and the selected integrator advance the state.
`NativeBioreactorAssembly.solve()` applies scheduled feeds and withdrawals between
native solves and returns their native result segments. Recipes declare physical
time units separately from reporting/integration spacing. Distinct representable
event times remain distinct, and simultaneous events retain their declared order.
A terminal state event stops the run before coincident or later operations.
A zero-flow stop requires an active inlet of the same name.
Initial material changes and terminal operations retain both event sides at the
same time. Adjacent solve windows apply their shared events once. Use
`assembly.reset()` before replaying the recipe.

Volume is an explicit modeling choice. Native mixture density must agree with
initial mass and volume. An explicit constant mixture density or additive
`working-volume` policy can be selected; carrier density is not silently treated
as mixture density. Rate rules operate on the resulting physical concentration
basis. Output-data requests do not change the native material-limiter policy.

The idealized `target_concentration` addition requires explicit working volume: it
adds solute without specifying displaced or added liquid volume. Native-volume
operation rejects this event during construction, including a zero-dose target.
Use `stock_to_target` with declared stock composition/density, or a volume-defined
feed, when the addition must also change native liquid volume.

`read_observations` creates native `Measurement` objects in an `Experiment`.
Paired observations are stably sorted by time, while original source ordering and
declarations remain in the experiment's keyword inputs. `sampling_times` and
`predict_measurements` use exact times and explicit pre/post event sides.
A snapshot and a restart at the same time can both be post-feed. They cannot
supply a missing pre-feed measurement. Native
`CalibrationRecord` provides serialization; no separate bioreactor record format
exists. An unfitted forward record can contain genuine declared parameter seeds
and no optimizer result. A parameter-free forward record uses an empty parameter
sequence with no optimizer settings or parameter covariance; estimator
reconstruction is rejected explicitly. No dummy parameter is required.

Use `assembly.balance_report` for inventory accounting and `assembly.diagnostics`
for depletion and feed checks on saved histories. The feed audit counts each
scheduled addition with a recorded post-event state once. `assembly.input_audit()`
checks the current recipe window. The `PharmaPy.Bioreactors.diagnostics` module provides grid refinement,
observation residuals and declared rate-domain checks. These do not establish
unrepresented elemental balances, continuous-time validity or external scientific
validation. Direct arbitrary source rules have no implicit elemental closure.
This slice is isothermal; metabolic rate reconciliation and thermal extensions
are introduced separately.

See `examples/bioreactors/direct_kinetics/README.md` for batch, fed-batch and
continuous synthetic examples and their independent analytical equations. Every
advanced reserved schema slot must remain empty in a direct-kinetics declaration;
populated unsupported mechanisms are rejected explicitly.
The rule graph checks declared output bases. It does not infer dimensions
for scalar operands. Reported rates must use distinct names from native states.
`carrier_density_kg_l` describes the carrier [kg/L]. Initial mass and volume
describe the same inventory. Derive one from the other using the mixture
density before rounding. The default uses the native thermodynamic mixture.
A net sink at an empty pool is infeasible and stops the solve.

`semibatch` aliases `fed-batch`. A `flow` always uses solution volume.
A `feed` defaults to `volume_basis: "solution"`, so its density includes
the solutes. For older recipes that specify carrier volume before mixing,
set `volume_basis: "carrier"` on the feed and use carrier density. Solute
concentrations are per litre of the selected volume. Exclude the carrier
from the solute list. Omitted density uses `carrier_density_kg_l`.

`stock_to_target` tops up to a minimum. `target_concentration` specifies
an exact target and rejects a decrease that addition cannot achieve.


## Pathway metabolism

Set `mechanism` to `pathway-lp` and fill `model.pathways` with the ordered state
and pathway identifiers, exchange matrix, growth/objective coefficients, uptake
constraints and any pathway bounds. `PathwayModelDefinition` validates these
inputs; `ConfiguredPathwayModel.solve_fluxes` maximizes the declared linear
objective with real SciPy/HiGHS. Direct kinetics remains available unchanged.

`PathwayMetabolism` maps the resulting species rates and dry-biomass growth to
native vessel balances. It converts declared molecular, dry-mass and time bases
explicitly, counts actual inlet and signed outlet supply, and enforces fixed-step
inventory constraints or adaptive empty-pool boundary constraints.
Auxiliary biomass is outside native liquid inventory, so this route requires
explicit `working-volume`. Neither biomass density nor heat capacity is invented.

Pathway activities are nonnegative. Represent reversible pathways with separate
forward and reverse activities. Exchange matrix rows follow `state_ids` and
columns follow `pathway_ids`. Positive entries denote secretion, negative
entries uptake. Several activity mixes can achieve the same objective. At zero
biomass, metabolic production stops while physical transport can continue.

Species keys normally match the input. If a species shares the model key
`growth_rate` in provider results or `growth` in the closed-uptake report,
all species keys in that mapping gain the prefix `exchange:`. Reported
ambiguity includes alternatives indistinguishable within solver tolerances.

The LP scales coordinates and constraint rows for the optimizer, then audits the
original physical bounds and rows. Relative solver feasibility settings are
1e-9 and the independent returned-flux audit budget is 1e-8; these are numerical
settings, not biological parameters or a guarantee of componentwise relative
accuracy. Nonfinite scales, failed solves and genuine infeasibility are errors.
No rate is clipped to make an infeasible solution appear valid.

A primary growth optimum can have multiple exchange predictions. Source ranges
expose this ambiguity; default lexicographic tie-breaking is numerical, not a
biological objective. An explicit scaled minimum-norm policy is available and
changes the model selection. Positive dual multipliers with full rank certify
when the primary flux is unique; that witness needs no redundant tie-break.
Explicit `source_ranges=True` still requests independent range solves.

The reduced exchange/growth map does not certify an intracellular network or
unrepresented elemental balances. Examples under `generic_batch`,
`generic_fed_batch` and `generic_chemostat` are synthetic numerical qualification,
not experimentally validated organisms. Their canonical inputs and executable
workbooks ship with this increment. Independent scale, optimality and native
material-balance checks accompany them in the test suite.
