# Input-configured native bioreactors: direct kinetics

`build_bioreactor(document, thermo_path=...)` constructs an ordinary native
`BatchReactor`, `SemiBatchReactor` or `ContinuousReactor`. A canonical schema-3
process JSON declares the initial inventory, recipe, numerical settings and
`configured-kinetics` rule graph. The existing thermodynamic JSON supplies native
species properties. No metabolic optimizer is needed by this baseline.

`ConfiguredRates` evaluates named volumetric species source rates, converts their
declared mass or molar units, and returns native `TransferResult` mass rates in
kg/s. Native vessel balances and the selected integrator advance the state.
`NativeBioreactorAssembly.solve()` applies scheduled feeds and withdrawals between
native solves and returns their native result segments. Recipes declare physical
time units separately from reporting/integration spacing. Distinct representable
event times remain distinct, and simultaneous events retain their declared order.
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
`predict_measurements` use exact times and explicit pre/post event sides. Native
`CalibrationRecord` provides serialization; no separate bioreactor record format
exists. An unfitted forward record can contain genuine declared parameter seeds
and no optimizer result. A parameter-free forward record uses an empty parameter
sequence with no optimizer settings or parameter covariance; estimator
reconstruction is rejected explicitly. No dummy parameter is required.

`diagnostics` provides represented-inventory accounting, grid refinement,
observation residuals and declared rate-domain checks. These do not establish
unrepresented elemental balances, continuous-time validity or external scientific
validation. Direct arbitrary source rules have no implicit elemental closure.
This slice is isothermal; pathway optimization, metabolic rate reconciliation and
thermal extensions are introduced separately.

See `examples/bioreactors/direct_kinetics/README.md` for batch, fed-batch and
continuous synthetic examples and their independent analytical equations. Every
advanced reserved schema slot must remain empty in a direct-kinetics declaration;
populated unsupported mechanisms are rejected explicitly.
