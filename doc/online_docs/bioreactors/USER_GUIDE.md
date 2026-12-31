# Bioreactor construction contracts

`build_bioreactor(document, thermo_path=path)` composes native PharmaPy phases,
mechanisms, vessels and integrators. The process document is a single combined
schema-3 mapping. `operation` contains physical conditions and the recipe;
`numerical` contains solver controls. Species, rates, parameters and material
inventories remain input-defined. The existing thermodynamic file is unchanged.

## Input migration

Separate schema-1/schema-2 case and mechanism files are no longer accepted.
Combine the physical case's operation, conditions and recipe into `operation`,
and move its solver settings to `numerical` in the mechanism document. The
maintained examples and fixtures use this combined declaration. Compiled mappings
returned by internal normalization are constructor arguments, not a second input
format. No runtime translation of an old public schema remains.

Recipe times must be explicit quantities such as `{"unit":"h","value":3}`,
or scalar values with `operation.recipe.time_unit` declared. Output-step units
never supply physical recipe units. Events beyond the runtime are errors;
equal-time events run in recipe order. Nearby times are never merged.
Initial material changes and terminal operations retain both event sides at the
same time. Adjacent solve windows apply their shared events once. Use
`assembly.reset()` before replaying the recipe.
Volumes, flows, densities and
target concentrations use `{unit,value}` quantities; composition uses
`concentrations: {unit,values}`. Unknown fields are errors, including misspelled
built-in provider validity settings. Registered providers retain their own
explicit declaration contracts.

A terminal state event stops the run before coincident or later operations.
A zero-flow stop requires an active inlet of the same name.

`semibatch` aliases `fed-batch`. A `flow` always uses solution volume.
A `feed` defaults to `volume_basis: "solution"`, so its density includes
the solutes. For older recipes that specify carrier volume before mixing,
set `volume_basis: "carrier"` on the feed and use carrier density. Solute
concentrations are per litre of the selected volume. Exclude the carrier
from the solute list. Omitted density uses `carrier_density_kg_l`.

`stock_to_target` tops up to a minimum. `target_concentration` specifies
an exact target and rejects a decrease that addition cannot achieve.

The idealized `target_concentration` addition requires explicit working volume: it
adds solute without specifying displaced or added liquid volume. Native-volume
operation rejects this event during construction, including a zero-dose target.
Use `stock_to_target` with declared stock composition/density, or a volume-defined
feed, when the addition must also change native liquid volume.

## Material, volume and withdrawal

Between events, each liquid species obeys a mass balance. Its rate of change
[kg/s] equals inflow minus outflow plus net transfer and biological production
(or consumption with a negative sign). Mass concentration [kg/L] is species
mass [kg] divided by current liquid volume [L].

Pathway and reconciled mechanisms store population and product separately from
the native liquid species. They therefore require `volume_policy: "working-volume"`.
This represents prescribed liquid working volume, adjusted by declared feeds and
withdrawals. It prevents a numerical disappearance of broth volume when liquid
substrate moves into an auxiliary population pool. It does not invent a cell
density, add population mass to native phase properties, or prove elemental
closure. Configured kinetics can represent biomass as an explicit liquid species
and use native volume, or use the same explicit working-volume contract.

Initial declared mass and volume must agree with the selected mixture density.
The default checks actual native mixture properties. An explicit constant-mixture
density is a separate physical assumption, not a carrier-density fallback.
Redundant quantities use an arithmetic roundoff allowance proportional to their
scale. Feed density and initial mixture density remain separate declarations.

`operation.material_limiter` selects the native vessel's `limiter_policy`:
`smooth` retains the native default; `hard` applies the exact feasible transfer
limit. Requesting outlet data never changes the limiter. A direct vessel user
can select the same option. The hard policy has a derivative kink at the
availability boundary; it is not a general redesign of native smoothing.

## Metabolic and population scope

Pathway activities are nonnegative. Represent reversible pathways with separate
forward and reverse activities. Exchange matrix rows follow `state_ids` and
columns follow `pathway_ids`. Positive entries denote secretion, negative
entries uptake. Several activity mixes can achieve the same objective. At zero
biomass, metabolic production stops while physical transport can continue.

Species keys normally match the input. If a species shares the model key
`growth_rate` in provider results or `growth` in the closed-uptake report,
all species keys in that mapping gain the prefix `exchange:`. Reported
ambiguity includes alternatives indistinguishable within solver tolerances.

Pathway optimization is scaled before solving and audited in original physical
coordinates afterward. A primary growth optimum can permit different exchange
rates. Reported source intervals expose that ambiguity; a deterministic numerical
tie-break is not evidence for a unique biological prediction. An explicitly
selected secondary objective is a modeling choice. Reconciliation never searches
beyond its declared maximum relative half-width, including nondividing increments.

A full-rank certificate from nonzero optimal dual constraints can prove the
primary flux is unique. In that case the audited primary solution is retained
without redundant lexicographic solves; an explicitly requested minimum-norm
policy still executes. Activity at a vertex alone is not this certificate.

For frozen growth `mu`, death `kd` and dead-cell degradation `kr`, the viable/dead
model solves `dX/dt=(mu-kd)X` and `dD/dt=kd*X-kr*D` exactly for the population
update. Newly born cells can die within the same step. The removable exponential
singularity is evaluated continuously. This exactness does not apply to a whole
reactor with changing coefficients: fixed-step material exposure still uses its
stated quadrature and requires step-refinement evidence.

The supported population descriptions are the explicit dry-biomass and
viable/dead-cell contracts defined by the selected mechanism and quantity basis.
Integrated viable-cell exposure has its declared cell/time/volume basis. This is
not a general physiology language or a claim that every organism's populations,
lysis, gas transfer or intracellular metabolism are represented.

Auxiliary populations/product are not silently added to native thermal holdup.
A working-volume correction alone therefore does not qualify a thermal model
whose omitted pools have material heat capacity. Use explicitly represented
species and physical thermal inputs for such a claim, and audit the actual pools.

## Native observations and records

`read_observations` and `predict_measurements` use native `Experiment` and
`Measurement` objects. `Measurement.event_side` specifies `pre` or `post` for a
scheduled discontinuity; `None` preserves the native undeclared default.
Bioreactor sampling selects actual stored event sides without interpolation.
Native measurement times are ordered. Import retains original source snapshots
and uses a stable paired sort, preserving repeated samples and field identity.

Use native `CalibrationRecord` for unfitted forward records as well as fitted
records, with `DataSource`, `Transformation`, `ParameterRecord`, `FieldRecord`
and `ModelRevision` metadata. The parallel bioreactor provenance module is
removed. Record source hashes and transformations explicitly; storing a hash
alone is not a claim that arbitrary snapshots have been checked during replay.
The introducing tests exercise native serialization and a real replay callback;
maintained downstream examples supply the process-specific replay handoff.

## What the tests establish

The small examples and synthetic fixtures qualify equations, physical accounting,
unit invariance, input failures, solver handoffs and replay. The synthetic growth
chain has independently derived flux targets and a formal conserved inventory.
It replaces unverified organism-specific coefficients in generic tests. Numerical
regression counterexamples are labeled as optimizer problems with pinned source
identity; they are not biological measurements or validation datasets.

## Introducing examples

- [Direct kinetics](../../../examples/bioreactors/direct_kinetics/README.md) supplies
  independent batch, fed-batch and continuous balance references without an
  optimization closure.
- [Pathway batch](../../../examples/bioreactors/generic_batch/README.md),
  [fed-batch](../../../examples/bioreactors/generic_fed_batch/README.md) and
  [chemostat](../../../examples/bioreactors/generic_chemostat/README.md) demonstrate
  a reduced exchange/growth optimization map.
- [Reconciled culture](../../../examples/bioreactors/reconciled_culture/README.md)
  runs the derived synthetic population/product chain using the real constrained
  reconciliation closure. Its coefficients are explicit test assumptions.

The current increment remains isothermal. A numerical feasibility budget emitted
through `TransferResult.aux['material_rate_error_budget']` preserves the native
empty-pool diagnostic while accounting for the explicitly audited reconciliation
residual tolerance. It is aligned with written material rates and validated as
finite and nonnegative; absent metadata gives zero allowance. The original rates
are unchanged. This is neither physical uncertainty nor a guarantee of positivity
between accepted states; independently declared inventory acceptance still applies.
Parameter-free forward records use an empty parameter sequence, with no optimizer
settings or parameter covariance. They retain native experiments and fields;
estimator reconstruction is rejected explicitly. No dummy parameter is required.
Domain approval remains separate from this software contract.
