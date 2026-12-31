# Doyle — Exercise 4.15

Open `workbook.ipynb` with the PharmaPy Python environment and run all cells.
The notebook shows the six explicit forward-simulation steps: choose folders,
load/edit inputs, construct and solve, extract trajectories, plot, and export.
It does not call a runner or apply benchmark scenario overrides. The nominal
input is an equilibrium; Step 2 shows how to request a dilution-step transient.

For the separate automated numerical comparisons, from this folder run:

```sh
PYTHONPATH=../../.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_benchmarks.py
```

The optional `benchmark.json` defines the textbook checks and synthetic study. Inputs and the
unexecuted notebook are committable; generated `outputs/` remain local and ignored.
The runner is self-contained, requiring no Alterable files.

## Optional synthetic hybrid and estimation connection

The forward and calibration workbooks both read `inputs/mechanism.json` and
`inputs/thermo.json`. The growth law is
`mu = mu_Monod * exp(theta * S/(S + S_ref))` [1/h], using substrate S [g/L].
The fixed scale S_ref=1 g/L equals Ks; only theta [-] is fitted. Theta=0
recovers the mechanistic model. The calibration bound |theta|<=ln(2) restricts the
multiplier to [1/2, 2] for nonnegative substrate.

Biomass production and substrate consumption use the same corrected growth,
preserving `r_S + r_X/Y = 0`. In nominal sterile continuous culture,
`S+X/Y` stays at 10 g substrate-equivalent/L. The declared S range [0,10] g/L
and X range [0,5] gDW/L follow this nominal invariant with Y=0.5 gDW/g substrate.
These limits are specific to this benchmark. Formal weights of 1000 g/mol make
the numerical mmol/L values equal to g/L here. The hybrid graph nevertheless
explicitly converts each species using its declared g/mmol factor before
applying mass-basis equations and domain bounds; the callback does not infer
that equivalence for other models. The balance tracks substrate equivalents; oxygen is omitted.

The public `simulate_measurements` function connects the existing input builder
and observation mapper to shared `ParameterEstimation`. It accepts explicit
parameter order, returns explicit field order/units, and reconstructs the model
for every trial so feeds and numerical histories do not leak across evaluations.
See the [user guide](../../../doc/online_docs/bioreactors/USER_GUIDE.md#4-predict-measured-fields).

Run the local synthetic qualification from the repository root:

```sh
python -m pytest tests/Bioreactor/test_bioreactor_estimation_handoff.py -q
python -m pytest tests/Bioreactor/test_bioreactor_estimation_stress.py -q
```

Tests independently integrate concentration balances and check the yield
invariant, neutral equivalence, depleted inventories, domain failures, repeated
calls, schema rejection and field/parameter/sample ordering. Native estimation
fits theta=ln(1.2) from noiseless biomass/substrate observations over 8 h at
D=0.1/h, then predicts the held-out D=0.12/h case. Both fields use g/L and
1 g/L numerical residual scales.

The separate stress suite uses the existing calibration `design` section noise
assumptions: independent Gaussian errors with standard deviation
`sqrt((0.001 g/L)^2 + (fraction * concentration)^2)`, at 1% and 5% relative
noise. It checks two seeded realizations, three interior starting coefficients,
and unequal sampling grids at D=0.06/h and 0.14/h. Fits are compared with an
independently integrated and minimized weighted objective, then predictions
at the held-out D=0.12/h are compared with that reference fit. The 5e-4
coefficient comparison budget covers forward-difference and integration error;
it is not a confidence interval. The stress suite exercises two realizations from the 20-realization design.

Additional checks cover optimizer budgets, domain errors, finite-difference
and integration refinement, short-window and singular information, depletion,
washout and repeated reconciled evaluations. Parameter sensitivities use
finite differences, including at a zero coefficient.

## Complete calibration and validation workflow

Open `calibration.ipynb` from the repository root or this example folder and run
its six steps. It is a companion to the forward `workbook.ipynb`.
From the repository root the equivalent commands are:

```sh
python -m examples.bioreactors.Doyle_Exercise_4_15.calibrate
python -m examples.bioreactors.Doyle_Exercise_4_15.calibrate --replay --refit
```

Use `--output /path/to/new-directory` to preserve existing results. Generation and fitting
require a new or empty destination. Experiment names must leave room for
their fitted files and the reserved calibration and thermo inputs. Noise
labels must be distinct from `truth`. Zero noise is identified by its value. Generation and fitting are separate functions in the
existing example; the generator itself still performs no fitting.
The synthetic example reads `benchmark.json` beside `inputs/`. Its `calibration`
section sets fitting bounds, experiments, noise and optimizer settings. These
limits apply to the study. A forward run needs only the two process files.
Use `--input` to select a relocated benchmark or an earlier combined study.
`--settings` and `--design` override the corresponding sections. Replay uses
saved inputs.

The design retains the 15 reporting times through 100 h, the two entire training experiments at
D=0.06/h and 0.14/h, and the untouched D=0.12/h validation experiment. The
generator independently cross-checks DOP853 and Radau. Only one alternative
realization is fitted; the 20 generated realizations are never pooled as
additional biological experiments. Initial states and mechanistic parameters
remain exact synthetic assumptions.

The workflow passes known positive synthetic standard deviations through
`Measurement.uncertainty`, builds shared `Experiment` objects and calls existing
`ParameterEstimation` with `simulate_measurements`. The zero-noise control uses
an explicitly declared numerical residual scale rather than dividing by zero.
The saved inverse-information matrix is not a statistical uncertainty estimate
for that control. LM does not enforce recorded domains; invalid native trials
raise. `tol_fun=0` deliberately disables residual-norm termination for this
noisy-data qualification; gradient, step and evaluation-budget criteria remain active.
An exhausted budget is saved as nonconvergence and the CLI returns a nonzero
exit status. Source observations are not modified or clipped.

Generated evidence includes:

- Original observation CSVs, truth and generator manifest under `data/`.
- Native input JSON for each experiment, copied thermo input, saved numerical
  configuration and `*-fitted.json` replay files under `inputs/`.
- For accepted fits, point Step 1 of `workbook.ipynb` at `fitted/<experiment>/`
  in the output directory. Each folder contains a standalone mechanism and thermo pair.
- `predictions.csv` with experiment/field identity, held-out membership,
  observations, fitted and neutral predictions, residuals and numerical scales.
- `fit-residual-layout.csv` from the shared estimator, showing exactly which
  observations participated in fitting.
- `calibration-record.json`, saved by the native shared record API.
- `fit-report.json` with convergence status, accepted theta, absolute-form
  linearized covariance, training/validation errors, code revision and dirty
  state, versions and content checksums.

Replay checks assets, source hashes, parameter and experiment identities,
covariance, optimizer outcome, residuals and split metrics. It compares both
fitted and neutral predictions against the concentration tolerance. Relative
paths use forward slashes and replay also reads Windows separators. Keep the
same source files when moving a run. Only the thermo path is rebound.
`--refit` uses the native record and `CalibrationRecord.check_rerun`. The
parameter, local steps and inverse sensitivity norms must reproduce within
the declared parameter tolerance.
Checksums detect changed content, not malicious modification or authenticity.

This uses the native `CalibrationRecord` API on the reconciled
`MPVRefactor-formerge` baseline `fa47a388`. `calibration-record.json` stores the
training experiments, measurements, parameter order/units, source provenance,
solver settings and fitted covariance through that shared API. Held-out data
remain in the source CSV and verification outputs, outside the fitted record.
Unfitted forward cases use the same native `CalibrationRecord` API, with
`ParameterRecord.fitted is None` and no optimizer execution recorded.

## Structural mismatch and a fitted interpolation provider

The separate comparison keeps the same CSTR balances but generates observations
from substrate-inhibited growth, `mu = mu_max*S/(Ks + S + S**2/Ki)` [1/h].
This is Andrews' inhibition model (1968, equations 1 and 6,
DOI:10.1002/bit.260100602). The synthetic design sets Ki=20 g/L. The existing same-family datasets and forward
workbook are retained. See [SYNTHETIC_DATA.md](SYNTHETIC_DATA.md) for the design.

```sh
python -m examples.bioreactors.Doyle_Exercise_4_15.compare_kinetics --output /path/to/new-directory
```

`compare_kinetics.py` uses the existing `simulate_measurements`, `Measurement`,
`Experiment` and `ParameterEstimation` interfaces. It compares a Monod model
with one fitted positive growth-rate scale, the existing one-parameter hybrid,
and `tabulated_growth.py`. The latter registers an example provider through
`register_rate_provider`; it changes neither reactor balances nor the estimator.

The table interpolates specific growth between four declared substrate nodes
spanning 0–10 g/L. Zero substrate fixes growth at zero. Three positive nodal
rates are fitted as `mu_max*exp(log_rate)`; initial guesses come from Monod,
not the synthetic truth. Both mass rates share the fixed yield, so substrate
consumption remains `-growth/Y`. The provider explicitly maps species names
and mmol/L-to-g/L factors, declares g/(L h) outputs, and rejects substrate
outside its node interval. It supplies no analytic derivatives: native parameter
finite differences operate through the same simulation handoff. A piecewise
linear curve has slope changes at its nodes. The report separates observed and predicted substrate ranges at training sample times.

Only D=0.06/h and 0.14/h enter fitting. D=0.12/h remains the interpolative
holdout; D=0.154/h is a separate extrapolative holdout. The Haldane peak growth
is about 0.1382/h, so the latter deliberately probes washout. Washout is a
physically feasible declining-biomass trajectory, not a solver failure.
Only numerically accepted starts compete on training loss. Every start's
termination or exception is retained. No held-out score selects parameters,
nodes, seeds or physical coefficients.

Outputs contain one shared dataset and manifest, ordinary inputs for each
model/experiment, predicted and observed concentrations, training residual
layouts, per-experiment/per-species RMSE and weighted SSE, and source/content
checksums. Tenfold tighter integration tolerances and half the maximum step
check accepted predictions against the existing numerical budget. The report
retains nonconvergence; the command exits nonzero for an unsuccessful fit or
refinement check. The comparison uses one synthetic noise realization and fixed physical inputs.

For the declared 1% realization, the local comparison gives the following
RMSE. Each cell is **substrate / biomass [g/L]**; training combines the two
training runs with equal sample counts. All methods retain their predeclared
parameterization even when it performs poorly.

| Model | Fitted parameters | Training RMSE | Interpolative holdout RMSE | Extrapolative holdout RMSE |
| --- | ---: | ---: | ---: | ---: |
| Monod growth scale | 1 | 0.25451 / 0.13486 | 0.14361 / 0.09292 | 1.33494 / 0.65627 |
| Existing hybrid | 1 | 0.13513 / 0.08646 | 0.17738 / 0.10971 | 0.93681 / 0.45795 |
| Coarse interpolation table | 3 | 1.11220 / 0.55043 | 0.47354 / 0.22438 | 3.30860 / 1.64162 |

The hybrid improves training and extrapolative scores but worsens the
interpolative score. The coarse table performs poorly: training trajectories
never excite `responses.node2` or `responses.node3`, so those parameters retain
their starting guesses and have zero reported information and undefined
covariance. Both starts terminate by the native small-step criterion. Any
revised node design needs a new comparison with untouched holdout data.

Across the three accepted parameter vectors, tighter ODE integration changes
predictions by at most 3.53e-8 g/L, below the existing 1e-5 g/L refinement budget.
The independent truth solvers disagree by at most 5.02e-12 g/L. Small numerical
errors therefore do not explain the much larger model-data discrepancies.

## Input field guide: direct-kinetics template

### Named selections and the native estimator

The [user guide](../../../doc/online_docs/bioreactors/USER_GUIDE.md#select-a-named-relationship)
shows a drop-in named Monod selection in the existing hybrid input. The
[catalog](../../../doc/online_docs/bioreactors/USER_GUIDE.md)
also documents Haldane–Andrews, first-order death, and the existing Pirt and
Luedeking–Piret compositions. Preserve the raw named declaration when changing
trial parameters: the public callback replaces parameters **before** normalization,
then constructs a fresh native reactor for each evaluation. An already expanded
graph is also supported, but will no longer retain its original named selection.

The fitting route is unchanged:
`ParameterEstimation -> simulate_measurements -> build_bioreactor ->`
`normalize_forward_inputs -> expand_relationships -> configured rates ->`
`native reactor/ScipyBackend -> predict_measurements`.
Pass the selected raw `model` as `Experiment.kwargs['case']`, bind scalar paths
with `parameter_names`, and use the observation declaration's field insertion
order for `output_names`. Measurement labels do not convert concentrations;
the observation declaration does. Each trial retains fixed inputs and starts
from the declared initial state and recipe.

`tests/Bioreactor/test_bioreactor_named_kinetics.py` supplies executable, small
recovery demonstrations using native `Experiment`, `Measurement` and
`ParameterEstimation.optimize_fn(method='least_squares', bounds=...)`:

- Monod and substrate-inhibited growth fit only `rates.mu_max`; affinity,
  inhibition, yield and neutral hybrid correction stay fixed. Independent
  concentration balances supply the synthetic truth, including the inhibition
  term when selected.
- A batch death-only model fits `rates.death` to `X0 exp(-kd t)` and reconstructs
  an ordinary `build_bioreactor` forward run with the accepted coefficient.
- Both input layouts and unequal formal molecular weights are checked against
  explicit equations; invalid affinity, output dimensions and provider domains
  remain errors. Existing handoff/stress/workflow tests qualify ordering, event
  sides, noisy multistarts, missing observations, derivatives and saved replay.

Run the focused demonstrations from the repository root:

```sh
python -m pytest tests/Bioreactor/test_bioreactor_named_kinetics.py
```

Recovery tests use positive numerical residual scales for noise-free data. Bounds are passed to the actual
bounded optimizer; the original LM workflow above remains unbounded and rejects
invalid provider trials. The death fixture explicitly removes biomass without
a dead pool and therefore does not claim material closure. Named forms supply
no analytic sensitivities; numerical differences use the same native forward
equations. Source hashes from the existing calibration workflow identify the
actual implementation in addition to its Git revision and dirty state.

The additional `test_bioreactor_named_kinetics_stress.py` checks inhibition ratios
and concentration rescalings, long-horizon productive/washout attraction basins,
coupled product/maintenance/death accounting, zero inventories and hazards,
parameter sensitivities, and bounded recovery from multiple seeds. These fixtures
exercise the specified kinetic equations across their configured domains.
Stricter absolute prediction or derivative budgets can require tighter integration
tolerances; local solver tolerances are not guarantees of global prediction error.

For bounded `least_squares` starting exactly at zero, default relative-cost
termination can report success before a meaningful step away from the bound.
The synthetic death stress tests use `optim_options={'ftol': None, 'xtol': 1e-12,
'gtol': 1e-10, 'max_nfev': 128}` and an explicit finite-difference step [1/h].

Inspect residuals, optimality, accepted parameters and termination reason;
`success=True` alone does not establish parameter recovery or identifiability.

Use this textbook case as a direct-kinetics template; configure parameters
and measurement errors for the intended process.

| Section | Category | What to configure |
| --- | --- | --- |
| `schema_version`, `mechanism` | Required for this model | Keep version 3 and `configured-kinetics` for this formulation. |
| `$comment` | Descriptive | Explain the case; it does not affect the equations. |
| `operation` | Required for this model | Continuous mode, working volume, carrier, duration and selected recipe. The 1 L volume and density are benchmark conventions. |
| `state.species` | Required for this model | Initial amounts and their unit (`g` here). Product is intentionally zero and inactive, not a missing input. |
| `parameters` | Required for this model | Monod maximum growth rate, affinity and biomass yield; keep unused groups empty. |
| `model.kinetics` | Required for this model | Explicit rate graph, species mass-rate mapping, constants and rate units. |
| `recipes` | Required for this model | Sterile feed flow and composition; continuous operation supplies withdrawal through the native reactor. |
| Other model sections, `network`, `rate_provider`, `transport`, blank state fields | Optional | Leave the inactive slots empty/null; they are not needed for this direct-kinetics formulation. |
| `numerical` | Numerical | Solver, requested output grid, tolerances and maximum step. |
| `thermo.json` | Required for this model / optional properties | Preserve formal molecular weights and density conventions described below. Unused thermal properties remain blank. |
| `benchmark.json` | Numerical verification / scenario inputs | The verification runner uses declared scenario changes and acceptance limits. This is not a third runtime input required by `build_bioreactor`. |

For a different process, change equations and parameters together with their
units. Preserve the distinction between initial amounts and concentrations.
The separate verification runner applies declared benchmark scenarios; editing only
the nominal mechanism does not replace those overrides.

### Source and methodology

Source: Seborg, Edgar, Mellichamp and Doyle, *Process Dynamics and Control*,
fourth edition (Wiley, 2017). Exercise 4.15: printed p. 67 (PDF p. 79).
No copyrighted page images are redistributed here.

## Purpose and execution

The benchmark runner compares the native reactor against independent textbook
balances. It does not exercise the pathway LP or reconciliation optimizer.

From an environment containing the existing PharmaPy dependencies:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="/absolute/path/to/Bioreactor WP3.1" \
python run_benchmarks.py
```

The mechanism JSON file specifies every biological equation and coefficient.
`inputs/mechanism.json` includes physical `operation` and solver `numerical` settings.
`benchmark.json` specifies operating scenarios and acceptance limits. The runner
changes only the declared initial amounts and inlet flow for each scenario and
saves the complete resolved case/mechanism inputs beside the generated outputs.
Reference equations are independently written concentration balances; they do
not call the production rate evaluator, vessel balances, or rule interpreter.

## Inputs, units, and assumptions

- This example uses a perfectly mixed, isothermal continuous culture with
  sterile substrate feed, fixed working volume, and no cell retention.
- Working volume 1 L and density 1 kg/L are explicit benchmark conventions,
  not textbook measurements. Volume cancels from the concentration equations
  because feed flow is set to dilution rate times volume.
- Biomass, substrate and product are unspecified lumped masses. Formal molecular
  weights of 1000 g/mol make each numerical concentration in mmol/L equal to
  its value in g/L (1 g per formal mmol). This is a bookkeeping conversion,
  not a chemical identity. Water has MW 18.015 g/mol. No thermal properties or
  organism-specific constants are inferred.
- Kinetic rates returned by the graph are g/(L h). Native integration uses
  kg, m3 and seconds. No empirical correction, clipping of the textbook growth
  equation, or fitted coefficient is introduced.
- The substrate-plus-biomass invariant is the one implied by the printed
  model. Matching it does not establish complete elemental conservation.

## Exercise 4.15

The Monod model uses mu_max=0.20/h, Ks=1 g/L, Y=0.5 gDW/g substrate,
feed substrate=10 g/L. Initial X=4.5 gDW/L and S=1 g/L are the stated
equilibrium for D=0.1/h. Product is an inactive zero-valued bookkeeping species.
The +/-10% dilution steps and 100 h horizon are declared extensions for
transient verification; the exercise itself asks for a linearized model.

Balances are X'=(mu-D)X, S'=D(Sin-S)-mu X/Y, with mu=mu_max S/(Ks+S).
The exact positive equilibrium is S*=Ks D/(mu_max-D), X*=Y(Sin-S*), where
positive biomass is feasible. Its transfer function can independently be
derived; full nonlinear histories are compared with separate integrations.

## Predeclared acceptance

`benchmark.json` was fixed before the first simulation. Maximum full-history
absolute concentration discrepancy must be <=1e-5 g/L (well below the book's
two-decimal initial-state precision). Independent DOP853 and Radau reference
solutions must agree within 1e-7 g/L. Tightening native relative/absolute
tolerances tenfold and halving maximum step must change predictions by
<=1e-5 g/L. The analytical equivalent-substrate balance must hold to
1e-6 g/L, constant volume to 1e-9 L, and nonnegativity to 1e-9 g/L.

The reference identity is:

`S + X/Y = Sin + (S0 + X0/Y - Sin) exp(-D t)`.

Reference integrations use rtol=1e-11, atol=1e-12 g/L, max step=0.1 h.
Native baseline uses rtol=1e-9, atol=1e-12 in native units, max step=0.25 h.
All histories are compared every 0.25 h; these are reporting points, not an
assumption that the adaptive integrator uses fixed steps.

## Output and scope

`outputs/report.json` records the Git revision when available (otherwise null), runtime environment, input and runner
checksums, measured errors and all acceptance decisions. Each scenario has
resolved inputs, `trajectories.csv`, `comparison.png` and `metrics.json`.
Generated outputs are ignored by Git. Keep the source inputs, runner and this
documentation if later committing this standalone benchmark package.

## Numerical fit acceptance

The calibration report distinguishes solver termination from local numerical
acceptance. `fit_acceptance` checks the feasible Gauss–Newton displacement
at the declared parameter resolution and half that step. The single correction
respects its provider bounds. For the interpolation table, minimum-norm least
squares checks stationarity in informed directions and reports local rank. `converged` requires
both a successful stopping reason and this assessment; replay with refitting
applies the same check. A heavily damped, unchanged seed can therefore report
`Small step` while remaining unaccepted. Training observations alone enter this
assessment. Exported covariance is local inverse information under the
declared noise model.

## Kinetics selection

The `mu_mechanistic` rule in `inputs/mechanism.json` binds `rates.mu_max` [1/h],
`affinities.Ks` [g/L] and substrate concentration [g/L]. The synthetic study
assumes Monod growth and fits only `corrections.theta`.

Step 2 lists available forms through `relationship_catalog()`. See
[named relationship inputs](../../../doc/online_docs/bioreactors/USER_GUIDE.md#select-a-named-relationship).

### Configurable correction

The `mu` expression declares the multiplier through `correction`. Its base remains the separately
named `mu_mechanistic` rate. Select that base relationship independently, and set
`parameters.corrections.theta` [-] to choose correction strength; zero retains
the base exactly. The reference concentration remains the declared
`feature_scale_g_l` constant [g/L]. Growth and substrate consumption continue to
share the corrected rate, and all existing validity limits remain in place.

The [generic correction contract](../../../doc/online_docs/bioreactors/USER_GUIDE.md#optional-configurable-kinetic-correction)
also permits attaching the same `correction` object directly to any named
relationship. `input: "substrate_g_l"` binds the existing converted graph rule;
it does not ask the simulator to infer a species or its units. This syntax selects
an explicit hypothesis; fitting theta or selecting correction forms from data is
a separate workflow. Existing explicit operator expressions remain valid.

### Neutral kinetic correction

Set `parameters.corrections.theta` to change the correction; zero preserves
the baseline. See the [shared correction contract](../../../doc/online_docs/bioreactors/USER_GUIDE.md#optional-configurable-kinetic-correction)
for the equation, scales and pathway bindings.
