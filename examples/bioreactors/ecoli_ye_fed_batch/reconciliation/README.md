# E. Coli Yeast-Extract Fed-Batch Process — rate reconciliation

The two illustrative runs use the direct example's inventory and schedule.
For source replay, follow the parent README and select
`EXAMPLE / 'reference/inputs/reconciliation'` as `INPUT_ROOT`.
The outputs distinguish kinetic oxygen demand from accepted-flux oxygen demand.
The latter reuses Equation 19 with accepted oxidative, acetate, yeast-fraction
and maintenance extents. Internal formal mmol rates divide by 1000 to recover
g/(gDW h); dry biomass in kg multiplies by 1000/volume_L to give gDW/L.
The expressions are input-defined and add no oxygen state or feedback.
No coefficients are fitted here. The original direct-kinetic regression reference remains intact.

Run `workflow.ipynb` with Run All. It uses the same six forward-only steps and
native `build_bioreactor -> assembly.solve -> SemiBatchReactor.solve_unit` path.
Each of `inputs/F10/` and `inputs/F11/` contains its own `mechanism.json` and
`thermo.json`. Outputs are CSV trajectories and PNG/SVG figures.
There are no notebook-local mechanisms or solvers.

## Input field guide: rate-reconciliation template

See the [parent source and assumptions](../README.md#source-and-corrections).

| Section | Category | What to configure |
| --- | --- | --- |
| `schema_version`, `mechanism` | Required for this model | Keep version 3 and `rate-reconciled-culture` for this formulation. |
| `$comment` | Descriptive | Explain the case without changing scientific inputs. |
| `operation` | Required for this model | Working-volume basis, carrier, initial mass/volume, runtime, conditions, and F10/F11 recipe selection. |
| `state` | Required for this model | Initial species amounts and dry biomass. Here phase biomass and `biomass_kg` describe the same population and must agree. |
| `parameters` | Required for this model | Referenced source kinetic coefficients and yields; empty groups remain empty. |
| `model.kinetics` | Required for this model | Rate relationships, target outputs, exchange mappings and dry-mass basis. Preserve explicit unit conversions. |
| `model.reconciliation`, `network` | Required for this model | Yield balances, reaction bounds, targeted internal rates, reconciliation policy and reference scales. |
| `rate_provider` | Required for this model | Select the rule graph and declare its output units; its identifier/version also document provenance. |
| `recipes` | Required for this model | Feed flows, base additions and sampling times/volumes. These are operating inputs, not adjustable fitting corrections. |
| `model.pathways`, `transport`, `flux_time_unit`, blank cell-count fields | Optional | Retain the inactive empty/null slots. Do not replace intentional zero rates or the zero product mapping with blanks. |
| `numerical` | Numerical | Solver, requested time grid, tolerances, maximum step and Jacobian settings. |
| `thermo.json` | Required for this model / optional properties | Preserve molecular-weight bookkeeping and liquid densities; unused thermal properties stay blank. |

Reconciliation weights/scales, constraints and secondary selection policies can
affect accepted fluxes. They remain model choices, not harmless solver controls.
The `network.objective` field does not make this formulation growth-maximizing.
The configured network represents reduced yield balances, not full elemental
conservation. Reusing the template requires appropriate biology and operating
records; do not borrow these values for an unrelated experiment.

### Mathematical transfer

Let `q_s`, `q_ox`, `q_a`, `q_b`, and `q_ac` be the source specific glucose uptake,
oxidative glucose use, two yeast-fraction uptakes, and acetate uptake in g/(gDW h).
The source predicts

```
q_overflow = q_s - q_ox
q_acetate_net = Y_AS*q_overflow - q_ac
mu = Y_XSem*(q_ox - qm) + Y_XYEF_A*q_a + Y_XYEF_B*q_b + Y_XA*q_ac
```

The configured network imposes these same yield relationships as linear balances.
The glucose and acetate pools use mmol; yeast-fraction and biomass pools use
formal mmol with the existing 1 g/mol bookkeeping basis. Internal mass-based
reaction extents are converted by 1000 mmol/formal mol. The growth column uses
1/h and consumes 1000 formal mmol biomass per unit specific growth. The exchange
mappings undo these coordinate changes before native kg/s balances are applied.

The source's kinetic rates target glucose/acetate exchanges, yeast-fraction
uptakes, oxidative glucose use, acetate use, maintenance and net growth. Remaining
rates are determined by the balances. A unit-scaled quadratic objective reconciles
these targets; its reference scales are declared in JSON. Compatible targets
have objective zero regardless of positive weights. The network's `objective`
entry is not a growth-maximization instruction for this closure.

Finite bounds follow from the source maximum uptake rates and yields. The lower
net-growth bound is `-qm*Y_XSem`, preserving source biomass loss under starvation.
No density cap, new survival law, ATP requirement or artificial cell mass is added.
The required product mapping has zero flux because this source has no separate
product model.

These are **reduced yield balances, not an independently established intracellular
or elemental network**. The maintenance term retains the source's mathematical
meaning as a biomass-growth offset; it is not an identified ATP maintenance flux.

## General implementation changes

The existing `state.biomass_kg` selects a dry-mass population in reconciliation.
Its rate basis converts to kgDW directly; cell-count configurations retain their
existing behavior. A biomass population cannot silently use cell-count rules or
cell-count initial states. Native sampling removes the same fraction of biomass
and liquid inventories. In this example the phase biomass and population state
represent the same quantity, whose agreement is checked explicitly.

The closure also checks whether supplied targets and balances uniquely specify a
feasible zero-residual optimum. If so, it returns that optimum directly. Otherwise
it retains the existing constrained optimization and tie-break. This avoids
optimization noise in an already-consistent model without changing its objective.
No native reactor class, schema template, or source-specific architectural branch
was added.

## Acceptance criteria fixed before the campaign

- Full concentrations and volume, including both event sides: agree with the
  freshly executed direct model at `atol=2e-5, rtol=2e-5`.
- Independent concentration-based Radau balances: same tolerance away from jumps.
- Population biomass agrees with phase biomass; sampling preserves concentrations
  and removes proportional inventories; exported inventories remain nonnegative
  to roundoff.
- Accepted-state target deviations below `2e-6` after scaling by `max(1, |target|)`;
  network balance residual below `2e-7` in declared coordinates.
- In optional source replay, experimental RMSE changes by less than `2e-4 g/L` from the frozen direct model.
  This tests preservation of prior agreement, not a new industry accuracy standard.
- Equivalent physical units and existing cell-based reconciliation regressions pass.

Generate the assessment and comparison figures with:

```sh
BIOREACTOR_RECONCILIATION_OUTPUT=examples/bioreactors/ecoli_ye_fed_batch/reconciliation/outputs \
MPLBACKEND=Agg python -m pytest tests/Bioreactor/test_bioreactor_ecoli_reconciliation.py -q
```

`outputs/assessment.json` records the comparison with direct-model trajectories.
The optional source audit also checks measurement RMSE.

## Kinetics selection

Both runs use `monod` for `q_s`, `q_a`, `q_b` and the nested uptake term in `q_ac`. The existing `additive-inhibition`, `capacity-limited-rate` and `yield-sum` compositions remain explicit. Concentrations/affinities use their declared mass bases and uptake maxima their source-specific normalization. Edit the relevant `inputs/F10/mechanism.json` or `inputs/F11/mechanism.json`; Step 2 displays their parameter/rule selections. Retain each run's feed history, source coefficients and reconciliation constraints to reproduce the published case.

Step 2 lists available forms through `relationship_catalog()`. See
[named relationship inputs](../../../../doc/online_docs/bioreactors/USER_GUIDE.md#select-a-named-relationship).

### Neutral kinetic correction

Set `parameters.corrections.theta` to change the correction; zero preserves
the baseline. See the [shared correction contract](../../../../doc/online_docs/bioreactors/USER_GUIDE.md#optional-configurable-kinetic-correction)
for the equation and concentration basis.
