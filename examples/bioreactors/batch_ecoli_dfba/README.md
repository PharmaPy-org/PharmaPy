# Native E. coli batch dFBA

This [diauxic growth example](#scientific-source) uses a native `LiquidPhase`,
`PathwayMetabolism` and `BatchReactor`. The [process input](inputs/mechanism.json)
defines the pathways, constraints, initial state and transport. The
[property file](inputs/thermo.json) supplies the liquid properties.

## Input field guide: reduced-pathway template

| Section | Category | What to configure |
| --- | --- | --- |
| `schema_version`, `mechanism` | Required for this model | Keep version 3 and `pathway-lp` for this formulation. |
| `$comment`, `model.pathways.problem_name` | Descriptive | Explain and identify the case; these do not define biological rates. |
| `operation` | Required for this model | Mode, volume/mass basis, carrier, duration, and selected recipe. |
| `state` | Required for this model | Initial species amounts with their unit, and biomass in kg. |
| `parameters` | Required for this model | Supply the coefficients referenced by the uptake and transfer rules; retain empty parameter groups. |
| `model.pathways` | Required for this model | Define species/pathway order, exchange matrix, growth yields, objective and uptake constraints. Preserve matching matrix/vector dimensions. |
| `transport`, `flux_time_unit` | Required for this model | This oxygen-transfer example uses both; specify transfer coefficients in the declared units. |
| `recipes` | Required for this model | The selected `batch` recipe is empty because no scheduled additions are made. |
| Inactive `model` sections, `network`, `rate_provider`, blank state/condition fields | Optional | Leave their existing empty/null slots intact; they are inactive, not zero-valued biological parameters. |
| `numerical`, `model.pathways.depletion_tolerance` | Numerical | Solver, sampling grid, tolerances, maximum step, Jacobian settings, and depletion threshold. |
| `thermo.json` | Required for this model / optional properties | Keep species/carrier molecular weights and liquid densities. Unused properties remain blank for this isothermal calculation. |

The objective and pathway bounds are scientific modeling choices, not merely
solver settings. Changing them can change predictions. `numerical.step` specifies
the requested grid for this SciPy example, not a fixed internal integration step.
This example selects SciPy’s Radau method because BDF can stall at a
discontinuous depletion switch. The physical cutoff is unchanged.
Empty thermodynamic slots must be populated before enabling calculations that
need them. Do not reorder species/pathway arrays independently of their matrices.

### Run the notebook

Open [workflow.ipynb](workflow.ipynb) and run all six steps with Run All or
Shift+Enter: select folders, load/edit inputs, simulate, extract trajectories,
plot, and export. Only `mechanism.json` and `thermo.json` are loaded.
`WRITE_ARTIFACTS = True` replaces `outputs/trajectories.csv`, `trajectories.png`,
and `trajectories.svg`. Change `EXPORT_DIR` to preserve earlier files.
Concentrations use the recorded volume, and feed boundaries retain pre/post rows.

## Kinetics selection

The shipped empirical uptake capacity is defined in `model.pathways.rule_graph` and connected by a `type: "provider"` constraint. Select its `relationship` and fill the required inputs; constant capacities use a parameter expression. Native `constant`, `monod`, and `transfer-cap` constraints remain supported; switching back to them also requires removing unused provider bindings. The oxygen transfer cap remains a native constraint.

Step 2 lists available forms through `relationship_catalog()`. See
[named relationship inputs](../../../doc/online_docs/bioreactors/USER_GUIDE.md#select-a-named-relationship).

### Neutral kinetic correction

Set `parameters.corrections.theta` to change the correction; zero preserves
the baseline. See the [shared correction contract](../../../doc/online_docs/bioreactors/USER_GUIDE.md#optional-configurable-kinetic-correction)
for the equation, scales and pathway bindings.

## Scientific source

Radhakrishnan Mahadevan, Jeremy S. Edwards, and Francis J. Doyle III (2002),
*Dynamic Flux Balance Analysis of Diauxic Growth in Escherichia coli*,
Biophysical Journal **83**, 1331–1340.
[Original paper](https://doi.org/10.1016/S0006-3495(02)73903-9).

This reduced-pathway example targets Figure 4's relaxed-flux-rate
static-optimization formulation. Figure 5's rate-constrained case and
full-horizon dynamic optimization are different formulations. The packaged
mechanism and thermo inputs define the reconstruction; experimental trajectories
and published panels are not included.
