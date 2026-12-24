# Native bioreactor forward examples

Start with the [generic batch workbook](generic_batch/workflow.ipynb).
Run its six steps in order. Choose the folders, load the inputs, build and
solve the reactor, inspect the trajectory table, plot it and optionally export.
Export replaces matching CSV, PNG and SVG files in `outputs/`.

Each forward run uses two files. The generic batch keeps both in `inputs/`.

- [mechanism.json](generic_batch/inputs/mechanism.json) defines the initial state, operation, model and solver settings.
- [thermo.json](generic_batch/inputs/thermo.json) supplies species properties in native phase order.

`build_bioreactor` constructs a native batch, semi-batch or continuous reactor.
`assembly.solve()` runs it through `solve_unit`. No calibration file is required.
The yeast-extract workbooks use one mechanism per run and share the property file.
See the [configuration guide](../../doc/online_docs/bioreactors/USER_GUIDE.md)
and [input templates](../../doc/online_docs/bioreactors/templates/README.md).

## Choose an example

| Example | What it demonstrates |
| --- | --- |
| [Generic batch](generic_batch/README.md) | Configurable batch kinetics with analytical checks. |
| [Generic fed-batch](generic_fed_batch/README.md) | Feed events, dilution and material accounting. |
| [Generic chemostat](generic_chemostat/README.md) | Monod equilibrium, dilution and washout with interchangeable kinetics. |
| [Doyle Exercise 4.15](Doyle_Exercise_4_15/README.md#input-field-guide-direct-kinetics-template) | Direct kinetics and textbook balances in [workbook.ipynb](Doyle_Exercise_4_15/workbook.ipynb). |
| [E. coli batch](batch_ecoli_dfba/README.md#input-field-guide-reduced-pathway-template) | Reduced-pathway optimization for a published model of diauxic growth. |
| [E. Coli Yeast-Extract Fed-Batch Process](ecoli_ye_fed_batch/reconciliation/README.md#input-field-guide-rate-reconciliation-template) | Rate reconciliation with source-calibrated kinetics and reduced yield balances. [Runs F10 and F11](ecoli_ye_fed_batch/README.md) include continuous feed and sampling. |

The last three examples double as runnable templates.
Each guide labels inputs **required for this model**, **optional**, **numerical**,
or **descriptive**. Optional means inactive or conditional, not necessarily that
the schema permits deleting the key. Preserve required blank slots and intentional
zeros. Prefer measured inputs and applicable literature parameters, and document
assumptions; example values are not universal defaults. Objective coefficients,
reconciliation scales and constraints belong to the model, not the solver controls.

`operation.volume_policy` selects native mass/density volume or the declared
working-volume basis. Pathway/reconciled auxiliary population models require
working-volume; configured kinetics may use native volume when the relevant
pools are native liquid species. Both execute through native reactors. Working-volume
supports declared continuous inlets, additions and well-mixed samples; continuous
well-mixed outlets are supported in continuous mode. Perfusion and unmanaged connections remain unsupported. Configure rate
units and biological conversion properties explicitly; the converter cannot infer
missing cell mass, feed composition or biological coefficients.

Recipe times have physical units independent of output spacing; use explicit
quantities or `operation.recipe.time_unit`. The E. coli record workflow uses
native `Experiment`, `Measurement` and `CalibrationRecord` through
`_shared/records.py`, preserving source snapshots, units and event-side identity.
It does not fit parameters or establish external predictive validation.

## Installation and execution

From the repository root, install the package and test extra in your environment:

```sh
python -m pip install -e '.[test]'
python -m pytest tests/ -m "not assimulo"
```

Runtime dependencies are declared in `pyproject.toml`. The provisioned qualification
environment uses Python 3.11; this is not a clean-installation qualification.

For interactive execution, open the example notebook in an
editor and select this environment as its Python kernel. If you do not already
have an editor/kernel integration, install the optional notebook tools:

```sh
python -m pip install jupyterlab ipykernel
python -m jupyter lab examples/bioreactors
```

Notebook tools are optional, unpinned interface
dependencies, not required by the simulator or test suite. The supplied
SciPy and fixed-step demonstrations do not require Assimulo; using the optional
IDA backend requires a compatible Assimulo installation separately.

[Reconciliation fixtures](../../tests/Bioreactor/fixtures/reconciliation/README.md)
provide synthetic benchmarks and their mathematical references.

## Empty optional input slots

The core examples are isothermal liquid-phase simulations. Their
`thermo.json` files retain molecular weights (`mw`) and liquid densities
(`rho_liq`), which native construction and balances use. Unused property arrays
(including `cp_liq` and `p_vap`) are `[]`; unused scalar/text properties are `null`.
Every property key is retained. Empty arrays satisfy phase/stream construction
without supplying invented heat-capacity or vapor-pressure coefficients.

These blanks mean **not supplied**, not zero. Repopulate the corresponding
properties before requesting energy balances, vapor-liquid calculations, or other
property calculations that need them.

- [Direct kinetics: independently derived native mass-balance examples.](direct_kinetics/README.md)

- [Reconciled culture: explicit synthetic population/product reconciliation.](reconciled_culture/README.md)
