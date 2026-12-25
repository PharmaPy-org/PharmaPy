# Generic fed batch

The same model with a scheduled feed pulse, dilution and feed-corrected material balances.

Run all six steps of [workflow.ipynb](workflow.ipynb). Edit the values in
`inputs/mechanism.json` and `inputs/thermo.json` to change
operating conditions, kinetics and properties. The shared `build_bioreactor`
workflow creates native PharmaPy reactors and exports CSV/PNG/SVG trajectories
under `outputs/`. No runner or verification helper is required.

The synthetic inputs demonstrate execution and material accounting. Analytical checks are in
`tests/Bioreactor/test_bioreactor_generic_example.py`.

The [reconciliation benchmark](../../../tests/Bioreactor/fixtures/reconciliation/README.md) is maintained with the test fixtures
with known-answer metabolic networks and progressively harder numerical tests.

## Kinetics selection

The shipped empirical uptake capacity is defined in `model.pathways.rule_graph` and connected by a `type: "provider"` constraint. Select its `relationship` and fill the required inputs; constant capacities use a parameter expression. Set `parameters.corrections.theta` to change the optional correction. Native `constant`, `monod`, and `transfer-cap` constraints remain supported; switching back to them also requires removing unused provider bindings. The oxygen transfer cap remains a native constraint.

Step 2 lists available forms through `relationship_catalog()`. See
[named relationship inputs](../../../doc/online_docs/bioreactors/USER_GUIDE.md#select-a-named-relationship).

### Neutral kinetic correction

Set `parameters.corrections.theta` to change the correction; zero preserves
the baseline. See the [shared correction contract](../../../doc/online_docs/bioreactors/USER_GUIDE.md#optional-configurable-kinetic-correction)
for the equation, scales and pathway bindings.

The [bioreactor construction contracts](../../../PharmaPy/Bioreactors/README.md) describe input migration, volume and density assumptions, recipe timing, native records and scientific limits.
