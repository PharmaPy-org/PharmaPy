# Generic chemostat

Synthetic, isothermal, sterile-feed Monod culture using PharmaPy's native
`ContinuousReactor`, liquid streams and volume controller. These inputs are a
analytical test case.

The 1 L culture receives 0.1 L/h containing 10 mmol/L nutrient. The native
well-mixed outlet maintains the target volume. Declared uptake is
`q = 4 S/(1 + S)` mol/(kgDW h), with S in mmol/L; yield is 0.1 kgDW/mol.
Thus maximum growth is 0.4/h and dilution is 0.1/h. No maintenance, death,
cell retention, gas transfer or oxygen limitation is represented.

At the positive equilibrium, `S* = Ks D/(mu_max-D) = 1/3 mmol/L` and
`X* = Y(Sin-S*) = 0.9667 gDW/L`. The washout threshold is
`Dcrit = mu(Sin) = 0.3636/h`. With growth disabled, biomass follows
`X(t) = X(0) exp(-D t)`. These are independent test oracles.

Run the six notebook steps. The default `inputs/` selects pathway optimization.
To run the same Monod model as configured kinetics, select `INPUT_SET = "kinetics"` in Step 1; both paths update together.
That representation includes biomass as a phase species; its formula weight is
bookkeeping. Both representations use the same yield and operating conditions.
Exports are local generated files and are excluded from version control.

`operation.mode: "continuous"` is the only new selection. Existing flow events
set, change or stop inlet streams. `working-volume` assumes additive solution
volumes with explicit feed densities. The native controller targets the initial
volume; after a sample or bolus it relaxes back toward that target when the available inlet flow permits. This is a
well-mixed chemostat, not perfusion or selective cell retention. Exposure integrals
remain accumulated history rather than being withdrawn with cells.

## Kinetics selection

In Step 1 choose `INPUT_SET = "pathway"` or `"kinetics"`; input and thermo paths change together. The output table handles either biomass representation and all event segments. In direct kinetics, select `relationship: "monod"` inside `biomass_rate` and `nutrient_rate`. The two rates share `parameters.affinities.nutrient` [mmol/L]; growth is [1/h] and uptake [mol/(kgDW h)]. Preserve their stated yield relationship when editing either maximum. The pathway route uses `relationship: "monod"` in `model.pathways.rule_graph`, connected through a `type: "provider"` uptake constraint.

Step 2 lists available forms through `relationship_catalog()`. See
[named relationship inputs](../../../doc/online_docs/bioreactors/USER_GUIDE.md#select-a-named-relationship).

### Neutral kinetic correction

Set `parameters.corrections.theta` to change the correction; zero preserves
the baseline. See the [shared correction contract](../../../doc/online_docs/bioreactors/USER_GUIDE.md#optional-configurable-kinetic-correction)
for the equation, scales and pathway bindings.

The [bioreactor construction contracts](../../../PharmaPy/Bioreactors/README.md) describe input migration, volume and density assumptions, recipe timing, native records and scientific limits.
