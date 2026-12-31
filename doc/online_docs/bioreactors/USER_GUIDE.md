# Direct native batch assembly

`build_bioreactor(document, thermo_path=...)` constructs a native batch
reactor from the canonical schema-3 declaration. This increment requires
an empty recipe; unsupported flow modes and scheduled operations fail
explicitly. `assembly.solve()` returns native histories. The synthetic
`examples/bioreactors/direct_kinetics/batch/inputs/mechanism.json` has independently verified
one-per-hour first-order decay and a conserved one-kilogram charge.

The rule graph checks declared output bases. It does not infer dimensions
for scalar operands. Reported rates must use distinct names from native states.
`carrier_density_kg_l` describes the carrier [kg/L]. Initial mass and volume
describe the same inventory. Derive one from the other using the mixture
density before rounding. The default uses the native thermodynamic mixture.
A net sink at an empty pool is infeasible and stops the solve.
