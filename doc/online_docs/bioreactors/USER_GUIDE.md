# Direct native batch assembly

`build_bioreactor(document, thermo_path=...)` constructs a native batch
reactor from the canonical schema-3 declaration. This increment requires
an empty recipe; unsupported flow modes and scheduled operations fail
explicitly. `assembly.solve()` returns native histories. The synthetic
`examples/bioreactors/direct_kinetics/batch.json` has independently verified
one-per-hour first-order decay and a conserved one-kilogram charge.
