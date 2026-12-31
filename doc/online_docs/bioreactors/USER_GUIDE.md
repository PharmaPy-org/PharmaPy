# Bioreactor input and kinetic contracts

The combined schema-3 declaration keeps model choices, physical inputs and
numerical settings separate. `normalize_forward_inputs` validates it without
mutating its input; rule-graph providers evaluate named rates with explicit
output units. The synthetic batch declaration illustrates these inputs;
native assembly follows in a later increment.

The rule graph checks declared output bases. It does not infer dimensions
for scalar operands. Forward inputs are the batch mechanism and thermo
files in `examples/bioreactors/direct_kinetics/batch/inputs`.
