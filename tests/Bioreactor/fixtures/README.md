# Active regression fixtures

`synthetic_culture/inputs` is the small manufactured population/product problem
used for generic construction, unit conversion, volume and physical-feasibility
tests. Its governing chain, constants and formal conserved inventory are derived
in [synthetic_culture/README.md](synthetic_culture/README.md). The canonical
process declaration is `mechanism.json`; the existing thermophysical input is
`thermo.json`. These fixtures test numerical contracts.

The prior CHO and Khare fixtures are preserved in the local migration archive.
Their generic consumers now use the independently derived synthetic case; no
organism-specific acceptance is inferred from these manufactured tests.

`reconciliation/closure_states.json` contains selected historical numerical
failure states, copied without changing their values from historical coupled-system
reports and trajectories. Tests independently resolve each problem with original
constraints and objective checks. These snapshots are optimizer regression
problems.
