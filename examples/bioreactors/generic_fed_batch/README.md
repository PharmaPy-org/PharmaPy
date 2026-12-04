# Generic fed batch

The same model with a scheduled feed pulse, dilution and feed-corrected material balances.

Run all six steps of [workflow.ipynb](workflow.ipynb). Edit the values in
`inputs/mechanism.json` and `inputs/thermo.json` to change
operating conditions, kinetics and properties. The shared `build_bioreactor`
workflow creates native PharmaPy reactors and exports CSV/PNG/SVG trajectories
under `outputs/`. No runner or verification helper is required.

The synthetic inputs demonstrate execution and material accounting, not
experimental validation. Analytical checks are in
`tests/Bioreactor/test_bioreactor_generic_example.py`.

See the [bioreactor construction contracts](../../../PharmaPy/Bioreactors/README.md) for the canonical input layout, volume and density assumptions, explicit recipe timing, native records and scientific limits.
