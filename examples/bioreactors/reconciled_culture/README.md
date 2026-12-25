# Synthetic population and product fixture

This manufactured balance problem reuses the independently specified population-dynamics growth chain:
`u = 1.2 v`, `p = 0.2 v`, `g = v`. Each flux is mmol/(million viable cells day).
The formal conversion partitions 1.2 substrate units into 1 biomass unit and
0.2 product units. With 2 mmol/million cells and growth 0.4/day, the consistent
kinetic targets are g=0.8, u=0.96 and p=0.16. Death is explicitly 0.1/day;
this is the specified test rate.

Initial inventory: 10 mmol nutrient, 1 million viable cells, zero dead cells
and product, 1 L liquid at 298.15 K. Nutrient and product molecular masses are
synthetic 100 g/mol; liquid density is 1 kg/L. Reaction bounds [0,10] exceed all
nominal targets by more than a decade and are declared constraints. The formal
closed-batch invariant is nutrient_mmol + 10 product_g + 2 (viable+dead)_million.
The invariant covers the declared pools.

A stock-to-target event at day 0.05 uses 1000 mmol/L stock to reach 100 mmol/L.
Its amount is derived from (target*initial_volume - initial_amount)/(stock-target).
The 0.1-day run tests volume dilution, sampling and rate-basis handoffs. Working volume is explicit because
population/product live outside the native liquid inventory.

The product-basis tests declare four carbon atoms per synthetic 100 g/mol molecule,
so its carbon-normalized mass is exactly 100/4 = 25 g/Cmol for this test model.

## Run the native process

From the repository root, run `python -m examples.bioreactors.reconciled_culture.run`.
The script reads only its existing process and thermodynamic JSON files, constructs
native PharmaPy objects, solves the declared process and prints final inventories.
It does not fit parameters or write generated outputs. Change physical and kinetic
values in `inputs/mechanism.json`; no new input format is introduced.

The first segment, before the day-0.05 feed, obeys the formal invariant stated
above. The feed changes that invariant by its delivered nutrient amount. See
`tests/test_phase3_metabolic_population.py` for independent frozen-population
solutions and `tests/Bioreactor/test_bioreactor_known_answer.py` for independently
derived reconciliation projections. Those tests qualify numerical behavior;
the test uses the specified synthetic values.
