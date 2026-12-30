# Direct kinetics through native PharmaPy reactors

These three synthetic examples isolate equal-mass conversion of nutrient into
carrier. They are analytical verification cases, not organism models or measured
data. The configured rate is first order, k = 1/h; the initial 1 L contains 1 g
nutrient. Both formal species have density 1000 kg/m3. The 100 g/mol nutrient
molecular weight gives the explicit 0.1 g/mmol factor in the rate rule.

Run from the repository root:

```sh
python examples/bioreactors/direct_kinetics/run.py examples/bioreactors/direct_kinetics/batch/inputs/mechanism.json
python examples/bioreactors/direct_kinetics/run.py examples/bioreactors/direct_kinetics/fed_batch/inputs/mechanism.json
python examples/bioreactors/direct_kinetics/run.py examples/bioreactors/direct_kinetics/continuous/inputs/mechanism.json
```

Each run uses the same native species, rate rule and explicit additive working
volume. Feed is 0.1 L/h at 1 g nutrient/L. Let t be time in hours, M nutrient mass
in grams, V volume in litres, and q = 0.1 g/h the inlet nutrient mass rate.
Independent balances give:

- Batch: M(t) = exp(-t), V(t) = 1.
- Fed-batch: M(t) = q/k + (1 - q/k) exp(-k t), V(t) = 1 + 0.1 t.
- Continuous: D = 0.1/h, V(t) = 1, and M(t) = q/(k+D) +
  (1 - q/(k+D)) exp(-(k+D)t).

Concentration is M/V in g/L. The continuous example selects the hard
native limiter. Both limiter settings agree for these undepleted inventories.
Output-grid spacing is a
numerical setting and does not determine recipe time units. These cases are
isothermal and certify balances over the represented species only.
