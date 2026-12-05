# Hexamine from ethanol: kinetics with a measured product size

A published case with the seed, the concentration over time and the product size
all reported, used to show what a measured crystal size adds to a fit of
crystallization kinetics. `kinetics_from_measured_size.ipynb` goes through it step
by step on the refactored `BatchCrystallizer` and `ParameterEstimation`, first with
the method of moments and then on a size grid. The seed descriptions and the
predicted measurements come from `PharmaPy.SizeDistributions` and
`PharmaPy.SlurryMeasurements`. The limit on nucleation comes from
`ParameterEstimation.profile_parameter`, and the bands on the predictions from
`StatsModule.prediction_band`. It needs the Assimulo solver stack and takes about
25 minutes to run.

## Source

Leeming, R.; Mahmud, T.; Roberts, K. J.; George, N.; Webb, J.; Simone, E.; Brown,
C. J. Development of a Digital Twin for the Prediction and Control of
Supersaturation during Batch Cooling Crystallization. *Ind. Eng. Chem. Res.* 2023,
62, 11067-11081. DOI 10.1021/acs.iecr.3c00371. Open access, CC BY 4.0. Its
Supporting Information holds the model inputs (Tables S2 to S4).

Five seeded cooling crystallizations of hexamine from 400 g of ethanol in a 500 mL
vessel: two with sieved seed (runs A and D) and three with milled seed (B, C, E).
The paper reports the concentration by ATR-FTIR, and the seed and product size
distributions by image analysis of the filtered crystals.

## Files

| File | Content |
|---|---|
| `digitized/run_<x>_concentration.csv` | Measured dissolved hexamine per ethanol [kg/kg] against time from seeding [s], read from the red line of Figure 4 of the paper. |
| `digitized/run_<x>_saturation.csv` | Saturation concentration at the measured temperature [kg/kg], read from the dashed line of the same figure. It has a gap where the line crosses the axis labels of the figure. |
| `digitized/seed_<kind>_distribution.csv` | Measured volume distribution of the sieved and of the milled seed: volume percent per size class against the circle-equivalent diameter [um], read from Figure 6 of the paper. |
| `digitized/run_<x>_product_distribution.csv` | The same for the product of each run. |
| `digitize_figure4.py`, `digitize_figure6.py` | Read those curves from the figure images. The images are not in the repository; each script names the page of the article its figure is on. |
| `compounds.json` | Property data of hexamine and ethanol for the model, each value with its source. |

The tables have a row of titles and a row of units.

## How the curves were read

The paper gives the measured curves only as a figure. Each panel has two vertical
axis lines; their ends mark 0.055 and 0.02 g/g on the concentration axis, and they
stand at 0 and 250 min. Within a panel, the row of the red pixels of every image
column gives one point of the measured concentration, and the row of the dark
pixels one point of the dashed line. One image column is 0.33 min and one row is
8e-5 kg/kg, so the reading error is about 1e-4 kg/kg. The paper states a
measurement precision of 5e-4 kg/kg.

The size distributions of Figure 6 were read the same way, one curve per line
colour, on a logarithmic size axis from 10 to 1000 um, and stored on 121 sizes of
equal ratio. Where one curve hides another, the gap is bridged by interpolation.
The volume mean of every curve read agrees with the mean size the paper prints
within about 1 % (for example 480.6 against 478.5 um for run D). That agreement
also shows the size classes of the figure have equal ratio, not equal width.

## What had to be settled in the paper

- **Solubility.** Table 1 of the paper and Table S2 of its Supporting Information
  give different curves. The notebook recovers the curve behind the dashed line of
  Figure 4: `0.019355 + 3.5277e-4 T + 9.0884e-6 T**2` kg/kg with T in Celsius,
  which leaves 9e-5 kg/kg of the dashed lines unexplained. It passes through the
  two values the text of the paper states (0.0267 at 15 C; the charge saturated at
  around 42 C). Table 1 is 0.004 kg/kg lower at 7 C. Table S2 is probably the same
  curve with rounded coefficients: as printed it is within 0.002 kg/kg, and its
  last printed digit alone moves the result by 0.005 kg/kg. The recovered curve is
  the paper's working curve, not an independent measurement.
- **Cooling rate of run E.** Table 2 of the paper says 0.2 C/min. Table S4 and the
  dashed line of Figure 4 both give 0.3 C/min, which is used.
- **Concentration basis.** The text writes "g per g solution" for values that are
  per g of solvent: 20.28 g of hexamine in 400 g of ethanol is the stated 0.0507.
  Everything here is per kg of solvent.

## Limits

The measured curves come from figures, and the uncertainty given to a mean size
(35 um) is an assumption taken from the difference between the two sieved-seed
products. The sizes were measured on dry, filtered crystals.

The result depends on how the seed is described. With the lognormal curve of the
paper's Table S3 the sieved-seed runs look like growth on the seed alone. With the
measured seed distribution, which has a tail of fine crystals, growth alone ends
at about 288 um against a measured 408 and 479 um, and the fitted growth rate is a third
lower. The model has no agglomeration and no size-dependent growth, so it cannot
say what removes the fine crystals.

## WP1 calibration, provenance replay and experiment design

`examples/pat/hexamine_m6.py` runs the hexamine case through the shared WP1
calibration, provenance, identifiability, and experiment-design interfaces
(`CalibrationRecord`, `ParameterEstimation`, and `ExperimentDesign.rank_experiments`)
using the locked Assimulo environment and a clean source revision. The first
command writes the calibration record outside the checkout; the second verifies
the Git checkout, every digitized input SHA-256, embedded observations, and
solver settings, and reproduces the accepted growth parameters.

```bash
pixi run -e assimulo python -m examples.pat.hexamine_m6 \
    --seed lognormal --revision "$(git rev-parse HEAD)" --record /tmp/hexamine-lognormal.json
pixi run -e assimulo python -m examples.pat.hexamine_m6 \
    --seed lognormal --revision "$(git rev-parse HEAD)" --replay /tmp/hexamine-lognormal.json
```

Pass `--seed measured` to repeat the calibration, profile bound, replay, and
experiment-design ranking with the digitized Figure 6 measured seed distributions.
On `--replay`, `--seed` is optional; if supplied, it must match the record.

Published calibration records for both seed models live under
`examples/pat/hexamine/records/` (`hexamine_lognormal.json` and
`hexamine_measured.json`). Because a committed record stores the Git commit
that produced it rather than the later commit that adds the JSON file, replay
a published record on a clean successor checkout with `--allow-revision-change`
(all clean-checkout, SHA-256 input, solver-setting, and embedded-observation
checks remain enforced):

```bash
pixi run -e assimulo python -m examples.pat.hexamine_m6 \
    --revision "$(git rev-parse HEAD)" --allow-revision-change \
    --replay examples/pat/hexamine/records/hexamine_lognormal.json
```

### Calibration and identifiability contract

- **Model and solver:** refactored `BatchCrystallizer` with 5-moment
  `MomentsPopulationBalance`, recovered Figure 4 working quadratic solubility
  and linear cooling ramps (recovery RMSE `9e-5 kg/kg`), and Assimulo CVode at
  `rtol = 1e-8`, `atol = 1e-10`. Every simulated trajectory enforces solute and
  solvent mass closure within `1e-6` relative tolerance.
- **Fit and holdout roles:** sieved-seed runs `A` and `D` are fitted jointly to
  their 5-min ATR-FTIR concentration curves (`sigma = 0.0005 kg/kg`) and
  filtered product volume-mean diameters (`sigma = 35 um`, attached at the final
  concentration timestamp). Milled-seed runs `B`, `C`, and `E` are held out as
  validation checks and retain their documented agglomeration shortfall.
- **Three-parameter screen vs. replayable growth record:** a joint 3-parameter
  fit (`log10_G_ref`, `g`, `log10_J_ref` at `dC_ref = 0.003 kg/kg`, fixed
  `n = 2.6`) drives nucleation into the flat negligible floor where
  `get_identifiability` flags `log10_J_ref` unresolved (`identifiable = False`),
  and `profile_parameter` establishes a nominal 95 % upper bound
  (`J_ref <= 4.09e4 1/m^3/s` for `lognormal`, `<= 7.66e4 1/m^3/s` for `measured`,
  with no lower bound). Holding `log10_J_ref = 0.0` fixed via
  `optimize_flags = [True, True, False]` yields an identifiable, deterministically
  replayable growth calibration while preserving all three physical parameters
  in `CalibrationRecord`.

| Quantity | `--seed lognormal` | `--seed measured` |
| --- | --- | --- |
| `log10_G_ref` [`log10(m/s)`] | `-7.4495` (cond. SE `0.0187`, deriv. err `6.3e-3`) | `-7.6143` (cond. SE `0.0267`, deriv. err `6.0e-3`) |
| `G_ref` at `0.003 kg/kg` [`m/s`] | `3.55e-8` (`8.8x` below literature) | `2.43e-8` (`12.9x` below literature) |
| Growth order `g` [`-`] | `1.540` (cond. SE `0.14`, deriv. err `7.7e-4`) | `1.668` (cond. SE `0.20`, deriv. err `1.0e-3`) |
| Residual mean square (`MSE`) / param corr | `1.067` / `0.395` | `1.861` / `0.400` |
| CVode 100x refinement max rel. change (ref. stencil) | `8.6e-8` (`A`), `8.6e-8` (`D`) | `7.4e-8` (`A`), `1.1e-7` (`D`) |
| Run `A` / `D` conc RMSE [`kg/kg`] (lag-1 `r`) | `0.0004` (`0.68`) / `0.0006` (`0.91`) | `0.0005` (`0.73`) / `0.0007` (`0.92`) |
| Run `A` / `D` predicted product [`um`] (meas. `407.7` / `478.5`) | `437` / `436` | `287` / `287` |
| Nominal 95 % profile upper `J_ref` [`1/m^3/s`] | `<= 4.09e4` | `<= 7.66e4` |

### Experiment-design recommendation and validity limits

`design_experiments` evaluates five physically feasible sieved-seed candidate
cooling, seed-mass, and sizing plans at the accepted growth fit using central
finite differences and `ExperimentDesign.rank_experiments` (D-optimal,
`relative_noise = True` under the fitted MSE scale):

- **`low_seed_fast_cool`** (`0.5 g` sieved seed, `40 C` seeding, `0.45 C/min`,
  `108 min`, 21 concentration + 1 final size sample): highest D-optimal gain
  (`+1.97` lognormal / `+1.79` measured; predicted joint uncertainty volume
  `0.37x` / `0.41x`). **Validity caveat:** its predicted peak supersaturation
  (`0.0066` / `0.0063 kg/kg`) exceeds the `0.005 kg/kg` upper end observed in
  runs A–E, so executing it risks crossing into unmodeled nucleation onset or
  metastable-zone breach (which also makes it a strong diagnostic for whether
  nucleation activates near the profile upper limit).
- **`high_seed_slow_cool`** (`3.0 g` sieved seed, `40 C` seeding, `0.15 C/min`,
  `255 min`, 51 concentration + 1 final size sample): highest-ranked candidate
  strictly **inside** the observed supersaturation envelope (`peak dC = 0.0019`
  / `0.0020 kg/kg`; gain `+0.92` / `+0.92`, volume ratio `0.63x`).
- **`repeat_d_with_mid_size`** (`+0.81` / `+0.80`), **`cool_seed_fast_ramp`**
  (`+0.78` / `+0.75`), and **`baseline_repeat_a`** (`+0.75` / `+0.77`) follow
  in both seed treatments.

All covariance, profile, and D-optimal forecasts are local, conditional on the
fixed seed description, recovered working solubility, `n = 2.6`, and independent
error weights; strong lag-1 autocorrelation (`0.68–0.92`) in the 5-min averaged
concentration residuals means true intervals are wider and experimental
confirmation is required before treating predicted gains as realized precision.
This workflow contributes to #351, #352, #355, #358, #359, #360, and #370.
