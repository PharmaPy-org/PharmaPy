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

A replay passes if each growth parameter lands within 0.01 of its recorded
conditional standard error (`REPLAY_SE_FRACTION`). The same source does not refit
to identical digits under another Python, SciPy or platform build: the shifts seen
so far reach 0.001 standard errors. The command first prints every environment
entry that differs from the record. Input digests are computed on LF line endings,
so a Windows checkout with CRLF files gives the same values.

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

### Experiment-design ranking and validity limits

`design_experiments` ranks five sieved-seed candidate plans at the accepted growth
fit, using central finite differences and `ExperimentDesign.rank_experiments`
(D-optimal, `relative_noise = True` under the fitted MSE scale). Each cell gives the
`lognormal` / `measured` seed result:

| Candidate | Seed [g], seeding [C], rate [C/min] | Duration [min] | Gain | Volume ratio | Peak supersaturation [kg/kg] | Peak undercooling [C] |
| --- | --- | --- | --- | --- | --- | --- |
| `low_seed_fast_cool` | 0.5, 40, 0.45 | 108 | 1.97 / 1.79 | 0.37 / 0.41 | 0.0066 / 0.0063 | 6.7 / 6.4 |
| `high_seed_slow_cool` | 3.0, 40, 0.15 | 255 | 0.92 / 0.92 | 0.63 / 0.63 | 0.0019 / 0.0020 | 1.7 / 1.9 |
| `repeat_d_with_mid_size` | 1.0, 40, 0.30 | 145 | 0.81 / 0.80 | 0.67 / 0.67 | 0.0042 / 0.0042 | 4.2 / 4.1 |
| `cool_seed_fast_ramp` | 1.0, 38, 0.40 | 113 | 0.78 / 0.75 | 0.68 / 0.69 | 0.0043 / 0.0042 | 4.6 / 4.4 |
| `baseline_repeat_a` | 1.0, 40, 0.20 | 200 | 0.75 / 0.77 | 0.69 / 0.68 | 0.0033 / 0.0034 | 3.3 / 3.3 |

**Only the first place is resolved.** The ranking treats the 5-min concentration
errors as independent, but the fitted residuals have lag-1 correlations of 0.68 to
0.92. With an AR(1) covariance at 0.68 or 0.91, for the fitted runs and the
candidates alike, `low_seed_fast_cool` stays first (gain 1.86 to 2.15) and the
others change order. `high_seed_slow_cool` falls to fourth at 0.68 and to last at
0.91 for both seed models. The table therefore does not identify a best plan among
places two to five. AR(1) is an assumed shape, and part of the correlation may be
model misfit.

**The size samples do not affect this ranking.** With nucleation fixed at a
negligible rate the seed sets the number of crystals, and the mass balance then sets
the mean size. The size rows alone add less than 0.002 to the gain of every
candidate, including the extra mid-run sample of `repeat_d_with_mid_size`. Size
measurements matter for nucleation, which this design does not address.

**Operating bounds.** What the paper states, and what is assumed here:

| Quantity | Stated in the paper | Candidates |
| --- | --- | --- |
| Temperature | Seeding at 38 or 40 C, cooling to 7 C (Table 2, Sec. 2.6) | Same |
| Seed mass | 1 g sieved or milled, 3 g milled (Table 2) | 0.5 g, and 3 g of sieved seed, are design assumptions |
| Cooling rate | Runs at 0.2 and 0.3 C/min. Circulator maximum 0.6 C/min, stated for cooling from 50 to 40 C (Sec. 3.5). Supersaturation-controlled runs in the same vessel cooled from 40 C to about 5 C at varying rates (Sec. 3.5, Fig. 10) | 0.15, 0.40 and 0.45 C/min are design choices, not rates of runs A-E; Fig. 10 shows the vessel reaching them |
| Undercooling | Metastable zone of 5 to 10 C in the 500 mL vessel, unseeded, at 0.3 C/min (Secs. 2.4 and 3.1) | Compared with the lower end, 5 C |
| Supersaturation | No numerical maximum in kg/kg | Runs A-E peak at 0.0036, 0.0034, 0.0028, 0.0039 and 0.0035 kg/kg in the digitized curves |

The support for the added cooling rates comes from the vessel temperature curves of
Figure 10, digitized for this check. In the fastest of those runs (Fig. 10e) the
vessel cooled at 0.44 C/min on average from 37 to 7 C, and at 0.48 C/min from 15 to
7 C. In the slowest (Fig. 10a) it cooled at about 0.12 to 0.17 C/min. These runs
used 1 g of seed and a controlled, not linear, ramp. They show what the vessel can
do, not how a run with 0.5 g of seed would behave.

The largest measured supersaturation is 0.0039 kg/kg, in run D (0.0037 on the 5-min
grid). `low_seed_fast_cool` is predicted well above it and is the only candidate
beyond 5 C of undercooling, so it risks nucleation that the fit does not describe.
`repeat_d_with_mid_size` and `cool_seed_fast_ramp` also exceed 0.0039, but by less
than the 0.0006 kg/kg concentration error of the model on run D, whose recipe the
first of them repeats. The undercooling comparison is the more useful one here. It
is an indication and not a tested limit, because the zone was measured without seed
and at a lower cooling rate than 0.45 C/min.

The published records were written with an earlier observed maximum of 0.005 kg/kg.
Their `within_observed_supersaturation_envelope` entries for `repeat_d_with_mid_size`
and `cool_seed_fast_ramp` are therefore `true`, where the current script gives
`false`, and they hold no undercooling. Their fits and gains are unaffected.

This section delivers the ranking and its limits. The next section proposes one run
to carry out for #360.

All covariance, profile, and D-optimal forecasts are local, conditional on the
fixed seed description, recovered working solubility, `n = 2.6`, and independent
error weights; strong lag-1 autocorrelation (`0.68–0.92`) in the 5-min averaged
concentration residuals means true intervals are wider and experimental
confirmation is required before treating predicted gains as realized precision.
This workflow contributes to #351, #352, #355, #358, #359, #360, and #370.

### Next run for the nucleation limit

The fit of runs A and D leaves nucleation with an upper limit only.
`examples/pat/hexamine_design.py` asks which run would lower that limit. It reads
the growth fit, the limit and the residual correlations from the published
records and goes beyond the ranking above in three ways:

- **Correlated concentration errors.** The concentration samples of a run get a
  first-order autoregressive covariance, for the fitted runs and the candidate
  alike. Each score is given three times: for independent errors and for the
  lag-1 residual correlation of run A and of run D.
- **The metastable zone as a limit.** A plan counts as feasible only when its
  predicted peak undercooling stays below 5 K, the lower end of the zone in the
  table above. Assumption: this unseeded limit also bounds a seeded run. The
  measured concentrations of runs A to E peak at 3.0 to 4.5 K of undercooling.
- **A forecast for the nucleation limit.** The added rise of the profile
  objective at the published nominal 95 % limit on `J_ref`, if the run were made
  and nucleation were in fact negligible. A plan that adds more lowers the limit
  more. The rise that runs A and D give there today is 1.92 only for independent
  errors and lower for correlated ones, so each score belongs with the value of
  its own errors. For the recommended plan the command prints both, and the
  limit before and after the run.

```bash
pixi run -e assimulo python -m examples.pat.hexamine_design --seed lognormal --scan
```

`--scan` adds 20 sieved-seed plans to the five candidates: 0.5, 1, 2 and 3 g of
seed at 0.15 to 0.45 C/min, seeded at 40 C, with one product size sample. A scan
takes about 5 min. The scores below are for independent errors / the correlation
of run A / the correlation of run D. The product size is taken at the end of the
cooling ramp, also when that falls between two concentration samples.

`--seed lognormal` (correlations 0.68 and 0.91):

| Plan | Seed [g] | Cooling [C/min] | Peak undercooling [K] | Growth gain [-] | Added rise at the limit [-] |
| --- | --- | --- | --- | --- | --- |
| `seed_0.5g_cool_0.15` | 0.5 | 0.15 | 3.7 | 1.08 / 0.98 / 0.78 | 1.24 / 0.91 / 0.87 |
| `seed_0.5g_cool_0.2` | 0.5 | 0.20 | 4.3 | 1.16 / 1.09 / 0.95 | 1.67 / 1.10 / 1.03 |
| `seed_0.5g_cool_0.3` | 0.5 | 0.30 | 5.4, not feasible | 1.50 / 1.46 / 1.44 | 2.24 / 1.39 / 1.32 |
| `low_seed_fast_cool` | 0.5 | 0.45 | 6.7, not feasible | 1.96 / 1.99 / 2.14 | 2.52 / 1.70 / 1.73 |
| `cool_seed_fast_ramp` (seeded at 38 C) | 1.0 | 0.40 | 4.6 | 0.78 / 0.86 / 1.01 | 0.15 / 0.09 / 0.09 |
| `repeat_d_with_mid_size` | 1.0 | 0.30 | 4.2 | 0.80 / 0.85 / 0.92 | 0.09 / 0.06 / 0.06 |
| `baseline_repeat_a` | 1.0 | 0.20 | 3.3 | 0.75 / 0.72 / 0.66 | 0.05 / 0.04 / 0.04 |
| `high_seed_slow_cool` | 3.0 | 0.15 | 1.7 | 0.92 / 0.77 / 0.52 | 0.06 / 0.01 / 0.01 |

`--seed measured` (correlations 0.73 and 0.92):

| Plan | Seed [g] | Cooling [C/min] | Peak undercooling [K] | Growth gain [-] | Added rise at the limit [-] |
| --- | --- | --- | --- | --- | --- |
| `seed_0.5g_cool_0.15` | 0.5 | 0.15 | 3.6 | 1.08 / 0.95 / 0.75 | 0.20 / 0.11 / 0.10 |
| `seed_0.5g_cool_0.2` | 0.5 | 0.20 | 4.2 | 1.13 / 1.04 / 0.92 | 0.28 / 0.14 / 0.13 |
| `seed_0.5g_cool_0.3` | 0.5 | 0.30 | 5.2, not feasible | 1.39 / 1.37 / 1.40 | 0.39 / 0.18 / 0.17 |
| `low_seed_fast_cool` | 0.5 | 0.45 | 6.4, not feasible | 1.78 / 1.88 / 2.10 | 0.45 / 0.23 / 0.25 |
| `cool_seed_fast_ramp` (seeded at 38 C) | 1.0 | 0.40 | 4.4 | 0.75 / 0.84 / 0.99 | 0.04 / 0.01 / 0.02 |
| `repeat_d_with_mid_size` | 1.0 | 0.30 | 4.1 | 0.79 / 0.85 / 0.93 | 0.02 / 0.01 / 0.01 |
| `baseline_repeat_a` | 1.0 | 0.20 | 3.3 | 0.76 / 0.72 / 0.66 | 0.01 / 0.01 / 0.01 |
| `high_seed_slow_cool` | 3.0 | 0.15 | 1.9 | 0.92 / 0.73 / 0.51 | 0.02 / 0.00 / 0.00 |

**Recommended run:** 0.5 g of sieved seed added at 40 C, a 35 min hold, cooling
at 0.20 C/min to 7 C (the program of run A with half the seed), concentration
every 5 min, and the size distributions of the seed and of the product measured.
It is the feasible plan with the largest added rise for both seed descriptions.

Nominal 95 % limit on `log10_J_ref` [`log10(1/m**3/s)`] before and after that run,
and the rise of the objective at the published limit (4.61 and 4.88):

| Seed | Concentration errors | Rise today | Rise with the run | Limit today | Limit with the run |
| --- | --- | --- | --- | --- | --- |
| Lognormal | Independent | 1.92 | 3.53 | 4.61 | 4.40 |
| Lognormal | Correlation of run A, 0.68 | 0.61 | 1.70 | 5.05 | 4.65 |
| Lognormal | Correlation of run D, 0.91 | 0.57 | 1.60 | 5.07 | 4.66 |
| Measured | Independent | 1.87 | 2.12 | 4.90 | 4.84 |
| Measured | Correlation of run A, 0.73 | 1.13 | 1.26 | 5.12 | 5.05 |
| Measured | Correlation of run D, 0.92 | 1.15 | 1.27 | 5.11 | 5.05 |

With correlated errors the runs A and D allow more nucleation than the published
limit says. The run would lower that looser limit by a factor of about 2.6 with
the lognormal seed, but not below the published value: the rise with the run
stays under 1.92. With the measured seed it would lower the limit by a factor of
1.2 at most. The 4.90 is the published 4.88 read from this first-order profile.

What the scan shows:

- The nucleation information comes from the low seed mass, not from the fast
  cooling. Every plan with 1 g of seed or more adds 0.15 or less (0.04 or less
  with the measured seed), at any cooling rate.
- With 0.5 g of seed, cooling at 0.30 C/min or faster adds more but takes the
  predicted undercooling past 5 K. The scan has no rate between 0.20 and
  0.30 C/min. `low_seed_fast_cool`, first in the growth ranking, is one of the
  plans past 5 K.
- The product size carries most of the forecast. Without the size sample the
  recommended run adds 0.73 / 0.16 / 0.09 with the lognormal seed. The model
  predicts a product of 537 um without nucleation and 489 um at the limit, a
  difference larger than the assumed size uncertainty of 35 um.
- With the measured seed the recommended run adds 0.13 to 0.28 only, so the
  limit would barely move. The forecast depends on the seed description more
  than on the plan, which is why the seed of the run has to be measured.

Where the recommended run leaves the tested range:

- Its predicted peak supersaturation, 0.0043 kg/kg, is above the 0.0039 kg/kg
  that runs A to E reached, so the growth law is extrapolated there.
- Its margin to 5 K is thinner than the 4.3 K of the table suggests. The model
  puts the peak undercooling of runs A and D 0.3 to 0.4 K too low (3.3 against
  3.7 K and 4.2 against 4.5 K), so 4.6 to 4.7 K is a more careful estimate.

How well the seed must be measured: the forecast takes the seed size of the run as
exactly known. At a fixed seed mass the product size follows the seed size almost
in proportion, so a seed 9 % finer than assumed (5 % with the measured seed) gives
the same product size as nucleation at the published limit, and a coarser seed can
hide nucleation. The mean seed size should therefore be known to about 2 %. Counted
as an added error of the run, a standard error of 2 % leaves the factor of 2.6 of
the lognormal seed at about 2.5, while 5 % lowers it to 2.1 and 10 % to 1.6.

Limits: these are forecasts, local to the fit and not confirmed by an
experiment. The growth law is refitted to first order around the published fit,
which assumes independent errors. 0.5 g is half the smallest seed mass of the
paper's runs (1 and 3 g). The first-order autoregressive errors rest on the
residuals of two runs, and the 5 K limit on unseeded turbidity tests at one
cooling rate. The size uncertainty of 35 um and `n = 2.6` are those of the fit.
