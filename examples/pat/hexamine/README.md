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
