# OABA in isopropanol and water: dataset description and reduced tables

Third dataset described for the PAT readers in `examples/pat`: ortho-aminobenzoic
acid (OABA) crystallized from 10 % w/w isopropanol in water. The raw files are not
in the repository; the reduced tables are.

| File | Content |
|---|---|
| `runs.json` | The four runs: planned charge, seeding, temperature program, clock, reduction settings and notes. Each `basis` entry states where the numbers come from. |
| `huber_log.layout.json` | Layout of the thermostat log `expttsd1.csv`. |
| `reduced/<run>_temperature.csv` | Jacket, external and setpoint temperature [K], 30 s block means. |
| `reduced/<run>_fbrm.csv` | Counts in the bands 1 to 10, 10 to 100 and 100 to 1000 um [counts] and the square-weighted mean chord [um], every 10 s sample. |
| `reduced/<run>_ir.csv` | Height of the IR band at 1236 cm-1 [-] and the absorbance at the water band at 1640 cm-1 [-], every spectrum. |
| `reduced_*.layout.json` | Layouts of the three reduced tables, for `table_layout.read_table`. |
| `ir_signals.ipynb` | Goes from the files of `high_seed_slow_cool` to the band height and to the whole-spectrum score with the package alone, and checks them against each other. Needs the raw files. |

Time in every reduced table is the run clock [s]: zero when the temperature program
starts. Each run folder holds one `.iCIR` and one `.icFbrm` file and the thermostat
log `expttsd1.csv`. To rebuild the tables, run from the repository root:

    python -m examples.pat.reduce_runs examples/pat/oaba "<folder that holds the four run folders>"

## The IR band

OABA has a band the solvent leaves free, at 1236 cm-1, so the dissolved solute is
read as a band height (`PharmaPy.PATSignals.band_height`) with baseline anchors at
1264 and 1192 cm-1. `ir_signals.ipynb` shows how the band was chosen and checked.
The height is not yet a concentration: no calibration has been made.

## What the reduced tables show

- The seed survives in all four runs. The counts above 10 um step up at seeding,
  from about 10 to about 80 and 120 with the high seed load and to about 37 with the
  low one, and rise further on cooling.
- The seed shows only above 10 um. The band from 1 to 10 um reads 20 to 130 counts
  in the clear solution and does not change at the addition.
- The band height rises by 0.008 to 0.009 between the slurry at 20 C and the
  dissolved charge at 45 C in every run, and falls again on cooling.
- The level of the band height differs between runs. With everything dissolved it
  reads 0.011 in `high_seed_slow_cool`, the first run, and 0.015 to 0.016 in the
  three later runs. Back at 20 C it ends at 0.003 against 0.006 to 0.008. The cause
  is not known, so heights of different runs cannot be compared without a
  reference inside each run.
- In the final hold at 20 C of the two slow runs the counts above 10 um keep rising
  for hours, from about 320 to 1130 and from about 560 to 1830, while the band
  height moves by less than 5 % of that rise of 0.008 to 0.009.
- In `high_seed_fast_cool` the band height rises in one step near 5000 s, after the
  counts above 10 um have already fallen to their clear-solution level. This is not
  explained.

## Assumptions to carry into any use of these runs

- The charge, the solvent composition and the seed masses are targets from the
  lab's planning sheet. Weighed masses were not reported, and the lab has not
  confirmed that the runs followed the sheet.
- The seed size distribution and its crystal form were not reported.
- "External T" is taken as the temperature of the liquid in the vessel.
- The clock of each run comes from the modification time of its thermostat log and
  is good to about one minute.
- The seeding times of the two low-seed runs rest on a step of about 25 counts.
