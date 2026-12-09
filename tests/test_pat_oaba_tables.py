"""The committed OABA tables against the run design and the rules stated in their description.

The raw runs are not in the repository. The tables in ``examples/pat/oaba/reduced``
were written by ``examples/pat/reduce_runs.py``; here they are read back through
their layouts and checked against ``runs.json``.
"""
from pathlib import Path

import numpy as np
import pytest

from examples.pat import dataset

pytestmark = pytest.mark.unit

CASE = Path(dataset.__file__).parent / "oaba"
DESCRIPTION = dataset.load_description(CASE)
RUNS = {run["id"]: run for run in DESCRIPTION["runs"]}
ZERO_CELSIUS = 273.15  # [K]
LOG_ROW_SECONDS = 2.0  # [s] between rows of the thermostat log (runs.json, temperature_log)
FINAL_RAMP_START = 9360.0  # [s] end of the 37 C hold in the setpoint program of runs.json
CLEAR_WINDOW = (7000.0, 7600.0)  # [s] cooling from 45 to 37 C, the clear-solution stretch of the seeding rule
SEEDED_WINDOW = (9300.0, 9700.0)  # [s] end of the hold and first minutes of the ramp, after the latest onset (9089 s)
LEVEL_FACTOR, LASTING_SAMPLES = 2.0, 5  # [-] the seeding rule of runs.json: twice the clear level for five samples


def _coarse_counts(fbrm: dict) -> np.ndarray:
    """Return the FBRM counts above 10 um [counts], the two upper bands together."""
    return fbrm["counts_10_to_100um"] + fbrm["counts_100_to_1000um"]


@pytest.mark.parametrize("run_id", sorted(RUNS))
def test_reduced_tables_follow_the_temperature_program(run_id):
    temperature = dataset.read_reduced(CASE, run_id, "temperature")
    fbrm = dataset.read_reduced(CASE, run_id, "fbrm")
    block_seconds = DESCRIPTION["temperature_log"]["block_samples"] * LOG_ROW_SECONDS  # [s]

    assert np.median(np.diff(temperature["time"])) == pytest.approx(block_seconds, abs=0.1)
    assert np.median(np.diff(fbrm["time"])) == pytest.approx(DESCRIPTION["fbrm"]["sample_interval_s"], abs=0.5)
    assert temperature["external_temperature"].max() == pytest.approx(45.0 + ZERO_CELSIUS, abs=0.2)
    in_hold = (temperature["time"] > 8000.0) & (temperature["time"] < FINAL_RAMP_START)
    assert np.median(temperature["setpoint_temperature"][in_hold]) == pytest.approx(
        DESCRIPTION["seeding"]["temperature_C"] + ZERO_CELSIUS, abs=0.01)
    on_ramp = (temperature["time"] > FINAL_RAMP_START + 300.0) & (temperature["time"] < FINAL_RAMP_START + 1500.0)
    slope = np.polyfit(temperature["time"][on_ramp], temperature["setpoint_temperature"][on_ramp], 1)[0]  # [K/s]
    assert -slope * 60.0 == pytest.approx(RUNS[run_id]["final_ramp_rate_C_per_min"], rel=0.02)


@pytest.mark.parametrize("run_id", sorted(RUNS))
def test_seeding_time_is_the_first_lasting_rise_of_the_coarse_counts(run_id):
    run = RUNS[run_id]
    fbrm = dataset.read_reduced(CASE, run_id, "fbrm")
    time, coarse = fbrm["time"], _coarse_counts(fbrm)
    clear_level = np.median(coarse[(time >= CLEAR_WINDOW[0]) & (time <= CLEAR_WINDOW[1])])  # [counts]
    above = coarse > LEVEL_FACTOR * clear_level
    after_clear = np.flatnonzero(time > CLEAR_WINDOW[1])
    onset = next(index for index in after_clear if above[index:index + LASTING_SAMPLES].all())

    assert 7.5 <= clear_level < 11.5  # the description gives it as 8 to 11 counts
    assert time[onset] == pytest.approx(run["seeding_time_s"], abs=1.0)  # the description rounds to the second
    # The larger seed leaves more coarse counts: about 80 and 120 against about 37.
    seeded_level = np.median(coarse[(time >= SEEDED_WINDOW[0]) & (time <= SEEDED_WINDOW[1])])  # [counts]
    assert (seeded_level > 60.0) == (run["seed_percent_of_yield"] == 5.0)
    assert seeded_level > LEVEL_FACTOR * clear_level


@pytest.mark.parametrize("run_id", sorted(RUNS))
def test_band_height_rises_when_the_solid_dissolves(run_id):
    ir = dataset.read_reduced(CASE, run_id, "ir")
    slurry = (ir["time"] > 600.0) & (ir["time"] < 1800.0)  # 20 C hold, solid present
    dissolved = (ir["time"] > 5600.0) & (ir["time"] < 6600.0)  # 45 C hold
    step = np.median(ir["band_height"][dissolved]) - np.median(ir["band_height"][slurry])  # [-] absorbance

    assert 0.007 < step < 0.010
    # The probe stayed in the liquid: the water band keeps its level through the program.
    program = ir["time"] > 0.0
    assert 0.69 < ir["solvent_absorbance"][program].min() and ir["solvent_absorbance"][program].max() < 0.80


def test_first_run_starts_with_solvent_only_spectra():
    ir = dataset.read_reduced(CASE, "high_seed_slow_cool", "ir")
    first_five = ir["band_height"][:5]  # [-] absorbance

    assert np.all(ir["time"][:5] < -650.0)
    assert np.all((first_five > -0.005) & (first_five < -0.004))
    assert np.all(ir["solvent_absorbance"][:5] < 0.70)
