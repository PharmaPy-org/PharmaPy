"""Fit and design experiments for the hexamine crystallization case via WP1 APIs.

This module adopts the selected Month 6 crystallization benchmark — seeded batch
cooling crystallization of hexamine from ethanol (Leeming et al., Ind. Eng.
Chem. Res. 2023, 62, 11067–11081, DOI 10.1021/acs.iecr.3c00371, CC BY 4.0) —
into PharmaPy's shared WP1 interfaces:

- ``PharmaPy.Records.CalibrationRecord`` for observation, provenance, solver,
  and parameter-record persistence and deterministic replay (#351);
- ``PharmaPy.ParamEstim.ParameterEstimation`` (``check_derivatives``,
  ``get_identifiability``, ``profile_parameter``) for validated calibration,
  derivative verification, practical identifiability, and profile-likelihood
  nucleation bounding (#352, #359);
- ``PharmaPy.ExperimentDesign.rank_experiments`` for local D-optimal ranking of
  physically feasible next experiments (#355, #360).

See ``examples/pat/hexamine/README.md`` for CLI usage, quantitative findings,
and modeling assumptions.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from subprocess import run as run_process
import sys
from typing import Any

import numpy as np
from scipy.optimize import Bounds, least_squares

from PharmaPy import SizeDistributions, SlurryMeasurements
from PharmaPy.Crystallizers_Refactored import BatchCrystallizer
from PharmaPy.ExperimentDesign import (
    CandidateExperiment,
    ExperimentDesignReport,
    rank_experiments,
)
from PharmaPy.IntegratorBackends import AssimuloBackend
from PharmaPy.Kinetics import (
    CrystKinetics,
    prefactor_from_reference_rate,
    reference_rate_from_prefactor,
)
from PharmaPy.Mechanisms import MomentsPopulationBalance
from PharmaPy.ParamEstim import (
    DerivativeCheck,
    Experiment,
    Measurement,
    ParameterEstimation,
)
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ProcessControl_Refactored import SimpleTemperatureController
from PharmaPy.Records import (
    CalibrationRecord,
    DataSource,
    ModelRevision,
    RerunMismatchError,
    Transformation,
)
from PharmaPy.StatsModule import IdentifiabilityReport
from PharmaPy.jac_module import DEFAULT_OUTPUT_RTOL, numerical_jac_central


CASE = Path(__file__).with_name("hexamine")
PUBLISHED_RECORDS_DIR = CASE / "records"
CASE_ID = "hexamine_ethanol_batch_cooling"
MODEL_NAME = "examples.pat.hexamine_m6:predict_run"
SHARING_STATEMENT = (
    "CC BY 4.0 open-access literature figures digitized from "
    "Leeming et al., Ind. Eng. Chem. Res. 2023, 62, 11067-11081 "
    "(DOI 10.1021/acs.iecr.3c00371)"
)

# Exact physical and unit conversions.
ZERO_CELSIUS = 273.15  # [K], exact Celsius-to-kelvin offset
SECONDS_PER_MINUTE = 60.0  # [s/min], exact time conversion
MICROMETERS_PER_METER = 1.0e6  # [um/m], exact length conversion

# Vessel charge and solid properties from Leeming et al. (2023), Sec. 2.6 and
# Supporting Information Tables S2 and S3.
SOLVENT_MASS = 0.400  # [kg] ethanol charge (Sec. 2.6)
LIQUID_MASS = 0.42028  # [kg] total clear solution at seeding (Table S3)
SOLUTE_MASS = LIQUID_MASS - SOLVENT_MASS  # [kg] dissolved hexamine (20.28 g)
CRYSTAL_DENSITY = 1330.0  # [kg/m**3] crystal density (Table S2, Rohani & Bourne 1990)
SHAPE_FACTOR = float(np.pi / 6.0)  # [-] spherical volume shape factor (Table S2)
END_TEMPERATURE_C = 7.0  # [C] final batch cooling temperature (Sec. 2.6)

# Run specifications from Leeming et al. (2023) Tables 2 and 3 and SI Table S3.
# Per-entry units: seeding_c [C], seed_mass [kg], seed_mean_um [um],
# lognormal_um (median [um], std [um]), product_um [um].
RUN_SPECS: dict[str, dict[str, Any]] = {
    "A": {
        "seed": "sieved",
        "seeding_c": 40.0,
        "seed_mass": 0.001,
        "seed_mean_um": 178.4,
        "lognormal_um": (199.0, 40.0),
        "product_um": 407.7,
    },
    "B": {
        "seed": "milled",
        "seeding_c": 40.0,
        "seed_mass": 0.001,
        "seed_mean_um": 69.4,
        "lognormal_um": (58.0, 30.0),
        "product_um": 207.4,
    },
    "C": {
        "seed": "milled",
        "seeding_c": 40.0,
        "seed_mass": 0.003,
        "seed_mean_um": 69.4,
        "lognormal_um": (58.0, 30.0),
        "product_um": 157.8,
    },
    "D": {
        "seed": "sieved",
        "seeding_c": 40.0,
        "seed_mass": 0.001,
        "seed_mean_um": 178.4,
        "lognormal_um": (199.0, 40.0),
        "product_um": 478.5,
    },
    "E": {
        "seed": "milled",
        "seeding_c": 38.0,
        "seed_mass": 0.001,
        "seed_mean_um": 69.4,
        "lognormal_um": (58.0, 30.0),
        "product_um": 214.4,
    },
}
ALL_RUNS = ("A", "B", "C", "D", "E")
# Sieved-seed runs where mass balance supports a growth-and-nucleation model;
# milled-seed runs (B, C, E) show agglomeration beyond growth alone.
FIT_RUNS = ("A", "D")
HOLDOUT_RUNS = ("B", "C", "E")
SEED_MODELS = ("lognormal", "measured")
OUTPUT_NAMES = ("concentration", "size")

# Concentration sampling and stated/assumed measurement uncertainties from
# Leeming et al. (2023) Fig. 4 / SI Sec. 1 and hexamine notebook Secs. 4 and 8.
SAMPLE_STEP_S = 300.0  # [s], 5-min averaged ATR-FTIR curves in Fig. 4
SIGMA_CONCENTRATION = 0.0005  # [kg/kg], ATR-FTIR precision (SI Sec. 1)
SIGMA_SIZE = 35.0  # [um], assumption: half the 70.8 um spread between runs A and D
# Largest measured supersaturation of runs A-E: run D peaks at 0.00391 kg/kg about
# 62 min after seeding, digitized Fig. 4 concentration minus saturation curve
# (reading error ~1e-4 kg/kg). On the fitted 5-min grid the same peak is 0.0037.
OBSERVED_MAX_SUPERSATURATION = 0.0039  # [kg/kg]
# Lower end of the 5-10 C metastable zone width measured in the 500 mL vessel
# (Leeming et al. 2023, Sec. 3.1). It was measured unseeded at -0.3 C/min, so it
# indicates nucleation risk for a seeded plan and is not a tested limit.
METASTABLE_ZONE_LOWER_C = 5.0  # [C] undercooling below saturation

# Working solubility and ramp recovery tolerances from digitized Fig. 4 curves.
# Starting guess: Table 1 solubility polynomial [kg/kg, kg/kg/C, kg/kg/C**2],
# 35 min hold, and 0.25 C/min midpoint cooling rate.
SOLUBILITY_INITIAL_GUESS = (1.4e-2, 5.7e-4, 6.7e-6)  # [kg/kg], [kg/kg/C], [kg/kg/C**2]
RAMP_START_INITIAL_MIN = 35.0  # [min], approx. 30-40 min seeding hold (Sec. 2.6)
RAMP_RATE_INITIAL_C_MIN = 0.25  # [C/min], midpoint of 0.2 and 0.3 C/min ramps
SOLUBILITY_X_SCALE = (1.0e-2, 1.0e-4, 1.0e-6)  # [kg/kg], [kg/kg/C], [kg/kg/C**2]
RAMP_START_SCALE_MIN = 10.0  # [min], scale for hold-duration optimization
RAMP_RATE_SCALE_C_MIN = 0.1  # [C/min], scale for cooling-rate optimization
# Digitization error is ~1e-4 kg/kg; 2e-4 kg/kg guards against corrupted CSVs.
SOLUBILITY_RECOVERY_MAX_RMSE = 2.0e-4  # [kg/kg]

# Reference supersaturation and literature kinetics (Myerson, Decker & Fan 1986;
# Leeming et al. 2023, Table 1).
REFERENCE_SUPERSATURATION = 0.003  # [kg/kg], typical run supersaturation
LITERATURE_GROWTH_PREFACTOR = 2.6e-2  # [m/s per (kg/kg)**g], Table 1
LITERATURE_GROWTH_ORDER = 1.95  # [-], Table 1
LITERATURE_NUCLEATION_PREFACTOR = 5.0e13  # [1/m**3/s per (kg/kg)**n], Table 1
LITERATURE_NUCLEATION_ORDER = 2.6  # [-], Table 1 (held fixed in calibration)
LITERATURE_GROWTH_REF = float(
    reference_rate_from_prefactor(
        LITERATURE_GROWTH_PREFACTOR,
        LITERATURE_GROWTH_ORDER,
        REFERENCE_SUPERSATURATION,
    )
)  # [m/s]
LITERATURE_NUCLEATION_REF = float(
    reference_rate_from_prefactor(
        LITERATURE_NUCLEATION_PREFACTOR,
        LITERATURE_NUCLEATION_ORDER,
        REFERENCE_SUPERSATURATION,
    )
)  # [1/m**3/s]

# Parameter contract: log10(G_ref [m/s]), growth order g [-], and
# log10(J_ref [1/m**3/s]). Units mapping keys match ParameterEstimation order.
PARAMETER_UNITS: dict[str, str] = {
    "log10_G_ref": "log10(m/s)",
    "g": "1",
    "log10_J_ref": "log10(1/m^3/s)",
}
GROWTH_PARAMETER_UNITS: dict[str, str] = {
    "log10_G_ref": "log10(m/s)",
    "g": "1",
}
# Negligible baseline nucleation rate (1 crystal/m**3/s, ~1e4 below the nominal
# 95% profile upper limit) where the A+D objective is flat and growth kinetics
# remain identifiable and replayable.
FIXED_LOG10_J_REF = 0.0  # [log10(1/m**3/s)]
# Starting values and wide search bounds matching hexamine notebook Secs. 8-9.
# Tuple entries follow PARAMETER_UNITS order: (log10(m/s), [-], log10(1/m**3/s)).
JOINT_INITIAL_THETA = (-7.8, 1.95, 5.0)
GROWTH_INITIAL_THETA = (-7.8, 1.95, FIXED_LOG10_J_REF)
JOINT_LOWER_BOUNDS = (-9.5, 0.3, 0.0)
JOINT_UPPER_BOUNDS = (-5.0, 5.0, 12.0)
JOINT_BOUNDS = Bounds(np.array(JOINT_LOWER_BOUNDS), np.array(JOINT_UPPER_BOUNDS))
GROWTH_BOUNDS = Bounds(
    np.array(JOINT_LOWER_BOUNDS[:2]), np.array(JOINT_UPPER_BOUNDS[:2])
)
# Typical parameter scales [log10(m/s), -, log10(1/m**3/s)]: one order of
# magnitude for log10 rates and unit order for the growth exponent, preventing
# zero-value division if log10_J_ref reaches its 0.0 lower bound.
JOINT_PARAM_SCALE = (1.0, 1.0, 1.0)
GROWTH_PARAM_SCALE = (1.0, 1.0)
# SciPy trust-region scaling factors matching hexamine notebook Cell 19.
JOINT_X_SCALE = (0.3, 0.3, 1.0)
GROWTH_X_SCALE = (0.3, 0.3)
MAX_OPTIMIZER_EVALUATIONS = 60  # [-], cap matching hexamine notebook Cell 19
# Profile-likelihood grid for log10(J_ref [1/m**3/s]) spanning the flat floor
# through the nominal 95% rise crossing (4.5-5.0) up to clear rejection (5.5).
PROFILE_LOG10_J_VALUES = (0.0, 2.0, 4.0, 4.5, 4.6, 4.7, 5.0, 5.5)

# Numerical solver, moment-count, and verification tolerances.
MOMENT_COUNT = 5  # [-], moments mu_0..mu_4 (volume mean size = mu_4 / mu_3)
# Start two decimal orders below PharmaPy's reference CVode rtol (1e-6), then
# refine by another factor of 100 in observable_refinement.
REFINEMENT_FACTOR = 100.0  # [-]
CVODE_RTOL = DEFAULT_OUTPUT_RTOL / REFINEMENT_FACTOR  # [-] (1e-8)
# Scalar CVode absolute tolerance set two orders below CVODE_RTOL, keeping
# liquid solute mass (~2e-2 kg) and vessel volume (~5e-4 m**3) well resolved.
CVODE_ATOL = CVODE_RTOL * 1.0e-2  # [state-dependent: kg, m**3, um**k/m**3]
# Heterogeneous mapping: rtol [-], atol [state-dependent solver units].
CVODE_OPTIONS: dict[str, float] = {"rtol": CVODE_RTOL, "atol": CVODE_ATOL}
# Second-order central-difference step (rtol**(1/3)) suggested by
# ParameterEstimation.check_derivatives for CVODE_RTOL-accurate outputs.
CENTRAL_RELATIVE_STEP = float(CVODE_RTOL ** (1.0 / 3.0))  # [-]
# Output-time matching tolerance against CVode reported grid (whole seconds).
TIME_MATCH_TOLERANCE_S = 1.0e-6  # [s]
# Relative solute and solvent mass-closure tolerance across every simulated run.
BALANCE_RTOL = 1.0e-6  # [-]
# Replay tolerance as a fraction of each parameter's recorded conditional standard
# error. Design choice: a shift of 0.01 SE raises the root-mean-square error of an
# estimate by only 0.01**2 / 2 = 0.005 %, so it cannot change a conclusion drawn
# from the fit. Refits under other interpreter, SciPy, or platform builds moved g
# by up to 1e-3 SE (review of PR #574), ten times less than this tolerance.
REPLAY_SE_FRACTION = 0.01  # [-]
# Fallback cap strictly inside (0, 1) when an unidentifiable parameter's
# finite-difference derivative disagreement is >= 1 or NaN (design assumption:
# keeps IdentifiabilityReport construction finite while flagging the parameter
# unresolved; raw disagreement is preserved separately in diagnostics).
MAX_VALID_JACOBIAN_RTOL = 1.0 - 1.0e-6  # [-]

# Candidate experiments for WP2.3 (#360) using sieved seed (the regime where the
# growth-and-nucleation model applies). Sources in Leeming et al. (2023):
# - Seeding at 38 or 40 C, cooling to 7 C, and 1 or 3 g of seed are the settings
#   of runs A-E (Table 2, Sec. 2.6). The 3 g run used milled, not sieved, seed.
# - Runs A-E cooled at 0.2 or 0.3 C/min. The circulator reached at most
#   0.6 C/min, stated for cooling from 50 to 40 C (Sec. 3.5).
# - The supersaturation-controlled runs of Fig. 10 cooled the same vessel from
#   40 C to about 5 C. Read from the figure, the vessel averaged 0.44 C/min from
#   37 to 7 C in Fig. 10e and cooled at about 0.12 to 0.17 C/min in Fig. 10a.
# Design choices: the 0.15, 0.40, and 0.45 C/min linear ramps, which extend the
# rates of runs A-E to either side and which Fig. 10 shows the vessel can reach.
# Design assumption, not stated in the paper: 0.5 g of seed (half the smallest
# charge used).
# Units: seeding_c [C], seed_mass [kg], ramp_start_min [min],
# cooling_rate_c_min [C/min], size_schedule ('end' or 'mid_and_end').
CANDIDATE_PLANS: dict[str, dict[str, Any]] = {
    "baseline_repeat_a": {
        "seeding_c": 40.0,
        "seed_mass": 0.001,
        "ramp_start_min": 35.0,
        "cooling_rate_c_min": 0.20,
        "size_schedule": "end",
        "rationale": "Repeat of Run A baseline (1 g sieved seed, 0.20 C/min).",
    },
    "high_seed_slow_cool": {
        "seeding_c": 40.0,
        "seed_mass": 0.003,
        "ramp_start_min": 35.0,
        "cooling_rate_c_min": 0.15,
        "size_schedule": "end",
        "rationale": (
            "High seed loading (3 g, matching Run C) and slower 0.15 C/min "
            "cooling to probe low supersaturation inside the observed envelope."
        ),
    },
    "low_seed_fast_cool": {
        "seeding_c": 40.0,
        "seed_mass": 0.0005,
        "ramp_start_min": 35.0,
        "cooling_rate_c_min": 0.45,
        "size_schedule": "end",
        "rationale": (
            "Low seed loading (0.5 g) and faster 0.45 C/min cooling to widen "
            "the high-supersaturation lever arm on growth order g (note: predicted "
            "undercooling enters the 5-10 C unseeded metastable zone)."
        ),
    },
    "cool_seed_fast_ramp": {
        "seeding_c": 38.0,
        "seed_mass": 0.001,
        "ramp_start_min": 35.0,
        "cooling_rate_c_min": 0.40,
        "size_schedule": "end",
        "rationale": (
            "Cooler seeding (38 C, matching Run E) with 0.40 C/min cooling to "
            "raise mid-ramp supersaturation to the upper end of the observed range."
        ),
    },
    "repeat_d_with_mid_size": {
        "seeding_c": 40.0,
        "seed_mass": 0.001,
        "ramp_start_min": 35.0,
        "cooling_rate_c_min": 0.30,
        "size_schedule": "mid_and_end",
        "rationale": (
            "Repeat of Run D (0.30 C/min) with an extra mid-batch crystal size "
            "sample, which adds no information on growth at fixed nucleation."
        ),
    },
}

_VERIFIED_PHARMAPY_MODULES = (
    SizeDistributions,
    SlurryMeasurements,
    BatchCrystallizer,
    AssimuloBackend,
    MomentsPopulationBalance,
    ParameterEstimation,
    CalibrationRecord,
    rank_experiments,
)


@dataclass(frozen=True)
class SolubilityRecovery:
    """Working quadratic solubility curve and per-run cooling ramps from Fig. 4.

    Attributes
    ----------
    coefficients : tuple of float
        Quadratic coefficients ``(a [kg/kg], b [kg/kg/C], c [kg/kg/C**2])``
        for ``C_sat(T_C) = a + b * T_C + c * T_C**2`` (hexamine per ethanol).
    ramps : dict of str to tuple of float
        Per-run ``(ramp_start_min [min], cooling_rate_c_min [C/min])``.
    rmse_kg_per_kg : float
        Root-mean-square residual [kg/kg] against the digitized saturation
        lines across all five runs.
    """

    coefficients: tuple[float, float, float]
    ramps: dict[str, tuple[float, float]]
    rmse_kg_per_kg: float

    def saturated_ratio(self, temp_k: np.ndarray | float) -> np.ndarray:
        """Evaluate the recovered working saturation ratio [kg/kg] at T [K].

        Parameters
        ----------
        temp_k : float or array_like
            Slurry temperature [K].

        Returns
        -------
        numpy.ndarray
            Dissolved hexamine per ethanol at saturation [kg/kg].
        """
        temp_c = np.asarray(temp_k, dtype=float) - ZERO_CELSIUS  # [C]
        c0, c1, c2 = self.coefficients  # [kg/kg], [kg/kg/C], [kg/kg/C**2]
        return c0 + c1 * temp_c + c2 * (temp_c ** 2)

    def saturation_temperature_c(self, ratio: np.ndarray | float) -> np.ndarray:
        """Invert the recovered solubility curve for the saturation temperature [C].

        Parameters
        ----------
        ratio : float or array_like
            Dissolved hexamine per ethanol [kg/kg].

        Returns
        -------
        numpy.ndarray
            Temperature [C] at which ``ratio`` is saturated. Subtracting the
            slurry temperature [C] gives the undercooling [C].

        Notes
        -----
        Takes the root of ``c2 * T**2 + c1 * T + c0 - ratio = 0`` on the branch
        where solubility rises with temperature (``c1, c2 > 0``).
        """
        c0, c1, c2 = self.coefficients  # [kg/kg], [kg/kg/C], [kg/kg/C**2]
        excess = np.asarray(ratio, dtype=float) - c0  # [kg/kg]
        return (np.sqrt(c1 ** 2 + 4.0 * c2 * excess) - c1) / (2.0 * c2)


@dataclass(frozen=True)
class HexamineRun:
    """Prepared inputs and observations for one Leeming et al. (2023) run.

    Attributes
    ----------
    name : str
        Run identifier (``"A"`` through ``"E"``).
    seed_kind : str
        ``"sieved"`` or ``"milled"``.
    seeding_c : float
        Seeding temperature [C].
    seed_mass : float
        Charged dry seed mass [kg].
    ramp_start_min : float
        Recovered cooling ramp start time after seeding [min].
    cooling_rate_c_min : float
        Recovered linear cooling rate [C/min].
    seed_moments : numpy.ndarray
        Total initial crystal moments ``mu_0..mu_4`` [um**k], shape ``(5,)``.
    concentration : Measurement
        Interpolated 5-min dissolved hexamine per ethanol [kg/kg] on time [s]
        after seeding, with stated uncertainty ``SIGMA_CONCENTRATION``.
    size : Measurement
        Final filtered product volume-weighted mean diameter [um] placed at
        the final concentration time [s] (``NaN`` elsewhere), with assumed
        uncertainty ``SIGMA_SIZE``.
    measured_product_um : float
        Published filtered product volume-weighted mean diameter [um].
    """

    name: str
    seed_kind: str
    seeding_c: float
    seed_mass: float
    ramp_start_min: float
    cooling_rate_c_min: float
    seed_moments: np.ndarray
    concentration: Measurement
    size: Measurement
    measured_product_um: float


@dataclass(frozen=True)
class HexamineCase:
    """Complete loaded hexamine dataset for one seed-distribution treatment.

    Attributes
    ----------
    case_dir : pathlib.Path
        Directory containing ``compounds.json`` and ``digitized/*.csv``.
    database_path : pathlib.Path
        Path to ``compounds.json``.
    seed_model : str
        Seed-distribution treatment (``"lognormal"`` or ``"measured"``).
    solubility : SolubilityRecovery
        Working quadratic solubility curve and per-run cooling ramps recovered
        from the digitized Figure 4 saturation traces.
    runs : dict of str to HexamineRun
        Prepared runs in canonical order ``("A", "B", "C", "D", "E")``.
    measured_seed_distributions : dict of str to tuple of numpy.ndarray
        Raw ``(size_um [um], volume_percent [%])`` arrays keyed by seed kind
        (``"sieved"`` and ``"milled"``).
    """

    case_dir: Path
    database_path: Path
    seed_model: str
    solubility: SolubilityRecovery
    runs: dict[str, HexamineRun]
    measured_seed_distributions: dict[str, tuple[np.ndarray, np.ndarray]]


def _read_digitized_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column digitized CSV with header and unit rows.

    Parameters
    ----------
    path : pathlib.Path
        Path to a two-column CSV file with two header lines.

    Returns
    -------
    first_col : numpy.ndarray
        First column values in file units, shape ``(n_rows,)``.
    second_col : numpy.ndarray
        Second column values in file units, shape ``(n_rows,)``.

    Raises
    ------
    ValueError
        If the table is not a nonempty finite two-column numeric array.
    """
    values = np.genfromtxt(path, delimiter=",", skip_header=2, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or values.shape[0] == 0:
        raise ValueError(f"{path.name}: expected a nonempty 2-column CSV table.")
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: digitized table contains non-finite values.")
    return values[:, 0], values[:, 1]


def _cooling_program_c(
    seeding_c: float,
    time_min: np.ndarray | float,
    ramp_start_min: float,
    cooling_rate_c_min: float,
) -> np.ndarray:
    """Evaluate a hold-then-linear-cooling temperature profile [C].

    Parameters
    ----------
    seeding_c : float
        Initial isothermal hold temperature at seeding [C].
    time_min : float or array_like
        Elapsed time after seeding [min].
    ramp_start_min : float
        Hold duration before linear cooling starts [min].
    cooling_rate_c_min : float
        Linear cooling rate [C/min] (positive for cooling).

    Returns
    -------
    numpy.ndarray
        Slurry temperature [C], clipped to ``[END_TEMPERATURE_C, seeding_c]``.
    """
    elapsed = np.asarray(time_min, dtype=float)  # [min]
    cooled = seeding_c - cooling_rate_c_min * (elapsed - ramp_start_min)  # [C]
    return np.clip(cooled, END_TEMPERATURE_C, seeding_c)


def _geometric_std_from_median_and_std(location_um: float, std_um: float) -> float:
    """Convert lognormal volume median and standard deviation [um] to sigma_g [-].

    Parameters
    ----------
    location_um : float
        Median diameter of the volume distribution [um], positive.
    std_um : float
        Standard deviation of the volume distribution [um], positive.

    Returns
    -------
    float
        Geometric standard deviation ``exp(sigma)`` [-].

    Notes
    -----
    For a lognormal random variable with median ``m`` and variance
    ``s**2 = m**2 * exp(sigma**2) * (exp(sigma**2) - 1)``, solving the
    quadratic for ``exp(sigma**2)`` yields
    ``(1 + sqrt(1 + 4 * (s / m)**2)) / 2``. Applies the notebook assumption
    that Leeming et al. Table S3 reports the volume-distribution median and
    standard deviation.
    """
    ratio_sq = (std_um / location_um) ** 2  # [-]
    exp_sigma_sq = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * ratio_sq))  # [-]
    return float(np.exp(np.sqrt(np.log(exp_sigma_sq))))


def _seed_moments(
    seed_model: str,
    seed_kind: str,
    seed_mass: float,
    lognormal_um: tuple[float, float],
    measured_distributions: Mapping[str, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute total seed moments mu_0..mu_4 [um**k] for a chosen seed model.

    Parameters
    ----------
    seed_model : {'lognormal', 'measured'}
        Seed-distribution treatment.
    seed_kind : {'sieved', 'milled'}
        Seed sieve/mill class.
    seed_mass : float
        Dry seed crystal mass [kg], positive.
    lognormal_um : tuple of float
        Lognormal volume median [um] and standard deviation [um].
    measured_distributions : mapping of str to tuple of numpy.ndarray
        Digitized ``(size_um [um], volume_percent [%])`` per seed kind.

    Returns
    -------
    numpy.ndarray
        Total moments ``mu_0..mu_4`` [um**k], shape ``(5,)``.

    Raises
    ------
    ValueError
        If ``seed_model`` is not in ``SEED_MODELS`` or ``seed_mass <= 0``.
    """
    if seed_model not in SEED_MODELS:
        raise ValueError(f"Choose a seed model from {SEED_MODELS}; got {seed_model!r}.")
    if not np.isfinite(seed_mass) or seed_mass <= 0.0:
        raise ValueError(f"seed_mass must be positive and finite; got {seed_mass!r}.")
    seed_volume_m3 = seed_mass / CRYSTAL_DENSITY  # [m**3] crystal solid volume
    if seed_model == "lognormal":
        location_um, std_um = lognormal_um  # [um], [um]
        sigma_g = _geometric_std_from_median_and_std(location_um, std_um)  # [-]
        return np.asarray(
            SizeDistributions.lognormal_moments(
                location_um, sigma_g, seed_volume_m3, SHAPE_FACTOR, MOMENT_COUNT
            ),
            dtype=float,
        )
    sizes_um, volume_percent = measured_distributions[seed_kind]  # [um], [%]
    return np.asarray(
        SizeDistributions.moments_from_volume(
            sizes_um, volume_percent, seed_volume_m3, SHAPE_FACTOR, MOMENT_COUNT
        ),
        dtype=float,
    )


def recover_solubility_and_ramps(case: Path) -> SolubilityRecovery:
    """Recover the Fig. 4 working solubility curve and cooling ramps jointly.

    Parameters
    ----------
    case : pathlib.Path
        Hexamine dataset directory containing ``digitized/run_<x>_saturation.csv``.

    Returns
    -------
    SolubilityRecovery
        Fitted quadratic solubility coefficients, per-run hold/ramp schedules,
        and recovery RMSE [kg/kg].

    Raises
    ------
    RuntimeError
        If least-squares recovery fails to converge or exceeds
        ``SOLUBILITY_RECOVERY_MAX_RMSE``.
    """
    saturation_tables: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in ALL_RUNS:
        path = case / "digitized" / f"run_{name.lower()}_saturation.csv"
        time_s, sat_ratio = _read_digitized_table(path)  # [s], [kg/kg]
        saturation_tables[name] = (time_s, sat_ratio)

    def residuals(unknowns: np.ndarray) -> np.ndarray:
        """Compute quadratic saturation residuals [kg/kg] across all five runs."""
        c0, c1, c2 = unknowns[:3]  # [kg/kg], [kg/kg/C], [kg/kg/C**2]
        parts = []
        for index, name in enumerate(ALL_RUNS):
            time_s, sat_ratio = saturation_tables[name]  # [s], [kg/kg]
            start_min = unknowns[3 + index]  # [min]
            rate_c_min = unknowns[8 + index]  # [C/min]
            temp_c = _cooling_program_c(
                RUN_SPECS[name]["seeding_c"],
                time_s / SECONDS_PER_MINUTE,
                start_min,
                rate_c_min,
            )  # [C]
            parts.append(c0 + c1 * temp_c + c2 * (temp_c ** 2) - sat_ratio)
        return np.concatenate(parts)

    guess = np.array(
        [
            *SOLUBILITY_INITIAL_GUESS,
            *([RAMP_START_INITIAL_MIN] * len(ALL_RUNS)),
            *([RAMP_RATE_INITIAL_C_MIN] * len(ALL_RUNS)),
        ],
        dtype=float,
    )
    scales = np.array(
        [
            *SOLUBILITY_X_SCALE,
            *([RAMP_START_SCALE_MIN] * len(ALL_RUNS)),
            *([RAMP_RATE_SCALE_C_MIN] * len(ALL_RUNS)),
        ],
        dtype=float,
    )
    solved = least_squares(residuals, guess, x_scale=scales)
    if not solved.success:
        raise RuntimeError(
            f"Working solubility and ramp recovery did not converge: {solved.message}"
        )
    rmse = float(np.sqrt(np.mean(solved.fun ** 2)))  # [kg/kg]
    if not np.isfinite(rmse) or rmse > SOLUBILITY_RECOVERY_MAX_RMSE:
        raise RuntimeError(
            f"Recovered solubility RMSE {rmse:.3e} kg/kg exceeds "
            f"{SOLUBILITY_RECOVERY_MAX_RMSE:.3e} kg/kg."
        )
    coefficients = tuple(float(val) for val in solved.x[:3])
    ramps = {
        name: (float(solved.x[3 + index]), float(solved.x[8 + index]))
        for index, name in enumerate(ALL_RUNS)
    }
    return SolubilityRecovery(coefficients=coefficients, ramps=ramps, rmse_kg_per_kg=rmse)


def _text_sha256(path: Path) -> str:
    """Hash a text input independently of the checkout's line endings.

    Parameters
    ----------
    path : pathlib.Path
        Text file to hash.

    Returns
    -------
    str
        SHA-256 hex digest of the bytes with CRLF replaced by LF.

    Notes
    -----
    Git for Windows checks text files out with CRLF by default. The published
    records hold digests of the committed LF bytes, which this leaves unchanged.
    """
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def case_inputs(case: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Compute SHA-256 digests of every digitized data and property input file.

    Parameters
    ----------
    case : pathlib.Path
        Hexamine dataset directory.

    Returns
    -------
    measurements : dict of str to str
        SHA-256 hex digests keyed by relative path for all digitized
        concentration, saturation, seed-distribution, and product-distribution
        CSV files, computed on LF line endings (see ``_text_sha256``).
    model_inputs : dict of str to str
        SHA-256 hex digests keyed by relative path for property input files
        (``compounds.json``).
    """
    measurement_files = [
        f"digitized/run_{name.lower()}_{kind}.csv"
        for name in ALL_RUNS
        for kind in ("concentration", "saturation", "product_distribution")
    ]
    measurement_files.extend(
        f"digitized/seed_{kind}_distribution.csv" for kind in ("sieved", "milled")
    )
    model_files = ("compounds.json",)
    return (
        {
            rel: _text_sha256(case / rel)
            for rel in measurement_files
        },
        {rel: _text_sha256(case / rel) for rel in model_files},
    )


def load_case(case: Path = CASE, seed: str = "lognormal") -> HexamineCase:
    """Load all five Leeming et al. (2023) runs for one seed treatment.

    Parameters
    ----------
    case : pathlib.Path, optional
        Hexamine dataset directory. Defaults to ``examples/pat/hexamine``.
    seed : {'lognormal', 'measured'}, optional
        Seed-distribution treatment (default ``'lognormal'``).

    Returns
    -------
    HexamineCase
        Prepared runs in canonical order ``A..E``, recovered working solubility
        and cooling ramps, and digitized seed distributions.

    Raises
    ------
    ValueError
        If ``seed`` is invalid or any digitized concentration curve fails
        monotonicity or coverage checks.
    """
    if seed not in SEED_MODELS:
        raise ValueError(f"Choose a seed model from {SEED_MODELS}; got {seed!r}.")
    case_dir = Path(case)
    database_path = case_dir / "compounds.json"
    if not database_path.is_file():
        raise ValueError(f"Missing property database {database_path}.")

    solubility = recover_solubility_and_ramps(case_dir)
    measured_seeds = {
        kind: _read_digitized_table(case_dir / "digitized" / f"seed_{kind}_distribution.csv")
        for kind in ("sieved", "milled")
    }

    runs: dict[str, HexamineRun] = {}
    for name in ALL_RUNS:
        spec = RUN_SPECS[name]
        raw_time_s, raw_ratio = _read_digitized_table(
            case_dir / "digitized" / f"run_{name.lower()}_concentration.csv"
        )  # [s], [kg/kg]
        if raw_time_s.size < 2 or np.any(np.diff(raw_time_s) <= 0.0):
            raise ValueError(
                f"Run {name}: digitized concentration times must be strictly increasing."
            )
        grid_s = np.arange(SAMPLE_STEP_S, float(raw_time_s[-1]), SAMPLE_STEP_S)  # [s]
        if grid_s.size < 2:
            raise ValueError(
                f"Run {name}: concentration trace is too short for 5-min sampling."
            )
        ratio_grid = np.interp(grid_s, raw_time_s, raw_ratio)  # [kg/kg]
        conc_meas = Measurement(
            "concentration",
            grid_s,
            ratio_grid,
            uncertainty=SIGMA_CONCENTRATION,
            units="kg/kg",
            basis="dissolved hexamine per kg ethanol",
            x_units="s",
        )
        size_values = np.full(grid_s.size, np.nan, dtype=float)  # [um]
        size_values[-1] = float(spec["product_um"])  # [um] filtered product mean
        size_meas = Measurement(
            "size",
            grid_s,
            size_values,
            uncertainty=SIGMA_SIZE,
            units="um",
            basis="volume-weighted mean diameter (mu_4 / mu_3) of filtered product",
            x_units="s",
        )
        ramp_start_min, cooling_rate_c_min = solubility.ramps[name]  # [min], [C/min]
        moments = _seed_moments(
            seed,
            spec["seed"],
            float(spec["seed_mass"]),
            spec["lognormal_um"],
            measured_seeds,
        )  # [um**k]
        runs[name] = HexamineRun(
            name=name,
            seed_kind=spec["seed"],
            seeding_c=float(spec["seeding_c"]),
            seed_mass=float(spec["seed_mass"]),
            ramp_start_min=ramp_start_min,
            cooling_rate_c_min=cooling_rate_c_min,
            seed_moments=moments,
            concentration=conc_meas,
            size=size_meas,
            measured_product_um=float(spec["product_um"]),
        )
    return HexamineCase(
        case_dir=case_dir,
        database_path=database_path,
        seed_model=seed,
        solubility=solubility,
        runs=runs,
        measured_seed_distributions=measured_seeds,
    )


def build_experiments(case_data: HexamineCase) -> dict[str, Experiment]:
    """Build ordered ``ParameterEstimation`` experiments for the fitted runs.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded hexamine dataset.

    Returns
    -------
    dict of str to Experiment
        Ordered mapping for ``FIT_RUNS`` (``"A"``, ``"D"``), each containing
        ``"concentration"`` and ``"size"`` measurements.
    """
    return {
        name: Experiment(
            {
                "concentration": case_data.runs[name].concentration,
                "size": case_data.runs[name].size,
            },
            args=(name,),
            name=name,
        )
        for name in FIT_RUNS
    }


def _match_reported_rows(
    reported: np.ndarray, requested: np.ndarray, label: str
) -> np.ndarray:
    """Locate requested output times [s] in CVode's reported time grid [s].

    Parameters
    ----------
    reported : numpy.ndarray
        Reported integrator time stamps [s], sorted ascending.
    requested : numpy.ndarray
        Requested output times [s], positive and strictly increasing.
    label : str
        Run or plan label used in error messages.

    Returns
    -------
    numpy.ndarray
        Integer row indices into ``reported``, shape ``requested.shape``.

    Raises
    ------
    RuntimeError
        If any requested time is missing beyond ``TIME_MATCH_TOLERANCE_S``.
    """
    reported_arr = np.asarray(reported, dtype=float)  # [s]
    requested_arr = np.asarray(requested, dtype=float)  # [s]
    if reported_arr.size == 0:
        raise RuntimeError(f"{label}: the solver returned an empty time grid.")
    rows = np.clip(
        np.searchsorted(reported_arr, requested_arr), 0, reported_arr.size - 1
    )
    prev_closer = (rows > 0) & (
        np.abs(reported_arr[rows - 1] - requested_arr)
        < np.abs(reported_arr[rows] - requested_arr)
    )
    rows = np.where(prev_closer, rows - 1, rows)
    max_error = float(np.max(np.abs(reported_arr[rows] - requested_arr)))  # [s]
    if max_error > TIME_MATCH_TOLERANCE_S:
        raise RuntimeError(
            f"{label}: the solver missed a requested time by {max_error:.3e} s."
        )
    return rows


def simulate_profile(
    case_data: HexamineCase,
    *,
    seeding_c: float,
    seed_mass: float,
    ramp_start_min: float,
    cooling_rate_c_min: float,
    params: Sequence[float] | np.ndarray,
    times: np.ndarray,
    seed_kind: str = "sieved",
    solver_options: Mapping[str, float] = CVODE_OPTIONS,
    label: str = "hexamine",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Simulate a seeded hexamine batch cooling schedule on ``BatchCrystallizer``.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded dataset supplying property database, solubility, and seed model.
    seeding_c : float
        Seeding temperature [C], strictly above ``END_TEMPERATURE_C``.
    seed_mass : float
        Dry seed mass [kg], positive.
    ramp_start_min : float
        Isothermal hold duration before linear cooling [min], non-negative.
    cooling_rate_c_min : float
        Linear cooling rate [C/min], positive.
    params : array_like
        Full kinetic parameter vector
        ``(log10_G_ref [log10(m/s)], g [-], log10_J_ref [log10(1/m**3/s)])``,
        shape ``(3,)``.
    times : numpy.ndarray
        Output times [s] after seeding, shape ``(n_times,)``, positive and
        strictly increasing.
    seed_kind : {'sieved', 'milled'}, optional
        Seed class used to construct initial moments (default ``'sieved'``).
    solver_options : mapping of str to float, optional
        CVode options forwarded to ``AssimuloBackend(options=...)``. Defaults
        to ``CVODE_OPTIONS``.
    label : str, optional
        Identifier for error messages.

    Returns
    -------
    dissolved_ratio : numpy.ndarray
        Predicted dissolved hexamine per ethanol [kg/kg], shape ``(n_times,)``.
    mean_size_um : numpy.ndarray
        Predicted volume-weighted mean diameter ``mu_4 / mu_3`` [um], shape
        ``(n_times,)``.
    crystal_count_ratio : numpy.ndarray
        Total crystal number relative to initial seed number ``mu_0 / mu_0(0)``
        [-], shape ``(n_times,)``.
    peak_supersaturation : float
        Maximum absolute supersaturation ``C - C_sat`` [kg/kg] over ``times``.

    Raises
    ------
    ValueError
        If operating controls, ``params``, or ``times`` are invalid.
    RuntimeError
        If the integrator misses requested times or violates solute/solvent
        mass closure beyond ``BALANCE_RTOL``.
    """
    theta = np.asarray(params, dtype=float)
    if theta.shape != (len(PARAMETER_UNITS),) or not np.isfinite(theta).all():
        raise ValueError(
            f"{label}: params must be a finite 3-element vector; got {theta!r}."
        )
    times_s = np.asarray(times, dtype=float)  # [s]
    if (
        times_s.ndim != 1
        or times_s.size == 0
        or not np.isfinite(times_s).all()
        or times_s[0] <= 0.0
        or np.any(np.diff(times_s) <= 0.0)
    ):
        raise ValueError(
            f"{label}: times must be 1-D, finite, positive, and strictly increasing."
        )
    if seeding_c <= END_TEMPERATURE_C or cooling_rate_c_min <= 0.0 or ramp_start_min < 0.0:
        raise ValueError(f"{label}: invalid cooling profile controls.")

    log10_g_ref, growth_order, log10_j_ref = theta  # [log10(m/s)], [-], [log10(1/m**3/s)]
    growth_ref_m_s = float(10.0 ** log10_g_ref)  # [m/s]
    nucleation_ref = float(10.0 ** log10_j_ref)  # [1/m**3/s]

    ref_spec = RUN_SPECS["A"] if seed_kind == "sieved" else RUN_SPECS["B"]
    moments = _seed_moments(
        case_data.seed_model,
        seed_kind,
        seed_mass,
        ref_spec["lognormal_um"],
        case_data.measured_seed_distributions,
    )  # [um**k]

    def temp_k_at(time_s: float) -> float:
        """Return slurry temperature [K] at elapsed time [s] after seeding."""
        temp_c = float(
            _cooling_program_c(
                seeding_c,
                time_s / SECONDS_PER_MINUTE,
                ramp_start_min,
                cooling_rate_c_min,
            )
        )  # [C]
        return temp_c + ZERO_CELSIUS

    start_temp_k = temp_k_at(0.0)  # [K]
    database = str(case_data.database_path)
    liquid = LiquidPhase(
        database,
        temp=start_temp_k,
        mass=LIQUID_MASS,
        name_solv="ethanol",
        mass_frac=[SOLUTE_MASS / LIQUID_MASS, SOLVENT_MASS / LIQUID_MASS],
    )
    solid = SolidPhase(database, mass=seed_mass, mass_frac=[1.0, 0.0])
    slurry_volume_m3 = float(liquid.vol + seed_mass / CRYSTAL_DENSITY)  # [m**3]
    solid.mechanisms = MomentsPopulationBalance(
        owning_phase=solid,
        target_components="hexamine",
        solvent_name="ethanol",
        moments_init=moments / slurry_volume_m3,  # [um**k/m**3]
        kv=SHAPE_FACTOR,
        density=CRYSTAL_DENSITY,
    )
    unit = BatchCrystallizer(
        integrator=AssimuloBackend(options=dict(solver_options)),
        controller=SimpleTemperatureController(temp_func=temp_k_at),
    )
    unit.Phases = [liquid, solid]
    growth_k_um_s = float(
        prefactor_from_reference_rate(
            growth_ref_m_s * MICROMETERS_PER_METER,
            growth_order,
            REFERENCE_SUPERSATURATION,
        )
    )  # [um/s per (kg/kg)**g]
    rates: dict[str, tuple[float, ...]] = {
        "growth": (growth_k_um_s, 0.0, float(growth_order))
    }
    if nucleation_ref > 0.0:
        nucl_k = float(
            prefactor_from_reference_rate(
                nucleation_ref,
                LITERATURE_NUCLEATION_ORDER,
                REFERENCE_SUPERSATURATION,
            )
        )  # [1/m**3/s per (kg/kg)**n]
        rates["nucl_prim"] = (nucl_k, 0.0, LITERATURE_NUCLEATION_ORDER)
    unit.CrystKinetics = CrystKinetics(
        solub_fn=lambda temp_k, conc=None: case_data.solubility.saturated_ratio(temp_k),
        sup_sat_type="absolute",
        solubility_basis="mass_per_mass_solvent",
        **rates,
    )
    time_grid_s = np.concatenate(([0.0], times_s))  # [s]
    reported_s, _ = unit.solve_unit(time_grid=time_grid_s, verbose=False)
    rows = _match_reported_rows(reported_s, times_s, label)
    state = SlurryMeasurements.state_from_specific_moments(
        times_s,
        np.asarray(unit.result.mu_n_solid0, dtype=float)[rows],
        np.asarray(unit.result.mass_j_liquid0, dtype=float)[rows],
        np.asarray(unit.result.vessel_vol, dtype=float)[rows],
        0,
        1,
    )

    solute_charge_kg = SOLUTE_MASS + seed_mass  # [kg] hexamine
    solute_total_kg = SlurryMeasurements.total_solute(
        state, CRYSTAL_DENSITY, SHAPE_FACTOR
    )  # [kg] hexamine
    if not (
        np.allclose(solute_total_kg, solute_charge_kg, rtol=BALANCE_RTOL, atol=0.0)
        and np.allclose(state.solvent_mass, SOLVENT_MASS, rtol=BALANCE_RTOL, atol=0.0)
    ):
        raise RuntimeError(
            f"{label}: the crystallizer solve exceeded the {BALANCE_RTOL:.1e} "
            "relative mass-balance tolerance."
        )

    ratio = SlurryMeasurements.dissolved_ratio(state)  # [kg/kg]
    mean_size_um = (
        SlurryMeasurements.mean_size(state, upper=4, lower=3) * MICROMETERS_PER_METER
    )  # [um]
    crystal_count_ratio = state.moments[:, 0] / moments[0]  # [-]
    temp_profile_k = (
        _cooling_program_c(
            seeding_c,
            times_s / SECONDS_PER_MINUTE,
            ramp_start_min,
            cooling_rate_c_min,
        )
        + ZERO_CELSIUS
    )  # [K]
    sat = case_data.solubility.saturated_ratio(temp_profile_k)  # [kg/kg]
    peak_dc = float(np.max(ratio - sat))  # [kg/kg]
    return ratio, mean_size_um, crystal_count_ratio, peak_dc


def predict_run(
    params: Sequence[float] | np.ndarray,
    times: np.ndarray,
    name: str,
    *,
    case_data: HexamineCase,
    solver_options: Mapping[str, float] = CVODE_OPTIONS,
) -> np.ndarray:
    """Predict concentration [kg/kg] and volume mean size [um] for one run.

    Parameters
    ----------
    params : array_like
        Full parameter vector
        ``(log10_G_ref [log10(m/s)], g [-], log10_J_ref [log10(1/m**3/s)])``,
        shape ``(3,)``.
    times : numpy.ndarray
        Requested output times [s] after seeding, shape ``(n_times,)``.
    name : str
        Run identifier (``"A"`` through ``"E"``).
    case_data : HexamineCase
        Loaded dataset.
    solver_options : mapping of str to float, optional
        CVode options. Defaults to ``CVODE_OPTIONS``.

    Returns
    -------
    numpy.ndarray
        Two-column prediction array of shape ``(n_times, 2)`` in
        ``OUTPUT_NAMES`` order: column 0 is dissolved hexamine per ethanol
        [kg/kg] and column 1 is volume-weighted mean diameter [um].
    """
    run = case_data.runs[name]
    ratio, mean_size_um, _, _ = simulate_profile(
        case_data,
        seeding_c=run.seeding_c,
        seed_mass=run.seed_mass,
        ramp_start_min=run.ramp_start_min,
        cooling_rate_c_min=run.cooling_rate_c_min,
        params=params,
        times=times,
        seed_kind=run.seed_kind,
        solver_options=solver_options,
        label=f"run {name}",
    )
    return np.column_stack((ratio, mean_size_um))


def _sanitize_jacobian_rtol(
    relative_error: np.ndarray,
) -> tuple[np.ndarray, dict[str, float | None]]:
    """Convert raw derivative disagreements to valid ``jacobian_rtol`` in (0, 1).

    Parameters
    ----------
    relative_error : numpy.ndarray
        Per-parameter relative derivative disagreement ``||J_i - R_i|| / ||R_i||``
        [-] from ``ParameterEstimation.check_derivatives``.

    Returns
    -------
    bounded_rtol : numpy.ndarray
        Strictly valid tolerances in ``(0, 1)`` for ``get_identifiability``.
    raw_flags : dict of str to float or None
        Summary of entries that were non-finite or ``>= 1`` (clamped to
        ``MAX_VALID_JACOBIAN_RTOL``).
    """
    raw = np.asarray(relative_error, dtype=float)  # [-]
    eps = float(np.finfo(float).eps)  # [-]
    bounded = np.empty_like(raw)  # [-]
    clamped: dict[str, float | None] = {}
    for index, value in enumerate(raw):
        if not np.isfinite(value) or value >= 1.0:
            bounded[index] = MAX_VALID_JACOBIAN_RTOL
            clamped[str(index)] = None if not np.isfinite(value) else float(value)
        else:
            bounded[index] = max(float(value), eps)
    return bounded, clamped


def fit_hexamine(
    case_data: HexamineCase,
    *,
    initial_theta: Sequence[float] = GROWTH_INITIAL_THETA,
    max_nfev: int = MAX_OPTIMIZER_EVALUATIONS,
    xtol: float | None = None,
) -> tuple[ParameterEstimation, dict[str, Experiment]]:
    """Fit identifiable growth kinetics with negligible fixed nucleation.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded hexamine dataset.
    initial_theta : sequence of float, optional
        Initial full 3-parameter vector ``(log10_G_ref, g, log10_J_ref)`` in
        ``PARAMETER_UNITS`` units. Defaults to ``GROWTH_INITIAL_THETA`` with
        ``log10_J_ref`` held fixed at ``FIXED_LOG10_J_REF``.
    max_nfev : int, optional
        Maximum SciPy objective evaluations [-]. Defaults to
        ``MAX_OPTIMIZER_EVALUATIONS``.
    xtol : float, optional
        Relative step [-] at which SciPy stops; its own default when omitted.

    Returns
    -------
    estimator : ParameterEstimation
        Converged estimator with ``optimize_flags=[True, True, False]`` so
        ``CalibrationRecord`` preserves all three physical parameters while
        replaying only the identifiable growth subspace.
    experiments : dict of str to Experiment
        Ordered ``FIT_RUNS`` experiments passed to ``estimator``.

    Raises
    ------
    RuntimeError
        If SciPy optimization does not report convergence.
    """
    experiments = build_experiments(case_data)
    estimator = ParameterEstimation(
        partial(predict_run, case_data=case_data),
        list(initial_theta),
        experiments=experiments,
        name_params=list(PARAMETER_UNITS),
        optimize_flags=[True, True, False],
        output_names=list(OUTPUT_NAMES),
    )
    options = {"x_scale": list(GROWTH_X_SCALE), "max_nfev": int(max_nfev)}
    if xtol is not None:
        options["xtol"] = float(xtol)
    _, _, status = estimator.optimize_fn(
        method="scipy",
        bounds=(GROWTH_BOUNDS.lb, GROWTH_BOUNDS.ub),
        optim_options=options,
        verbose=False,
    )
    if not status["success"]:
        raise RuntimeError(f"Hexamine growth fit did not converge: {status['message']}")
    return estimator, experiments


def assess_nucleation_limit(
    case_data: HexamineCase,
    *,
    initial_theta: Sequence[float] = JOINT_INITIAL_THETA,
    profile_values: Sequence[float] = PROFILE_LOG10_J_VALUES,
) -> dict[str, Any]:
    """Run the joint 3-parameter fit and profile-likelihood nucleation bound.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded hexamine dataset.
    initial_theta : sequence of float, optional
        Initial 3-parameter vector ``(log10_G_ref, g, log10_J_ref)``. Defaults
        to ``JOINT_INITIAL_THETA``.
    profile_values : sequence of float, optional
        Values of ``log10_J_ref`` [log10(1/m**3/s)] at which to refit growth
        kinetics via ``ParameterEstimation.profile_parameter``.

    Returns
    -------
    dict
        Joint 3-parameter fit summary, raw derivative disagreements,
        identifiability verdict, and nominal 95% profile-likelihood bounds on
        ``log10_J_ref`` (both absolute-uncertainty and MSE-scaled).

    Raises
    ------
    RuntimeError
        If the 3-parameter fit or any profile refit fails to converge.
    """
    experiments = build_experiments(case_data)
    estimator = ParameterEstimation(
        partial(predict_run, case_data=case_data),
        list(initial_theta),
        experiments=experiments,
        name_params=list(PARAMETER_UNITS),
        optimize_flags=[True, True, True],
        output_names=list(OUTPUT_NAMES),
    )
    _, _, status = estimator.optimize_fn(
        method="scipy",
        bounds=(JOINT_BOUNDS.lb, JOINT_BOUNDS.ub),
        optim_options={
            "x_scale": list(JOINT_X_SCALE),
            "max_nfev": MAX_OPTIMIZER_EVALUATIONS,
        },
        verbose=False,
    )
    if not status["success"]:
        raise RuntimeError(f"Joint 3-parameter fit did not converge: {status['message']}")

    derivatives = estimator.check_derivatives(
        rel_step=CENTRAL_RELATIVE_STEP,
        param_scale=list(JOINT_PARAM_SCALE),
        bounds=JOINT_BOUNDS,
    )
    bounded_rtol, clamped = _sanitize_jacobian_rtol(derivatives.relative_error)
    report = estimator.get_identifiability(
        include_mse=True,
        output_rtol=CVODE_RTOL,
        jacobian_rtol=bounded_rtol,
        param_scale=list(JOINT_PARAM_SCALE),
    )
    scan = estimator.profile_parameter("log10_J_ref", list(profile_values))
    if not bool(scan.converged.all()):
        raise RuntimeError("One or more profile-likelihood refits failed to converge.")
    lower_nominal, upper_nominal = scan.interval(alpha=0.95, include_mse=False)
    lower_mse, upper_mse = scan.interval(alpha=0.95, include_mse=True)

    def _bound_json(value: float) -> float | None:
        """Convert finite profile limits to float and infinite ones to None."""
        return float(value) if np.isfinite(value) else None

    return {
        "joint_estimates": {
            name: float(val)
            for name, val in zip(PARAMETER_UNITS, estimator.params_convg)
        },
        "joint_identifiable": bool(report.identifiable),
        "joint_unresolved_parameters": list(report.unresolved_parameters),
        "joint_raw_derivative_disagreement": {
            name: (None if not np.isfinite(err) else float(err))
            for name, err in zip(PARAMETER_UNITS, derivatives.relative_error)
        },
        "joint_clamped_derivative_indices": clamped,
        "joint_residual_mean_square": float(report.residual_mean_square),
        "profile_grid_log10_J_ref": [float(v) for v in scan.values],
        "profile_objective": [float(v) for v in scan.objective],
        "profile_rise": [float(v) for v in scan.rise],
        "profile_all_converged": bool(scan.converged.all()),
        "nominal_95_interval_log10_J_ref": [
            _bound_json(lower_nominal),
            _bound_json(upper_nominal),
        ],
        "nominal_95_upper_J_ref_1_m3_s": (
            float(10.0 ** upper_nominal) if np.isfinite(upper_nominal) else None
        ),
        "mse_scaled_95_interval_log10_J_ref": [
            _bound_json(lower_mse),
            _bound_json(upper_mse),
        ],
        "mse_scaled_95_upper_J_ref_1_m3_s": (
            float(10.0 ** upper_mse) if np.isfinite(upper_mse) else None
        ),
        "profile_assumptions": (
            "Nominal 95% profile limits hold under independent stated errors "
            "(sigma_C = 0.0005 kg/kg, sigma_L = 35 um) with fixed nucleation "
            "order n = 2.6; serial residual correlation widens true intervals."
        ),
    }


def observable_refinement(
    derivatives: DerivativeCheck,
    case_data: HexamineCase,
    *,
    fixed_log10_j_ref: float = FIXED_LOG10_J_REF,
) -> dict[str, dict[str, float]]:
    """Audit CVode tolerance refinement on ``FIT_RUNS`` across the reference stencil.

    Parameters
    ----------
    derivatives : DerivativeCheck
        Derivative check at the accepted growth parameters
        ``(log10_G_ref, g)``, supplying stencil steps and formulas.
    case_data : HexamineCase
        Loaded hexamine dataset.
    fixed_log10_j_ref : float, optional
        Fixed nucleation parameter [log10(1/m**3/s)] held during the growth
        fit. Defaults to ``FIXED_LOG10_J_REF``.

    Returns
    -------
    dict of str to dict of str to float
        Per-run maximum relative difference [-] between working
        ``CVODE_OPTIONS`` and 100x-refined CVode tolerances across the accepted
        point and all reference stencil points, reported separately for
        ``"concentration"`` and final ``"size"`` as well as ``"max"``.

    Notes
    -----
    This audits CVode accuracy on the second-order reference derivative stencil
    of ``check_derivatives``, not the optimizer's internal forward-difference
    steps.
    """
    # Offsets for central and one-sided 3-point second-order stencils.
    offsets = {"central": (-1, 1), "forward": (1, 2), "backward": (-1, -2)}
    base_growth = np.asarray(derivatives.params, dtype=float)  # [log10(m/s), -]
    points = [base_growth]
    for index, (step, formula) in enumerate(zip(derivatives.steps, derivatives.formulas)):
        for offset in offsets[formula]:
            perturbed = base_growth.copy()
            perturbed[index] += offset * float(step)
            points.append(perturbed)

    tighter = {
        key: value / REFINEMENT_FACTOR for key, value in CVODE_OPTIONS.items()
    }  # rtol [-], atol [solver units]
    summary: dict[str, dict[str, float]] = {}
    for name in FIT_RUNS:
        times_s = case_data.runs[name].concentration.x  # [s]
        conc_errs: list[float] = []
        size_errs: list[float] = []
        for growth_point in points:
            full_theta = np.array(
                [growth_point[0], growth_point[1], fixed_log10_j_ref], dtype=float
            )
            base_out = predict_run(full_theta, times_s, name, case_data=case_data)
            fine_out = predict_run(
                full_theta, times_s, name, case_data=case_data, solver_options=tighter
            )
            conc_errs.append(
                float(
                    np.max(np.abs(base_out[:, 0] - fine_out[:, 0]) / np.abs(fine_out[:, 0]))
                )
            )
            size_errs.append(
                float(
                    abs(base_out[-1, 1] - fine_out[-1, 1]) / abs(fine_out[-1, 1])
                )
            )
        max_conc = max(conc_errs)  # [-]
        max_size = max(size_errs)  # [-]
        summary[name] = {
            "concentration": max_conc,
            "size": max_size,
            "max": max(max_conc, max_size),
        }
    return summary


def measurement_diagnostics(
    observation: Measurement, prediction: np.ndarray
) -> dict[str, float | int | None]:
    """Compare 1-D model predictions against measured observations and scatter.

    Parameters
    ----------
    observation : Measurement
        Measured series with values and uncertainties in observation units.
    prediction : numpy.ndarray
        1-D model prediction array in the exact observation order, matching
        ``observation.values.shape``.

    Returns
    -------
    dict
        Observation count, mean residual (bias), stated uncertainty, RMSE,
        mean squared standardized residual (``variance_vs_stated`` [-]),
        lag-1 Pearson autocorrelation [-] (``None`` when fewer than 3 observed
        points or constant residuals), and sign-change count [-] (``None``
        when fewer than 2 observed points).

    Raises
    ------
    ValueError
        If ``prediction`` is not a 1-D array matching ``observation.values.shape``,
        if ``observation`` has no finite measured entries, or if ``prediction``
        is non-finite at any observed entry.
    """
    obs_values = np.asarray(observation.values, dtype=float)
    pred_values = np.asarray(prediction, dtype=float)
    if pred_values.ndim != 1 or pred_values.shape != obs_values.shape:
        raise ValueError(
            f"prediction must be 1-D with shape {obs_values.shape}; "
            f"got shape {pred_values.shape}."
        )
    observed = np.isfinite(obs_values)
    if not observed.any():
        raise ValueError("observation has no finite observed entries.")
    if not np.isfinite(pred_values[observed]).all():
        raise ValueError("prediction contains non-finite values at observed entries.")

    residual = pred_values[observed] - obs_values[observed]  # [observation unit]
    sigma = np.asarray(observation.uncertainty, dtype=float)[observed]  # [obs unit]
    weighted = residual / sigma  # [-] standardized residual
    correlation: float | None = None  # [-]
    if residual.size > 2 and np.ptp(residual[:-1]) > 0.0 and np.ptp(residual[1:]) > 0.0:
        correlation = float(np.corrcoef(residual[:-1], residual[1:])[0, 1])
    sign_changes: int | None = None  # [-]
    if residual.size >= 2:
        signs = np.sign(residual)
        nonzero = signs[signs != 0.0]
        sign_changes = (
            int(np.sum(np.diff(nonzero) != 0.0)) if nonzero.size >= 2 else 0
        )
    return {
        "count": int(residual.size),
        "units": observation.units,
        "bias": float(np.mean(residual)),
        "stated_uncertainty": float(sigma[0]),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "variance_vs_stated": float(np.mean(weighted ** 2)),
        "adjacent_residual_correlation": correlation,
        "sign_changes": sign_changes,
    }


def _candidate_times_and_size_indices(
    plan: Mapping[str, Any]
) -> tuple[np.ndarray, tuple[int, ...], float]:
    """Construct 5-min concentration times [s] and size row indices for a plan.

    Parameters
    ----------
    plan : mapping
        Candidate plan specification with ``seeding_c`` [C],
        ``ramp_start_min`` [min], ``cooling_rate_c_min`` [C/min], and
        ``size_schedule`` (``'end'`` or ``'mid_and_end'``).

    Returns
    -------
    times_s : numpy.ndarray
        5-min concentration grid [s] from seeding through end of ramp.
    size_indices : tuple of int
        Row indices into ``times_s`` where volume-mean product size is sampled.
    duration_min : float
        Total batch duration [min].

    Raises
    ------
    ValueError
        If ``size_schedule`` is unsupported or produces fewer than 2 samples.
    """
    ramp_min = (float(plan["seeding_c"]) - END_TEMPERATURE_C) / float(
        plan["cooling_rate_c_min"]
    )  # [min]
    duration_min = float(plan["ramp_start_min"]) + ramp_min  # [min]
    duration_s = duration_min * SECONDS_PER_MINUTE  # [s]
    times_s = np.arange(SAMPLE_STEP_S, duration_s + TIME_MATCH_TOLERANCE_S, SAMPLE_STEP_S)
    if times_s.size < 2:
        raise ValueError("Candidate plan must span at least two 5-min samples.")
    schedule = plan["size_schedule"]
    if schedule == "end":
        size_indices = (int(times_s.size - 1),)
    elif schedule == "mid_and_end":
        size_indices = (int(times_s.size // 2), int(times_s.size - 1))
    else:
        raise ValueError(
            f"Unsupported size_schedule {schedule!r}; choose 'end' or 'mid_and_end'."
        )
    return times_s, size_indices, duration_min


def design_experiments(
    fit: IdentifiabilityReport,
    case_data: HexamineCase,
    *,
    plans: Mapping[str, Mapping[str, Any]] = CANDIDATE_PLANS,
    fixed_log10_j_ref: float = FIXED_LOG10_J_REF,
) -> tuple[ExperimentDesignReport, dict[str, dict[str, Any]]]:
    """Rank physically feasible candidate cooling/seeding/sampling plans.

    Parameters
    ----------
    fit : IdentifiabilityReport
        Accepted growth-parameter calibration report with
        ``parameter_names == ('log10_G_ref', 'g')`` and MSE-scaled noise.
    case_data : HexamineCase
        Loaded hexamine dataset.
    plans : mapping of str to mapping, optional
        Feasible candidate plans. Defaults to ``CANDIDATE_PLANS``.
    fixed_log10_j_ref : float, optional
        Fixed nucleation parameter [log10(1/m**3/s)]. Defaults to
        ``FIXED_LOG10_J_REF``.

    Returns
    -------
    report : ExperimentDesignReport
        D-optimal ranking returned by ``PharmaPy.ExperimentDesign.rank_experiments``.
    plan_summaries : dict of str to dict
        Per-plan controls, observation counts, duration [min], peak
        supersaturation [kg/kg] and undercooling [C] with their comparisons to
        ``OBSERVED_MAX_SUPERSATURATION`` and ``METASTABLE_ZONE_LOWER_C``,
        D-optimal gain [-], and predicted uncertainty volume ratio
        ``exp(-gain / 2)`` [-].

    Raises
    ------
    ValueError
        If ``fit`` is not an identifiable interior 2-parameter growth fit or
        ``plans`` is empty.

    Notes
    -----
    Concentration errors are treated as independent, as in the fit. The fitted
    residuals are correlated in time, and an AR(1) covariance reorders every
    place below the first, so only the first place is resolved. With nucleation
    fixed, the seed sets the crystal count and the mass balance the product
    size, so size samples do not enter the growth ranking.
    """
    parameters = np.asarray(fit.estimates, dtype=float)  # [log10(m/s), -]
    if (
        fit.parameter_names != tuple(GROWTH_PARAMETER_UNITS)
        or not fit.identifiable
        or fit.active_bounds
        or not np.isfinite(parameters).all()
    ):
        raise ValueError(
            "Experiment design requires an identifiable interior fit of "
            f"{tuple(GROWTH_PARAMETER_UNITS)}."
        )
    if not plans:
        raise ValueError("Supply at least one candidate experiment plan.")

    deltas = CENTRAL_RELATIVE_STEP * np.asarray(GROWTH_PARAM_SCALE, dtype=float)
    candidates: list[CandidateExperiment] = []
    metadata: dict[str, dict[str, Any]] = {}

    for plan_name, plan in plans.items():
        times_s, size_indices, duration_min = _candidate_times_and_size_indices(plan)

        def eval_candidate_vector(
            growth_params: np.ndarray,
            *,
            spec: Mapping[str, Any] = plan,
            grid_s: np.ndarray = times_s,
            sz_idx: tuple[int, ...] = size_indices,
            pname: str = plan_name,
        ) -> np.ndarray:
            """Evaluate stacked concentration [kg/kg] and size [um] outputs."""
            full_theta = np.array(
                [growth_params[0], growth_params[1], fixed_log10_j_ref], dtype=float
            )
            ratio, size_um, _, _ = simulate_profile(
                case_data,
                seeding_c=float(spec["seeding_c"]),
                seed_mass=float(spec["seed_mass"]),
                ramp_start_min=float(spec["ramp_start_min"]),
                cooling_rate_c_min=float(spec["cooling_rate_c_min"]),
                params=full_theta,
                times=grid_s,
                seed_kind="sieved",
                label=f"plan {pname}",
            )
            return np.concatenate((ratio, size_um[list(sz_idx)]))

        nominal_theta = np.array(
            [parameters[0], parameters[1], fixed_log10_j_ref], dtype=float
        )
        nominal_ratio, _, _, peak_dc = simulate_profile(
            case_data,
            seeding_c=float(plan["seeding_c"]),
            seed_mass=float(plan["seed_mass"]),
            ramp_start_min=float(plan["ramp_start_min"]),
            cooling_rate_c_min=float(plan["cooling_rate_c_min"]),
            params=nominal_theta,
            times=times_s,
            seed_kind="sieved",
            label=f"plan {plan_name}",
        )
        slurry_c = _cooling_program_c(
            float(plan["seeding_c"]),
            times_s / SECONDS_PER_MINUTE,
            float(plan["ramp_start_min"]),
            float(plan["cooling_rate_c_min"]),
        )  # [C]
        peak_undercooling_c = float(
            np.max(
                case_data.solubility.saturation_temperature_c(nominal_ratio) - slurry_c
            )
        )  # [C]
        jacobian = numerical_jac_central(
            eval_candidate_vector,
            parameters,
            dx=deltas,
        )  # [observation unit / parameter unit], shape (n_obs, 2)
        variances = np.concatenate(
            (
                np.full(times_s.size, SIGMA_CONCENTRATION ** 2, dtype=float),
                np.full(len(size_indices), SIGMA_SIZE ** 2, dtype=float),
            )
        )  # [(kg/kg)**2, ..., um**2]
        covariance = np.diag(variances)

        def supply_sensitivities(
            point: Mapping[str, float], jac_rows: np.ndarray = jacobian
        ) -> dict[str, np.ndarray]:
            """Return evaluated candidate sensitivities at the accepted point."""
            if any(
                point[key] != value
                for key, value in zip(GROWTH_PARAMETER_UNITS, parameters)
            ):
                raise ValueError("Candidate design must use the accepted fit point.")
            return {
                key: jac_rows[:, idx]
                for idx, key in enumerate(GROWTH_PARAMETER_UNITS)
            }

        candidates.append(
            CandidateExperiment(
                plan_name,
                supply_sensitivities,
                covariance,
                relative_noise=True,
            )
        )
        metadata[plan_name] = {
            "seeding_c": float(plan["seeding_c"]),
            "seed_mass_g": float(plan["seed_mass"]) * 1000.0,  # [g]
            "ramp_start_min": float(plan["ramp_start_min"]),
            "cooling_rate_c_min": float(plan["cooling_rate_c_min"]),
            "size_schedule": str(plan["size_schedule"]),
            "duration_min": float(duration_min),
            "n_concentration_samples": int(times_s.size),
            "n_size_samples": int(len(size_indices)),
            "peak_supersaturation_kg_per_kg": float(peak_dc),
            "within_observed_supersaturation_envelope": bool(
                peak_dc <= OBSERVED_MAX_SUPERSATURATION
            ),
            "peak_undercooling_c": peak_undercooling_c,
            "below_metastable_zone": bool(
                peak_undercooling_c < METASTABLE_ZONE_LOWER_C
            ),
            "rationale": str(plan.get("rationale", "")),
        }

    report = rank_experiments(
        fit, candidates, parameter_units=GROWTH_PARAMETER_UNITS
    )
    summaries: dict[str, dict[str, Any]] = {}
    for entry in report.candidates:
        gain = entry.log_information_gain
        summaries[entry.name] = {
            **metadata[entry.name],
            "status": entry.status,
            "score": None if entry.score is None else float(entry.score),
            "log_information_gain": None if gain is None else float(gain),
            "predicted_uncertainty_volume_ratio": (
                None if gain is None else float(np.exp(-0.5 * gain))
            ),
            "diagnostic": entry.diagnostic,
        }
    return report, summaries


def capture_record(
    case_data: HexamineCase,
    revision: str,
    experiments: Mapping[str, Experiment],
    estimator: ParameterEstimation,
    diagnostics: Mapping[str, Any],
    environment: Mapping[str, str | None],
) -> CalibrationRecord:
    """Capture the accepted hexamine growth calibration with full provenance.

    Parameters
    ----------
    case_data : HexamineCase
        Loaded hexamine dataset.
    revision : str
        Verified Git commit hash of the source checkout.
    experiments : mapping of str to Experiment
        Ordered ``FIT_RUNS`` experiments fitted by ``estimator``.
    estimator : ParameterEstimation
        Converged growth estimator (``optimize_flags=[True, True, False]``).
    diagnostics : mapping
        Derivative-check, CVode-refinement, residual, nucleation-profile, and
        experiment-design diagnostics.
    environment : mapping of str to str or None
        Python, Assimulo, NumPy, SciPy, SUNDIALS versions and ``pixi.lock``
        SHA-256 digest.

    Returns
    -------
    CalibrationRecord
        Replayable calibration record with literature provenance and metadata.
    """
    measurements, model_inputs = case_inputs(case_data.case_dir)
    fit_prefixes = tuple(f"run_{name.lower()}_" for name in FIT_RUNS)
    sources = []
    for filename, digest in measurements.items():
        basename = Path(filename).name
        if basename.startswith(fit_prefixes) and "concentration" in basename:
            role = "sieved-seed concentration fitting (A, D)"
        elif "saturation" in basename:
            role = "Figure 4 working solubility and cooling-ramp recovery (A-E)"
        elif basename.startswith("seed_"):
            role = "measured seed volume distribution (Figure 6)"
        elif basename.startswith(fit_prefixes) and "product_distribution" in basename:
            role = "sieved-seed product distribution check (Figure 6)"
        else:
            role = "held-out milled-seed validation check (B, C, E)"
        sources.append(
            DataSource(
                filename,
                "literature",
                SHARING_STATEMENT,
                uri=f"examples/pat/hexamine/{filename}",
                sha256=digest,
                role=role,
                description=(
                    "Digitized hexamine-in-ethanol seeded batch cooling "
                    "crystallization curve from Leeming et al. (2023)."
                ),
            )
        )

    return CalibrationRecord.from_estimation(
        estimator,
        experiments,
        case=CASE_ID,
        parameter_units=PARAMETER_UNITS,
        model=ModelRevision(
            MODEL_NAME,
            revision=revision,
            description=(
                "Refactored BatchCrystallizer with MomentsPopulationBalance "
                "(5 moments), Assimulo CVode, recovered Fig. 4 working "
                "solubility, and reference-supersaturation power-law kinetics"
            ),
        ),
        sources=sources,
        transformations=[
            Transformation(
                (
                    "Interpolate digitized concentration curves onto 5-min grids "
                    "(300 s), attach published filtered product mean diameter to "
                    "the final grid timestamp, recover the shared Fig. 4 working "
                    "quadratic solubility curve and linear cooling ramps, and "
                    "initialize moments from the declared seed model."
                ),
                fields=("concentration", "size"),
                parameters={
                    "seed_model": case_data.seed_model,
                    "source_sha256": model_inputs,
                    "sample_step_s": SAMPLE_STEP_S,
                    "reference_supersaturation_kg_per_kg": REFERENCE_SUPERSATURATION,
                    "fixed_nucleation_order": LITERATURE_NUCLEATION_ORDER,
                    "fixed_log10_J_ref": FIXED_LOG10_J_REF,
                    "recovered_solubility_coefficients_kg_per_kg_C": list(
                        case_data.solubility.coefficients
                    ),
                    "recovered_solubility_rmse_kg_per_kg": (
                        case_data.solubility.rmse_kg_per_kg
                    ),
                    "recovered_ramps_min_and_C_per_min": {
                        name: list(vals)
                        for name, vals in case_data.solubility.ramps.items()
                    },
                },
            )
        ],
        model_solver={
            "name": "Assimulo CVode",
            **CVODE_OPTIONS,
            "inventory_rtol": BALANCE_RTOL,
            "diagnostics": dict(diagnostics),
            "environment": dict(environment),
        },
        covariance_include_mse=True,
    )


def _verify_embedded_experiments(
    record: CalibrationRecord, case_data: HexamineCase
) -> None:
    """Assert that embedded record observations match rebuilt hashed case inputs.

    Parameters
    ----------
    record : CalibrationRecord
        Loaded calibration record to audit.
    case_data : HexamineCase
        Case rebuilt from the verified on-disk source files.

    Raises
    ------
    ValueError
        If experiment keys, order, callback args/kwargs, measurement channel
        names/order, time grids, values, NaN masks, uncertainties, units, or
        bases differ from the rebuilt source case.
    """
    expected = build_experiments(case_data)
    if tuple(record.experiments.keys()) != tuple(expected.keys()):
        raise ValueError(
            f"Record experiment keys {tuple(record.experiments.keys())!r} do "
            f"not match expected fit runs {tuple(expected.keys())!r}."
        )
    for name, exp_expected in expected.items():
        exp_actual = record.experiments[name]
        if exp_actual.args != exp_expected.args or exp_actual.kwargs != exp_expected.kwargs:
            raise ValueError(
                f"Experiment {name!r}: callback inputs differ from rebuilt hexamine case."
            )
        if tuple(exp_actual.measurements.keys()) != tuple(
            exp_expected.measurements.keys()
        ):
            raise ValueError(
                f"Experiment {name!r}: measurement channels "
                f"{tuple(exp_actual.measurements.keys())!r} differ from "
                f"{tuple(exp_expected.measurements.keys())!r}."
            )
        for channel, meas_expected in exp_expected.measurements.items():
            meas_actual = exp_actual.measurements[channel]
            if not np.array_equal(meas_actual.x, meas_expected.x):
                raise ValueError(
                    f"Experiment {name!r}, channel {channel!r}: embedded time "
                    "grid differs from hashed source files."
                )
            if not np.array_equal(
                meas_actual.values, meas_expected.values, equal_nan=True
            ):
                raise ValueError(
                    f"Experiment {name!r}, channel {channel!r}: embedded "
                    "observation values differ from hashed source files."
                )
            if not np.array_equal(
                meas_actual.uncertainty, meas_expected.uncertainty, equal_nan=True
            ):
                raise ValueError(
                    f"Experiment {name!r}, channel {channel!r}: embedded "
                    "uncertainties differ from hashed source files."
                )
            if (
                meas_actual.units != meas_expected.units
                or meas_actual.x_units != meas_expected.x_units
                or meas_actual.basis != meas_expected.basis
            ):
                raise ValueError(
                    f"Experiment {name!r}, channel {channel!r}: embedded units "
                    "or basis differ from the hexamine contract."
                )


def verify_source(revision: str, *, root: Path | None = None) -> Path:
    """Verify imported code and Git tree match the requested commit cleanly.

    Parameters
    ----------
    revision : str
        Full Git commit hash selected for calibration or replay.
    root : pathlib.Path, optional
        Checkout root to verify. Defaults to the repository containing this
        module; when omitted, imported PharmaPy modules are also verified to
        resolve inside ``<root>/PharmaPy``.

    Returns
    -------
    pathlib.Path
        Resolved root of the verified checkout.

    Raises
    ------
    ValueError
        If imported PharmaPy modules come from outside the checkout, ``HEAD``
        differs from ``revision``, or tracked or untracked files under
        ``PharmaPy``, ``examples/pat``, ``pyproject.toml``, or ``pixi.lock``
        modify or shadow the verified tree.
    subprocess.CalledProcessError
        If Git cannot inspect the checkout.
    """
    checkout_root = (
        Path(__file__).resolve().parents[2] if root is None else Path(root).resolve()
    )
    if root is None:
        package_dir = (checkout_root / "PharmaPy").resolve()
        for module in _VERIFIED_PHARMAPY_MODULES:
            module_file = getattr(module, "__file__", None)
            if module_file is None:
                module_file = sys.modules[module.__module__].__file__
            resolved = Path(module_file).resolve()
            if package_dir not in resolved.parents:
                raise ValueError(
                    f"Imported {module} from {resolved}, outside {package_dir}."
                )
    head = run_process(
        ["git", "rev-parse", "HEAD"],
        cwd=checkout_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != head:
        raise ValueError(f"Pass the current full Git revision ({head}).")
    status = run_process(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--",
            "PharmaPy",
            "examples/pat",
            "pyproject.toml",
            "pixi.lock",
        ],
        cwd=checkout_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status.strip():
        raise ValueError(
            "Commit, remove, or discard tracked and untracked edits under "
            "PharmaPy, examples/pat, pyproject.toml, and pixi.lock before running."
        )
    return checkout_root


def environment_identity(root: Path) -> dict[str, str | None]:
    """Record interpreter, solver-stack versions, and ``pixi.lock`` digest.

    Parameters
    ----------
    root : pathlib.Path
        Checkout root containing ``pixi.lock``.

    Returns
    -------
    dict of str to str or None
        Version strings for Python, Assimulo, NumPy, SciPy, SUNDIALS (when
        uniquely identified in Conda metadata), and ``pixi_lock_sha256``.
    """
    native = sorted((Path(sys.prefix) / "conda-meta").glob("sundials-*.json"))
    sundials = (
        json.loads(native[0].read_text(encoding="utf-8"))["version"]
        if len(native) == 1
        else None
    )
    lock_path = root / "pixi.lock"
    return {
        "python": sys.version.split()[0],
        "assimulo": version("assimulo"),
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "sundials": sundials,
        "pixi_lock_sha256": (
            _text_sha256(lock_path) if lock_path.is_file() else None
        ),
    }


def environment_differences(
    record: CalibrationRecord, current: Mapping[str, str | None]
) -> tuple[str, ...]:
    """List the environment entries that differ from those of a record.

    Parameters
    ----------
    record : CalibrationRecord
        Loaded calibration record.
    current : mapping of str to str or None
        Output of ``environment_identity`` for the running interpreter.

    Returns
    -------
    tuple of str
        ``"<name> <current> (recorded <recorded>)"`` per differing entry, empty
        if the environments match.
    """
    settings = None if record.solver is None else record.solver.model_solver
    recorded = (settings or {}).get("environment") or {}
    return tuple(
        f"{key} {current.get(key)} (recorded {recorded.get(key)})"
        for key in sorted(recorded.keys() | current.keys())
        if recorded.get(key) != current.get(key)
    )


def replay_tolerances(record: CalibrationRecord) -> np.ndarray:
    """Return the largest accepted replay shift of each fitted parameter.

    Parameters
    ----------
    record : CalibrationRecord
        Growth calibration with a covariance.

    Returns
    -------
    numpy.ndarray
        ``REPLAY_SE_FRACTION`` times the recorded conditional standard errors
        ``[log10(m/s), -]``, shape ``(2,)``.

    Raises
    ------
    ValueError
        If the record holds no covariance.
    """
    if record.covariance is None:
        raise ValueError("The record needs a covariance to set the replay tolerance.")
    return REPLAY_SE_FRACTION * np.sqrt(np.diag(record.covariance))


def check_replayed_parameters(
    record: CalibrationRecord, estimates: Sequence[float] | np.ndarray
) -> None:
    """Compare each refitted parameter with the record on its own standard error.

    Parameters
    ----------
    record : CalibrationRecord
        Growth calibration with fitted values and a covariance.
    estimates : array_like
        Refitted ``(log10_G_ref [log10(m/s)], g [-])``, shape ``(2,)``.

    Raises
    ------
    ValueError
        If the record holds no covariance.
    PharmaPy.Records.RerunMismatchError
        If a parameter is not finite or moved by more than its entry in
        ``replay_tolerances``.
    """
    tolerances = replay_tolerances(record)  # [log10(m/s), -]
    shifts = np.abs(np.asarray(estimates, dtype=float) - record.fitted_values)
    outside = [
        f"{name}: moved {shift:.3g}, allowed {tolerance:.3g}"
        for name, shift, tolerance in zip(GROWTH_PARAMETER_UNITS, shifts, tolerances)
        if not shift <= tolerance
    ]
    if outside:
        raise RerunMismatchError(
            f"Replayed parameters moved by more than {REPLAY_SE_FRACTION} recorded "
            f"standard errors: {'; '.join(outside)}"
        )


def check_record_inputs(
    case: Path, record: CalibrationRecord, seed: str | None = None
) -> str:
    """Check that a record belongs to this case, seed model and input files.

    Parameters
    ----------
    case : pathlib.Path
        Hexamine dataset directory.
    record : CalibrationRecord
        Loaded calibration record created by this workflow.
    seed : {'lognormal', 'measured'}, optional
        Seed model the record must declare; any known one when omitted.

    Returns
    -------
    str
        Seed model declared by the record.

    Raises
    ------
    ValueError
        If the case or model identity, the seed model, or the digest of an
        input file differs.
    """
    if record.case != CASE_ID or record.model.name != MODEL_NAME:
        raise ValueError("The record belongs to a different case or model.")
    if len(record.transformations) != 1:
        raise ValueError("The hexamine record requires one input provenance entry.")
    inputs = record.transformations[0].parameters
    recorded_seed = inputs.get("seed_model")
    if recorded_seed not in SEED_MODELS:
        raise ValueError(
            f"The record declares an unknown seed_model {recorded_seed!r}."
        )
    if seed is not None and seed != recorded_seed:
        raise ValueError(
            f"Requested seed model {seed!r} conflicts with record seed_model "
            f"{recorded_seed!r}."
        )

    recorded_hashes = {source.name: source.sha256 for source in record.sources}
    recorded_hashes.update(inputs.get("source_sha256", {}))
    measurements, model_inputs = case_inputs(case)
    current_hashes = measurements | model_inputs
    if current_hashes.keys() != recorded_hashes.keys():
        raise ValueError("The record does not describe the complete hexamine input set.")
    for filename, digest in current_hashes.items():
        if recorded_hashes[filename] != digest:
            raise ValueError(
                f"{filename}: the bytes differ from the calibration record."
            )
    return recorded_seed


def replay_hexamine(
    case: Path,
    record: CalibrationRecord,
    revision: str,
    *,
    seed: str | None = None,
    verify_checkout: bool = True,
    checkout_root: Path | None = None,
    allow_revision_change: bool = False,
) -> ParameterEstimation:
    """Verify source, provenance, and embedded observations, then replay fit.

    Parameters
    ----------
    case : pathlib.Path
        Hexamine dataset directory.
    record : CalibrationRecord
        Loaded calibration record created by this workflow.
    revision : str
        Expected Git commit hash of the current checkout.
    seed : {'lognormal', 'measured'}, optional
        Optional explicit seed-model assertion. Raises ``ValueError`` if it
        conflicts with the seed model stored in ``record``.
    verify_checkout : bool, optional
        If True (default), verify the Git checkout via ``verify_source`` before
        replaying. Pass False only for isolated temporary-directory fixtures.
    checkout_root : pathlib.Path, optional
        Optional explicit Git root forwarded to ``verify_source``.
    allow_revision_change : bool, optional
        If False (default), require ``record.model.revision == revision``.
        Set True when replaying a published record committed at an earlier
        revision on a clean successor checkout; all data-hash, solver-setting,
        and embedded-observation checks remain enforced.

    Returns
    -------
    ParameterEstimation
        Replayed estimator whose parameters each lie within
        ``REPLAY_SE_FRACTION`` of the recorded standard error.

    Raises
    ------
    ValueError
        If checkout verification, case/model identity, revision (when
        ``allow_revision_change`` is False), seed model, input hashes, solver
        settings, parameter structure, or embedded observations fail
        validation.
    PharmaPy.Records.RerunMismatchError
        If a replayed parameter deviates from its recorded value by more than
        ``REPLAY_SE_FRACTION`` of its recorded standard error.
    """
    if verify_checkout:
        verify_source(revision, root=checkout_root)
    recorded_seed = check_record_inputs(case, record, seed)
    if not allow_revision_change and record.model.revision != revision:
        raise ValueError(
            "Pass the source revision recorded by the hexamine fit "
            f"({record.model.revision}), or pass --allow-revision-change to "
            "replay a published record on a later clean checkout."
        )

    model_settings = None if record.solver is None else record.solver.model_solver
    required_solver = {
        "name": "Assimulo CVode",
        **CVODE_OPTIONS,
        "inventory_rtol": BALANCE_RTOL,
    }
    if model_settings is None or any(
        model_settings.get(key) != value for key, value in required_solver.items()
    ):
        raise ValueError(
            "The record's model solver settings differ from the hexamine workflow."
        )

    param_names = tuple(param.name for param in record.parameters)
    param_flags = tuple(param.optimized for param in record.parameters)
    if param_names != tuple(PARAMETER_UNITS) or param_flags != (True, True, False):
        raise ValueError(
            "The record's parameter names or optimize flags differ from the "
            "hexamine growth-calibration contract."
        )
    if record.parameters[2].seed != FIXED_LOG10_J_REF:
        raise ValueError(
            f"Expected fixed log10_J_ref = {FIXED_LOG10_J_REF}; "
            f"got {record.parameters[2].seed!r}."
        )
    if tuple(record.output_names or ()) != OUTPUT_NAMES:
        raise ValueError(
            f"Record output_names {record.output_names!r} differ from "
            f"expected {OUTPUT_NAMES!r}."
        )

    case_data = load_case(case, recorded_seed)
    _verify_embedded_experiments(record, case_data)
    # rerun takes one absolute tolerance for all parameters, so pass the widest
    # and then hold each parameter to its own.
    estimator = record.rerun(
        partial(predict_run, case_data=case_data),
        rtol=0.0,
        atol=float(replay_tolerances(record).max()),
    )
    check_replayed_parameters(record, estimator.params_convg)
    return estimator


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the hexamine calibration and replay workflow.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed options. ``seed`` defaults to ``None`` so ``--replay`` can
        reject conflicting explicit ``--seed`` values while ``--record``
        defaults to ``'lognormal'``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        choices=SEED_MODELS,
        default=None,
        help="Seed-distribution model ('lognormal' default on --record; checked on --replay)",
    )
    parser.add_argument(
        "--revision", required=True, help="Full source Git revision of this checkout"
    )
    parser.add_argument(
        "--allow-revision-change",
        action="store_true",
        help=(
            "Allow --replay of a published record created on an earlier Git "
            "commit while still enforcing clean checkout, input hashes, and "
            "embedded observation checks."
        ),
    )
    artifacts = parser.add_mutually_exclusive_group(required=True)
    artifacts.add_argument(
        "--record", type=Path, help="Path to write the calibration JSON record"
    )
    artifacts.add_argument(
        "--replay", type=Path, help="Path to an existing calibration JSON record"
    )
    return parser.parse_args(argv)


def build_diagnostics(
    *,
    derivatives: DerivativeCheck,
    refinement: Mapping[str, Mapping[str, float]],
    output_scale: float,
    clamped_indices: Mapping[str, float | None],
    residuals: Mapping[str, Mapping[str, Any]],
    fit: IdentifiabilityReport,
    nucleation_profile: Mapping[str, Any] | None = None,
    design_summary: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble JSON-serializable numerical, residual, and design diagnostics.

    Parameters
    ----------
    derivatives : DerivativeCheck
        Derivative check at the accepted growth parameters.
    refinement : mapping
        Per-run CVode 100x refinement relative changes [-].
    output_scale : float
        Sampled output relative error scale [-] passed to ``get_identifiability``.
    clamped_indices : mapping of str to float or None
        Derivative indices clamped inside ``(0, 1)``, if any.
    residuals : mapping
        Per-run concentration and product-size residual diagnostics.
    fit : IdentifiabilityReport
        Identifiability report for the accepted growth parameters.
    nucleation_profile : mapping, optional
        Output of ``assess_nucleation_limit``, when computed.
    design_summary : mapping, optional
        Output summary of ``design_experiments``, when computed.

    Returns
    -------
    dict
        Plain JSON-serializable diagnostics mapping stored under
        ``model_solver['diagnostics']`` in ``CalibrationRecord``.
    """
    rel_steps = np.asarray(derivatives.rel_step, dtype=float).ravel()  # [-]
    return {
        "stencil_relative_output_changes": {
            run_name: {metric: float(val) for metric, val in metrics.items()}
            for run_name, metrics in refinement.items()
        },
        "reference_stencil_relative_step": {
            name: float(step)
            for name, step in zip(GROWTH_PARAMETER_UNITS, rel_steps)
        },
        "relative_derivative_disagreement": {
            name: (None if not np.isfinite(err) else float(err))
            for name, err in zip(GROWTH_PARAMETER_UNITS, derivatives.relative_error)
        },
        "clamped_derivative_indices": dict(clamped_indices),
        "sampled_output_relative_error_scale": float(output_scale),
        "residuals": {run_name: dict(val) for run_name, val in residuals.items()},
        "residual_variance_multiplier": float(fit.residual_mean_square),
        "numerical_directions_resolved": bool(fit.identifiable),
        "active_bounds": (
            list(fit.active_bounds) if fit.active_bounds is not None else None
        ),
        "precision_assumption": (
            "Local linearization with MSE-scaled independent concentration "
            "(0.0005 kg/kg) and product-size (35 um) uncertainties; serial "
            "autocorrelation in concentration residuals makes true intervals wider."
        ),
        "nucleation_profile": (
            None if nucleation_profile is None else dict(nucleation_profile)
        ),
        "experiment_design": (
            {} if design_summary is None else {k: dict(v) for k, v in design_summary.items()}
        ),
    }


def _format_optional(value: float | None, spec: str) -> str:
    """Format a diagnostic that is None when it could not be computed.

    Parameters
    ----------
    value : float or None
        Diagnostic in any unit.
    spec : str
        Format specification applied to a number.

    Returns
    -------
    str
        Formatted number, or ``"n/a"`` for None.
    """
    return "n/a" if value is None else format(value, spec)


def nucleation_summary(profile: Mapping[str, Any]) -> str:
    """Summarize ``assess_nucleation_limit`` in one printable line.

    Parameters
    ----------
    profile : mapping
        Output of ``assess_nucleation_limit``. The upper ``J_ref`` limit
        [1/m**3/s] is None if the profile has no finite limit on its grid.

    Returns
    -------
    str
        Summary line.
    """
    upper = _format_optional(profile["nominal_95_upper_J_ref_1_m3_s"], ".2e")
    return (
        f"  Joint 3-param identifiable = {profile['joint_identifiable']}, "
        f"unresolved = {profile['joint_unresolved_parameters']}, "
        f"nominal 95% J_ref <= {upper} 1/m^3/s"
    )


def design_summary_lines(design_summary: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Describe the ranked candidates and the limits of the ranking.

    Parameters
    ----------
    design_summary : mapping
        Per-plan summaries from ``design_experiments`` in ranking order. Gain
        and volume ratio [-] are None for a candidate that was not ranked.

    Returns
    -------
    list of str
        One line per candidate, then one on what the ranking resolves.
    """
    lines = []
    for name, info in design_summary.items():
        zone_note = "below" if info["below_metastable_zone"] else "INSIDE"
        volume_ratio = info["predicted_uncertainty_volume_ratio"]  # [-]
        lines.append(
            f"  {name:24s} [{info['status']}]: "
            f"gain = {_format_optional(info['log_information_gain'], '.4f')}, "
            f"vol_ratio = {_format_optional(volume_ratio, '.3f')}, "
            f"peak dC = {info['peak_supersaturation_kg_per_kg']:.4f} kg/kg "
            f"(observed max {OBSERVED_MAX_SUPERSATURATION}), "
            f"undercooling = {info['peak_undercooling_c']:.1f} C ({zone_note} the "
            f"unseeded metastable zone from {METASTABLE_ZONE_LOWER_C:.0f} C)"
        )
    lines.append(
        "  Only the first place is resolved: correlated concentration errors "
        "reorder the others, and size samples add no information on growth."
    )
    return lines


def main(argv: Sequence[str] | None = None) -> None:
    """Run hexamine calibration, profiling, design ranking, or deterministic replay.

    Parameters
    ----------
    argv : sequence of str, optional
        Optional CLI arguments forwarded to ``parse_args``.
    """
    options = parse_args(argv)
    root = verify_source(options.revision)

    if options.replay is not None:
        record = CalibrationRecord.load(options.replay)
        differences = environment_differences(record, environment_identity(root))
        env_note = (
            "environment differs from record" if differences
            else "matching recorded environment"
        )
        print(
            f"Replaying to within {REPLAY_SE_FRACTION} recorded standard errors; "
            f"{env_note}{': ' if differences else ''}{', '.join(differences)}."
        )
        replay_hexamine(
            CASE,
            record,
            options.revision,
            seed=options.seed,
            verify_checkout=False,
            allow_revision_change=options.allow_revision_change,
        )
        rev_note = (
            f"exact revision {options.revision[:7]}"
            if record.model.revision == options.revision
            else f"recorded {record.model.revision[:7]} replayed on {options.revision[:7]}"
        )
        print(
            f"Reproduced the hexamine fit in {options.replay} "
            f"({rev_note}; {env_note})."
        )
        return

    seed_model = "lognormal" if options.seed is None else options.seed
    case_data = load_case(CASE, seed_model)
    print(
        f"Loaded hexamine case ({seed_model} seed); recovered Fig. 4 solubility "
        f"RMSE = {case_data.solubility.rmse_kg_per_kg:.5f} kg/kg."
    )

    estimator, experiments = fit_hexamine(case_data)
    growth_params = np.asarray(estimator.params_convg, dtype=float)  # [log10(m/s), -]
    full_params = np.array(
        [growth_params[0], growth_params[1], FIXED_LOG10_J_REF], dtype=float
    )
    print("Growth fit completed. Checking derivatives and CVode observable refinement.")
    derivatives = estimator.check_derivatives(
        rel_step=CENTRAL_RELATIVE_STEP,
        param_scale=list(GROWTH_PARAM_SCALE),
        bounds=GROWTH_BOUNDS,
    )
    refinement = observable_refinement(derivatives, case_data)
    max_refinement = max(entry["max"] for entry in refinement.values())  # [-]
    output_scale = max(max_refinement, float(np.finfo(float).eps))  # [-]
    bounded_rtol, clamped = _sanitize_jacobian_rtol(derivatives.relative_error)
    fit = estimator.get_identifiability(
        include_mse=True,
        output_rtol=output_scale,
        jacobian_rtol=bounded_rtol,
        param_scale=list(GROWTH_PARAM_SCALE),
    )

    print("Fit termination:", fit.convergence["message"])
    for name, estimate, err, units, disagreement in zip(
        fit.parameter_names,
        growth_params,
        fit.standard_errors,
        GROWTH_PARAMETER_UNITS.values(),
        derivatives.relative_error,
    ):
        print(
            f"  {name}: {estimate:.6g} [{units}], conditional SE {err:.3g}, "
            f"relative derivative disagreement {disagreement:.3g}"
        )
    print(
        f"  G_ref = {10.0 ** growth_params[0]:.3e} m/s "
        f"({LITERATURE_GROWTH_REF / (10.0 ** growth_params[0]):.1f}x slower than literature)"
    )
    print(
        f"  identifiable = {fit.identifiable}, correlation = {fit.correlation[0, 1]:.3f}, "
        f"residual mean square = {fit.residual_mean_square:.3f}"
    )
    print("  CVode 100x refinement max relative change (reference stencil):", refinement)

    residuals: dict[str, dict[str, Any]] = {}
    for name in ALL_RUNS:
        run = case_data.runs[name]
        times_s = run.concentration.x  # [s]
        ratio_pred, size_pred, count_ratio, peak_dc = simulate_profile(
            case_data,
            seeding_c=run.seeding_c,
            seed_mass=run.seed_mass,
            ramp_start_min=run.ramp_start_min,
            cooling_rate_c_min=run.cooling_rate_c_min,
            params=full_params,
            times=times_s,
            seed_kind=run.seed_kind,
            label=f"run {name}",
        )
        conc_metrics = measurement_diagnostics(run.concentration, ratio_pred)
        size_metrics = measurement_diagnostics(run.size, size_pred)
        role = "fit (sieved)" if name in FIT_RUNS else "holdout (milled)"
        residuals[name] = {
            "role": role,
            "concentration": conc_metrics,
            "size": size_metrics,
            "predicted_product_um": float(size_pred[-1]),
            "measured_product_um": float(run.measured_product_um),
            "final_crystal_count_ratio": float(count_ratio[-1]),
            "peak_supersaturation_kg_per_kg": float(peak_dc),
        }
        print(
            f"  Run {name} ({role}): conc RMSE {conc_metrics['rmse']:.4f} kg/kg "
            f"(lag-1 r = {conc_metrics['adjacent_residual_correlation']:.2f}, "
            f"sign changes = {conc_metrics['sign_changes']}), "
            f"product {size_pred[-1]:.0f} vs {run.measured_product_um:.1f} um"
        )

    print("Assessing joint 3-parameter nucleation identifiability and profile bound.")
    nucleation_profile = assess_nucleation_limit(case_data)
    print(nucleation_summary(nucleation_profile))

    design_summary: dict[str, dict[str, Any]] = {}
    if fit.identifiable and not fit.active_bounds:
        _, design_summary = design_experiments(fit, case_data)
        print("D-optimal candidate ranking (2-parameter growth kinetics, independent-error forecast):")
        print("\n".join(design_summary_lines(design_summary)))
    else:
        print("Candidate experiment ranking requires an identifiable interior growth fit.")

    diagnostics = build_diagnostics(
        derivatives=derivatives,
        refinement=refinement,
        output_scale=output_scale,
        clamped_indices=clamped,
        residuals=residuals,
        fit=fit,
        nucleation_profile=nucleation_profile,
        design_summary=design_summary,
    )
    record = capture_record(
        case_data,
        options.revision,
        experiments,
        estimator,
        diagnostics,
        environment_identity(root),
    )
    record.save(options.record)
    print(f"Wrote calibration record to {options.record}.")


if __name__ == "__main__":
    main()
