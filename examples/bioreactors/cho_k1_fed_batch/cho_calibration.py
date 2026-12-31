"""WP3.3 (#362) CHO-K1 fed-batch calibration, identifiability, and replay workflow.

Calibrates an unstructured CHO-K1 fed-batch macro-kinetic model on the
license-clean Uhlendorff et al. (2026) Zenodo dataset (DOI
``10.5281/zenodo.20829178``, CC BY 4.0) using PharmaPy's native interfaces:

- ``PharmaPy.Bioreactors`` (``build_bioreactor``, ``read_observations``,
  ``predict_measurements``, ``sampling_times``) with schema-3
  ``configured-kinetics`` + ``working-volume``;
- ``PharmaPy.ParamEstim.ParameterEstimation`` (``optimize_fn``,
  ``check_derivatives``, ``get_identifiability``, ``profile_parameter``);
- ``PharmaPy.Records.CalibrationRecord`` (``from_estimation``, ``save``,
  ``load``, ``check_rerun``).

Run ``python examples/bioreactors/cho_k1_fed_batch/cho_calibration.py --help``
for CLI commands.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from copy import deepcopy
import csv
from dataclasses import dataclass
from functools import partial
import hashlib
from importlib.metadata import version as pkg_version
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np
from scipy.optimize import Bounds

from PharmaPy.Bioreactors import (
    build_bioreactor,
    predict_measurements,
    read_observations,
    sampling_times,
)
from PharmaPy.ParamEstim import (
    DerivativeCheck,
    Experiment,
    Measurement,
    ParameterEstimation,
)
from PharmaPy.Records import (
    CalibrationRecord,
    DataSource,
    ModelRevision,
    RerunMismatchError,
    Transformation,
)
from PharmaPy.StatsModule import IdentifiabilityReport, ParameterProfile

if __package__:
    from .extract_zenodo_subset import (
        UPSTREAM_DOI,
        UPSTREAM_LICENSE,
        lf_sha256_bytes,
        verify_curated_data,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from extract_zenodo_subset import (  # type: ignore[no-redef]
        UPSTREAM_DOI,
        UPSTREAM_LICENSE,
        lf_sha256_bytes,
        verify_curated_data,
    )


EXAMPLE_DIR = Path(__file__).resolve().parent
DATA_DIR = EXAMPLE_DIR / "data"
INPUTS_DIR = EXAMPLE_DIR / "inputs"
RECORDS_DIR = EXAMPLE_DIR / "records"
DEFAULT_RECORD_PATH = RECORDS_DIR / "cho_k1_calibration.json"

CASE_ID = "cho_k1_tcx6d_fed_batch_uhlendorff_2026"
MODEL_NAME = "examples.bioreactors.cho_k1_fed_batch.cho_calibration:predict_cho_run"
SHARING_STATEMENT = (
    f"{UPSTREAM_LICENSE} (Uhlendorff et al., 2026, Zenodo DOI {UPSTREAM_DOI}, "
    "https://creativecommons.org/licenses/by/4.0/)"
)

# Exact physical conversions and molar masses (IUPAC 2021 standard atomic weights).
SECONDS_PER_HOUR = 3600.0  # [s/h], exact time conversion
MW_GLUCOSE_G_MOL = 180.156  # [g/mol], anhydrous D-glucose C6H12O6
MW_LACTATE_G_MOL = 90.078  # [g/mol], lactic acid C3H6O3
MW_AMMONIUM_G_MOL = 18.039  # [g/mol], ammonium ion NH4+
MW_WATER_G_MOL = 18.015  # [g/mol], water H2O
# Formal cell bookkeeping scale: 1 formal g/L = 10^6 cells/mL = 10^9 cells/L
# with formal mw = 1.0 g/mol in inputs/thermo.json.
CELL_BOOKKEEPING_SCALE_LABEL = "1 formal g/L = 10^6 cells/mL (10^9 cells/L)"
AMMONIUM_G_PER_MMOL = MW_AMMONIUM_G_MOL / 1000.0  # [g/mmol], exact unit conversion

# Homogeneous TCX6D fed-batch run selection audited in data/provenance.json.
CALIBRATION_RUNS: tuple[str, ...] = ("EXP012_R01", "EXP012_R02")
HOLDOUT_RUNS: tuple[str, ...] = ("EXP011_R01",)
ALL_EXTRACTED_RUNS: tuple[str, ...] = (
    "EXP010_R01",
    "EXP010_R02",
    "EXP011_R01",
    "EXP012_R01",
    "EXP012_R02",
)
# Clean parallel replicate pair sharing the TCX6D calibration medium.
REPLICATE_PAIRS_TCX6D: tuple[tuple[str, str], ...] = (("EXP012_R01", "EXP012_R02"),)
REPLICATE_PAIRS_TC42: tuple[tuple[str, str], ...] = (("EXP010_R01", "EXP010_R02"),)

# Measurement field order and CSV column mapping.
FIELD_NAMES: tuple[str, ...] = (
    "viable_cells",
    "dead_cells",
    "glucose",
    "lactate",
    "ammonium",
)
FIELD_TO_CSV_COLUMN: dict[str, str] = {
    "viable_cells": "vcd_million_per_ml",
    "dead_cells": "dead_million_per_ml",
    "glucose": "glucose_g_l",
    "lactate": "lactate_g_l",
    "ammonium": "ammonium_mmol_l",
}
FIELD_BASES: dict[str, str] = {
    "viable_cells": f"concentration ({CELL_BOOKKEEPING_SCALE_LABEL}; viable cells)",
    "dead_cells": f"concentration ({CELL_BOOKKEEPING_SCALE_LABEL}; dead cells)",
    "glucose": "concentration (D-glucose)",
    "lactate": "concentration (L-lactate)",
    "ammonium": "concentration (ammonium ion)",
}

# Full 11-parameter CHO-K1 unstructured kinetic vector in log10 space.
# Kinetic structure follows large-scale CHO fed-batch Monod/inhibition modeling
# (Xing, Z., Bishop, N., Leister, K., & Li, Z. J., Biotechnology Progress, 2010,
# 26(1), 208-219, DOI 10.1002/btpr.284, PubMed 19834967) and the hybridoma
# unstructured kinetic-structure precedent of Jang, J.-D., & Barford, J. P.
# (Biochemical Engineering Journal, 2000, 4(2), 153-168,
# DOI 10.1016/S1369-703X(99)00041-8; hybridoma structure precedent only, NOT a
# CHO-K1 numerical parameter source).
# Primary-literature reference values from Xing et al. (2010) on their 5000 L
# CHO process (mu_max ~ 0.029 1/h, K_glc = 0.56 mM ~ 0.101 g/L,
# K_I,lac = 57.7 mM ~ 5.20 g/L, K_I,amm = 4.7 mM) provide order-of-magnitude
# context across CHO cell lines/media; all fixed parameter values and all
# optimization bounds below are explicitly labeled modeling/design assumptions.
# Parameter order is fixed across screening, fitting, replay, and MBDoE.
ALL_PARAMETER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "log10_mu_max",
        "path": ("rates", "mu_max"),
        "unit": "log10(1/h)",
        "linear_unit": "1/h",
        "seed": float(np.log10(0.045)),  # [log10(1/h)], ~15.4 h CHO doubling time (design seed)
        "lower": float(np.log10(0.01)),  # [log10(1/h)], slow mammalian growth bound (design assumption)
        "upper": float(np.log10(0.15)),  # [log10(1/h)], CHO-K1 physiological ceiling (design assumption)
        "core_optimized": True,
        "provenance_class": "fitted_core_parameter",
        "source": (
            "Fitted in core calibration. Bounds [0.01, 0.15] 1/h are physiological "
            "CHO-K1 design bounds (cf. Xing et al., Biotechnol. Prog. 2010, 26(1), "
            "208-219, DOI 10.1002/btpr.284, mu_max ~ 0.029 1/h on a different CHO line)."
        ),
    },
    {
        "name": "log10_K_S",
        "path": ("affinities", "K_S"),
        "unit": "log10(g/L)",
        "linear_unit": "g/L",
        "seed": float(np.log10(0.18)),  # [log10(g/L)], 1.0 mmol/L D-glucose (modeling assumption)
        "lower": float(np.log10(0.02)),  # [log10(g/L)], 0.11 mM lower Monod bound (design assumption)
        "upper": float(np.log10(2.0)),  # [log10(g/L)], 11.1 mM upper Monod bound (design assumption)
        "core_optimized": False,
        "provenance_class": "modeling_assumption",
        "source": (
            "Modeling assumption (fixed in core fit because glucose depletes "
            "rapidly under ~14.6 h sampling): K_S = 0.18 g/L (~1.0 mmol/L D-glucose; "
            "order-of-magnitude prior, cf. Xing et al. 2010 K_glc = 0.56 mM ~ 0.101 g/L)."
        ),
    },
    {
        "name": "log10_K_iL",
        "path": ("affinities", "K_iL"),
        "unit": "log10(g/L)",
        "linear_unit": "g/L",
        "seed": float(np.log10(10.0)),  # [log10(g/L)], ~111 mM lactate inhibition (design seed)
        "lower": float(np.log10(1.0)),  # [log10(g/L)], strong inhibition bound (design assumption)
        "upper": float(np.log10(80.0)),  # [log10(g/L)], weak inhibition bound (design assumption)
        "core_optimized": True,
        "provenance_class": "fitted_core_parameter",
        "source": (
            "Fitted in core calibration. Bounds [1.0, 80.0] g/L are wide positive "
            "design bounds (cf. Xing et al. 2010 K_I,lac = 57.7 mM ~ 5.20 g/L; "
            "Jang & Barford 2000 hybridoma inhibition-form precedent)."
        ),
    },
    {
        "name": "log10_K_iA",
        "path": ("affinities", "K_iA"),
        "unit": "log10(mmol/L)",
        "linear_unit": "mmol/L",
        "seed": float(np.log10(15.0)),  # [log10(mmol/L)], modeling assumption (weak/moderate inhibition)
        "lower": float(np.log10(1.0)),  # [log10(mmol/L)], design assumption
        "upper": float(np.log10(100.0)),  # [log10(mmol/L)], design assumption
        "core_optimized": False,
        "provenance_class": "modeling_assumption",
        "source": (
            "Modeling assumption (fixed in core fit because ammonium co-accumulates "
            "with lactate, collinearity ~304 with K_iL): K_iA = 15.0 mmol/L "
            "(order-of-magnitude prior; cf. Xing et al. 2010 K_I,amm = 4.7 mM on a "
            "different CHO process)."
        ),
    },
    {
        "name": "log10_k_d0",
        "path": ("rates", "k_d0"),
        "unit": "log10(1/h)",
        "linear_unit": "1/h",
        "seed": float(np.log10(0.0008)),  # [log10(1/h)], ~0.019 1/day basal death (modeling assumption)
        "lower": float(np.log10(1.0e-4)),  # [log10(1/h)], design assumption
        "upper": float(np.log10(0.02)),  # [log10(1/h)], design assumption
        "core_optimized": False,
        "provenance_class": "modeling_assumption",
        "source": (
            "Modeling assumption (fixed in core fit because exponential-phase "
            "viability stays ~96%, driving unfixed log10_k_d0 onto its lower bound): "
            "k_d0 = 0.0008 1/h (~0.019 1/day nutrient-replete basal death)."
        ),
    },
    {
        "name": "log10_k_dS",
        "path": ("rates", "k_dS"),
        "unit": "log10(1/h)",
        "linear_unit": "1/h",
        "seed": float(np.log10(0.020)),  # [log10(1/h)], starvation death rate (design seed)
        "lower": float(np.log10(0.002)),  # [log10(1/h)], design assumption
        "upper": float(np.log10(0.15)),  # [log10(1/h)], design assumption
        "core_optimized": True,
        "provenance_class": "fitted_core_parameter",
        "source": (
            "Fitted in core calibration. Bounds [0.002, 0.15] 1/h are wide positive "
            "design bounds for post-depletion starvation death."
        ),
    },
    {
        "name": "log10_Y_XS",
        "path": ("yields", "Y_XS"),
        "unit": "log10((10^6 cells/mL)/(g/L))",
        "linear_unit": "(10^6 cells/mL)/(g/L)",
        "seed": float(np.log10(1.35)),  # [log10((10^6 cells/mL)/(g/L))], design seed
        "lower": float(np.log10(0.25)),  # [log10((10^6 cells/mL)/(g/L))], design assumption
        "upper": float(np.log10(5.0)),  # [log10((10^6 cells/mL)/(g/L))], design assumption
        "core_optimized": True,
        "provenance_class": "fitted_core_parameter",
        "source": (
            "Fitted in core calibration. Bounds [0.25, 5.0] (10^6 cells/mL)/(g/L) "
            "are mammalian CHO cell-yield design bounds."
        ),
    },
    {
        "name": "log10_m_S",
        "path": ("maintenance", "m_S"),
        "unit": "log10(g/(10^9 cells h))",
        "linear_unit": "g/(10^9 cells h)",
        "seed": float(np.log10(0.015)),  # [log10(g/(10^9 cells h))], modeling assumption
        "lower": float(np.log10(1.0e-4)),  # [log10(g/(10^9 cells h))], design assumption
        "upper": float(np.log10(0.20)),  # [log10(g/(10^9 cells h))], design assumption
        "core_optimized": False,
        "provenance_class": "modeling_assumption",
        "source": (
            "Modeling assumption (fixed in core fit due to collinearity ~33 with "
            "Y_XS and K_S): m_S = 0.015 g/(10^9 cells h) glucose maintenance prior."
        ),
    },
    {
        "name": "log10_Y_LS",
        "path": ("yields", "Y_LS"),
        "unit": "log10(g/g)",
        "linear_unit": "g/g",
        "seed": float(np.log10(0.70)),  # [log10(g/g)], design seed
        "lower": float(np.log10(0.15)),  # [log10(g/g)], design assumption
        "upper": float(np.log10(1.20)),  # [log10(g/g)], lumped glucose + amino-acid yield bound
        "core_optimized": True,
        "provenance_class": "fitted_core_parameter",
        "source": (
            "Fitted in core calibration (fitted value ~0.6935 g/g). Pure "
            "homofermentative glycolysis stoichiometry is 2*MW_lactate/MW_glucose "
            "= 1.000 g/g; upper design bound 1.20 g/g accommodates minor lumped "
            "lactate overflow from unmeasured amino-acid catabolism projected onto q_S."
        ),
    },
    {
        "name": "log10_Y_AX",
        "path": ("yields", "Y_AX"),
        "unit": "log10(mmol/10^9 cells)",
        "linear_unit": "mmol/10^9 cells",
        "seed": float(np.log10(0.72)),  # [log10(mmol/10^9 cells)], design seed
        "lower": float(np.log10(0.10)),  # [log10(mmol/10^9 cells)], design assumption
        "upper": float(np.log10(4.0)),  # [log10(mmol/10^9 cells)], design assumption
        "core_optimized": True,
        "provenance_class": "fitted_core_parameter",
        "source": (
            "Fitted in core calibration. Bounds [0.10, 4.0] mmol/(10^9 cells) are "
            "design bounds for lumped growth-associated ammonium release from "
            "unmeasured L-glutamine metabolism."
        ),
    },
    {
        "name": "log10_m_A",
        "path": ("maintenance", "m_A"),
        "unit": "log10(mmol/(10^9 cells h))",
        "linear_unit": "mmol/(10^9 cells h)",
        "seed": float(np.log10(0.010)),  # [log10(mmol/(10^9 cells h))], modeling assumption
        "lower": float(np.log10(1.0e-4)),  # [log10(mmol/(10^9 cells h))], design assumption
        "upper": float(np.log10(0.15)),  # [log10(mmol/(10^9 cells h))], design assumption
        "core_optimized": False,
        "provenance_class": "modeling_assumption",
        "source": (
            "Modeling assumption (fixed in core fit due to collinearity with Y_AX): "
            "m_A = 0.010 mmol/(10^9 cells h) basal non-growth ammonium release "
            "representing unmeasured L-glutamine maintenance/deamination."
        ),
    },
)

ALL_PARAMETER_NAMES: tuple[str, ...] = tuple(spec["name"] for spec in ALL_PARAMETER_SPECS)
ALL_PARAMETER_SCHEMA3_PATHS: tuple[str, ...] = tuple(
    ".".join(spec["path"]) for spec in ALL_PARAMETER_SPECS
)
ALL_PARAMETER_UNITS: dict[str, str] = {
    spec["name"]: spec["unit"] for spec in ALL_PARAMETER_SPECS
}
ALL_PARAMETER_SEEDS: np.ndarray = np.array(
    [spec["seed"] for spec in ALL_PARAMETER_SPECS], dtype=float
)  # [log10 parameter units]
ALL_PARAMETER_LOWER: np.ndarray = np.array(
    [spec["lower"] for spec in ALL_PARAMETER_SPECS], dtype=float
)  # [log10 parameter units]
ALL_PARAMETER_UPPER: np.ndarray = np.array(
    [spec["upper"] for spec in ALL_PARAMETER_SPECS], dtype=float
)  # [log10 parameter units]
CORE_OPTIMIZE_FLAGS: tuple[bool, ...] = tuple(
    bool(spec["core_optimized"]) for spec in ALL_PARAMETER_SPECS
)
CORE_PARAMETER_NAMES: tuple[str, ...] = tuple(
    spec["name"] for spec in ALL_PARAMETER_SPECS if spec["core_optimized"]
)
CORE_PARAMETER_UNITS: dict[str, str] = {
    spec["name"]: spec["unit"]
    for spec in ALL_PARAMETER_SPECS
    if spec["core_optimized"]
}
CORE_LOWER_BOUNDS: np.ndarray = np.array(
    [spec["lower"] for spec in ALL_PARAMETER_SPECS if spec["core_optimized"]],
    dtype=float,
)  # [log10 parameter units]
CORE_UPPER_BOUNDS: np.ndarray = np.array(
    [spec["upper"] for spec in ALL_PARAMETER_SPECS if spec["core_optimized"]],
    dtype=float,
)  # [log10 parameter units]
CORE_BOUNDS = Bounds(CORE_LOWER_BOUNDS, CORE_UPPER_BOUNDS)

# Structural starvation-death switching constant held fixed in mechanism_template.json
# (modeling assumption placed near the empirical glucose depletion transition;
# not attributed to Xing et al. 2010, which models metabolite-induced cell death).
FIXED_K_DS_G_L = 0.20  # [g/L]

# Empirical glucose censoring floor [g/L] (design assumption): the companion
# descriptor (Uhlendorff et al., 2026, 10.20944/preprints202611.0377.v1) notes
# blank offline metabolite cells represent concentrations below detection /
# quantification limit without publishing an exact numeric LOD. Set to 0.10 g/L
# just below the lowest positive finite glucose reading in the curated fed-batch
# dataset (0.1065 g/L in EXP011_R01).
EMPIRICAL_GLUCOSE_CENSOR_FLOOR_G_L = 0.10  # [g/L]

# Working and 100x-refined numerical solver tolerances (design assumptions:
# reactor species inventories are 1e-5 to 4e-3 kg in a ~0.55 L vessel;
# atol = 1e-12 kg keeps 100x tolerance-refinement drift <= 7.2e-8, giving
# >14x margin below StatsModule's certified SVD rank floor at cond ~ 98).
WORKING_RTOL = 1.0e-8  # [-], working relative ODE integration tolerance
WORKING_ATOL = 1.0e-12  # [native state units: kg, m3], working absolute tolerance
REFINEMENT_FACTOR = 100.0  # [-], 100x tolerance-refinement audit factor
REFINED_RTOL = WORKING_RTOL / REFINEMENT_FACTOR  # [-], 1e-10
REFINED_ATOL = WORKING_ATOL / REFINEMENT_FACTOR  # [native state units], 1e-14
# Default Assimulo maximum step [h] when mechanism_template omits maximum_step.
DEFAULT_ASSIMULO_MAX_STEP_H = 2.0  # [h]
# Forward finite-difference step matched to sqrt(WORKING_RTOL) in log10 space
# (typical parameter scale = 1.0 decade); central-difference reference step
# matched to WORKING_RTOL**(1/3) per Nocedal & Wright (2006) Sec. 8.1.
FD_FORWARD_STEP = float(np.sqrt(WORKING_RTOL))  # [log10 units], 1.0e-4
FD_CENTRAL_REL_STEP = float(WORKING_RTOL ** (1.0 / 3.0))  # [-], ~2.154e-3
PARAM_SCALE_DECADE = 1.0  # [log10 units], uniform 1-decade scaling in log10 space
MAX_OPTIMIZER_NFEV = 60  # [-], trust-region reflective evaluation budget
# Optimizer tolerances matched directly to the forward-FD step (1e-4) while
# remaining >75x tighter than the smallest parameter SE (0.0078 on log10_Y_LS)
# and >1000x tighter than SE(log10_K_iL) = 0.1107; verified to agree with 1e-7
# tolerances to 1.01e-3 * SE and identical 9-digit objective (173.353619).
OPTIMIZER_FTOL = 1.0e-4  # [-], objective change stopping tolerance
OPTIMIZER_XTOL = 1.0e-4  # [-], parameter step stopping tolerance
OPTIMIZER_GTOL = 1.0e-4  # [-], gradient norm stopping tolerance
# Replay tolerance defaults (design choices tightly bounding numerical replay
# drift well below parameter SEs ~1e-2 log10 units).
REPLAY_DEFAULT_RTOL = 1.0e-4  # [-]
REPLAY_DEFAULT_ATOL = 1.0e-5  # [log10 units]
# Replay tolerance expressed as a fraction of the recorded conditional SE
# (design choice: 1% of SE bounds numerical replay drift well below statistical uncertainty).
REPLAY_SE_FRACTION = 0.01  # [-]
# Multi-start agreement threshold in units of conditional SE (design choice matching replay).
MULTISTART_MAX_SE_SPREAD = 0.01  # [-]
# Interior safety margins [log10 units] keeping perturbed seeds and profile
# grids strictly inside CORE_BOUNDS (design assumptions).
MULTISTART_BOUND_MARGIN = 0.05  # [log10 units]
PROFILE_BOUND_MARGIN = 1.0e-3  # [log10 units]
# Profile-likelihood scan defaults (design assumptions: 7 points over +/-3 SE
# bracket the 95% chi-square(1) threshold with minimal refit cost).
PROFILE_DEFAULT_GRID_POINTS = 7  # [-]
PROFILE_DEFAULT_SPAN_SE = 3.0  # [-]
PROFILE_CONFIDENCE_LEVEL = 0.95  # [-]
# Upper cap for jacobian_rtol passed into StatsModule.get_identifiability (strictly < 1).
MAX_VALID_JACOBIAN_RTOL = 0.99  # [-]
# Bounded screening pass constants for the full 11-parameter identifiability check
# (design choice: modest evaluation budget and coarse tolerances suffice to reveal
# rank deficiency, active bounds, and collinearity before fixing 5 parameters).
SCREENING_MAX_NFEV = 15  # [-]
SCREENING_TOL = 1.0e-4  # [-]
SCREENING_JACOBIAN_RTOL = 1.0e-3  # [-]
# Floating-point tolerances for timestamp and record-bounds verification.
TIMESTAMP_MATCH_ATOL_H = 1.0e-9  # [h]
RECORD_BOUNDS_ATOL = 1.0e-12  # [log10 units]
_GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")

# Three dispersed interior multi-start seeds in log10 space for the 6 core parameters
# (nominal seed, low-shifted seed, high-shifted seed, all strictly interior to CORE_BOUNDS).
MULTISTART_CORE_OFFSETS: dict[str, tuple[float, ...]] = {
    "nominal": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "low_shifted": (-0.12, -0.25, -0.15, -0.12, -0.10, -0.15),
    "high_shifted": (0.12, 0.25, 0.15, 0.12, 0.08, 0.15),
}


@dataclass(frozen=True)
class ChoRunData:
    """Curated offline observations, technical SEMs, and recipe for one physical reactor.

    Attributes
    ----------
    run_id : str
        Reactor identifier (e.g. ``'EXP012_R01'``).
    times_h : numpy.ndarray
        Offline sampling timestamps [h], shape ``(n_rows,)``.
    values : dict of str to numpy.ndarray
        Per-channel arrays in declared assay units (``NaN`` preserved for BLOD).
    vcd_sem : numpy.ndarray
        Countstar BioTech VCD technical standard error of the mean [10^6 cells/mL].
    tcd_sem : numpy.ndarray
        Countstar BioTech TCD technical standard error of the mean [10^6 cells/mL].
    recipe : dict
        Extracted initial state, operating parameters, piecewise events, and
        volume-closure audit from ``data/recipes_extracted.json``.
    """

    run_id: str
    times_h: np.ndarray
    values: dict[str, np.ndarray]
    vcd_sem: np.ndarray
    tcd_sem: np.ndarray
    recipe: dict[str, Any]


@dataclass(frozen=True)
class EmpiricalNoiseSummary:
    """Pooled biological replicate standard deviations and analyzer technical SEMs.

    Attributes
    ----------
    sigma_bio : dict of str to float
        Per-channel pooled biological replicate SD [assay unit] derived from
        matched timestamps of parallel reactors ``R01`` and ``R02``.
    pair_counts : dict of str to int
        Number of matched finite timestamp pairs ``N_c`` per channel [-].
    heteroscedasticity_corr : dict of str to float
        Pearson correlation ``corr(|y_R01 - y_R02|, mean)`` [-] per channel.
    countstar_vcd_sem_median : float
        Median Countstar BioTech VCD technical SEM [10^6 cells/mL] across the pooled pairs.
    countstar_vcd_sem_mean : float
        Mean Countstar BioTech VCD technical SEM [10^6 cells/mL] across the pooled pairs.
    countstar_tcd_sem_median : float
        Median Countstar BioTech TCD technical SEM [10^6 cells/mL] across the pooled pairs.
    countstar_tcd_sem_mean : float
        Mean Countstar BioTech TCD technical SEM [10^6 cells/mL] across the pooled pairs.
    pairs : tuple of tuple of str
        Parallel reactor pairs used in the variance pool.
    """

    sigma_bio: dict[str, float]
    pair_counts: dict[str, int]
    heteroscedasticity_corr: dict[str, float]
    countstar_vcd_sem_median: float
    countstar_vcd_sem_mean: float
    countstar_tcd_sem_median: float
    countstar_tcd_sem_mean: float
    pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ChoCaseData:
    """Loaded, hash-verified CHO-K1 fed-batch dataset, templates, and noise model.

    Attributes
    ----------
    example_dir : pathlib.Path
        Root directory of the CHO-K1 example.
    thermo_path : pathlib.Path
        Path to ``inputs/thermo.json``.
    mechanism_template : dict
        Parsed schema-3 ``inputs/mechanism_template.json``.
    declaration : dict
        Parsed ``data/observations_declaration.json``.
    provenance : dict
        Parsed ``data/provenance.json``.
    runs : dict of str to ChoRunData
        All curated fed-batch runs keyed by ``run_id``.
    noise_tcx6d : EmpiricalNoiseSummary
        Empirical biological noise summary pooled from TCX6D ``EXP012`` replicates.
    noise_tc42 : EmpiricalNoiseSummary
        Empirical biological noise summary pooled from TC-42 ``EXP010`` replicates.
    curated_sha256 : dict of str to str
        Verified LF-normalized SHA-256 digests of ``data/`` files.
    input_sha256 : dict of str to str
        LF-normalized SHA-256 digests of ``inputs/`` files.
    """

    example_dir: Path
    thermo_path: Path
    mechanism_template: dict[str, Any]
    declaration: dict[str, Any]
    provenance: dict[str, Any]
    runs: dict[str, ChoRunData]
    noise_tcx6d: EmpiricalNoiseSummary
    noise_tc42: EmpiricalNoiseSummary
    curated_sha256: dict[str, str]
    input_sha256: dict[str, str]


def _parse_optional_float(text: str) -> float:
    """Parse a CSV numeric string, mapping empty strings to ``np.nan``.

    Parameters
    ----------
    text : str
        CSV cell text.

    Returns
    -------
    float
        Parsed floating-point value or ``np.nan`` if blank.
    """
    stripped = text.strip()
    if stripped == "":
        return float("nan")
    return float(stripped)


def compute_empirical_noise(
    runs: Mapping[str, ChoRunData],
    pairs: Sequence[tuple[str, str]],
) -> EmpiricalNoiseSummary:
    """Compute per-channel pooled biological replicate SD from parallel reactor pairs.

    Uses the unbiased paired-replicate estimator
    ``sigma_bio_c^2 = (1 / (2 * N_c)) * sum_k (y_R01,c(t_k) - y_R02,c(t_k))^2``
    over matched finite timestamps (excluding ``NaN`` entries without zero-filling).

    Parameters
    ----------
    runs : mapping of str to ChoRunData
        Loaded reactor tables keyed by ``run_id``.
    pairs : sequence of (str, str)
        Clean parallel reactor pairs ``(r01_id, r02_id)``.

    Returns
    -------
    EmpiricalNoiseSummary
        Pooled per-channel biological SDs, pair counts, heteroscedasticity
        correlations, and Countstar BioTech VCD/TCD technical SEM summaries.

    Raises
    ------
    ValueError
        If ``pairs`` is empty, timestamps do not match, any channel has zero
        finite matched pairs, or any pooled variance is non-positive/non-finite.

    Notes
    -----
    1. **Same-run variance pooling:** For TCX6D calibration, the parallel pair
       ``(EXP012_R01, EXP012_R02)`` supplies both the empirical noise estimates
       and the calibration observations because ``EXP011_R02`` was contaminated
       and ``EXP010`` used a different basal medium (TC-42).
    2. **Inclusion of ``t = 0 h``:** Matched finite inoculation readings at
       ``t = 0 h`` are included in the biological replicate variance pool
       (``viable_cells``, ``dead_cells``, ``glucose``; ``lactate`` and
       ``ammonium`` are blank/``NaN`` at ``t = 0 h`` and therefore excluded
       automatically). Excluding ``t = 0 h`` shifts the pooled SDs by at most
       ~3% (``viable_cells`` 0.1991 vs 0.2056, ``dead_cells`` 0.3647 vs 0.3766,
       ``glucose`` 0.2272 vs 0.2226).
    3. **Small glucose sample count:** Only ``N_pairs = 7`` finite matched
       glucose pairs exist before post-depletion censoring (``0-91 h``), giving
       wider chi-square sampling uncertainty on ``sigma_bio['glucose']`` than on
       the 15-16 pair channels.
    4. **Objective convention:** ``ParameterEstimation`` / SciPy ``least_squares``
       minimizes ``0.5 * sum_i ((y_pred,i - y_obs,i) / sigma_i)^2``, so the
       reported residual mean square satisfies ``s^2 = 2 * objective / dof``.
    5. **Initial-condition BLOD assumption:** Raw ``.xlsx`` leaves ``t = 0 h``
       lactate and ammonium blank (below detection/quantification limit); the
       ODE initial conditions explicitly assume ``L(0) = 0 g/L`` and
       ``A(0) = 0 mmol/L``.
    """
    if not pairs:
        raise ValueError("At least one parallel reactor pair is required for empirical noise.")

    squared_diffs: dict[str, list[np.ndarray]] = {ch: [] for ch in FIELD_NAMES}
    abs_diffs: dict[str, list[np.ndarray]] = {ch: [] for ch in FIELD_NAMES}
    pair_means: dict[str, list[np.ndarray]] = {ch: [] for ch in FIELD_NAMES}
    vcd_sems: list[np.ndarray] = []
    tcd_sems: list[np.ndarray] = []

    for r1_id, r2_id in pairs:
        if r1_id not in runs or r2_id not in runs:
            raise ValueError(f"Replicate pair ({r1_id!r}, {r2_id!r}) missing from loaded runs.")
        run1, run2 = runs[r1_id], runs[r2_id]
        if run1.times_h.shape != run2.times_h.shape or not np.allclose(
            run1.times_h, run2.times_h, rtol=0.0, atol=TIMESTAMP_MATCH_ATOL_H
        ):
            raise ValueError(
                f"Replicate pair ({r1_id}, {r2_id}) has mismatched sampling timestamps."
            )
        vcd_sems.extend((run1.vcd_sem, run2.vcd_sem))
        tcd_sems.extend((run1.tcd_sem, run2.tcd_sem))
        for channel in FIELD_NAMES:
            y1 = run1.values[channel]  # [channel unit]
            y2 = run2.values[channel]  # [channel unit]
            finite_mask = np.isfinite(y1) & np.isfinite(y2)
            if finite_mask.any():
                diff = y1[finite_mask] - y2[finite_mask]  # [channel unit]
                squared_diffs[channel].append(diff ** 2)
                abs_diffs[channel].append(np.abs(diff))
                pair_means[channel].append(0.5 * (y1[finite_mask] + y2[finite_mask]))

    sigma_bio: dict[str, float] = {}
    pair_counts: dict[str, int] = {}
    hetero_corr: dict[str, float] = {}
    for channel in FIELD_NAMES:
        if not squared_diffs[channel]:
            raise ValueError(
                f"Channel {channel!r} has zero matched finite replicate pairs."
            )
        sq_all = np.concatenate(squared_diffs[channel])  # [channel unit**2]
        ad_all = np.concatenate(abs_diffs[channel])  # [channel unit]
        mn_all = np.concatenate(pair_means[channel])  # [channel unit]
        variance = float(np.mean(sq_all) / 2.0)  # [channel unit**2]
        if not np.isfinite(variance) or variance <= 0.0:
            raise ValueError(
                f"Channel {channel!r} pooled biological variance must be finite "
                f"and positive; got {variance!r}."
            )
        sigma_bio[channel] = float(np.sqrt(variance))  # [channel unit]
        pair_counts[channel] = int(sq_all.size)  # [-]
        if sq_all.size > 2 and np.std(ad_all) > 0.0 and np.std(mn_all) > 0.0:
            hetero_corr[channel] = float(np.corrcoef(ad_all, mn_all)[0, 1])  # [-]
        else:
            hetero_corr[channel] = float("nan")

    vcd_all = np.concatenate(vcd_sems)  # [10^6 cells/mL]
    tcd_all = np.concatenate(tcd_sems)  # [10^6 cells/mL]
    return EmpiricalNoiseSummary(
        sigma_bio=sigma_bio,
        pair_counts=pair_counts,
        heteroscedasticity_corr=hetero_corr,
        countstar_vcd_sem_median=float(np.median(vcd_all)),
        countstar_vcd_sem_mean=float(np.mean(vcd_all)),
        countstar_tcd_sem_median=float(np.median(tcd_all)),
        countstar_tcd_sem_mean=float(np.mean(tcd_all)),
        pairs=tuple((a, b) for a, b in pairs),
    )


def load_case_data(example_dir: Path = EXAMPLE_DIR) -> ChoCaseData:
    """Verify curated SHA-256 digests and load all CHO-K1 inputs and noise statistics.

    Parameters
    ----------
    example_dir : pathlib.Path, optional
        Directory containing ``data/`` and ``inputs/``. Defaults to the
        ``examples/bioreactors/cho_k1_fed_batch`` directory.

    Returns
    -------
    ChoCaseData
        Verified dataset, mechanism template, observation declaration, and
        empirical biological replicate noise models.

    Raises
    ------
    FileNotFoundError
        If any required curated data or input file is missing.
    ValueError
        If any curated data file fails LF-normalized SHA-256 verification.
    """
    root = Path(example_dir)
    data_dir = root / "data"
    inputs_dir = root / "inputs"

    curated_sha256 = verify_curated_data(data_dir)
    provenance = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    declaration = json.loads(
        (data_dir / "observations_declaration.json").read_text(encoding="utf-8")
    )
    recipes_doc = json.loads(
        (data_dir / "recipes_extracted.json").read_text(encoding="utf-8")
    )
    thermo_path = inputs_dir / "thermo.json"
    mech_path = inputs_dir / "mechanism_template.json"
    if not thermo_path.is_file() or not mech_path.is_file():
        raise FileNotFoundError(f"Missing thermo.json or mechanism_template.json in {inputs_dir}.")
    mechanism_template = json.loads(mech_path.read_text(encoding="utf-8"))

    input_sha256 = {
        "inputs/thermo.json": lf_sha256_bytes(thermo_path.read_bytes()),
        "inputs/mechanism_template.json": lf_sha256_bytes(mech_path.read_bytes()),
    }

    runs: dict[str, ChoRunData] = {}
    for run_id in ALL_EXTRACTED_RUNS:
        csv_path = data_dir / f"{run_id}_offline.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        times_h = np.array([float(row["time_h"]) for row in rows], dtype=float)  # [h]
        values = {
            field: np.array(
                [_parse_optional_float(row[csv_col]) for row in rows], dtype=float
            )
            for field, csv_col in FIELD_TO_CSV_COLUMN.items()
        }
        vcd_sem = np.array(
            [_parse_optional_float(row["vcd_sem_million_per_ml"]) for row in rows],
            dtype=float,
        )  # [10^6 cells/mL]
        tcd_sem = np.array(
            [_parse_optional_float(row["tcd_sem_million_per_ml"]) for row in rows],
            dtype=float,
        )  # [10^6 cells/mL]
        runs[run_id] = ChoRunData(
            run_id=run_id,
            times_h=times_h,
            values=values,
            vcd_sem=vcd_sem,
            tcd_sem=tcd_sem,
            recipe=deepcopy(recipes_doc["runs"][run_id]),
        )

    noise_tcx6d = compute_empirical_noise(runs, REPLICATE_PAIRS_TCX6D)
    noise_tc42 = compute_empirical_noise(runs, REPLICATE_PAIRS_TC42)
    return ChoCaseData(
        example_dir=root,
        thermo_path=thermo_path,
        mechanism_template=mechanism_template,
        declaration=declaration,
        provenance=provenance,
        runs=runs,
        noise_tcx6d=noise_tcx6d,
        noise_tc42=noise_tc42,
        curated_sha256=curated_sha256,
        input_sha256=input_sha256,
    )


def build_run_case_document(
    case_data: ChoCaseData,
    run_id: str,
    *,
    numerical_overrides: Mapping[str, Any] | None = None,
    delta_t_k: float = 0.0,
) -> dict[str, Any]:
    """Assemble a schema-3 bioreactor input document for one physical reactor.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset and schema-3 template.
    run_id : str
        Physical reactor identifier (e.g. ``'EXP012_R01'``).
    numerical_overrides : mapping, optional
        Optional overrides merged into ``document['numerical']`` while
        preserving all seven required ``NUMERICAL_FIELDS`` keys. When
        ``backend='assimulo'`` is selected, ``jacobian_relative_step`` and
        ``jacobian_state_scale`` are set to ``None`` automatically.
    delta_t_k : float, optional
        Temperature shift relative to the 37 degC (310.15 K) isothermal
        reference [K]. Defaults to ``0.0`` for isothermal runs.

    Returns
    -------
    dict
        Complete schema-3 document ready for ``build_bioreactor``.

    Raises
    ------
    ValueError
        If ``run_id`` is unknown or ``numerical_overrides`` sets invalid keys.
    """
    if run_id not in case_data.runs:
        raise ValueError(f"Unknown CHO-K1 run_id {run_id!r}.")
    run = case_data.runs[run_id]
    recipe = run.recipe
    doc = deepcopy(case_data.mechanism_template)

    v0_l = float(recipe["initial_volume_l"])  # [L]
    ic = recipe["initial_concentrations"]
    # Initial species inventories in grams [g] (viable_cells/dead_cells in formal g).
    doc["state"]["species"] = {
        "unit": "g",
        "amounts": {
            "viable_cells": float(ic["viable_cells_million_per_ml"]) * v0_l,
            "dead_cells": float(ic["dead_cells_million_per_ml"]) * v0_l,
            "glucose": float(ic["glucose_g_l"]) * v0_l,
            "lactate": float(ic["lactate_g_l"]) * v0_l,
            "ammonium": float(ic["ammonium_mmol_l"]) * AMMONIUM_G_PER_MMOL * v0_l,
        },
    }
    doc["operation"].update(
        {
            "carrier_density_kg_l": 1.0,
            "carrier_species": "water",
            "initial_mass_kg": v0_l,  # [kg] at 1.0 kg/L carrier density
            "initial_volume": {"unit": "L", "value": v0_l},
            "mode": str(recipe["mode"]),
            "runtime": {"unit": "h", "value": float(recipe["runtime_h"])},
            "temperature_k": float(recipe["median_temperature_k"]) + float(delta_t_k),
            "volume_policy": "working-volume",
            "conditions": {"delta_T_K": float(delta_t_k)},
            "recipe": {
                "name": run_id,
                "require_complete_inputs": True,
                "time_unit": "h",
            },
        }
    )
    doc["recipes"] = {run_id: deepcopy(recipe["events"])}

    if numerical_overrides is not None:
        num = doc["numerical"]
        for key, value in numerical_overrides.items():
            if key not in num and key not in ("method", "inventory_acceptance"):
                raise ValueError(f"Unsupported numerical override key {key!r}.")
            num[key] = deepcopy(value)
        if num.get("backend") == "assimulo":
            num["jacobian_relative_step"] = None
            num["jacobian_state_scale"] = None
            num.pop("method", None)
            if num.get("maximum_step") is None:
                num["maximum_step"] = {"unit": "h", "value": DEFAULT_ASSIMULO_MAX_STEP_H}
    return doc


def log10_params_to_schema3(
    parameters: Sequence[float] | np.ndarray,
    parameter_names: Sequence[str] = ALL_PARAMETER_NAMES,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Map ``log10_*`` kinetic parameters into linear dotted schema-3 parameter paths.

    Parameters
    ----------
    parameters : array_like
        1-D parameter vector aligned with ``parameter_names``. Entries whose
        name is in ``ALL_PARAMETER_NAMES`` are converted from ``log10`` space
        via ``10 ** value`` into linear kinetic units; entries already named as
        dotted schema-3 paths (e.g. ``'responses.alpha_T'``) are passed through
        unchanged in linear units.
    parameter_names : sequence of str, optional
        Parameter names aligned with ``parameters``. Defaults to
        ``ALL_PARAMETER_NAMES``.

    Returns
    -------
    linear_values : numpy.ndarray
        Linear kinetic parameter values aligned with ``schema3_paths``.
    schema3_paths : tuple of str
        Dotted schema-3 parameter paths (e.g. ``'rates.mu_max'``).

    Raises
    ------
    ValueError
        If lengths disagree, values are nonfinite, or any parameter name is unknown.
    """
    theta = np.asarray(parameters, dtype=float)
    if theta.ndim != 1 or theta.size != len(parameter_names):
        raise ValueError(
            f"parameters length ({theta.size}) != parameter_names length ({len(parameter_names)})."
        )
    if not np.isfinite(theta).all():
        raise ValueError("All kinetic parameters must be finite.")

    spec_by_name = {spec["name"]: spec for spec in ALL_PARAMETER_SPECS}
    linear_vals: list[float] = []
    schema3_paths: list[str] = []
    for name, val in zip(parameter_names, theta):
        if name in spec_by_name:
            group, leaf = spec_by_name[name]["path"]
            linear_vals.append(float(10.0 ** val))
            schema3_paths.append(f"{group}.{leaf}")
        elif "." in name:
            linear_vals.append(float(val))
            schema3_paths.append(name)
        else:
            raise ValueError(f"Unknown kinetic parameter name {name!r}.")
    return np.asarray(linear_vals, dtype=float), tuple(schema3_paths)


def _apply_parameters_to_document(
    document: dict[str, Any],
    parameters: Sequence[float] | np.ndarray,
    parameter_names: Sequence[str],
) -> dict[str, Any]:
    """Return a copy of a schema-3 document with dotted linear parameters updated.

    Parameters
    ----------
    document : dict
        Schema-3 bioreactor declaration.
    parameters : array_like
        Linear kinetic parameter vector aligned with ``parameter_names``.
    parameter_names : sequence of str
        Dotted schema-3 parameter paths such as ``'rates.mu_max'``,
        ``'yields.Y_XS'``, or ``'responses.alpha_T'``. Non-dotted or
        ``log10_*`` names are rejected explicitly so this helper matches
        ``#551`` (``PharmaPy.Bioreactors.observations.simulate_measurements``).

    Returns
    -------
    dict
        Updated copy of ``document``.

    Raises
    ------
    ValueError
        If ``parameter_names`` is a string, empty, contains non-string, blank,
        or duplicate entries, if ``parameters`` is not a finite real 1-D vector
        matching ``len(parameter_names)``, if any name is not a valid dotted
        schema-3 parameter path present in ``document['parameters']``, if two
        paths resolve to the same scalar location, or if a target is not a
        numeric scalar (e.g. ``str``, ``bool``, or container).
    """
    if isinstance(parameter_names, (str, bytes)):
        raise ValueError(
            "parameter_names must be a nonempty sequence of dotted schema-3 "
            "parameter paths, not a string."
        )
    names = list(parameter_names)
    if not names:
        raise ValueError("parameter_names must be nonempty.")
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"Each entry in parameter_names must be a nonempty str; got {name!r}."
            )
    if len(set(names)) != len(names):
        raise ValueError("parameter_names must not contain duplicate entries.")

    raw_theta = np.asarray(parameters)
    if raw_theta.dtype == bool or np.iscomplexobj(raw_theta):
        raise ValueError("parameters must be a finite real 1-D vector.")
    theta = np.asarray(raw_theta, dtype=float)
    if theta.shape != (len(names),):
        raise ValueError(
            f"parameters shape {theta.shape} != expected ({len(names)},)."
        )
    if not np.isfinite(theta).all():
        raise ValueError("All kinetic parameters must be finite.")

    updated = deepcopy(document)
    root = updated.get("parameters")
    if not isinstance(root, dict):
        raise ValueError("case['parameters'] must be a mapping.")

    bound_scalars: set[tuple[int, Any]] = set()
    for name, val in zip(names, theta):
        if "." not in name:
            raise ValueError(
                f"Expected dotted schema-3 parameter path (e.g. 'rates.mu_max'), "
                f"got {name!r}. Convert log10 parameters before calling "
                "simulate_bioreactor_measurements."
            )
        segments = name.split(".")
        if any(not seg for seg in segments):
            raise ValueError(f"Invalid dotted schema-3 parameter path {name!r}.")

        parent: Any = root
        for seg in segments[:-1]:
            if isinstance(parent, dict):
                if seg not in parent:
                    raise ValueError(f"Unknown schema-3 parameter path {name!r}.")
                parent = parent[seg]
            elif isinstance(parent, list):
                try:
                    idx = int(seg)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid list index {seg!r} in schema-3 parameter path {name!r}."
                    ) from exc
                if idx < 0 or idx >= len(parent):
                    raise ValueError(f"List index out of range in parameter path {name!r}.")
                parent = parent[idx]
            else:
                raise ValueError(f"Unknown schema-3 parameter path {name!r}.")

        leaf = segments[-1]
        if isinstance(parent, dict):
            if leaf not in parent:
                raise ValueError(f"Unknown schema-3 parameter path {name!r}.")
            key: Any = leaf
        elif isinstance(parent, list):
            try:
                idx = int(leaf)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid list index {leaf!r} in schema-3 parameter path {name!r}."
                ) from exc
            if idx < 0 or idx >= len(parent):
                raise ValueError(f"List index out of range in parameter path {name!r}.")
            key = idx
        else:
            raise ValueError(f"Unknown schema-3 parameter path {name!r}.")

        location = (id(parent), key)
        if location in bound_scalars:
            raise ValueError(
                f"Schema-3 parameter path {name!r} targets the same scalar twice."
            )
        target = parent[key]
        if isinstance(target, (bool, str)) or not isinstance(target, (int, float, np.number)):
            raise ValueError(
                f"Schema-3 parameter path {name!r} must target a numeric scalar; "
                f"got {type(target).__name__}."
            )
        bound_scalars.add(location)
        parent[key] = float(val)
    return updated


def simulate_bioreactor_measurements(
    parameters: Sequence[float] | np.ndarray,
    time_s: Sequence[float] | np.ndarray,
    *,
    case: Mapping[str, Any],
    parameter_names: Sequence[str],
    declaration: Mapping[str, Any],
    thermo_path: str | Path,
    definition: Mapping[str, Any] | None = None,
    source_data: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Forward-compatible ``#551`` measurement bridge over native PharmaPy solvers.

    Matches the ``#551`` ``PharmaPy.Bioreactors.observations.simulate_measurements``
    contract identically: rejects separate ``definition`` inputs, validates
    ``parameter_names``/``parameters`` and optional ``source_data`` via
    ``read_observations``, accepts **linear dotted schema-3 parameter paths**
    (such as ``'rates.mu_max'``, ``'yields.Y_XS'``, ``'responses.alpha_T'``),
    and delegates through ``build_bioreactor``,
    ``assembly.solve(report_times=sampling_times(...))``, and
    ``predict_measurements`` while preserving repeated timestamps and declared
    field order via stable sorting and inverse permutation.

    Parameters
    ----------
    parameters : array_like
        Linear kinetic parameter vector aligned with ``parameter_names``.
    time_s : array_like
        Requested sampling timestamps [s], shape ``(n_times,)``. May be
        unsorted or contain repeated timestamps.
    case : mapping
        Schema-3 combined bioreactor input document.
    parameter_names : sequence of str
        Dotted linear schema-3 parameter paths aligned with ``parameters``.
    declaration : mapping
        Schema-1 observation declaration mapping fields to phase species, units,
        and event sides.
    thermo_path : path-like
        Path to ``thermo.json`` matching the species in ``case``.
    definition : mapping, optional
        Unsupported separate bioreactor definition input retained solely for
        ``#551`` signature parity; passing a non-``None`` value raises
        ``ValueError``.
    source_data : mapping, optional
        Optional observation source mapping validated via
        ``read_observations(declaration, source_data)`` when provided.

    Returns
    -------
    numpy.ndarray
        Predicted concentrations of shape ``(n_times, n_fields)`` in the exact
        row order of ``time_s`` and column order of ``declaration['fields']``,
        each column in its declared observation unit.

    Raises
    ------
    ValueError
        If ``definition`` is not ``None``, ``time_s`` is empty/nonfinite/not 1-D,
        ``parameter_names`` or ``parameters`` fail ``#551`` validation, or
        supplied ``source_data`` fails ``read_observations`` validation.
    """
    if definition is not None:
        raise ValueError(
            "separate bioreactor inputs are unsupported; supply one canonical combined case"
        )
    if source_data is not None:
        read_observations(declaration, source_data)

    requested_s = np.asarray(time_s, dtype=float)  # [s]
    if requested_s.ndim != 1 or requested_s.size == 0 or not np.isfinite(requested_s).all():
        raise ValueError("time_s must be a nonempty 1-D array of finite timestamps [s].")

    updated_doc = _apply_parameters_to_document(dict(case), parameters, parameter_names)
    assembly = build_bioreactor(updated_doc, thermo_path=Path(thermo_path))

    # Build a query declaration in seconds with identical fields/order/event_side
    # so read_observations + predict_measurements honor exact timestamps without
    # floating-point round-trip drift between hours and seconds.
    query_decl = {
        "schema_version": 1,
        "time_unit": "s",
        "fields": deepcopy(declaration["fields"]),
    }
    order = np.argsort(requested_s, kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(order.size)

    # Zero placeholders are required only to satisfy read_observations' finite
    # vector contract; predict_measurements never reads observed values.
    zeros = np.zeros(requested_s.size, dtype=float)  # [declared field unit]
    query_source = {
        field_name: {
            field_cfg["time_key"]: requested_s,
            field_cfg["value_key"]: zeros,
        }
        for field_name, field_cfg in query_decl["fields"].items()
    }
    query_obs = read_observations(query_decl, query_source)
    histories = assembly.solve(report_times=sampling_times(query_obs))
    predictions = predict_measurements(assembly, histories, query_decl, query_obs)

    columns = [
        np.asarray(predictions.measurements[field_name].values, dtype=float)[inv_order]
        for field_name in declaration["fields"]
    ]
    return np.column_stack(columns)


# Maximum entries in the pure-function forward-solve cache (design choice:
# bounds memory while deduplicating exact repeat evaluations across
# optimization, derivative checks, refinement, and design).
PREDICTION_CACHE_MAXSIZE = 512  # [-]
_PREDICTION_CACHE: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()


def _canonical_json_sha256(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable payload.

    Parameters
    ----------
    payload : Any
        JSON-serializable mapping, sequence, or scalar (no ``NaN``/``Inf``).

    Returns
    -------
    str
        Lowercase 64-character hexadecimal SHA-256 digest of the canonical
        sorted-key UTF-8 JSON encoding.
    """
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cached_run_prediction(
    cache_key: tuple[Any, ...],
    *,
    case_doc: Mapping[str, Any],
    linear_params: np.ndarray,
    schema3_paths: tuple[str, ...],
    time_arr: np.ndarray,
    declaration: Mapping[str, Any],
    thermo_path: Path,
) -> np.ndarray:
    """Memoize pure deterministic forward ODE solves keyed by effective input digests.

    Parameters
    ----------
    cache_key : tuple
        Cryptographic key encoding the canonical SHA-256 digests of the
        effective ``case_doc`` (including in-memory recipe, initial-condition,
        mechanism, and numerical settings), ``thermo.json``, ordered
        ``declaration`` fields, parameter values/paths, and query timestamps.
    case_doc : mapping
        Effective schema-3 bioreactor document built from the caller's ``case_data``.
    linear_params : numpy.ndarray
        Linear kinetic parameter values aligned with ``schema3_paths``.
    schema3_paths : tuple of str
        Dotted schema-3 parameter paths.
    time_arr : numpy.ndarray
        Requested sampling timestamps [s].
    declaration : mapping
        Schema-1 measurement declaration.
    thermo_path : pathlib.Path
        Path to ``thermo.json``.

    Returns
    -------
    numpy.ndarray
        Writable copy of the prediction array of shape ``(n_times, n_fields)``
        in declared observation units.
    """
    cached = _PREDICTION_CACHE.get(cache_key)
    if cached is not None:
        _PREDICTION_CACHE.move_to_end(cache_key)
        return cached.copy()

    arr = simulate_bioreactor_measurements(
        linear_params,
        time_arr,
        case=case_doc,
        parameter_names=schema3_paths,
        declaration=declaration,
        thermo_path=thermo_path,
    )
    arr_ro = arr.copy()
    arr_ro.setflags(write=False)
    _PREDICTION_CACHE[cache_key] = arr_ro
    if len(_PREDICTION_CACHE) > PREDICTION_CACHE_MAXSIZE:
        _PREDICTION_CACHE.popitem(last=False)
    return arr


def clear_prediction_cache() -> None:
    """Clear the in-memory pure-function forward-solve cache."""
    _PREDICTION_CACHE.clear()


def predict_cho_run(
    parameters: Sequence[float] | np.ndarray,
    time_s: Sequence[float] | np.ndarray,
    run_id: str,
    *,
    declaration: Mapping[str, Any],
    source_data: Mapping[str, Any] | None = None,
    case_data: ChoCaseData | None = None,
    numerical_overrides: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Predict declared CHO-K1 measurement channels for one physical reactor.

    Converts ``parameters`` from ``log10`` space (``ALL_PARAMETER_NAMES``) into
    linear dotted schema-3 parameter paths via ``log10_params_to_schema3``
    before calling ``simulate_bioreactor_measurements``, memoizing exact repeat
    evaluations keyed by canonical SHA-256 digests of the effective in-memory
    case document, ``thermo.json``, and ordered declaration.

    Parameters
    ----------
    parameters : array_like
        Full 11-element ``log10`` parameter vector in ``ALL_PARAMETER_NAMES`` order.
    time_s : array_like
        Requested sampling times [s], shape ``(n_times,)``.
    run_id : str
        Physical reactor identifier supplied via ``Experiment.args``.
    declaration : mapping
        Schema-1 measurement declaration supplied via ``Experiment.kwargs``.
    source_data : mapping, optional
        Retained source data passed through ``Experiment.kwargs`` for record
        provenance; unused by the deterministic forward solve.
    case_data : ChoCaseData, optional
        Pre-loaded dataset; loaded from disk when omitted. In-memory edits to
        ``case_data`` (recipes, initial conditions, mechanism template, or
        ``thermo_path``) are reflected in the effective ``case_doc`` digest.
    numerical_overrides : mapping, optional
        Optional solver tolerance or backend overrides for refinement/Assimulo audits.

    Returns
    -------
    numpy.ndarray
        Predicted concentrations of shape ``(n_times, n_fields)`` in the order
        and units declared by ``declaration``.
    """
    del source_data  # Retained on Experiment.kwargs for CalibrationRecord replay.
    loaded = load_case_data() if case_data is None else case_data
    linear_params, schema3_paths = log10_params_to_schema3(
        parameters, ALL_PARAMETER_NAMES
    )
    time_arr = np.asarray(time_s, dtype=float)  # [s]
    if time_arr.ndim != 1 or time_arr.size == 0 or not np.isfinite(time_arr).all():
        raise ValueError("time_s must be a nonempty 1-D array of finite timestamps [s].")

    case_doc = build_run_case_document(
        loaded, run_id, numerical_overrides=numerical_overrides
    )
    field_order = tuple(str(name) for name in declaration["fields"])
    cache_key = (
        _canonical_json_sha256(case_doc),
        lf_sha256_bytes(Path(loaded.thermo_path).read_bytes()),
        field_order,
        _canonical_json_sha256(declaration),
        tuple(float(v) for v in linear_params),
        schema3_paths,
        tuple(float(t) for t in time_arr),
    )
    return _cached_run_prediction(
        cache_key,
        case_doc=case_doc,
        linear_params=linear_params,
        schema3_paths=schema3_paths,
        time_arr=time_arr,
        declaration=declaration,
        thermo_path=Path(loaded.thermo_path),
    )


def build_run_experiment(
    case_data: ChoCaseData,
    run_id: str,
    sigma_bio: Mapping[str, float],
    *,
    exclude_initial_time: bool = True,
    declaration: Mapping[str, Any] | None = None,
) -> tuple[Experiment, dict[str, list[float]]]:
    """Construct one native ``Experiment`` via ``read_observations`` + empirical SDs.

    Genuine ``NaN``/BLOD entries are dropped per channel before calling
    ``read_observations`` (which requires finite 1-D vectors), and the exact
    dropped timestamps are returned for provenance reporting. Initial ``t = 0``
    measurements (used as ODE initial conditions, where ``dy/dtheta == 0``) are
    excluded from the residual objective by default.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    run_id : str
        Physical reactor identifier.
    sigma_bio : mapping of str to float
        Fixed per-channel empirical biological replicate SDs [channel unit].
    exclude_initial_time : bool, optional
        Exclude ``t == 0`` initial-condition rows from calibration residuals
        (default ``True``).
    declaration : mapping, optional
        Override observation declaration (e.g. reordered fields). Defaults to
        ``case_data.declaration``.

    Returns
    -------
    experiment : PharmaPy.ParamEstim.Experiment
        Native experiment with ``args=(run_id,)``, JSON-primitive ``kwargs``,
        and fixed empirical ``Measurement.uncertainty`` per channel.
    dropped_nan_times_h : dict of str to list of float
        Exact timestamps [h] omitted per channel because raw ``.xlsx`` was ``NaN``.

    Raises
    ------
    ValueError
        If any declared channel lacks a finite positive empirical SD.
    """
    run = case_data.runs[run_id]
    active_decl = deepcopy(
        case_data.declaration if declaration is None else declaration
    )
    source_data: dict[str, dict[str, list[float]]] = {}
    dropped_nan_times_h: dict[str, list[float]] = {}

    for field_name, field_cfg in active_decl["fields"].items():
        if field_name not in sigma_bio:
            raise ValueError(f"Missing empirical uncertainty for channel {field_name!r}.")
        sigma_val = float(sigma_bio[field_name])  # [field unit]
        if not np.isfinite(sigma_val) or sigma_val <= 0.0:
            raise ValueError(
                f"Empirical uncertainty for {field_name!r} must be finite and positive; got {sigma_val!r}."
            )
        times = run.times_h  # [h]
        vals = run.values[field_name]  # [field unit]
        time_mask = (times > 0.0) if exclude_initial_time else np.ones(times.size, dtype=bool)
        nan_mask = time_mask & ~np.isfinite(vals)
        keep_mask = time_mask & np.isfinite(vals)
        dropped_nan_times_h[field_name] = [float(t) for t in times[nan_mask]]
        source_data[field_name] = {
            field_cfg["time_key"]: [float(t) for t in times[keep_mask]],
            field_cfg["value_key"]: [float(v) for v in vals[keep_mask]],
        }

    # First pass through native read_observations for schema validation, stable
    # sorting, and exact decimal hour-to-second conversion.
    raw_exp = read_observations(active_decl, source_data)

    # Rebuild Measurement objects attaching empirical biological uncertainties
    # while keeping basis='concentration' so each Experiment can be passed
    # directly into PharmaPy.Bioreactors.predict_measurements without error.
    # Species-specific basis descriptions (FIELD_BASES) are preserved in
    # Transformation metadata on CalibrationRecord.
    measurements: dict[str, Measurement] = {}
    for field_name, raw_meas in raw_exp.measurements.items():
        measurements[field_name] = Measurement(
            field_name,
            raw_meas.x,
            raw_meas.values,
            uncertainty=float(sigma_bio[field_name]),
            units=raw_meas.units,
            basis="concentration",
            x_units=raw_meas.x_units,
            event_side=raw_meas.event_side,
        )

    # Keep args and kwargs strictly JSON-primitive for CalibrationRecord round-trip.
    experiment = Experiment(
        measurements,
        args=(run_id,),
        kwargs=deepcopy(dict(raw_exp.kwargs)),
        name=run_id,
    )
    return experiment, dropped_nan_times_h


def build_calibration_experiments(
    case_data: ChoCaseData,
    run_ids: Sequence[str] = CALIBRATION_RUNS,
    *,
    declaration: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Experiment], dict[str, dict[str, list[float]]]]:
    """Build ordered native ``Experiment`` objects for a set of physical reactors.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    run_ids : sequence of str, optional
        Ordered physical reactor IDs. Defaults to ``CALIBRATION_RUNS``.
    declaration : mapping, optional
        Optional observation declaration override.

    Returns
    -------
    experiments : dict of str to Experiment
        Ordered experiments keyed by ``run_id``.
    dropped_nans : dict of str to dict of str to list of float
        Dropped ``NaN`` timestamps [h] per run and channel.
    """
    experiments: dict[str, Experiment] = {}
    dropped_nans: dict[str, dict[str, list[float]]] = {}
    for run_id in run_ids:
        exp, dropped = build_run_experiment(
            case_data,
            run_id,
            case_data.noise_tcx6d.sigma_bio,
            exclude_initial_time=True,
            declaration=declaration,
        )
        experiments[run_id] = exp
        dropped_nans[run_id] = dropped
    return experiments, dropped_nans


def _sanitize_jacobian_rtol(
    relative_error: np.ndarray,
) -> tuple[np.ndarray, dict[str, float | None]]:
    """Clamp raw derivative disagreements into ``(eps, MAX_VALID_JACOBIAN_RTOL)``.

    Parameters
    ----------
    relative_error : numpy.ndarray
        Per-parameter relative derivative disagreement ``||J_i - R_i|| / ||R_i||`` [-].

    Returns
    -------
    bounded : numpy.ndarray
        Valid ``jacobian_rtol`` values in ``(0, 1)`` for ``get_identifiability``.
    clamped : dict of str to float or None
        Entries that were non-finite or ``>= 1`` and therefore clamped.
    """
    raw = np.asarray(relative_error, dtype=float)  # [-]
    eps = float(np.finfo(float).eps)  # [-]
    bounded = np.empty_like(raw)  # [-]
    clamped: dict[str, float | None] = {}
    for idx, val in enumerate(raw):
        if not np.isfinite(val) or val >= 1.0:
            bounded[idx] = MAX_VALID_JACOBIAN_RTOL
            clamped[str(idx)] = None if not np.isfinite(val) else float(val)
        else:
            bounded[idx] = max(float(val), eps)
    return bounded, clamped


def _json_safe_value(value: Any) -> Any:
    """Recursively convert non-finite floats (``NaN``/``inf``) to ``None`` for JSON.

    ``PharmaPy.Records.CalibrationRecord`` requires strict RFC-8259 finite floats
    throughout ``model_solver`` metadata. Converting rank-deficient ``inf`` or
    ``NaN`` screening diagnostics (such as infinite condition numbers) to ``None``
    preserves machine-readable strict JSON without fabricating numbers.

    Parameters
    ----------
    value : Any
        Nested Python/NumPy diagnostic payload.

    Returns
    -------
    Any
        JSON-safe structure containing only finite floats, ints, bools, strs,
        ``None``, lists, and dicts.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if np.isfinite(fval) else None
    if isinstance(value, np.ndarray):
        return [_json_safe_value(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    return value


def screen_full_parameter_vector(
    case_data: ChoCaseData,
    *,
    evaluation_point: Sequence[float] | None = None,
    max_nfev: int = SCREENING_MAX_NFEV,
) -> dict[str, Any]:
    """Screen all 11 CHO-K1 kinetic parameters for collinearity and identifiability.

    Evaluates the full 11-parameter vector on the TCX6D calibration runs via a
    bounded screening pass and inspects ``get_identifiability`` to document
    singular values, collinearity index, active bounds, and unresolved
    directions justifying the 6-parameter identifiable core subset.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    evaluation_point : sequence of float, optional
        Starting 11-parameter ``log10`` vector (e.g. converged core optimum
        embedded in the full 11-parameter space). Defaults to ``ALL_PARAMETER_SEEDS``.
    max_nfev : int, optional
        Evaluation budget for the screening pass (default ``SCREENING_MAX_NFEV``).

    Returns
    -------
    dict
        Screening summary with singular values, condition number, collinearity
        index, active bounds, unresolved directions, and parameter estimates.
        Non-finite values (e.g. infinite condition numbers under active bounds
        or rank deficiency) are encoded as ``None`` for strict JSON serialization.
    """
    seed = (
        ALL_PARAMETER_SEEDS.copy()
        if evaluation_point is None
        else np.asarray(evaluation_point, dtype=float).copy()
    )
    experiments, _ = build_calibration_experiments(case_data, CALIBRATION_RUNS)
    estimator = ParameterEstimation(
        partial(predict_cho_run, case_data=case_data),
        seed,
        experiments=experiments,
        name_params=list(ALL_PARAMETER_NAMES),
        optimize_flags=[True] * len(ALL_PARAMETER_NAMES),
        output_names=list(FIELD_NAMES),
        dx_finitediff=FD_FORWARD_STEP,
    )
    _, _, optim_status = estimator.optimize_fn(
        method="scipy",
        bounds=(ALL_PARAMETER_LOWER, ALL_PARAMETER_UPPER),
        optim_options={
            "x_scale": PARAM_SCALE_DECADE,
            "max_nfev": int(max_nfev),
            "ftol": SCREENING_TOL,
            "xtol": SCREENING_TOL,
            "gtol": SCREENING_TOL,
        },
        verbose=False,
    )
    report = estimator.get_identifiability(
        include_mse=True,
        output_rtol=WORKING_RTOL * REFINEMENT_FACTOR,
        jacobian_rtol=SCREENING_JACOBIAN_RTOL,
        param_scale=PARAM_SCALE_DECADE,
    )
    return _json_safe_value(
        {
            "n_parameters": len(ALL_PARAMETER_NAMES),
            "parameter_names": list(ALL_PARAMETER_NAMES),
            "optimizer_success": bool(optim_status.get("success", False)),
            "optimizer_status": optim_status.get("status"),
            "optimizer_message": str(optim_status.get("message", "")),
            "optimizer_nfev": optim_status.get("nfev"),
            "optimizer_njev": optim_status.get("njev"),
            "max_nfev_budget": int(max_nfev),
            "estimates_log10": {
                name: float(val)
                for name, val in zip(ALL_PARAMETER_NAMES, report.estimates)
            },
            "residual_mean_square": float(report.residual_mean_square),
            "singular_values": [float(v) for v in report.singular_values],
            "condition_number": float(report.condition_number),
            "collinearity_index": float(report.collinearity_index),
            "active_bounds": list(report.active_bounds),
            "unresolved_parameters": list(report.unresolved_parameters),
            "unresolved_directions": [
                {
                    "singular_value": float(d.singular_value),
                    "collinearity": (
                        float(1.0 / d.singular_value)
                        if np.isfinite(d.singular_value) and d.singular_value > 0.0
                        else None
                    ),
                    "loadings": {k: float(v) for k, v in d.as_dict().items()},
                }
                for d in report.unresolved_directions
            ],
            "identifiable": bool(report.identifiable),
        }
    )


def fit_core_model(
    case_data: ChoCaseData,
    *,
    initial_seed: Sequence[float] | None = None,
    max_nfev: int = MAX_OPTIMIZER_NFEV,
    tol: float | None = None,
    numerical_overrides: Mapping[str, Any] | None = None,
) -> tuple[ParameterEstimation, dict[str, Experiment], dict[str, dict[str, list[float]]]]:
    """Fit the identifiable 6-parameter core CHO-K1 kinetic subset.

    All 11 physical kinetic parameters remain visible on the estimator (via
    ``optimize_flags``) so ``CalibrationRecord.parameters`` preserves both the
    6 fitted parameters and the 5 fixed literature constants.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    initial_seed : sequence of float, optional
        Full 11-element seed vector in ``log10`` parameter units. Defaults to
        ``ALL_PARAMETER_SEEDS``.
    max_nfev : int, optional
        Maximum SciPy objective evaluations [-]. Defaults to ``MAX_OPTIMIZER_NFEV``.
    tol : float, optional
        Optional symmetric ``ftol``/``xtol``/``gtol`` stopping tolerance [-].
        Defaults to ``OPTIMIZER_FTOL`` / ``OPTIMIZER_XTOL`` / ``OPTIMIZER_GTOL``.
    numerical_overrides : mapping, optional
        Optional solver overrides forwarded to ``predict_cho_run``.

    Returns
    -------
    estimator : ParameterEstimation
        Converged estimator with ``CORE_OPTIMIZE_FLAGS``.
    experiments : dict of str to Experiment
        Ordered calibration experiments (``EXP012_R01``, ``EXP012_R02``).
    dropped_nans : dict
        Dropped ``NaN`` timestamps [h] per run and channel.

    Raises
    ------
    RuntimeError
        If SciPy trust-region least squares does not report convergence.
    """
    seed = (
        ALL_PARAMETER_SEEDS.copy()
        if initial_seed is None
        else np.asarray(initial_seed, dtype=float).copy()
    )
    if seed.shape != ALL_PARAMETER_SEEDS.shape:
        raise ValueError(
            f"initial_seed must have shape {ALL_PARAMETER_SEEDS.shape}; got {seed.shape}."
        )
    experiments, dropped_nans = build_calibration_experiments(case_data, CALIBRATION_RUNS)
    estimator = ParameterEstimation(
        partial(
            predict_cho_run,
            case_data=case_data,
            numerical_overrides=numerical_overrides,
        ),
        seed,
        experiments=experiments,
        name_params=list(ALL_PARAMETER_NAMES),
        optimize_flags=list(CORE_OPTIMIZE_FLAGS),
        output_names=list(FIELD_NAMES),
        dx_finitediff=FD_FORWARD_STEP,
    )
    ftol = OPTIMIZER_FTOL if tol is None else float(tol)  # [-]
    xtol = OPTIMIZER_XTOL if tol is None else float(tol)  # [-]
    gtol = OPTIMIZER_GTOL if tol is None else float(tol)  # [-]
    _, _, status = estimator.optimize_fn(
        method="scipy",
        bounds=(CORE_LOWER_BOUNDS, CORE_UPPER_BOUNDS),
        optim_options={
            "x_scale": PARAM_SCALE_DECADE,
            "max_nfev": int(max_nfev),
            "ftol": ftol,
            "xtol": xtol,
            "gtol": gtol,
        },
        verbose=False,
    )
    if not status.get("success", False):
        raise RuntimeError(
            f"CHO-K1 core calibration did not converge: {status.get('message')}"
        )
    return estimator, experiments, dropped_nans


def verify_derivatives(estimator: ParameterEstimation) -> DerivativeCheck:
    """Run ``ParameterEstimation.check_derivatives`` using ``scipy.optimize.Bounds``.

    Parameters
    ----------
    estimator : ParameterEstimation
        Converged core estimator.

    Returns
    -------
    DerivativeCheck
        Comparison of estimator forward-difference Jacobian against second-order
        central differences at ``FD_CENTRAL_REL_STEP``.
    """
    return estimator.check_derivatives(
        rel_step=FD_CENTRAL_REL_STEP,
        param_scale=PARAM_SCALE_DECADE,
        bounds=CORE_BOUNDS,
    )


def audit_tolerance_refinement(
    case_data: ChoCaseData,
    derivatives: DerivativeCheck,
    *,
    experiments: Mapping[str, Experiment],
    stencil_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compare working tolerances against 100x-refined tolerances across stencil points.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    derivatives : DerivativeCheck
        Derivative check at the accepted core optimum supplying stencil points.
    experiments : mapping of str to Experiment
        Calibration experiments defining the exact sampling grids.
    stencil_indices : sequence of int, optional
        Optional subset of stencil point indices (0 = accepted optimum,
        1..2p = directional derivative-check perturbations). Defaults to
        ``None`` (evaluate all ``2p + 1`` stencil points).

    Returns
    -------
    dict
        Per-run and overall maximum relative observable drift [-] certifying
        ``output_rtol`` for ``get_identifiability``.
    """
    offsets = {"central": (-1, 1), "forward": (1, 2), "backward": (-1, -2)}
    base_core = np.asarray(derivatives.params, dtype=float)  # [log10 units]
    all_core_points = [base_core]
    for idx, (step, formula) in enumerate(zip(derivatives.steps, derivatives.formulas)):
        for off in offsets[formula]:
            pt = base_core.copy()
            pt[idx] += off * float(step)
            all_core_points.append(pt)
    if stencil_indices is None:
        core_points = all_core_points
    else:
        core_points = [all_core_points[int(i)] for i in stencil_indices]

    core_indices = [
        i for i, flag in enumerate(CORE_OPTIMIZE_FLAGS) if flag
    ]
    refined_num = {
        "relative_tolerance": REFINED_RTOL,
        "absolute_tolerance": REFINED_ATOL,
    }

    per_run_max: dict[str, float] = {}
    per_field_max: dict[str, float] = {field: 0.0 for field in FIELD_NAMES}
    overall_max = 0.0  # [-]

    for run_id, exp in experiments.items():
        # Evaluate on the union grid of observed post-inoculation times [s].
        times_s = sampling_times(exp)  # [s]
        run_max = 0.0  # [-]
        for core_pt in core_points:
            full_theta = ALL_PARAMETER_SEEDS.copy()
            full_theta[core_indices] = core_pt
            base_pred = predict_cho_run(
                full_theta,
                times_s,
                run_id,
                declaration=exp.kwargs["declaration"],
                case_data=case_data,
            )
            fine_pred = predict_cho_run(
                full_theta,
                times_s,
                run_id,
                declaration=exp.kwargs["declaration"],
                case_data=case_data,
                numerical_overrides=refined_num,
            )
            # Use channel empirical SD as scale floor so near-zero depleted
            # concentrations do not divide by ~0.
            for col_idx, field in enumerate(FIELD_NAMES):
                scale = np.maximum(
                    np.abs(fine_pred[:, col_idx]),
                    case_data.noise_tcx6d.sigma_bio[field],
                )  # [field unit]
                rel = float(
                    np.max(np.abs(base_pred[:, col_idx] - fine_pred[:, col_idx]) / scale)
                )  # [-]
                per_field_max[field] = max(per_field_max[field], rel)
                run_max = max(run_max, rel)
                overall_max = max(overall_max, rel)
        per_run_max[run_id] = run_max

    return {
        "working_rtol": WORKING_RTOL,
        "working_atol": WORKING_ATOL,
        "refined_rtol": REFINED_RTOL,
        "refined_atol": REFINED_ATOL,
        "n_stencil_points": len(core_points),
        "per_run_max_rel_drift": per_run_max,
        "per_field_max_rel_drift": per_field_max,
        "certified_output_rtol": max(overall_max, float(np.finfo(float).eps)),
    }


def run_multistart_check(
    case_data: ChoCaseData,
    reference_estimates: np.ndarray,
    reference_se: np.ndarray,
) -> dict[str, Any]:
    """Verify multi-start repeatability across three dispersed interior seeds.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    reference_estimates : numpy.ndarray
        Accepted core parameter estimates [log10 units], shape ``(6,)``.
    reference_se : numpy.ndarray
        Conditional standard errors (MSE-scaled) [log10 units], shape ``(6,)``.

    Returns
    -------
    dict
        Per-seed converged estimates, maximum spread in parameter units and in
        multiples of SE, and boolean repeatability verdict.
    """
    core_indices = [i for i, flag in enumerate(CORE_OPTIMIZE_FLAGS) if flag]
    runs_summary: dict[str, dict[str, Any]] = {}
    max_se_ratio = 0.0  # [-]
    for label, offsets in MULTISTART_CORE_OFFSETS.items():
        seed = ALL_PARAMETER_SEEDS.copy()
        for pos, (full_idx, delta) in enumerate(zip(core_indices, offsets)):
            shifted = seed[full_idx] + float(delta)
            # Keep every perturbed seed strictly interior to bounds.
            seed[full_idx] = float(
                np.clip(
                    shifted,
                    CORE_LOWER_BOUNDS[pos] + MULTISTART_BOUND_MARGIN,
                    CORE_UPPER_BOUNDS[pos] - MULTISTART_BOUND_MARGIN,
                )
            )
        est, _, _ = fit_core_model(case_data, initial_seed=seed)
        opt = np.asarray(est.params_convg, dtype=float)  # [log10 units]
        diff = np.abs(opt - reference_estimates)  # [log10 units]
        se_ratio = float(np.max(diff / reference_se))  # [-]
        max_se_ratio = max(max_se_ratio, se_ratio)
        runs_summary[label] = {
            "seed_core_log10": [float(seed[i]) for i in core_indices],
            "converged_core_log10": [float(v) for v in opt],
            "max_abs_diff_log10": float(np.max(diff)),
            "max_se_ratio": se_ratio,
            "objective": float(est.get_objective(opt, out_array=False, set_self=False)),
        }
    return {
        "seeds": runs_summary,
        "max_se_ratio": max_se_ratio,
        "threshold_se_ratio": MULTISTART_MAX_SE_SPREAD,
        "within_threshold": bool(max_se_ratio <= MULTISTART_MAX_SE_SPREAD),
    }


def profile_weakest_parameter(
    estimator: ParameterEstimation,
    report_mse: IdentifiabilityReport,
    *,
    n_grid: int = PROFILE_DEFAULT_GRID_POINTS,
    span_se: float = PROFILE_DEFAULT_SPAN_SE,
) -> tuple[ParameterProfile, dict[str, Any]]:
    """Compute nonlinear 95% profile-likelihood bounds on the weakest fitted parameter.

    Parameters
    ----------
    estimator : ParameterEstimation
        Converged core estimator.
    report_mse : IdentifiabilityReport
        MSE-scaled identifiability report selecting the largest-SE parameter.
    n_grid : int, optional
        Number of symmetric profile grid points around the optimum
        (default ``PROFILE_DEFAULT_GRID_POINTS``).
    span_se : float, optional
        Half-width of the profile scan in multiples of the MSE-scaled SE
        (default ``PROFILE_DEFAULT_SPAN_SE``, wide enough to bracket the 95%
        chi-square(1) rise).

    Returns
    -------
    profile : ParameterProfile
        Native profile-likelihood scan object.
    summary : dict
        JSON-serializable summary including both absolute-noise and MSE-scaled
        95% intervals in ``log10`` and linear units.
    """
    weakest_idx = int(np.argmax(report_mse.standard_errors))
    weakest_name = report_mse.parameter_names[weakest_idx]
    center = float(report_mse.estimates[weakest_idx])  # [log10 units]
    se_val = float(report_mse.standard_errors[weakest_idx])  # [log10 units]
    lo_bound = float(CORE_LOWER_BOUNDS[weakest_idx])  # [log10 units]
    hi_bound = float(CORE_UPPER_BOUNDS[weakest_idx])  # [log10 units]
    grid_lo = max(lo_bound + PROFILE_BOUND_MARGIN, center - span_se * se_val)  # [log10 units]
    grid_hi = min(hi_bound - PROFILE_BOUND_MARGIN, center + span_se * se_val)  # [log10 units]
    grid = np.linspace(grid_lo, grid_hi, int(n_grid))  # [log10 units]

    profile = estimator.profile_parameter(weakest_name, grid)
    if not bool(profile.converged.all()):
        raise RuntimeError(
            f"Profile-likelihood scan for {weakest_name!r} had unconverged refits."
        )
    lo_abs, hi_abs = profile.interval(alpha=PROFILE_CONFIDENCE_LEVEL, include_mse=False)
    lo_mse, hi_mse = profile.interval(alpha=PROFILE_CONFIDENCE_LEVEL, include_mse=True)

    def _json_opt(val: float) -> float | None:
        """Convert a finite scalar bound to ``float`` and infinite bounds to ``None``.

        Parameters
        ----------
        val : float
            Profile confidence endpoint [log10 parameter unit].

        Returns
        -------
        float or None
            Finite endpoint [log10 parameter unit], or ``None`` if unbounded.
        """
        return float(val) if np.isfinite(val) else None

    summary = {
        "parameter": weakest_name,
        "estimate_log10": center,
        "estimate_linear": float(10.0 ** center),
        "grid_log10": [float(v) for v in profile.values],
        "objective": [float(v) for v in profile.objective],
        "rise": [float(v) for v in profile.rise],
        "all_converged": bool(profile.converged.all()),
        "interval_95_abs_log10": [_json_opt(lo_abs), _json_opt(hi_abs)],
        "interval_95_abs_linear": [
            float(10.0 ** lo_abs) if np.isfinite(lo_abs) else None,
            float(10.0 ** hi_abs) if np.isfinite(hi_abs) else None,
        ],
        "interval_95_mse_log10": [_json_opt(lo_mse), _json_opt(hi_mse)],
        "interval_95_mse_linear": [
            float(10.0 ** lo_mse) if np.isfinite(lo_mse) else None,
            float(10.0 ** hi_mse) if np.isfinite(hi_mse) else None,
        ],
    }
    return profile, summary


def channel_residual_diagnostics(
    observation: Measurement, prediction: np.ndarray
) -> dict[str, float | int | str | None]:
    """Compute per-channel residual metrics against stated empirical uncertainty.

    Parameters
    ----------
    observation : Measurement
        Measured series with values and empirical standard deviation.
    prediction : numpy.ndarray
        1-D model predictions aligned with ``observation.x``.

    Returns
    -------
    dict
        Count, units, signed bias (prediction minus observation), RMSE,
        stated empirical SD, normalized MSE ``mse_vs_stated`` [-]
        (``mean((r / sigma)^2)``, which includes squared bias), centered
        unbiased sample variance ratio ``centered_var_vs_stated`` [-]
        (``var(r / sigma, ddof=1)``, excluding mean bias), lag-1 Pearson
        autocorrelation ``rho_1`` [-], and sign-change count [-].

    Raises
    ------
    ValueError
        If shapes disagree or predictions are non-finite at observed points.
    """
    obs_vals = np.asarray(observation.values, dtype=float)  # [obs unit]
    pred_vals = np.asarray(prediction, dtype=float)  # [obs unit]
    if pred_vals.ndim != 1 or pred_vals.shape != obs_vals.shape:
        raise ValueError(
            f"prediction must be 1-D with shape {obs_vals.shape}; got {pred_vals.shape}."
        )
    observed = np.isfinite(obs_vals)
    if not observed.any():
        raise ValueError("observation contains no finite measured entries.")
    if not np.isfinite(pred_vals[observed]).all():
        raise ValueError("prediction contains non-finite entries at observed times.")

    residual = pred_vals[observed] - obs_vals[observed]  # [obs unit]
    sigma = np.asarray(observation.uncertainty, dtype=float)[observed]  # [obs unit]
    weighted = residual / sigma  # [-]
    centered_var_ratio: float | None = (
        float(np.var(weighted, ddof=1)) if weighted.size > 1 else None
    )  # [-]
    rho_1: float | None = None  # [-]
    if residual.size > 2 and np.ptp(residual[:-1]) > 0.0 and np.ptp(residual[1:]) > 0.0:
        rho_1 = float(np.corrcoef(residual[:-1], residual[1:])[0, 1])
    sign_changes: int | None = None  # [-]
    if residual.size >= 2:
        signs = np.sign(residual)
        nonzero = signs[signs != 0.0]
        sign_changes = int(np.sum(np.diff(nonzero) != 0.0)) if nonzero.size >= 2 else 0
    return {
        "count": int(residual.size),
        "units": str(observation.units),
        "bias": float(np.mean(residual)),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "stated_sigma": float(sigma[0]),
        "mse_vs_stated": float(np.mean(weighted ** 2)),
        "centered_var_vs_stated": centered_var_ratio,
        "lag1_autocorrelation": rho_1,
        "sign_changes": sign_changes,
    }


def audit_post_depletion_glucose(
    case_data: ChoCaseData,
    full_theta: Sequence[float] | np.ndarray,
    run_ids: Sequence[str],
    *,
    censor_floor_g_l: float = EMPIRICAL_GLUCOSE_CENSOR_FLOOR_G_L,
    numerical_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit fitted glucose predictions at raw blank/BLOD offline timestamps.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    full_theta : array_like
        Full 11-element ``log10`` parameter vector.
    run_ids : sequence of str
        Reactor identifiers to inspect.
    censor_floor_g_l : float, optional
        Empirical glucose censoring floor [g/L] (design assumption; defaults to
        ``EMPIRICAL_GLUCOSE_CENSOR_FLOOR_G_L``).
    numerical_overrides : mapping, optional
        Optional solver overrides forwarded to ``predict_cho_run``.

    Returns
    -------
    dict
        Censoring floor metadata, minimum positive finite glucose reading across
        all curated runs [g/L], and per-run predicted glucose concentrations at
        raw blank/BLOD timestamps [g/L], flagging entries above ``censor_floor_g_l``.
    """
    min_positive_by_run: dict[str, float] = {}
    for rid, run in case_data.runs.items():
        glc = run.values["glucose"]  # [g/L]
        pos = glc[np.isfinite(glc) & (glc > 0.0)]  # [g/L]
        if pos.size:
            min_positive_by_run[rid] = float(np.min(pos))

    per_run: dict[str, Any] = {}
    glc_col = FIELD_NAMES.index("glucose")
    for run_id in run_ids:
        run = case_data.runs[run_id]
        blod_mask = (run.times_h > 0.0) & ~np.isfinite(run.values["glucose"])
        blod_times_h = run.times_h[blod_mask]  # [h]
        entries: list[dict[str, Any]] = []
        if blod_times_h.size > 0:
            preds = predict_cho_run(
                full_theta,
                blod_times_h * SECONDS_PER_HOUR,
                run_id,
                declaration=case_data.declaration,
                case_data=case_data,
                numerical_overrides=numerical_overrides,
            )
            for t_h, g_pred in zip(blod_times_h, preds[:, glc_col]):
                g_val = float(g_pred)  # [g/L]
                entries.append(
                    {
                        "time_h": float(t_h),
                        "predicted_glucose_g_l": round(g_val, 6),
                        "exceeds_censor_floor": bool(g_val > censor_floor_g_l),
                    }
                )
        above = [e for e in entries if e["exceeds_censor_floor"]]
        per_run[run_id] = {
            "n_blod_timestamps": len(entries),
            "n_exceeding_censor_floor": len(above),
            "max_predicted_glucose_g_l": (
                max(e["predicted_glucose_g_l"] for e in entries) if entries else None
            ),
            "predictions_at_blod": entries,
        }
    return {
        "censor_floor_g_l": float(censor_floor_g_l),
        "censor_floor_note": (
            "Empirical censoring floor (design assumption): companion descriptor "
            "(Uhlendorff et al., 2026, 10.20944/preprints202611.0377.v1) states "
            "blank cells represent below-detection/quantification readings without "
            "publishing a numeric LOD. Set below the lowest positive finite curated "
            "glucose reading across all runs."
        ),
        "min_positive_curated_glucose_g_l": min(min_positive_by_run.values()),
        "min_positive_curated_glucose_by_run_g_l": min_positive_by_run,
        "runs": per_run,
    }


def evaluate_runs_diagnostics(
    case_data: ChoCaseData,
    full_theta: Sequence[float] | np.ndarray,
    run_ids: Sequence[str],
    *,
    numerical_overrides: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Evaluate residual diagnostics separately for each requested reactor run.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    full_theta : array_like
        Full 11-element ``log10`` parameter vector.
    run_ids : sequence of str
        Ordered physical reactor IDs to audit.
    numerical_overrides : mapping, optional
        Optional solver overrides.

    Returns
    -------
    dict
        Nested mapping ``run_id -> field_name -> channel_residual_diagnostics``.
    """
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for run_id in run_ids:
        exp, _ = build_run_experiment(
            case_data,
            run_id,
            case_data.noise_tcx6d.sigma_bio,
            exclude_initial_time=True,
        )
        grid_s = sampling_times(exp)  # [s]
        preds = predict_cho_run(
            full_theta,
            grid_s,
            run_id,
            declaration=exp.kwargs["declaration"],
            case_data=case_data,
            numerical_overrides=numerical_overrides,
        )
        run_metrics: dict[str, dict[str, Any]] = {}
        for col_idx, field_name in enumerate(FIELD_NAMES):
            meas = exp.measurements[field_name]
            idx = np.searchsorted(grid_s, meas.x)
            run_metrics[field_name] = channel_residual_diagnostics(
                meas, preds[idx, col_idx]
            )
        out[run_id] = run_metrics
    return out


def _current_git_revision(repo_root: Path) -> str:
    """Return the current Git ``HEAD`` commit SHA of the repository.

    Parameters
    ----------
    repo_root : pathlib.Path
        Git repository root.

    Returns
    -------
    str
        40-character commit hash, or ``'unknown'`` if Git metadata is absent.
    """
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip()
    except Exception:
        return "unknown"


def capture_calibration_record(
    case_data: ChoCaseData,
    estimator: ParameterEstimation,
    experiments: Mapping[str, Experiment],
    dropped_nans: Mapping[str, Mapping[str, list[float]]],
    diagnostics: Mapping[str, Any],
) -> CalibrationRecord:
    """Capture the converged CHO-K1 calibration in a native ``CalibrationRecord``.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset and verified digests.
    estimator : ParameterEstimation
        Converged core estimator.
    experiments : mapping of str to Experiment
        Ordered calibration experiments passed to ``estimator``.
    dropped_nans : mapping
        Dropped raw ``.xlsx`` ``NaN``/BLOD timestamps [h] per run and channel.
    diagnostics : mapping
        Screening, derivative check, tolerance refinement, identifiability,
        multi-start, profile likelihood, and held-out audit metadata.

    Returns
    -------
    CalibrationRecord
        Replayable native calibration record with ``covariance_include_mse=True``.
    """
    repo_root = case_data.example_dir.parents[2]
    revision = _current_git_revision(repo_root)
    sources: list[DataSource] = []
    for filename, digest in sorted(case_data.curated_sha256.items()):
        if filename.startswith(("EXP012_R01", "EXP012_R02")):
            role = "TCX6D fed-batch calibration observations"
        elif filename.startswith("EXP011_R01"):
            role = (
                "TCX6D fed-batch independent, intervened out-of-campaign holdout "
                "(precautionary antibiotics after EXP011_R02 contamination; "
                "modified lower impeller configuration)"
            )
        elif filename.startswith("EXP010_"):
            role = "TC-42 fed-batch compatibility and bleed audit (excluded from TCX6D fit)"
        elif filename == "recipes_extracted.json":
            role = "Piecewise-constant feed/NaOH flows and sample/bleed events"
        else:
            role = "Dataset declaration and CC BY 4.0 attribution metadata"
        sources.append(
            DataSource(
                filename,
                "experimental",
                SHARING_STATEMENT,
                uri=f"https://doi.org/{UPSTREAM_DOI}",
                sha256=digest,
                role=role,
                description=(
                    f"Curated artifact {filename} extracted deterministically from "
                    f"Uhlendorff et al. (2026) Dataset.zip (MD5={case_data.provenance['upstream']['archive']['md5']})."
                ),
            )
        )

    transformations = [
        Transformation(
            (
                f"Extract offline Countstar BioTech cell counts and offline "
                f"metabolite assays for {run_id} from raw .xlsx worksheets "
                "preserving BLOD cells as NaN (no aligned-CSV zero-fill); "
                "scale cell densities to 10^6 cells/mL mapped onto formal g/L "
                "(1 formal g/L = 10^6 cells/mL, mw = 1.0 g/mol in thermo.json); "
                "exclude t = 0 h initial-condition rows from least-squares "
                "residuals (assuming L(0) = 0 g/L and A(0) = 0 mmol/L for "
                "blank t = 0 h metabolite cells); drop per-channel NaN "
                "timestamps explicitly; apply read_observations stable paired "
                "time sort and exact hour-to-second conversion (3600 s/h)."
            ),
            fields=list(FIELD_NAMES),
            source=f"{run_id}_offline.csv",
            parameters={
                "run_id": run_id,
                "time_factor_s_per_h": SECONDS_PER_HOUR,
                "exclude_initial_time": True,
                "dropped_nan_times_h": deepcopy(dict(dropped_nans[run_id])),
            },
        )
        for run_id in CALIBRATION_RUNS
    ]
    transformations.append(
        Transformation(
            (
                "Pool matched finite replicate pairs across parallel reactors "
                "EXP012_R01 and EXP012_R02 (including finite t = 0 h pairs) to "
                "attach fixed empirical biological replicate SDs; keep "
                "Measurement.basis='concentration' for direct predict_measurements "
                "compatibility while recording species-specific basis labels and "
                "LF-normalized SHA-256 digests of inputs/thermo.json and "
                "inputs/mechanism_template.json."
            ),
            fields=list(FIELD_NAMES),
            source=None,
            parameters={
                "replicate_pairs": [list(pair) for pair in REPLICATE_PAIRS_TCX6D],
                "cell_bookkeeping_basis": CELL_BOOKKEEPING_SCALE_LABEL,
                "species_basis_labels": dict(FIELD_BASES),
                "empirical_sigma_bio": dict(case_data.noise_tcx6d.sigma_bio),
                "empirical_pair_counts": dict(case_data.noise_tcx6d.pair_counts),
                "input_sha256_lf": dict(case_data.input_sha256),
            },
        )
    )

    num_cfg = case_data.mechanism_template["numerical"]
    max_step_cfg = num_cfg.get("maximum_step") or {}
    model_solver = {
        "name": "PharmaPy ScipyBackend LSODA (working-volume + configured-kinetics)",
        "backend": str(num_cfg["backend"]),
        "method": str(num_cfg["method"]),
        "rtol": float(num_cfg["relative_tolerance"]),
        "atol": float(num_cfg["absolute_tolerance"]),
        "maximum_step_h": (
            float(max_step_cfg["value"]) if "value" in max_step_cfg else None
        ),
        "jacobian_relative_step": num_cfg.get("jacobian_relative_step"),
        "jacobian_state_scale": num_cfg.get("jacobian_state_scale"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": pkg_version("scipy"),
        "diagnostics": _json_safe_value(diagnostics),
    }

    return CalibrationRecord.from_estimation(
        estimator,
        experiments,
        case=CASE_ID,
        parameter_units=ALL_PARAMETER_UNITS,
        model=ModelRevision(
            MODEL_NAME,
            revision=revision,
            description=(
                "Schema-3 configured-kinetics + working-volume unstructured CHO-K1 "
                "fed-batch model (structurally informed by Xing et al., Biotechnol. "
                "Prog. 2010, 26(1), 208-219, DOI 10.1002/btpr.284, and hybridoma "
                "kinetic-structure precedent Jang & Barford, Biochem. Eng. J. 2000, "
                "4(2), 153-168) fitted in log10 parameter space to homogeneous "
                "TCX6D runs EXP012_R01 and EXP012_R02."
            ),
        ),
        sources=sources,
        transformations=transformations,
        model_solver=model_solver,
        covariance_include_mse=True,
    )


def verify_record_integrity(
    record: CalibrationRecord,
    case_data: ChoCaseData,
) -> None:
    """Verify full provenance, digest, parameter, and experiment integrity of a record.

    Centralized integrity check invoked by ``verify_record_replay``,
    ``cho_design.rebuild_fit_from_record``, and ``calibration_and_design.ipynb``.

    Parameters
    ----------
    record : CalibrationRecord
        Loaded calibration record to validate.
    case_data : ChoCaseData
        Verified on-disk dataset, input digests, and templates.

    Raises
    ------
    ValueError
        If case/model identity, 40-character hexadecimal ``model.revision``,
        curated ``data/`` SHA-256 digests, model ``inputs/`` SHA-256 digests
        (``thermo.json``, ``mechanism_template.json``), ``output_names`` order,
        parameter names/order/units/``optimize_flags``/bounds/fitted-in-bounds,
        required finite MSE-scaled ``covariance``, or embedded experiments
        (including ordered declaration fields and ordered measurement keys)
        disagree with ``case_data``.
    """
    if record.case != CASE_ID or record.model.name != MODEL_NAME:
        raise ValueError(
            f"Record belongs to case={record.case!r}, model={record.model.name!r}; "
            f"expected {CASE_ID!r} and {MODEL_NAME!r}."
        )

    rev = record.model.revision
    if not isinstance(rev, str) or _GIT_SHA40_RE.fullmatch(rev) is None:
        raise ValueError(
            f"Record model.revision must be a 40-character lowercase hex Git SHA; got {rev!r}."
        )

    recorded_hashes = {src.name: src.sha256 for src in record.sources}
    if recorded_hashes != case_data.curated_sha256:
        raise ValueError(
            "Record curated data SHA-256 digests do not match verified data/ files."
        )

    found_input_digests = False
    for trans in record.transformations:
        params = trans.parameters or {}
        if "input_sha256_lf" in params:
            found_input_digests = True
            recorded_inputs = dict(params["input_sha256_lf"])
            if recorded_inputs != case_data.input_sha256:
                raise ValueError(
                    "Record model input_sha256_lf digests do not match on-disk "
                    "inputs/thermo.json and inputs/mechanism_template.json."
                )
    if not found_input_digests:
        raise ValueError(
            "Record transformations lack input_sha256_lf digests for model inputs."
        )

    if record.output_names is None or list(record.output_names) != list(FIELD_NAMES):
        raise ValueError(
            f"Record output_names {record.output_names!r} differ from "
            f"expected {FIELD_NAMES!r}."
        )

    rec_names = tuple(p.name for p in record.parameters)
    if rec_names != ALL_PARAMETER_NAMES:
        raise ValueError(
            f"Record parameter names/order {rec_names!r} differ from "
            f"expected {ALL_PARAMETER_NAMES!r}."
        )
    rec_flags = tuple(bool(p.optimized) for p in record.parameters)
    if rec_flags != CORE_OPTIMIZE_FLAGS:
        raise ValueError(
            f"Record optimize_flags {rec_flags!r} differ from expected {CORE_OPTIMIZE_FLAGS!r}."
        )

    core_pos = 0
    for idx, param in enumerate(record.parameters):
        expected_unit = ALL_PARAMETER_SPECS[idx]["unit"]
        if param.units != expected_unit:
            raise ValueError(
                f"Record parameter {param.name!r} unit {param.units!r} differs "
                f"from expected {expected_unit!r}."
            )
        if not np.isclose(float(param.seed), float(ALL_PARAMETER_SEEDS[idx]), rtol=0.0, atol=RECORD_BOUNDS_ATOL):
            raise ValueError(
                f"Record parameter {param.name!r} seed {param.seed!r} differs from expected."
            )
        if param.optimized:
            if (
                param.lower is None
                or param.upper is None
                or not np.isclose(float(param.lower), float(CORE_LOWER_BOUNDS[core_pos]), rtol=0.0, atol=RECORD_BOUNDS_ATOL)
                or not np.isclose(float(param.upper), float(CORE_UPPER_BOUNDS[core_pos]), rtol=0.0, atol=RECORD_BOUNDS_ATOL)
            ):
                raise ValueError(
                    f"Record parameter {param.name!r} bounds ({param.lower!r}, {param.upper!r}) "
                    "differ from CORE_BOUNDS."
                )
            if param.fitted is None or not np.isfinite(float(param.fitted)):
                raise ValueError(
                    f"Record optimized parameter {param.name!r} lacks a finite fitted value."
                )
            if not (float(param.lower) <= float(param.fitted) <= float(param.upper)):
                raise ValueError(
                    f"Record optimized parameter {param.name!r} fitted value "
                    f"{param.fitted!r} lies outside recorded bounds "
                    f"[{param.lower!r}, {param.upper!r}]."
                )
            core_pos += 1
        else:
            if param.lower is not None or param.upper is not None:
                raise ValueError(
                    f"Record fixed parameter {param.name!r} unexpectedly carries optimization bounds."
                )

    if record.covariance is None:
        raise ValueError(
            "Record covariance must be present (non-null) for integrity verification."
        )
    if record.covariance_include_mse is not True:
        raise ValueError(
            f"Record covariance_include_mse must be True; got {record.covariance_include_mse!r}."
        )
    cov = np.asarray(record.covariance, dtype=float)
    n_opt = sum(1 for flag in CORE_OPTIMIZE_FLAGS if flag)
    if cov.shape != (n_opt, n_opt) or not np.isfinite(cov).all():
        raise ValueError(
            f"Record covariance must be finite with shape ({n_opt}, {n_opt}); "
            f"got shape {cov.shape}."
        )

    expected_exps, _ = build_calibration_experiments(case_data, CALIBRATION_RUNS)
    if tuple(record.experiments.keys()) != tuple(expected_exps.keys()):
        raise ValueError("Record experiment keys differ from CALIBRATION_RUNS.")
    for run_id, exp_expected in expected_exps.items():
        exp_actual = record.experiments[run_id]
        if exp_actual.args != exp_expected.args or exp_actual.kwargs != exp_expected.kwargs:
            raise ValueError(f"Record experiment {run_id!r} args/kwargs tampered.")
        actual_decl = exp_actual.kwargs.get("declaration")
        expected_decl = exp_expected.kwargs.get("declaration")
        if (
            not isinstance(actual_decl, Mapping)
            or not isinstance(actual_decl.get("fields"), Mapping)
            or list(actual_decl["fields"].keys()) != list(expected_decl["fields"].keys())
        ):
            raise ValueError(
                f"Record experiment {run_id!r} declaration field order differs from expected."
            )
        if list(exp_actual.measurements.keys()) != list(exp_expected.measurements.keys()):
            raise ValueError(
                f"Record experiment {run_id!r} measurement key order differs from expected."
            )
        for field_name, meas_expected in exp_expected.measurements.items():
            meas_actual = exp_actual.measurements[field_name]
            if meas_actual.basis != meas_expected.basis:
                raise ValueError(
                    f"{run_id}/{field_name}: recorded basis {meas_actual.basis!r} "
                    f"!= {meas_expected.basis!r}."
                )
            if meas_actual.units != meas_expected.units or meas_actual.event_side != meas_expected.event_side:
                raise ValueError(f"{run_id}/{field_name}: recorded units/event_side differ.")
            if not np.array_equal(meas_actual.x, meas_expected.x):
                raise ValueError(f"{run_id}/{field_name}: recorded x grid differs.")
            if not np.array_equal(meas_actual.values, meas_expected.values, equal_nan=True):
                raise ValueError(f"{run_id}/{field_name}: recorded values differ.")
            if not np.array_equal(
                meas_actual.uncertainty, meas_expected.uncertainty, equal_nan=True
            ):
                raise ValueError(f"{run_id}/{field_name}: recorded uncertainties differ.")


def verify_record_replay(
    record_path: Path = DEFAULT_RECORD_PATH,
    case_data: ChoCaseData | None = None,
    *,
    rtol: float = REPLAY_DEFAULT_RTOL,
    atol: float = REPLAY_DEFAULT_ATOL,
) -> tuple[CalibrationRecord, ParameterEstimation, np.ndarray]:
    """Load a saved ``CalibrationRecord``, audit inputs, and verify deterministic replay.

    Parameters
    ----------
    record_path : pathlib.Path, optional
        Saved ``CalibrationRecord`` JSON file.
    case_data : ChoCaseData, optional
        Pre-loaded dataset; loaded and SHA-256-verified from disk when omitted.
    rtol : float, optional
        Relative replay tolerance [-] passed to ``record.check_rerun``.
    atol : float, optional
        Absolute replay tolerance [log10 units] passed to ``record.check_rerun``.

    Returns
    -------
    record : CalibrationRecord
        Reloaded calibration record.
    rerun_estimator : ParameterEstimation
        Rebuilt and re-optimized estimator.
    diffs : numpy.ndarray
        Absolute parameter differences ``|rerun - recorded|`` [log10 units].

    Raises
    ------
    ValueError
        If case identity, ``model.revision``, curated or model-input SHA-256
        digests, parameter specification, or embedded experiments disagree with
        the verified on-disk dataset.
    RerunMismatchError
        If ``record.check_rerun`` detects parameter drift beyond ``rtol``/``atol``.
    """
    loaded = load_case_data() if case_data is None else case_data
    record = CalibrationRecord.load(record_path)
    verify_record_integrity(record, loaded)

    est_inputs = record.estimation_inputs()
    opt_inputs = record.optimizer_inputs()
    rerun_estimator = ParameterEstimation(
        partial(predict_cho_run, case_data=loaded),
        **est_inputs,
    )
    _, _, status = rerun_estimator.optimize_fn(verbose=False, **opt_inputs)
    if not status.get("success", False):
        raise RuntimeError(f"Replay optimization failed: {status.get('message')}")
    diffs = record.check_rerun(rerun_estimator, rtol=rtol, atol=atol)
    return record, rerun_estimator, diffs


def run_full_calibration_workflow(
    *,
    example_dir: Path = EXAMPLE_DIR,
    save_record_path: Path | None = DEFAULT_RECORD_PATH,
    run_screening: bool = True,
    run_multistart: bool = True,
    run_profile: bool = True,
) -> dict[str, Any]:
    """Execute the full WP3.3 ``#362`` calibration, audit, and record-replay pipeline.

    Parameters
    ----------
    example_dir : pathlib.Path, optional
        Root directory of the CHO-K1 example.
    save_record_path : pathlib.Path or None, optional
        Destination path to write and replay-verify ``CalibrationRecord`` JSON.
        Pass ``None`` to skip writing to disk.
    run_screening : bool, optional
        Whether to run the 11-parameter screening fit (default ``True``).
    run_multistart : bool, optional
        Whether to run the 3-seed multi-start repeatability check (default ``True``).
    run_profile : bool, optional
        Whether to run the profile-likelihood scan on the weakest fitted parameter
        (default ``True``).

    Returns
    -------
    dict
        Comprehensive results bundle including estimator, identifiability reports
        (both ``include_mse=False`` and ``include_mse=True``), derivative check,
        tolerance refinement, multi-start check, profile scan, residual and
        holdout diagnostics, and ``CalibrationRecord`` replay status.
    """
    case_data = load_case_data(example_dir)
    estimator, experiments, dropped_nans = fit_core_model(case_data)
    full_theta = estimator.reconstruct_params(estimator.params_convg)
    screening = (
        screen_full_parameter_vector(case_data, evaluation_point=full_theta)
        if run_screening
        else None
    )
    derivatives = verify_derivatives(estimator)
    refinement = audit_tolerance_refinement(
        case_data, derivatives, experiments=experiments
    )
    bounded_jac_rtol, clamped_jac = _sanitize_jacobian_rtol(
        derivatives.relative_error
    )
    cert_output_rtol = float(refinement["certified_output_rtol"])  # [-]
    report_abs = estimator.get_identifiability(
        include_mse=False,
        output_rtol=cert_output_rtol,
        jacobian_rtol=bounded_jac_rtol,
        param_scale=PARAM_SCALE_DECADE,
    )
    report_mse = estimator.get_identifiability(
        include_mse=True,
        output_rtol=cert_output_rtol,
        jacobian_rtol=bounded_jac_rtol,
        param_scale=PARAM_SCALE_DECADE,
    )

    multistart = (
        run_multistart_check(
            case_data,
            np.asarray(report_mse.estimates, dtype=float),
            np.asarray(report_mse.standard_errors, dtype=float),
        )
        if run_multistart
        else None
    )
    profile_obj, profile_summary = (
        profile_weakest_parameter(estimator, report_mse)
        if run_profile
        else (None, None)
    )

    calibration_residuals = evaluate_runs_diagnostics(
        case_data, full_theta, CALIBRATION_RUNS
    )
    holdout_residuals = evaluate_runs_diagnostics(
        case_data, full_theta, HOLDOUT_RUNS
    )
    post_depletion_glucose = audit_post_depletion_glucose(
        case_data, full_theta, (*CALIBRATION_RUNS, *HOLDOUT_RUNS)
    )

    diagnostics_payload: dict[str, Any] = {
        "screening_11_param": screening,
        "derivative_check": {
            "rel_step": FD_CENTRAL_REL_STEP,
            "formulas": list(derivatives.formulas),
            "steps": [float(s) for s in derivatives.steps],
            "max_abs_error": [float(e) for e in derivatives.max_abs_error],
            "relative_error": [float(e) for e in derivatives.relative_error],
            "clamped_indices": clamped_jac,
        },
        "tolerance_refinement": refinement,
        "identifiability_abs": {
            "identifiable": bool(report_abs.identifiable),
            "residual_mean_square": float(report_abs.residual_mean_square),
            "degrees_of_freedom": int(report_abs.degrees_of_freedom),
            "condition_number": float(report_abs.condition_number),
            "collinearity_index": float(report_abs.collinearity_index),
            "singular_values": [float(v) for v in report_abs.singular_values],
            "standard_errors_log10": {
                k: float(v)
                for k, v in zip(report_abs.parameter_names, report_abs.standard_errors)
            },
            "active_bounds": list(report_abs.active_bounds),
            "unresolved_parameters": list(report_abs.unresolved_parameters),
        },
        "identifiability_mse": {
            "identifiable": bool(report_mse.identifiable),
            "residual_mean_square": float(report_mse.residual_mean_square),
            "degrees_of_freedom": int(report_mse.degrees_of_freedom),
            "condition_number": float(report_mse.condition_number),
            "collinearity_index": float(report_mse.collinearity_index),
            "singular_values": [float(v) for v in report_mse.singular_values],
            "estimates_log10": {
                k: float(v)
                for k, v in zip(report_mse.parameter_names, report_mse.estimates)
            },
            "estimates_linear": {
                k: float(10.0 ** v)
                for k, v in zip(report_mse.parameter_names, report_mse.estimates)
            },
            "standard_errors_log10": {
                k: float(v)
                for k, v in zip(report_mse.parameter_names, report_mse.standard_errors)
            },
            "active_bounds": list(report_mse.active_bounds),
            "unresolved_parameters": list(report_mse.unresolved_parameters),
        },
        "multistart": multistart,
        "profile_likelihood": profile_summary,
        "calibration_residuals": calibration_residuals,
        "holdout_residuals": holdout_residuals,
        "post_depletion_glucose_audit": post_depletion_glucose,
        "empirical_noise_tcx6d": {
            "sigma_bio": dict(case_data.noise_tcx6d.sigma_bio),
            "pair_counts": dict(case_data.noise_tcx6d.pair_counts),
            "heteroscedasticity_corr": dict(
                case_data.noise_tcx6d.heteroscedasticity_corr
            ),
            "countstar_vcd_sem_median": case_data.noise_tcx6d.countstar_vcd_sem_median,
            "countstar_tcd_sem_median": case_data.noise_tcx6d.countstar_tcd_sem_median,
        },
        "empirical_noise_tc42": {
            "sigma_bio": dict(case_data.noise_tc42.sigma_bio),
            "pair_counts": dict(case_data.noise_tc42.pair_counts),
            "countstar_vcd_sem_median": case_data.noise_tc42.countstar_vcd_sem_median,
            "countstar_tcd_sem_median": case_data.noise_tc42.countstar_tcd_sem_median,
        },
    }

    record = capture_calibration_record(
        case_data, estimator, experiments, dropped_nans, diagnostics_payload
    )
    replay_diffs: np.ndarray | None = None
    if save_record_path is not None:
        save_path = Path(save_record_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        record.save(save_path)
        # Ensure LF line endings on disk.
        raw_text = save_path.read_text(encoding="utf-8")
        save_path.write_bytes(
            (raw_text.replace("\r\n", "\n").rstrip("\n") + "\n").encode("utf-8")
        )
        _, _, replay_diffs = verify_record_replay(save_path, case_data=case_data)

    return {
        "case_data": case_data,
        "estimator": estimator,
        "experiments": experiments,
        "derivatives": derivatives,
        "refinement": refinement,
        "report_abs": report_abs,
        "report_mse": report_mse,
        "full_theta": full_theta,
        "multistart": multistart,
        "profile": profile_obj,
        "profile_summary": profile_summary,
        "calibration_residuals": calibration_residuals,
        "holdout_residuals": holdout_residuals,
        "post_depletion_glucose_audit": post_depletion_glucose,
        "record": record,
        "replay_diffs": replay_diffs,
        "diagnostics": diagnostics_payload,
    }


def _print_summary(bundle: Mapping[str, Any]) -> None:
    """Print a concise human-readable calibration and audit table.

    Parameters
    ----------
    bundle : mapping
        Output returned by ``run_full_calibration_workflow``.
    """
    rep_mse: IdentifiabilityReport = bundle["report_mse"]
    rep_abs: IdentifiabilityReport = bundle["report_abs"]
    deriv: DerivativeCheck = bundle["derivatives"]
    ref = bundle["refinement"]
    print("=== CHO-K1 TCX6D Fed-Batch Core Calibration Summary ===")
    print(
        f"Identifiable (MSE/Abs): {rep_mse.identifiable} / {rep_abs.identifiable} | "
        f"s2={rep_mse.residual_mean_square:.4f} | dof={rep_mse.degrees_of_freedom} | "
        f"cond={rep_mse.condition_number:.2f} | collin={rep_mse.collinearity_index:.2f} | "
        f"active_bounds={rep_mse.active_bounds}"
    )
    print(
        f"100x Tolerance refinement max drift: {ref['certified_output_rtol']:.3e} | "
        f"max deriv rel err: {float(np.max(deriv.relative_error)):.3e}"
    )
    print(
        f"{'Parameter':16s} {'log10_est':>10s} {'SE_mse':>9s} {'SE_abs':>9s} "
        f"{'linear_est':>11s} {'deriv_err':>10s}"
    )
    for idx, name in enumerate(rep_mse.parameter_names):
        est = rep_mse.estimates[idx]
        print(
            f"{name:16s} {est:+10.4f} {rep_mse.standard_errors[idx]:9.4f} "
            f"{rep_abs.standard_errors[idx]:9.4f} {10.0**est:11.4g} "
            f"{deriv.relative_error[idx]:10.2e}"
        )
    if bundle["profile_summary"] is not None:
        ps = bundle["profile_summary"]
        print(
            f"Profile ({ps['parameter']}): 95% MSE log10={ps['interval_95_mse_log10']}, "
            f"linear={ps['interval_95_mse_linear']}"
        )
    if bundle["multistart"] is not None:
        ms = bundle["multistart"]
        print(
            f"Multi-start max spread: {ms['max_se_ratio']:.3e} * SE "
            f"(<= {ms['threshold_se_ratio']}: {ms['within_threshold']})"
        )
    if bundle["replay_diffs"] is not None:
        print(
            f"CalibrationRecord replay max |diff|: {float(np.max(bundle['replay_diffs'])):.3e}"
        )
    for label, section in (
        ("Calibration", bundle["calibration_residuals"]),
        ("Holdout", bundle["holdout_residuals"]),
    ):
        print(f"--- {label} Residuals ---")
        for run_id, ch_map in section.items():
            parts = [
                f"{ch}: RMSE={m['rmse']:.3f} bias={m['bias']:+.3f} "
                f"mse/s={m['mse_vs_stated']:.2f} cvar/s={m['centered_var_vs_stated']:.2f} "
                f"rho1={m['lag1_autocorrelation']}"
                for ch, m in ch_map.items()
            ]
            print(f"  {run_id}: " + " | ".join(parts))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for fitting, auditing, or replaying the CHO-K1 calibration.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments.

    Returns
    -------
    int
        Process exit code (0 on success).
    """
    parser = argparse.ArgumentParser(
        description="WP3.3 CHO-K1 fed-batch calibration and CalibrationRecord replay."
    )
    parser.add_argument(
        "--replay-only",
        action="store_true",
        help="Verify and replay the committed CalibrationRecord JSON without overwriting it.",
    )
    parser.add_argument(
        "--record-path",
        type=Path,
        default=DEFAULT_RECORD_PATH,
        help="CalibrationRecord JSON path to write or replay.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run the full workflow without writing the CalibrationRecord JSON.",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print machine-readable JSON diagnostics.",
    )
    args = parser.parse_args(argv)

    if args.replay_only:
        record, _, diffs = verify_record_replay(args.record_path)
        print(
            f"Replayed {record.case} from {args.record_path}: "
            f"max |diff| = {float(np.max(diffs)):.3e} log10 units."
        )
        return 0

    bundle = run_full_calibration_workflow(
        save_record_path=None if args.no_save else args.record_path,
    )
    if args.json_summary:
        print(json.dumps(bundle["diagnostics"], indent=2))
    else:
        _print_summary(bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
