"""WP3.3 (#363) local D-optimal model-based experiment design for CHO-K1 fed-batch.

Ranks physically feasible next CHO-K1 bioreactor experiments around the accepted
TCX6D calibration via ``PharmaPy.ExperimentDesign.rank_experiments`` using raw
prediction sensitivities (``[observation unit / parameter unit]``) and
``relative_noise=True`` matched to the MSE-scaled ``IdentifiabilityReport``.

Covers:
1. Primary full-rank D-optimal ranking across seven named candidates
   (``baseline_repeat_fedbatch``, ``low_s0_early_depletion_batch``,
   ``delayed_step_feed_probe``, ``high_feed_lactate_lever``,
   ``transition_dense_sampling``, ``vcd_only_late_sampling``, and
   ``overfill_feed_infeasible`` triggering ``status == 'failed'`` when the
   0.80 L conservative design volume envelope — and 1.00 L equipment maximum
   working volume — is exceeded).
2. Availability-aware (BLOD-masked) D-optimal sensitivity rerun masking
   prospective scheduled glucose observations whose nominal predicted
   concentration at ``theta_hat`` falls below the empirical censoring floor
   (``0.10 g/L``, design assumption), applying the exact same mask to both
   sensitivity rows and noise-covariance rows/columns.
3. AR(1) dense-SPD correlated-noise robustness rerun derived from the empirical
   lag-1 calibration residual autocorrelations.
4. Augmented ``(p - 1)``-rank diagnostic (adding the Arrhenius temperature-shift
   sensitivity ``responses.alpha_T`` [1/K] that has exact zero information under
   isothermal 37 degC calibration), computing ``responses.alpha_T`` sensitivity
   on constant-temperature candidates via the exact analytical chain rule
   ``(delta_T_K / ln(10)) * d_y/d_log10(mu_max)`` so ``temp_shift_33c_fedbatch``
   properly exhibits ``candidate_rank == 6`` alone and repairs pooled rank
   ``6 -> 7`` (``status == 'ranked'``), while ``baseline_repeat_fedbatch``
   remains ``candidate_rank == 6``, ``combined_rank == 6``
   (``status == 'rank_deficient'``).

All D-optimal gains, uncertainty-volume ratios, and predicted SE reductions are
local linearized Gauss-Newton Fisher forecasts conditioned on ``theta_hat``,
distinct from experimental validation.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from PharmaPy.ExperimentDesign import (
    CandidateExperiment,
    ExperimentDesignReport,
    rank_experiments,
)
from PharmaPy.ParamEstim import ParameterEstimation
from PharmaPy.Records import CalibrationRecord
from PharmaPy.StatsModule import IdentifiabilityReport

if __package__:
    from . import cho_calibration as cal
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cho_calibration as cal  # type: ignore[no-redef]


# Equipment maximum working volume [L] documented in Uhlendorff et al. (2026)
# companion descriptor (10.20944/preprints202611.0377.v1). Historical fed-batch
# runs operate around ~0.55-0.8 L (EXP012_R02 reaches 0.80263 L logged at 219 h,
# inline peak 0.80761 L; EXP010_R01 peaks at 0.86676 L prior to bleed draws).
EQUIPMENT_MAX_VESSEL_VOLUME_L = 1.0  # [L]
# Conservative MBDoE design working-volume ceiling [L] (design assumption
# leaving 0.20 L headspace below the 1.0 L equipment maximum working volume).
MAX_VESSEL_VOLUME_L = 0.80  # [L]
# Reference temperature of the isothermal TCX6D calibration runs (~37 degC).
REFERENCE_TEMP_K = 310.15  # [K]
# Nominal CHO Arrhenius growth-rate temperature sensitivity near 37 degC
# (modeling/design assumption corresponding to Q10 ~ 1.8 => ln(1.8) / 10 K
# = 0.0588 ~ 0.059 1/K; Yoon, Song, & Lee, Biotechnol. Bioeng. 2003, 82(3),
# 289-298 and Fox, Patel, Yap, & Wang, Biotechnol. Bioeng. 2004, 85(2),
# 177-184 qualitatively motivate hypothermic 37 -> 33 degC growth reduction,
# not this specific numeric Q10 assumption).
NOMINAL_ALPHA_T_PER_K = 0.059  # [1/K]
# Bounds for augmented temperature-sensitivity parameter [1/K] (design
# assumption spanning Q10 in [1.0, 4.48]).
ALPHA_T_LOWER_PER_K = 0.0  # [1/K]
ALPHA_T_UPPER_PER_K = 0.15  # [1/K]
# Upper cap on empirical AR(1) lag-1 correlation [-] for SPD robustness check
# (design choice: retains strong positive correlation while avoiding singular rho -> 1).
AR1_MAX_RHO = 0.85  # [-]
# Reference offline sampling spacing [h] in TCX6D calibration: EXP012 has 15
# post-inoculation intervals over 219.0 h (mean 219.0 / 15 = 14.6 h, reflecting
# a twice-daily ~8 h / ~16 h alternating sampling cadence).
REFERENCE_SAMPLE_DT_H = 14.6  # [h]
# Feed and base solution density [kg/L] matching data/provenance.json.
CANDIDATE_STOCK_DENSITY_KG_L = 1.0  # [kg/L]
# Standard Sartorius/Xell 4Cell Basic Feed glucose concentration [g/L].
BASIC_FEED_GLUCOSE_G_L = 20.0  # [g/L]
# Enriched glucose feed concentration [g/L] for the lactate-lever candidate
# (design assumption within typical industrial CHO glucose feed range 20-50 g/L).
HIGH_FEED_GLUCOSE_G_L = 35.0  # [g/L]
# Empirical glucose censoring floor [g/L] (design assumption shared with
# cho_calibration.EMPIRICAL_GLUCOSE_CENSOR_FLOOR_G_L) used for availability-
# aware (BLOD-masked) prospective MBDoE ranking.
GLUCOSE_CENSOR_FLOOR_G_L = cal.EMPIRICAL_GLUCOSE_CENSOR_FLOOR_G_L  # [g/L]
# Forward finite-difference step in log10 units for candidate sensitivity matrices,
# matched to sqrt(WORKING_RTOL) (identical scheme to ParameterEstimation, verified
# within <1e-3 relative difference of central differences while cutting candidate
# ODE solves from 12 to 7 and reusing the unperturbed nominal pass for BLOD masking).
CANDIDATE_FD_STEP_LOG10 = cal.FD_FORWARD_STEP  # [log10 units]
# Finite-difference step [1/K] for alpha_T when numeric FD is needed (e.g.
# non-constant-temperature plans or verification checks against the analytical
# constant-temperature chain rule).
CANDIDATE_FD_STEP_ALPHA_T = 1.0e-3  # [1/K]
# Characteristic parameter scale [1/K] for alpha_T in trust-region and SVD
# conditioning (design choice matching decade order of magnitude).
ALPHA_T_PARAM_SCALE = 0.1  # [1/K]
# Conservative Jacobian relative error floor [-] used for the augmented
# rank-deficient baseline where alpha_T has exact zero sensitivity on isothermal runs.
AUGMENTED_JACOBIAN_RTOL = 1.0e-3  # [-]
# Default fallback output relative tolerance [-] for build_augmented_rank_deficient_fit
# when a caller does not pass a refinement-certified output_rtol (design assumption).
DEFAULT_AUGMENTED_OUTPUT_RTOL = 1.0e-5  # [-]
# Fallback per-parameter derivative relative error [-] when a saved record omits
# derivative_check diagnostics (design assumption matching AUGMENTED_JACOBIAN_RTOL).
DEFAULT_FALLBACK_DERIV_RTOL = 1.0e-3  # [-]
# Relative parity tolerance [-] verifying that the Jacobian-rebuilt covariance
# at the integrity-verified recorded optimum matches CalibrationRecord.covariance.
REBUILD_COV_RTOL = 1.0e-3  # [-]
# Exact fraction-to-percent factor [%] and timestamp-equality tolerance [h].
PERCENT_FACTOR = 100.0  # [%]
EVENT_TIME_ATOL_H = 1.0e-9  # [h]

FORECAST_DISCLAIMER = (
    "Local linearized Gauss-Newton Fisher forecast conditioned on accepted "
    "theta_hat and fixed covariance; experimental execution is required to "
    "validate predicted uncertainty reductions."
)


# Seven primary candidate experiment designs spanning baseline replication,
# early depletion, delayed step feeding, elevated lactate inhibition,
# transition-dense sampling, minimal VCD-only late sampling, and vessel overfill.
# Tuple schemas (units):
# - feed_segments: (t_start [h], t_end [h], volume_flow [L/h], glucose_conc [g/L])
# - base_segments: (t_start [h], t_end [h], volume_flow [L/h])
# - sample_times_h: list of sampling timestamps [h] per channel
CANDIDATE_PLANS: dict[str, dict[str, Any]] = {
    "baseline_repeat_fedbatch": {
        "description": "Repeat of EXP012-like TCX6D fed-batch protocol (20 g/L feed from 48 h).",
        "mode": "fed-batch",
        "initial_volume_l": 0.545,  # [L]
        "runtime_h": 216.0,  # [h]
        "delta_t_k": 0.0,  # [K]
        "initial_concentrations": {
            "viable_cells": 0.40,  # [10^6 cells/mL]
            "dead_cells": 0.05,  # [10^6 cells/mL]
            "glucose": 6.80,  # [g/L]
            "lactate": 0.0,  # [g/L]
            "ammonium": 0.0,  # [mmol/L]
        },
        "feed_segments": [
            (48.0, 120.0, 0.0029, BASIC_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
            (120.0, 216.0, 0.0006, BASIC_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
        ],
        "base_segments": [
            (48.0, 120.0, 0.00068),  # ([h], [h], [L/h])
        ],
        "sample_volume_l": 0.005,  # [L] per offline sample
        "sample_times_h": {
            ch: [16.0, 24.0, 40.0, 48.0, 72.0, 90.0, 112.0, 120.0, 136.0, 144.0, 160.0, 168.0, 184.0, 192.0, 216.0]  # [h]
            for ch in cal.FIELD_NAMES
        },
    },
    "low_s0_early_depletion_batch": {
        "description": "Low-initial-glucose (2.5 g/L) batch run with dense sampling through early depletion and death onset.",
        "mode": "batch",
        "initial_volume_l": 0.600,  # [L]
        "runtime_h": 144.0,  # [h]
        "delta_t_k": 0.0,  # [K]
        "initial_concentrations": {
            "viable_cells": 0.50,  # [10^6 cells/mL]
            "dead_cells": 0.05,  # [10^6 cells/mL]
            "glucose": 2.50,  # [g/L]
            "lactate": 0.0,  # [g/L]
            "ammonium": 0.0,  # [mmol/L]
        },
        "feed_segments": [],  # ([h], [h], [L/h], [g/L])
        "base_segments": [],  # ([h], [h], [L/h])
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            ch: [12.0, 24.0, 36.0, 44.0, 52.0, 60.0, 68.0, 76.0, 84.0, 92.0, 100.0, 112.0, 124.0, 136.0, 144.0]  # [h]
            for ch in cal.FIELD_NAMES
        },
    },
    "delayed_step_feed_probe": {
        "description": "Low-glucose batch (4.5 g/L) followed by a sharp delayed feed pulse (72-136 h) and starvation tail.",
        "mode": "fed-batch",
        "initial_volume_l": 0.545,  # [L]
        "runtime_h": 216.0,  # [h]
        "delta_t_k": 0.0,  # [K]
        "initial_concentrations": {
            "viable_cells": 0.45,  # [10^6 cells/mL]
            "dead_cells": 0.05,  # [10^6 cells/mL]
            "glucose": 4.50,  # [g/L]
            "lactate": 0.0,  # [g/L]
            "ammonium": 0.0,  # [mmol/L]
        },
        "feed_segments": [
            (72.0, 136.0, 0.0040, BASIC_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
        ],
        "base_segments": [
            (72.0, 136.0, 0.0005),  # ([h], [h], [L/h])
        ],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            ch: [18.0, 36.0, 54.0, 66.0, 72.0, 84.0, 96.0, 108.0, 120.0, 136.0, 152.0, 168.0, 184.0, 200.0, 216.0]  # [h]
            for ch in cal.FIELD_NAMES
        },
    },
    "high_feed_lactate_lever": {
        "description": "Sustained high-glucose feed (35 g/L stock) driving elevated lactate accumulation (>10 g/L) to sharpen K_iL.",
        "mode": "fed-batch",
        "initial_volume_l": 0.500,  # [L]
        "runtime_h": 216.0,  # [h]
        "delta_t_k": 0.0,  # [K]
        "initial_concentrations": {
            "viable_cells": 0.45,  # [10^6 cells/mL]
            "dead_cells": 0.05,  # [10^6 cells/mL]
            "glucose": 8.00,  # [g/L]
            "lactate": 0.0,  # [g/L]
            "ammonium": 0.0,  # [mmol/L]
        },
        "feed_segments": [
            (36.0, 168.0, 0.0022, HIGH_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
        ],
        "base_segments": [
            (36.0, 168.0, 0.00045),  # ([h], [h], [L/h])
        ],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            ch: [16.0, 36.0, 52.0, 68.0, 84.0, 100.0, 116.0, 132.0, 148.0, 164.0, 176.0, 188.0, 196.0, 206.0, 216.0]  # [h]
            for ch in cal.FIELD_NAMES
        },
    },
    "transition_dense_sampling": {
        "description": "EXP012-like fed-batch with 20 dense samples concentrated across the 72-156 h peak-VCD and depletion window.",
        "mode": "fed-batch",
        "initial_volume_l": 0.545,  # [L]
        "runtime_h": 216.0,  # [h]
        "delta_t_k": 0.0,  # [K]
        "initial_concentrations": {
            "viable_cells": 0.40,  # [10^6 cells/mL]
            "dead_cells": 0.05,  # [10^6 cells/mL]
            "glucose": 6.80,  # [g/L]
            "lactate": 0.0,  # [g/L]
            "ammonium": 0.0,  # [mmol/L]
        },
        "feed_segments": [
            (48.0, 120.0, 0.0029, BASIC_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
            (120.0, 216.0, 0.0006, BASIC_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
        ],
        "base_segments": [
            (48.0, 120.0, 0.00068),  # ([h], [h], [L/h])
        ],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            ch: [
                24.0, 48.0, 72.0, 84.0, 90.0, 96.0, 102.0, 108.0, 114.0, 120.0,
                126.0, 132.0, 138.0, 144.0, 150.0, 156.0, 168.0, 184.0, 200.0, 216.0,
            ]  # [h]
            for ch in cal.FIELD_NAMES
        },
    },
    "vcd_only_late_sampling": {
        "description": "Low-information late-stage schedule measuring only viable_cells at 3 timestamps (candidate_rank <= 3).",
        "mode": "fed-batch",
        "initial_volume_l": 0.485,  # [L], keeps peak volume 0.790 L <= 0.80 L with only 3 samples
        "runtime_h": 216.0,  # [h]
        "delta_t_k": 0.0,  # [K]
        "initial_concentrations": {
            "viable_cells": 0.40,  # [10^6 cells/mL]
            "dead_cells": 0.05,  # [10^6 cells/mL]
            "glucose": 6.80,  # [g/L]
            "lactate": 0.0,  # [g/L]
            "ammonium": 0.0,  # [mmol/L]
        },
        "feed_segments": [
            (48.0, 120.0, 0.0029, BASIC_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
            (120.0, 216.0, 0.0006, BASIC_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
        ],
        "base_segments": [
            (48.0, 120.0, 0.00068),  # ([h], [h], [L/h])
        ],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            "viable_cells": [168.0, 192.0, 216.0],  # [h]
        },
    },
    "overfill_feed_infeasible": {
        "description": (
            "Infeasible high-rate feed peaking at 1.121 L, violating both the "
            "0.80 L conservative design envelope and the 1.00 L equipment maximum "
            "working volume (must return status='failed')."
        ),
        "mode": "fed-batch",
        "initial_volume_l": 0.580,  # [L]
        "runtime_h": 216.0,  # [h]
        "delta_t_k": 0.0,  # [K]
        "initial_concentrations": {
            "viable_cells": 0.40,  # [10^6 cells/mL]
            "dead_cells": 0.05,  # [10^6 cells/mL]
            "glucose": 6.80,  # [g/L]
            "lactate": 0.0,  # [g/L]
            "ammonium": 0.0,  # [mmol/L]
        },
        "feed_segments": [
            (36.0, 180.0, 0.0035, BASIC_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
        ],
        "base_segments": [
            (36.0, 180.0, 0.0005),  # ([h], [h], [L/h])
        ],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            ch: [24.0, 48.0, 72.0, 96.0, 120.0, 144.0, 168.0, 192.0, 216.0]  # [h]
            for ch in cal.FIELD_NAMES
        },
    },
}

# Hypothermic 33 degC candidate (delta_T_K = -4.0 K) for augmented rank repair.
AUGMENTED_TEMP_SHIFT_PLAN: dict[str, Any] = {
    "description": (
        "Hypothermic 33 degC (delta_T_K = -4.0 K) TCX6D fed-batch protocol "
        "(candidate_rank = 6 alone; repairs pooled rank 6 -> 7 with 37 degC baseline)."
    ),
    "mode": "fed-batch",
    "initial_volume_l": 0.545,  # [L]
    "runtime_h": 216.0,  # [h]
    "delta_t_k": -4.0,  # [K], 33 degC hypothermic CHO culture shift
    "initial_concentrations": {
        "viable_cells": 0.40,  # [10^6 cells/mL]
        "dead_cells": 0.05,  # [10^6 cells/mL]
        "glucose": 6.80,  # [g/L]
        "lactate": 0.0,  # [g/L]
        "ammonium": 0.0,  # [mmol/L]
    },
    "feed_segments": [
        (48.0, 120.0, 0.0029, BASIC_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
        (120.0, 216.0, 0.0006, BASIC_FEED_GLUCOSE_G_L),  # ([h], [h], [L/h], [g/L])
    ],
    "base_segments": [
        (48.0, 120.0, 0.00068),  # ([h], [h], [L/h])
    ],
    "sample_volume_l": 0.005,  # [L]
    "sample_times_h": {
        ch: [16.0, 24.0, 40.0, 48.0, 72.0, 90.0, 112.0, 120.0, 136.0, 144.0, 160.0, 168.0, 184.0, 192.0, 216.0]  # [h]
        for ch in cal.FIELD_NAMES
    },
}


def ar1_time_covariance(
    sigma: float,
    times_h: Sequence[float] | np.ndarray,
    rho: float,
    *,
    dt_ref_h: float = REFERENCE_SAMPLE_DT_H,
) -> np.ndarray:
    """Build a strictly SPD continuous-time AR(1) (Ornstein-Uhlenbeck) covariance.

    Computes ``C_ij = sigma**2 * rho**(|t_i - t_j| / dt_ref_h)`` [unit**2].
    For any strictly increasing ``times_h`` and ``0 <= rho < 1``, this kernel is
    strictly positive definite and reduces to ``sigma**2 * I`` when ``rho == 0``
    and to discrete AR(1) ``sigma**2 * rho**|i - j|`` when samples are spaced
    by ``dt_ref_h``.

    Parameters
    ----------
    sigma : float
        Marginal standard deviation [observation unit], strictly positive.
    times_h : array_like
        Strictly increasing sampling timestamps [h], shape ``(n,)``.
    rho : float
        Autocorrelation over one ``dt_ref_h`` lag [-], in ``[0, 1)``.
    dt_ref_h : float, optional
        Reference lag duration [h], strictly positive. Defaults to
        ``REFERENCE_SAMPLE_DT_H``.

    Returns
    -------
    numpy.ndarray
        Symmetric positive-definite covariance matrix, shape ``(n, n)``
        [observation unit**2].

    Raises
    ------
    ValueError
        If ``sigma``, ``rho``, ``dt_ref_h``, or ``times_h`` is invalid.
    """
    if not (np.isfinite(sigma) and sigma > 0.0):
        raise ValueError(f"sigma must be finite and positive; got {sigma!r}.")
    if not (np.isfinite(rho) and 0.0 <= rho < 1.0):
        raise ValueError(f"rho must lie in [0, 1); got {rho!r}.")
    if not (np.isfinite(dt_ref_h) and dt_ref_h > 0.0):
        raise ValueError(f"dt_ref_h must be finite and positive; got {dt_ref_h!r}.")
    t_arr = np.asarray(times_h, dtype=float)  # [h]
    if t_arr.ndim != 1 or t_arr.size == 0 or not np.isfinite(t_arr).all():
        raise ValueError("times_h must be a nonempty 1-D finite array.")
    if t_arr.size > 1 and np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("times_h must be strictly increasing for SPD AR(1) covariance.")
    if rho == 0.0:
        return (float(sigma) ** 2) * np.eye(t_arr.size, dtype=float)
    lags = np.abs(np.subtract.outer(t_arr, t_arr)) / float(dt_ref_h)  # [-]
    cov = (float(sigma) ** 2) * (float(rho) ** lags)  # [observation unit**2]
    return 0.5 * (cov + cov.T)


def plan_volume_profile(plan: Mapping[str, Any]) -> tuple[float, float]:
    """Compute exact working-volume envelope ``(min_l, max_l)`` for a candidate plan.

    Parameters
    ----------
    plan : mapping
        Candidate experiment specification.

    Returns
    -------
    min_volume_l : float
        Minimum working volume across the batch/fed-batch schedule [L].
    max_volume_l : float
        Maximum working volume across the schedule [L].
    """
    v_cur = float(plan["initial_volume_l"])  # [L]
    v_min = v_cur  # [L]
    v_max = v_cur  # [L]
    runtime_h = float(plan["runtime_h"])  # [h]
    sample_vol_l = float(plan["sample_volume_l"])  # [L]

    # Collect unique sample withdrawal instants across all sampled channels.
    sample_instants = sorted(
        {
            float(t_h)
            for times in plan["sample_times_h"].values()
            for t_h in times
            if 0.0 < float(t_h) <= runtime_h
        }
    )  # [h]
    flow_times: set[float] = {0.0, runtime_h}
    for t_start, t_end, _, _ in plan["feed_segments"]:
        flow_times.update((float(t_start), float(t_end)))
    for t_start, t_end, _ in plan["base_segments"]:
        flow_times.update((float(t_start), float(t_end)))
    grid = sorted(flow_times | set(sample_instants))  # [h]

    def _active_rate(t_mid: float) -> float:
        """Compute total piecewise-constant inlet flow rate at a segment midpoint.

        Parameters
        ----------
        t_mid : float
            Segment midpoint timestamp [h].

        Returns
        -------
        float
            Combined feed plus base inlet volumetric flow rate [L/h].
        """
        rate = 0.0  # [L/h]
        for a, b, q_l_h, _ in plan["feed_segments"]:
            if a <= t_mid < b:
                rate += float(q_l_h)
        for a, b, q_l_h in plan["base_segments"]:
            if a <= t_mid < b:
                rate += float(q_l_h)
        return rate

    sample_set = set(sample_instants)
    for t_a, t_b in zip(grid[:-1], grid[1:]):
        dt_h = t_b - t_a  # [h]
        if dt_h > 0.0:
            v_cur += _active_rate(0.5 * (t_a + t_b)) * dt_h  # [L]
            v_min = min(v_min, v_cur)
            v_max = max(v_max, v_cur)
        if t_b in sample_set:
            v_cur -= sample_vol_l  # [L]
            v_min = min(v_min, v_cur)
            v_max = max(v_max, v_cur)
    return v_min, v_max


def build_candidate_case_document(
    case_data: cal.ChoCaseData,
    plan_name: str,
    plan: Mapping[str, Any],
    *,
    max_volume_l: float = MAX_VESSEL_VOLUME_L,
) -> dict[str, Any]:
    """Compile a candidate experiment plan into a schema-3 bioreactor document.

    Enforces the vessel working-volume feasibility constraint
    ``max_t V(t) <= max_volume_l`` and positivity ``min_t V(t) > 0``.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset providing ``mechanism_template``.
    plan_name : str
        Candidate identifier used as the recipe name and in error messages.
    plan : mapping
        Candidate control and sampling specification.
    max_volume_l : float, optional
        Maximum permitted working volume [L]. Defaults to ``MAX_VESSEL_VOLUME_L``.

    Returns
    -------
    dict
        Schema-3 bioreactor input document ready for
        ``simulate_bioreactor_measurements``.

    Raises
    ------
    ValueError
        If the planned volume trajectory exceeds ``max_volume_l`` or drops
        below zero.
    """
    v_min_l, v_max_l = plan_volume_profile(plan)  # [L], [L]
    if v_max_l > max_volume_l:
        equip_note = (
            f" (and exceeds the {EQUIPMENT_MAX_VESSEL_VOLUME_L:.2f} L equipment maximum working volume)"
            if v_max_l > EQUIPMENT_MAX_VESSEL_VOLUME_L
            else ""
        )
        raise ValueError(
            f"Candidate {plan_name!r} violates vessel working-volume design limit: "
            f"peak V = {v_max_l:.3f} L exceeds {max_volume_l:.2f} L{equip_note}."
        )
    if v_min_l <= 0.0:
        raise ValueError(
            f"Candidate {plan_name!r} drains reactor volume to {v_min_l:.3f} L <= 0."
        )

    doc = deepcopy(case_data.mechanism_template)
    v0_l = float(plan["initial_volume_l"])  # [L]
    runtime_h = float(plan["runtime_h"])  # [h]
    delta_t_k = float(plan.get("delta_t_k", 0.0))  # [K]
    ic = plan["initial_concentrations"]
    doc["state"]["species"] = {
        "unit": "g",
        "amounts": {
            "viable_cells": float(ic["viable_cells"]) * v0_l,
            "dead_cells": float(ic["dead_cells"]) * v0_l,
            "glucose": float(ic["glucose"]) * v0_l,
            "lactate": float(ic["lactate"]) * v0_l,
            "ammonium": float(ic["ammonium"]) * cal.AMMONIUM_G_PER_MMOL * v0_l,
        },
    }

    # Build ordered schema-3 events from feed segments, base segments, and samples.
    events: list[dict[str, Any]] = []
    # Track feed transitions cleanly so zero-flow only stops active inlets.
    feed_segs = sorted(plan["feed_segments"], key=lambda seg: float(seg[0]))
    for idx, (t_start, t_end, q_l_h, c_glc) in enumerate(feed_segs):
        events.append(
            {
                "time": float(t_start),
                "event_type": "flow",
                "inlet": "feed",
                "volume_flow": {"unit": "L/h", "value": float(q_l_h)},
                "concentrations": {
                    "unit": "g/L",
                    "values": {"glucose": float(c_glc)},
                },
                "density": {"unit": "kg/L", "value": CANDIDATE_STOCK_DENSITY_KG_L},
                "composition": "supplied",
            }
        )
        next_start = float(feed_segs[idx + 1][0]) if idx + 1 < len(feed_segs) else None
        if next_start is None or abs(next_start - float(t_end)) > EVENT_TIME_ATOL_H:
            events.append(
                {
                    "time": float(t_end),
                    "event_type": "flow",
                    "inlet": "feed",
                    "volume_flow": {"unit": "L/h", "value": 0.0},
                }
            )

    base_segs = sorted(plan["base_segments"], key=lambda seg: float(seg[0]))
    for idx, (t_start, t_end, q_l_h) in enumerate(base_segs):
        events.append(
            {
                "time": float(t_start),
                "event_type": "flow",
                "inlet": "base",
                "volume_flow": {"unit": "L/h", "value": float(q_l_h)},
                "concentrations": {"unit": "g/L", "values": {}},
                "density": {"unit": "kg/L", "value": CANDIDATE_STOCK_DENSITY_KG_L},
                "composition": "nutrient-free",
            }
        )
        next_start = float(base_segs[idx + 1][0]) if idx + 1 < len(base_segs) else None
        if next_start is None or abs(next_start - float(t_end)) > EVENT_TIME_ATOL_H:
            events.append(
                {
                    "time": float(t_end),
                    "event_type": "flow",
                    "inlet": "base",
                    "volume_flow": {"unit": "L/h", "value": 0.0},
                }
            )

    sample_vol_l = float(plan["sample_volume_l"])  # [L]
    sample_instants = sorted(
        {
            float(t_h)
            for times in plan["sample_times_h"].values()
            for t_h in times
            if 0.0 < float(t_h) <= runtime_h
        }
    )  # [h]
    for t_samp in sample_instants:
        events.append(
            {
                "time": t_samp,
                "event_type": "sample",
                "volume": {"unit": "L", "value": sample_vol_l},
            }
        )

    events.sort(key=lambda ev: float(ev["time"]))
    doc["operation"].update(
        {
            "carrier_density_kg_l": 1.0,
            "carrier_species": "water",
            "initial_mass_kg": v0_l,
            "initial_volume": {"unit": "L", "value": v0_l},
            "mode": str(plan["mode"]),
            "runtime": {"unit": "h", "value": runtime_h},
            "temperature_k": REFERENCE_TEMP_K + delta_t_k,
            "volume_policy": "working-volume",
            "conditions": {"delta_T_K": delta_t_k},
            "recipe": {
                "name": plan_name,
                "require_complete_inputs": True,
                "time_unit": "h",
            },
        }
    )
    doc["recipes"] = {plan_name: events}
    return doc


def candidate_noise_covariance(
    plan: Mapping[str, Any],
    sigma_bio: Mapping[str, float],
    *,
    rho_by_channel: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Build observation noise covariance for a candidate's stacked channel vector.

    Observation order is ``cal.FIELD_NAMES`` (filtered to channels present in
    ``plan['sample_times_h']``), then ascending sample times within each channel.

    Parameters
    ----------
    plan : mapping
        Candidate specification containing ``sample_times_h``.
    sigma_bio : mapping of str to float
        Empirical biological replicate SD [channel unit] per channel.
    rho_by_channel : mapping of str to float, optional
        Lag-1 AR(1) correlation [-] per channel. When ``None`` (default),
        observations are independent (diagonal variance matrix).

    Returns
    -------
    numpy.ndarray
        Symmetric positive-definite covariance matrix [obs_i unit * obs_j unit].
    """
    blocks: list[np.ndarray] = []
    for field_name in cal.FIELD_NAMES:
        times_h = plan["sample_times_h"].get(field_name)
        if not times_h:
            continue
        sigma = float(sigma_bio[field_name])  # [field unit]
        rho = 0.0 if rho_by_channel is None else float(rho_by_channel.get(field_name, 0.0))
        blocks.append(ar1_time_covariance(sigma, times_h, rho))
    total = sum(blk.shape[0] for blk in blocks)
    cov = np.zeros((total, total), dtype=float)
    offset = 0
    for blk in blocks:
        size = blk.shape[0]
        cov[offset : offset + size, offset : offset + size] = blk
        offset += size
    return cov


def _design_candidate_digest(
    case_doc: Mapping[str, Any],
    sampled_fields: Sequence[str],
    sample_times_h: Mapping[str, Sequence[float]],
    declaration_fields: Mapping[str, Any],
    thermo_path: Path,
    *,
    fixed_theta_full: np.ndarray | None = None,
) -> str:
    """Compute a canonical SHA-256 digest of a candidate's effective forward-solve inputs.

    Encodes the complete schema-3 ``case_doc`` (including initial conditions,
    events, ``delta_T_K``, mechanism parameters, and ``numerical``/solver
    settings), exact ordered sampling schedule, observation declaration fields,
    ``thermo.json`` contents, and optionally ``fixed_theta_full``.

    Parameters
    ----------
    case_doc : mapping
        Effective schema-3 bioreactor document for the candidate plan.
    sampled_fields : sequence of str
        Ordered channel names sampled by the candidate.
    sample_times_h : mapping of str to sequence of float
        Per-channel sampling timestamps [h].
    declaration_fields : mapping
        Observation declaration ``fields`` mapping.
    thermo_path : pathlib.Path
        Path to ``thermo.json``.
    fixed_theta_full : numpy.ndarray, optional
        Optional full 11-element baseline ``log10`` parameter vector supplying
        fixed parameters during sensitivity evaluation.

    Returns
    -------
    str
        Lowercase 64-character SHA-256 hex digest.
    """
    payload: dict[str, Any] = {
        "case_doc": case_doc,
        "sample_schedule": [
            [field, [float(t) for t in sample_times_h[field]]]
            for field in sampled_fields
        ],
        "declaration_fields": [
            [field, declaration_fields[field]] for field in sampled_fields
        ],
        "thermo_sha256": cal.lf_sha256_bytes(Path(thermo_path).read_bytes()),
    }
    if fixed_theta_full is not None:
        payload["fixed_theta_full"] = [
            float(v) for v in np.asarray(fixed_theta_full, dtype=float)
        ]
    return cal._canonical_json_sha256(payload)


def compute_candidate_observation_mask(
    case_data: cal.ChoCaseData,
    plan_name: str,
    plan: Mapping[str, Any],
    full_theta: np.ndarray,
    *,
    glucose_censor_floor_g_l: float = GLUCOSE_CENSOR_FLOOR_G_L,
    max_volume_l: float = MAX_VESSEL_VOLUME_L,
    nominal_cache: dict[tuple[Any, ...], np.ndarray] | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Compute a BLOD-availability mask for a candidate's stacked observations.

    Evaluates (or reuses from ``nominal_cache``) the candidate's nominal
    prediction at ``full_theta`` and masks out scheduled ``glucose``
    observations whose nominal predicted concentration falls below
    ``glucose_censor_floor_g_l`` (design assumption). Non-glucose channels
    remain unmasked. For volume-infeasible plans, returns ``mask=None`` so
    ``rank_experiments`` still routes them through ``sensitivities_callback``
    to record ``status == 'failed'``.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    plan_name : str
        Candidate identifier.
    plan : mapping
        Candidate control and sampling specification.
    full_theta : numpy.ndarray
        Full 11-element ``log10`` parameter vector at ``theta_hat``.
    glucose_censor_floor_g_l : float, optional
        Empirical glucose censoring floor [g/L] (design assumption; defaults to
        ``GLUCOSE_CENSOR_FLOOR_G_L``).
    max_volume_l : float, optional
        Maximum permitted working volume [L] (defaults to ``MAX_VESSEL_VOLUME_L``).
    nominal_cache : dict, optional
        Optional cache keyed by ``(plan_name, candidate_digest, full_theta_tuple)``
        mapping to the stacked nominal prediction vector already computed during
        forward-FD sensitivity evaluation.

    Returns
    -------
    keep_mask : numpy.ndarray or None
        1-D boolean array aligned with the candidate's stacked observation
        vector (``True`` = retained, ``False`` = masked BLOD glucose), or
        ``None`` when the plan is volume-infeasible.
    audit : dict
        Summary counts, masked glucose timestamps [h], and censoring floor [g/L].
    """
    sampled_fields = [
        field for field in cal.FIELD_NAMES if plan["sample_times_h"].get(field)
    ]
    n_total = sum(len(plan["sample_times_h"][f]) for f in sampled_fields)  # [-]
    v_min_l, v_max_l = plan_volume_profile(plan)  # [L], [L]
    if v_max_l > max_volume_l or v_min_l <= 0.0:
        return None, {
            "feasible": False,
            "censor_floor_g_l": float(glucose_censor_floor_g_l),
            "n_total_obs": int(n_total),
            "n_retained_obs": 0,
            "n_masked_glucose_obs": 0,
            "masked_glucose_times_h": [],
        }

    case_doc = build_candidate_case_document(
        case_data, plan_name, plan, max_volume_l=max_volume_l
    )
    doc_digest = _design_candidate_digest(
        case_doc,
        sampled_fields,
        plan["sample_times_h"],
        case_data.declaration["fields"],
        case_data.thermo_path,
    )
    full_theta_tuple = tuple(float(v) for v in np.asarray(full_theta, dtype=float))
    nom_key = (plan_name, doc_digest, full_theta_tuple)
    stacked_nom: np.ndarray | None = (
        nominal_cache.get(nom_key) if nominal_cache is not None else None
    )

    if stacked_nom is None:
        union_times_h = np.array(
            sorted({float(t) for f in sampled_fields for t in plan["sample_times_h"][f]}),
            dtype=float,
        )  # [h]
        union_times_s = union_times_h * cal.SECONDS_PER_HOUR  # [s]
        sub_decl = {
            "schema_version": 1,
            "time_unit": "h",
            "fields": {
                field: deepcopy(case_data.declaration["fields"][field])
                for field in sampled_fields
            },
        }
        linear_params, schema3_paths = cal.log10_params_to_schema3(
            full_theta, cal.ALL_PARAMETER_NAMES
        )
        pred_matrix = cal.simulate_bioreactor_measurements(
            linear_params,
            union_times_s,
            case=case_doc,
            parameter_names=schema3_paths,
            declaration=sub_decl,
            thermo_path=case_data.thermo_path,
        )
        stacked_parts = [
            pred_matrix[
                np.searchsorted(
                    union_times_h,
                    np.asarray(plan["sample_times_h"][field], dtype=float),
                ),
                col_idx,
            ]
            for col_idx, field in enumerate(sampled_fields)
        ]
        stacked_nom = np.concatenate(stacked_parts)
        if nominal_cache is not None:
            nominal_cache[nom_key] = stacked_nom.copy()

    mask_parts: list[np.ndarray] = []
    masked_times_h: list[float] = []
    offset = 0
    for field in sampled_fields:
        field_times = np.asarray(plan["sample_times_h"][field], dtype=float)  # [h]
        n_field = field_times.size
        field_vals = stacked_nom[offset : offset + n_field]  # [field unit]
        offset += n_field
        if field == "glucose":
            keep = field_vals >= float(glucose_censor_floor_g_l)
            masked_times_h = [float(t) for t in field_times[~keep]]
            mask_parts.append(keep)
        else:
            mask_parts.append(np.ones(n_field, dtype=bool))

    keep_mask = np.concatenate(mask_parts)
    audit = {
        "feasible": True,
        "censor_floor_g_l": float(glucose_censor_floor_g_l),
        "n_total_obs": int(keep_mask.size),
        "n_retained_obs": int(np.sum(keep_mask)),
        "n_masked_glucose_obs": int(len(masked_times_h)),
        "masked_glucose_times_h": masked_times_h,
    }
    return keep_mask, audit


def _make_candidate_experiment(
    case_data: cal.ChoCaseData,
    plan_name: str,
    plan: Mapping[str, Any],
    *,
    parameter_names: Sequence[str],
    fd_steps: Sequence[float],
    fixed_theta_full: np.ndarray,
    rho_by_channel: Mapping[str, float] | None = None,
    observation_mask: np.ndarray | None = None,
    sensitivity_cache: dict[tuple[Any, ...], dict[str, np.ndarray]] | None = None,
    nominal_cache: dict[tuple[Any, ...], np.ndarray] | None = None,
) -> CandidateExperiment:
    """Construct one ``CandidateExperiment`` supplying raw prediction derivatives.

    Uses forward finite differences with step ``fd_steps`` (matched to
    ``ParameterEstimation``'s ``sqrt(WORKING_RTOL)`` step), caching both raw
    sensitivities and the unperturbed nominal prediction vector so BLOD masking
    and noise-model comparisons incur zero redundant ODE solves.

    For constant-temperature candidates evaluated with ``responses.alpha_T``
    alongside ``log10_mu_max``, the ``responses.alpha_T`` sensitivity column is
    computed via the exact analytical chain rule
    ``dy/d(alpha_T) = (delta_T_K / ln(10)) * dy/d(log10_mu_max)`` (exact zero
    when ``delta_T_K == 0``), eliminating finite-difference truncation artifacts
    that would otherwise fabricate a spurious extra singular value. When
    ``delta_T_K == 0.0`` and the non-``alpha_T`` sensitivities are already cached
    under the same point, those cached columns are reused directly.

    When ``observation_mask`` is supplied (e.g. BLOD glucose masking), the
    exact same boolean mask is applied symmetrically to both the sensitivity
    rows and the noise covariance rows/columns, preserving strict SPD structure
    on every principal submatrix while allowing reuse of full unmasked cached
    raw sensitivities.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    plan_name : str
        Unique candidate identifier.
    plan : mapping
        Candidate control and sampling specification.
    parameter_names : sequence of str
        Fitted parameter names expected in ``sensitivities(estimates)``.
    fd_steps : sequence of float
        Forward finite-difference step per parameter in ``parameter_names`` order.
    fixed_theta_full : numpy.ndarray
        Full 11-element baseline ``log10`` vector supplying fixed parameters.
    rho_by_channel : mapping of str to float, optional
        Optional per-channel AR(1) correlations [-].
    observation_mask : numpy.ndarray, optional
        Optional 1-D boolean mask aligned with the stacked observation vector
        (``True`` = retained). Applied identically to sensitivity rows and
        covariance rows/columns.
    sensitivity_cache : dict, optional
        Optional memoization keyed by ``(plan_name, context_digest,
        parameter_names, fd_steps, estimates_tuple)`` mapping to unmasked raw
        sensitivity dictionaries so independent, AR(1), BLOD-masked, and
        isothermal augmented comparisons reuse identical raw model derivatives
        without redundant ODE solves while invalidating automatically on any
        plan, schedule, solver, fixed-parameter, or FD-step change.
    nominal_cache : dict, optional
        Optional memoization keyed by ``(plan_name, candidate_digest,
        full_theta_tuple)`` mapping to the unperturbed stacked nominal
        prediction vector for reuse by BLOD masking.

    Returns
    -------
    CandidateExperiment
        Candidate ready for ``PharmaPy.ExperimentDesign.rank_experiments`` with
        ``relative_noise=True``.

    Raises
    ------
    ValueError
        If ``observation_mask`` does not match the stacked observation count or
        retains zero observations.
    """
    cov = candidate_noise_covariance(
        plan, case_data.noise_tcx6d.sigma_bio, rho_by_channel=rho_by_channel
    )
    mask_arr: np.ndarray | None = None
    if observation_mask is not None:
        mask_arr = np.asarray(observation_mask, dtype=bool)
        if mask_arr.ndim != 1 or mask_arr.size != cov.shape[0]:
            raise ValueError(
                f"observation_mask shape {mask_arr.shape} != expected ({cov.shape[0]},)."
            )
        if not mask_arr.any():
            raise ValueError(
                f"observation_mask for {plan_name!r} retains zero observations."
            )
        cov = cov[np.ix_(mask_arr, mask_arr)]

    sampled_fields = [
        field for field in cal.FIELD_NAMES if plan["sample_times_h"].get(field)
    ]
    union_times_h = np.array(
        sorted({float(t) for f in sampled_fields for t in plan["sample_times_h"][f]}),
        dtype=float,
    )  # [h]
    union_times_s = union_times_h * cal.SECONDS_PER_HOUR  # [s]
    field_row_indices = {
        field: np.searchsorted(
            union_times_h, np.asarray(plan["sample_times_h"][field], dtype=float)
        )
        for field in sampled_fields
    }
    sub_decl = {
        "schema_version": 1,
        "time_unit": "h",
        "fields": {
            field: deepcopy(case_data.declaration["fields"][field])
            for field in sampled_fields
        },
    }
    param_names_tuple = tuple(parameter_names)
    steps_arr = np.asarray(fd_steps, dtype=float)  # [parameter units]
    all_name_to_idx = {name: i for i, name in enumerate(cal.ALL_PARAMETER_NAMES)}
    use_analytical_alpha_t = (
        "responses.alpha_T" in param_names_tuple
        and "log10_mu_max" in param_names_tuple
    )

    def sensitivities_callback(
        estimates: Mapping[str, float],
    ) -> dict[str, np.ndarray]:
        """Compute raw prediction derivatives [obs unit / param unit] at ``estimates``.

        Parameters
        ----------
        estimates : mapping of str to float
            Current parameter estimates keyed by ``parameter_names``.

        Returns
        -------
        dict of str to numpy.ndarray
            Per-parameter raw prediction sensitivity vectors aligned with the
            candidate's (optionally masked) noise covariance [obs unit / param unit].
        """
        # Vessel working-volume constraint is checked here so infeasible plans
        # propagate cleanly as status == 'failed' in rank_experiments.
        case_doc = build_candidate_case_document(case_data, plan_name, plan)
        point = np.array(
            [float(estimates[name]) for name in param_names_tuple], dtype=float
        )
        doc_digest = _design_candidate_digest(
            case_doc,
            sampled_fields,
            plan["sample_times_h"],
            case_data.declaration["fields"],
            case_data.thermo_path,
        )
        ctx_digest = _design_candidate_digest(
            case_doc,
            sampled_fields,
            plan["sample_times_h"],
            case_data.declaration["fields"],
            case_data.thermo_path,
            fixed_theta_full=fixed_theta_full,
        )
        fd_steps_tuple = tuple(float(s) for s in steps_arr)
        cache_key = (
            plan_name,
            ctx_digest,
            param_names_tuple,
            fd_steps_tuple,
            tuple(float(v) for v in point),
        )
        if sensitivity_cache is not None and cache_key in sensitivity_cache:
            raw_result = {
                k: v.copy() for k, v in sensitivity_cache[cache_key].items()
            }
        else:
            delta_t_k = float(
                case_doc["operation"].get("conditions", {}).get("delta_T_K", 0.0)
            )  # [K]
            if use_analytical_alpha_t:
                # For constant-temperature candidates, mu_eff = 10**(log10_mu_max
                # + alpha_T * delta_T_K / ln(10)), so dy/d(alpha_T) is an exact
                # analytical multiple of dy/d(log10_mu_max). Compute FD only over
                # the remaining parameters and reconstruct alpha_T exactly.
                fd_indices = [
                    i for i, name in enumerate(param_names_tuple)
                    if name != "responses.alpha_T"
                ]
            else:
                fd_indices = list(range(len(param_names_tuple)))

            fd_names_tuple = tuple(param_names_tuple[i] for i in fd_indices)
            fd_point = point[fd_indices]
            fd_steps_sub = steps_arr[fd_indices]
            sub_fd_steps_tuple = tuple(float(s) for s in fd_steps_sub)
            sub_cache_key = (
                plan_name,
                ctx_digest,
                fd_names_tuple,
                sub_fd_steps_tuple,
                tuple(float(v) for v in fd_point),
            )

            # Reuse already-cached core sensitivities for isothermal augmented candidates
            # (delta_T_K == 0.0 makes alpha_T drop out of the ODEs identically).
            if (
                use_analytical_alpha_t
                and delta_t_k == 0.0
                and sensitivity_cache is not None
                and sub_cache_key in sensitivity_cache
            ):
                raw_result = {
                    k: v.copy() for k, v in sensitivity_cache[sub_cache_key].items()
                }
            else:
                def eval_stacked(sub_vec: np.ndarray) -> np.ndarray:
                    """Evaluate stacked raw predictions across sampled fields and times.

                    Parameters
                    ----------
                    sub_vec : numpy.ndarray
                        Active finite-difference parameter subvector [parameter units].

                    Returns
                    -------
                    numpy.ndarray
                        1-D stacked concentration predictions in ``sampled_fields``
                        order and ascending sample-time order [obs unit].
                    """
                    full_point = point.copy()
                    full_point[fd_indices] = sub_vec
                    full_11 = fixed_theta_full.copy()
                    extra_names: list[str] = []
                    extra_vals: list[float] = []
                    for name, val in zip(param_names_tuple, full_point):
                        if name in all_name_to_idx:
                            full_11[all_name_to_idx[name]] = float(val)
                        else:
                            extra_names.append(name)
                            extra_vals.append(float(val))
                    sim_names = (*cal.ALL_PARAMETER_NAMES, *extra_names)
                    sim_params = np.concatenate(
                        (full_11, np.asarray(extra_vals, dtype=float))
                    )
                    linear_params, schema3_paths = cal.log10_params_to_schema3(
                        sim_params, sim_names
                    )
                    pred_matrix = cal.simulate_bioreactor_measurements(
                        linear_params,
                        union_times_s,
                        case=case_doc,
                        parameter_names=schema3_paths,
                        declaration=sub_decl,
                        thermo_path=case_data.thermo_path,
                    )
                    stacked_parts = [
                        pred_matrix[field_row_indices[field], col_idx]
                        for col_idx, field in enumerate(sampled_fields)
                    ]
                    return np.concatenate(stacked_parts)

                # Forward finite-difference Jacobian [observation unit / parameter unit]
                # reusing nominal evaluation for BLOD masking when cached.
                y_nom = eval_stacked(fd_point)  # [obs unit]
                if nominal_cache is not None and not use_analytical_alpha_t:
                    nom_full_11 = fixed_theta_full.copy()
                    for name, val in zip(fd_names_tuple, fd_point):
                        if name in all_name_to_idx:
                            nom_full_11[all_name_to_idx[name]] = float(val)
                    nominal_cache[
                        (plan_name, doc_digest, tuple(float(v) for v in nom_full_11))
                    ] = y_nom.copy()
                raw_result = {}
                for sub_col, orig_idx in enumerate(fd_indices):
                    step_val = float(fd_steps_sub[sub_col])  # [param unit]
                    perturbed = fd_point.copy()
                    perturbed[sub_col] += step_val
                    y_plus = eval_stacked(perturbed)  # [obs unit]
                    raw_result[param_names_tuple[orig_idx]] = (
                        (y_plus - y_nom) / step_val
                    )

            if use_analytical_alpha_t:
                mu_col = raw_result["log10_mu_max"]  # [obs unit / log10(1/h)]
                if delta_t_k == 0.0:
                    raw_result["responses.alpha_T"] = np.zeros_like(mu_col)  # [obs unit * K]
                else:
                    # Exact chain rule: d(log10(mu_eff))/d(alpha_T) = delta_T_K / ln(10).
                    raw_result["responses.alpha_T"] = (
                        (delta_t_k / float(np.log(10.0))) * mu_col
                    )  # [obs unit * K]
            # Preserve exact parameter_names dict order.
            raw_result = {name: raw_result[name] for name in param_names_tuple}
            if sensitivity_cache is not None:
                sensitivity_cache[cache_key] = {
                    k: v.copy() for k, v in raw_result.items()
                }

        if mask_arr is not None:
            return {k: v[mask_arr].copy() for k, v in raw_result.items()}
        return raw_result

    return CandidateExperiment(
        name=plan_name,
        sensitivities=sensitivities_callback,
        noise_covariance=cov,
        relative_noise=True,
    )


def _summarize_design_report(
    report: ExperimentDesignReport,
    plans: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Format an ``ExperimentDesignReport`` with SE-reduction and volume-ratio forecasts.

    Parameters
    ----------
    report : ExperimentDesignReport
        Output from ``PharmaPy.ExperimentDesign.rank_experiments``.
    plans : mapping
        Plan specifications keyed by candidate name.

    Returns
    -------
    list of dict
        Ordered per-candidate summary records including predicted uncertainty-
        volume ratio ``exp(-gain / 2)`` and per-parameter SE reduction [%].
    """
    fit = report.fit
    base_fisher = np.asarray(fit.fisher_information, dtype=float)  # [1/(p_i * p_j)]
    base_se = np.asarray(fit.standard_errors, dtype=float)  # [p_i]
    param_names = fit.parameter_names

    rows: list[dict[str, Any]] = []
    for entry in report.candidates:
        plan = plans[entry.name]
        v_min_l, v_max_l = plan_volume_profile(plan)
        gain = entry.log_information_gain
        vol_ratio = None if gain is None else float(np.exp(-0.5 * gain))
        se_post_map: dict[str, float] | None = None
        se_red_pct_map: dict[str, float] | None = None
        if entry.status == "ranked" and entry.added_information is not None:
            pooled = base_fisher + np.asarray(entry.added_information, dtype=float)
            pooled = 0.5 * (pooled + pooled.T)
            try:
                cov_post = np.linalg.inv(pooled)
                se_post = np.sqrt(np.maximum(np.diag(cov_post), 0.0))
                se_post_map = {
                    p: float(v) for p, v in zip(param_names, se_post)
                }
                if np.isfinite(base_se).all() and np.all(base_se > 0.0):
                    se_red_pct_map = {
                        p: float(PERCENT_FACTOR * (1.0 - post / pre))
                        for p, pre, post in zip(param_names, base_se, se_post)
                    }
            except np.linalg.LinAlgError:
                se_post_map = None
                se_red_pct_map = None

        rows.append(
            {
                "name": entry.name,
                "status": entry.status,
                "candidate_rank": entry.candidate_rank,
                "combined_rank": entry.combined_rank,
                "score": None if entry.score is None else float(entry.score),
                "log_information_gain": None if gain is None else float(gain),
                "predicted_uncertainty_volume_ratio": vol_ratio,
                "predicted_se_post": se_post_map,
                "predicted_se_reduction_pct": se_red_pct_map,
                "peak_volume_l": round(v_max_l, 4),
                "min_volume_l": round(v_min_l, 4),
                "diagnostic": entry.diagnostic,
                "description": str(plan.get("description", "")),
                "forecast_disclaimer": FORECAST_DISCLAIMER,
            }
        )
    return rows


def empirical_ar1_correlations(
    calibration_residuals: Mapping[str, Mapping[str, Mapping[str, Any]]]
) -> dict[str, float]:
    """Compute per-channel empirical AR(1) lag-1 correlations from calibration residuals.

    Averages lag-1 residual correlations across the calibration reactors per
    channel and clips to ``[0.0, AR1_MAX_RHO]`` so the resulting block-diagonal
    AR(1) covariance is guaranteed strictly SPD.

    Parameters
    ----------
    calibration_residuals : mapping
        Per-run, per-channel output of ``cal.evaluate_runs_diagnostics``.

    Returns
    -------
    dict of str to float
        Clipped per-channel lag-1 autocorrelation ``rho_c`` [-] in ``[0, AR1_MAX_RHO]``.
    """
    rhos: dict[str, float] = {}
    for channel in cal.FIELD_NAMES:
        vals = [
            float(run_metrics[channel]["lag1_autocorrelation"])
            for run_metrics in calibration_residuals.values()
            if run_metrics[channel]["lag1_autocorrelation"] is not None
            and np.isfinite(run_metrics[channel]["lag1_autocorrelation"])
        ]
        mean_rho = float(np.mean(vals)) if vals else 0.0  # [-]
        rhos[channel] = float(np.clip(mean_rho, 0.0, AR1_MAX_RHO))
    return rhos


def rank_primary_experiments(
    case_data: cal.ChoCaseData,
    fit_report: IdentifiabilityReport,
    full_theta: np.ndarray,
    *,
    rho_by_channel: Mapping[str, float] | None = None,
    plans: Mapping[str, Mapping[str, Any]] = CANDIDATE_PLANS,
    sensitivity_cache: dict[tuple[Any, ...], dict[str, np.ndarray]] | None = None,
    nominal_cache: dict[tuple[Any, ...], np.ndarray] | None = None,
) -> tuple[ExperimentDesignReport, list[dict[str, Any]]]:
    """Rank the primary candidate set around the accepted 6-parameter fit.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    fit_report : IdentifiabilityReport
        Converged, MSE-scaled identifiability report for ``cal.CORE_PARAMETER_NAMES``.
    full_theta : numpy.ndarray
        Full 11-element ``log10`` parameter vector at the accepted fit.
    rho_by_channel : mapping of str to float, optional
        Optional per-channel AR(1) lag-1 correlations [-] for the correlated-noise
        robustness rerun.
    plans : mapping, optional
        Candidate plans to rank. Defaults to ``CANDIDATE_PLANS``.
    sensitivity_cache : dict, optional
        Optional shared raw-sensitivity cache across noise-model comparisons.
    nominal_cache : dict, optional
        Optional shared unperturbed nominal-prediction cache for BLOD masking.

    Returns
    -------
    report : ExperimentDesignReport
        Native ranking returned by ``PharmaPy.ExperimentDesign.rank_experiments``.
    summary : list of dict
        Structured forecast summary table with SE reductions and disclaimers.
    """
    fd_steps = [CANDIDATE_FD_STEP_LOG10] * len(cal.CORE_PARAMETER_NAMES)
    candidates = [
        _make_candidate_experiment(
            case_data,
            name,
            spec,
            parameter_names=cal.CORE_PARAMETER_NAMES,
            fd_steps=fd_steps,
            fixed_theta_full=np.asarray(full_theta, dtype=float),
            rho_by_channel=rho_by_channel,
            sensitivity_cache=sensitivity_cache,
            nominal_cache=nominal_cache,
        )
        for name, spec in plans.items()
    ]
    report = rank_experiments(
        fit_report,
        candidates,
        parameter_units=cal.CORE_PARAMETER_UNITS,
        criterion="D-optimal",
    )
    return report, _summarize_design_report(report, plans)


def rank_blod_masked_experiments(
    case_data: cal.ChoCaseData,
    fit_report: IdentifiabilityReport,
    full_theta: np.ndarray,
    *,
    rho_by_channel: Mapping[str, float] | None = None,
    glucose_censor_floor_g_l: float = GLUCOSE_CENSOR_FLOOR_G_L,
    plans: Mapping[str, Mapping[str, Any]] = CANDIDATE_PLANS,
    sensitivity_cache: dict[tuple[Any, ...], dict[str, np.ndarray]] | None = None,
    nominal_cache: dict[tuple[Any, ...], np.ndarray] | None = None,
) -> tuple[ExperimentDesignReport, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Rank candidates after masking nominal post-depletion BLOD glucose samples.

    Masks prospective scheduled ``glucose`` observations whose nominal
    prediction at ``full_theta`` falls below ``glucose_censor_floor_g_l``
    (empirical censoring floor, design assumption), applying the exact same
    mask to sensitivity rows and noise-covariance rows/columns.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    fit_report : IdentifiabilityReport
        Converged, MSE-scaled identifiability report for ``cal.CORE_PARAMETER_NAMES``.
    full_theta : numpy.ndarray
        Full 11-element ``log10`` parameter vector at the accepted fit.
    rho_by_channel : mapping of str to float, optional
        Optional per-channel AR(1) lag-1 correlations [-].
    glucose_censor_floor_g_l : float, optional
        Empirical glucose censoring floor [g/L] (defaults to
        ``GLUCOSE_CENSOR_FLOOR_G_L``).
    plans : mapping, optional
        Candidate plans to rank. Defaults to ``CANDIDATE_PLANS``.
    sensitivity_cache : dict, optional
        Optional shared unmasked raw-sensitivity cache.
    nominal_cache : dict, optional
        Optional shared nominal-prediction cache avoiding redundant forward solves.

    Returns
    -------
    report : ExperimentDesignReport
        Native availability-aware ranking from ``rank_experiments``.
    summary : list of dict
        Structured forecast summary table annotated with BLOD mask counts.
    mask_audits : dict of str to dict
        Per-candidate BLOD mask counts and masked glucose timestamps [h].
    """
    fd_steps = [CANDIDATE_FD_STEP_LOG10] * len(cal.CORE_PARAMETER_NAMES)
    theta_arr = np.asarray(full_theta, dtype=float)
    candidates: list[CandidateExperiment] = []
    mask_audits: dict[str, dict[str, Any]] = {}
    for name, spec in plans.items():
        keep_mask, audit = compute_candidate_observation_mask(
            case_data,
            name,
            spec,
            theta_arr,
            glucose_censor_floor_g_l=glucose_censor_floor_g_l,
            nominal_cache=nominal_cache,
        )
        mask_audits[name] = audit
        candidates.append(
            _make_candidate_experiment(
                case_data,
                name,
                spec,
                parameter_names=cal.CORE_PARAMETER_NAMES,
                fd_steps=fd_steps,
                fixed_theta_full=theta_arr,
                rho_by_channel=rho_by_channel,
                observation_mask=keep_mask,
                sensitivity_cache=sensitivity_cache,
                nominal_cache=nominal_cache,
            )
        )
    report = rank_experiments(
        fit_report,
        candidates,
        parameter_units=cal.CORE_PARAMETER_UNITS,
        criterion="D-optimal",
    )
    summary = _summarize_design_report(report, plans)
    for row in summary:
        audit = mask_audits[row["name"]]
        row["n_total_obs"] = audit["n_total_obs"]
        row["n_retained_obs"] = audit["n_retained_obs"]
        row["n_masked_glucose_obs"] = audit["n_masked_glucose_obs"]
        row["masked_glucose_times_h"] = list(audit["masked_glucose_times_h"])
    return report, summary, mask_audits


def _predict_augmented_run(
    parameters: Sequence[float] | np.ndarray,
    time_s: Sequence[float] | np.ndarray,
    run_id: str,
    *,
    declaration: Mapping[str, Any],
    source_data: Mapping[str, Any] | None = None,
    case_data: cal.ChoCaseData,
) -> np.ndarray:
    """Predict one isothermal reactor with the 11 parameters plus ``responses.alpha_T``.

    Because isothermal calibration runs have ``delta_T_K == 0.0 K``,
    ``exp(alpha_T * 0.0) == 1.0`` identically; after validating ``alpha_T`` is
    finite, this delegates directly to ``cal.predict_cho_run`` on the 11 kinetic
    parameters so exact repeat evaluations share the pure-function cache.

    Parameters
    ----------
    parameters : array_like
        12-element vector: ``ALL_PARAMETER_NAMES`` (log10) followed by
        ``responses.alpha_T`` [1/K].
    time_s : array_like
        Sampling timestamps [s].
    run_id : str
        Physical reactor identifier.
    declaration : mapping
        Observation declaration.
    source_data : mapping, optional
        Retained source data forwarded for ``#551`` parity.
    case_data : ChoCaseData
        Loaded dataset.

    Returns
    -------
    numpy.ndarray
        Predicted concentrations of shape ``(n_times, n_fields)``.
    """
    theta_12 = np.asarray(parameters, dtype=float)
    n_base = len(cal.ALL_PARAMETER_NAMES)
    if theta_12.ndim != 1 or theta_12.size != n_base + 1:
        raise ValueError(
            f"Expected {n_base + 1} augmented parameters; got shape {theta_12.shape}."
        )
    if not np.isfinite(theta_12).all():
        raise ValueError("All augmented kinetic parameters must be finite.")
    return cal.predict_cho_run(
        theta_12[:n_base],
        time_s,
        run_id,
        declaration=declaration,
        source_data=source_data,
        case_data=case_data,
    )


def _evaluate_at_verified_optimum(
    seed: np.ndarray,
    objective_fun: Any,
    gradient_fun: Any,
    **options: Any,
) -> dict[str, Any]:
    """Custom optimizer callback that evaluates residuals at a verified optimum.

    Used by ``rebuild_fit_from_record`` (after ``verify_record_integrity``) and
    ``build_augmented_rank_deficient_fit`` to populate ``ParameterEstimation``
    residual, Jacobian, covariance, and identifiability state at the exact
    accepted parameter vector without taking redundant trust-region steps that
    would drift by solver noise or duplicate ODE solves.

    Parameters
    ----------
    seed : numpy.ndarray
        1-D free-parameter vector at the verified optimum [parameter units].
    objective_fun : callable
        ``ParameterEstimation.get_objective`` callback.
    gradient_fun : callable
        ``ParameterEstimation.get_gradient`` callback (evaluated subsequently
        by ``ParameterEstimation.optimize_fn`` for covariance/identifiability).
    **options : Any
        Unused optimizer keyword options (e.g. ``bounds``).

    Returns
    -------
    dict
        ``OptimizeResult``-compatible mapping at ``seed``.
    """
    del gradient_fun, options
    x_opt = np.asarray(seed, dtype=float).copy()
    _ = objective_fun(x_opt, out_array=True)
    return {
        "x": x_opt,
        "success": True,
        "status": 1,
        "message": "Evaluated directly at integrity-verified accepted optimum.",
        "nfev": 1,
        "njev": 0,
    }


def build_augmented_rank_deficient_fit(
    case_data: cal.ChoCaseData,
    core_full_theta: np.ndarray,
    *,
    output_rtol: float = DEFAULT_AUGMENTED_OUTPUT_RTOL,
) -> IdentifiabilityReport:
    """Build a genuine ``(p - 1)``-rank 7-parameter ``IdentifiabilityReport``.

    Augments the 6 identifiable core parameters with the Arrhenius
    temperature-shift coefficient ``responses.alpha_T`` [1/K] at the exact
    accepted core optimum. Because the calibration runs ``EXP012_R01`` and
    ``EXP012_R02`` are isothermal at 37 degC (``delta_T_K == 0.0 K``),
    ``responses.alpha_T`` has exact zero sensitivity on the calibration data,
    yielding ``baseline_rank == 6 < 7`` with ``responses.alpha_T`` in
    ``zero_information``.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    core_full_theta : numpy.ndarray
        Accepted 11-element ``log10`` parameter vector from the core fit.
    output_rtol : float, optional
        Certified solver output relative error [-] (default
        ``DEFAULT_AUGMENTED_OUTPUT_RTOL``).

    Returns
    -------
    IdentifiabilityReport
        7-parameter report (``include_mse=True``) evaluated at
        ``(core_full_theta, NOMINAL_ALPHA_T_PER_K)`` whose baseline Fisher rank
        is 6 (``identifiable == False``).
    """
    experiments, _ = cal.build_calibration_experiments(case_data, cal.CALIBRATION_RUNS)
    names_12 = [*cal.ALL_PARAMETER_NAMES, "responses.alpha_T"]
    flags_12 = [*cal.CORE_OPTIMIZE_FLAGS, True]
    seed_12 = np.r_[np.asarray(core_full_theta, dtype=float), NOMINAL_ALPHA_T_PER_K]
    lb_7 = np.r_[cal.CORE_LOWER_BOUNDS, ALPHA_T_LOWER_PER_K]
    ub_7 = np.r_[cal.CORE_UPPER_BOUNDS, ALPHA_T_UPPER_PER_K]

    estimator = ParameterEstimation(
        partial(_predict_augmented_run, case_data=case_data),
        seed_12,
        experiments=experiments,
        name_params=names_12,
        optimize_flags=flags_12,
        output_names=list(cal.FIELD_NAMES),
        dx_finitediff=cal.FD_FORWARD_STEP,
    )
    aug_scales = [
        *[cal.PARAM_SCALE_DECADE] * len(cal.CORE_PARAMETER_NAMES),
        ALPHA_T_PARAM_SCALE,
    ]
    _, _, status = estimator.optimize_fn(
        method=_evaluate_at_verified_optimum,
        bounds=(lb_7, ub_7),
        verbose=False,
    )
    if not status.get("success", False):
        raise RuntimeError(
            f"Augmented 7-parameter baseline evaluation failed: {status.get('message')}"
        )
    return estimator.get_identifiability(
        include_mse=True,
        output_rtol=output_rtol,
        jacobian_rtol=AUGMENTED_JACOBIAN_RTOL,
        param_scale=aug_scales,
    )


def rank_augmented_rank_repair(
    case_data: cal.ChoCaseData,
    augmented_fit: IdentifiabilityReport,
    core_full_theta: np.ndarray,
    *,
    sensitivity_cache: dict[tuple[Any, ...], dict[str, np.ndarray]] | None = None,
) -> tuple[ExperimentDesignReport, list[dict[str, Any]]]:
    """Run the augmented ``(p - 1)``-rank MBDoE diagnostic exercising rank repair.

    Compares:
    - ``baseline_repeat_fedbatch`` (isothermal 37 degC -> ``candidate_rank == 6``,
      ``combined_rank == 6``, ``status == 'rank_deficient'``);
    - ``temp_shift_33c_fedbatch`` (constant-temperature hypothermic 33 degC ->
      ``candidate_rank == 6`` alone via exact analytical ``alpha_T`` chain rule,
      repairing pooled rank ``6 -> 7``, ``status == 'ranked'``);
    - ``overfill_feed_infeasible`` (exceeds 0.80 L design and 1.00 L equipment
      limits -> ``status == 'failed'``).

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    augmented_fit : IdentifiabilityReport
        7-parameter report with ``baseline_rank == 6`` from
        ``build_augmented_rank_deficient_fit``.
    core_full_theta : numpy.ndarray
        Accepted 11-element ``log10`` parameter vector.
    sensitivity_cache : dict, optional
        Optional shared raw-sensitivity cache.

    Returns
    -------
    report : ExperimentDesignReport
        Native ``rank_experiments`` report with ``baseline_rank == 6`` and
        candidates spanning ``'ranked'``, ``'rank_deficient'``, and ``'failed'``.
    summary : list of dict
        Structured candidate diagnostic summary.
    """
    aug_names = (*cal.CORE_PARAMETER_NAMES, "responses.alpha_T")
    aug_units = {**cal.CORE_PARAMETER_UNITS, "responses.alpha_T": "1/K"}
    aug_steps = [
        *([CANDIDATE_FD_STEP_LOG10] * len(cal.CORE_PARAMETER_NAMES)),
        CANDIDATE_FD_STEP_ALPHA_T,
    ]
    aug_plans = {
        "baseline_repeat_fedbatch": CANDIDATE_PLANS["baseline_repeat_fedbatch"],
        "temp_shift_33c_fedbatch": AUGMENTED_TEMP_SHIFT_PLAN,
        "overfill_feed_infeasible": CANDIDATE_PLANS["overfill_feed_infeasible"],
    }
    candidates = [
        _make_candidate_experiment(
            case_data,
            name,
            spec,
            parameter_names=aug_names,
            fd_steps=aug_steps,
            fixed_theta_full=np.asarray(core_full_theta, dtype=float),
            rho_by_channel=None,
            sensitivity_cache=sensitivity_cache,
        )
        for name, spec in aug_plans.items()
    ]
    report = rank_experiments(
        augmented_fit,
        candidates,
        parameter_units=aug_units,
        criterion="D-optimal",
    )
    return report, _summarize_design_report(report, aug_plans)


def rebuild_fit_from_record(
    record_path: Path = cal.DEFAULT_RECORD_PATH,
    case_data: cal.ChoCaseData | None = None,
) -> tuple[
    cal.ChoCaseData,
    IdentifiabilityReport,
    np.ndarray,
    dict[str, Any],
    ParameterEstimation,
]:
    """Verify a saved record and rebuild its accepted MSE-scaled fit report and estimator.

    Calls ``cho_calibration.verify_record_integrity`` before evaluating
    ``ParameterEstimation`` directly at the verified recorded optimum (0
    optimizer steps) for identifiability, unconditional covariance parity
    against ``record.covariance``, and ``check_derivatives``. This helper does
    **not** perform cold-start optimization replay; call
    ``cho_calibration.verify_record_replay`` for genuine cold-start
    optimization ``check_rerun`` verification.

    Parameters
    ----------
    record_path : pathlib.Path, optional
        Saved ``CalibrationRecord`` JSON path.
    case_data : ChoCaseData, optional
        Pre-loaded dataset; loaded from disk when omitted.

    Returns
    -------
    loaded : ChoCaseData
        Verified dataset.
    fit_report : IdentifiabilityReport
        MSE-scaled identifiability report matching the saved record.
    full_theta : numpy.ndarray
        Full 11-element ``log10`` parameter vector at the accepted fit.
    diagnostics : dict
        Saved diagnostics dictionary from ``record.solver.model_solver``.
    estimator : ParameterEstimation
        Optimum-point estimator evaluated at ``record.fitted`` for
        identifiability, covariance parity, and derivative checks (not a
        cold-start optimization replay).

    Raises
    ------
    ValueError
        If record integrity fails or the rebuilt MSE-scaled covariance disagrees
        with ``record.covariance`` beyond ``REBUILD_COV_RTOL``.
    """
    loaded = cal.load_case_data() if case_data is None else case_data
    record = CalibrationRecord.load(record_path)
    cal.verify_record_integrity(record, loaded)
    saved_diag = (
        (record.solver.model_solver or {}).get("diagnostics", {})
        if record.solver is not None
        else {}
    )
    full_seed = np.array(
        [
            float(p.fitted if p.optimized and p.fitted is not None else p.seed)
            for p in record.parameters
        ],
        dtype=float,
    )
    experiments, _ = cal.build_calibration_experiments(loaded, cal.CALIBRATION_RUNS)
    est = ParameterEstimation(
        partial(cal.predict_cho_run, case_data=loaded),
        full_seed,
        experiments=experiments,
        name_params=list(cal.ALL_PARAMETER_NAMES),
        optimize_flags=list(cal.CORE_OPTIMIZE_FLAGS),
        output_names=list(cal.FIELD_NAMES),
        dx_finitediff=cal.FD_FORWARD_STEP,
    )
    _, _, status = est.optimize_fn(
        method=_evaluate_at_verified_optimum,
        bounds=(cal.CORE_LOWER_BOUNDS, cal.CORE_UPPER_BOUNDS),
        verbose=False,
    )
    if not status.get("success", False):
        raise RuntimeError(
            f"Rebuild evaluation at verified optimum failed: {status.get('message')}"
        )
    deriv_err = (
        saved_diag.get("derivative_check", {}).get("relative_error")
        or [DEFAULT_FALLBACK_DERIV_RTOL] * len(cal.CORE_PARAMETER_NAMES)
    )
    bounded_jac_rtol, _ = cal._sanitize_jacobian_rtol(np.asarray(deriv_err, dtype=float))
    cert_output_rtol = float(
        saved_diag.get("tolerance_refinement", {}).get(
            "certified_output_rtol", cal.WORKING_RTOL * cal.REFINEMENT_FACTOR
        )
    )
    fit_report = est.get_identifiability(
        include_mse=True,
        output_rtol=cert_output_rtol,
        jacobian_rtol=bounded_jac_rtol,
        param_scale=cal.PARAM_SCALE_DECADE,
    )
    if not np.allclose(
        fit_report.covariance, record.covariance, rtol=REBUILD_COV_RTOL, atol=0.0
    ):
        raise ValueError(
            "Rebuilt MSE-scaled covariance does not match recorded CalibrationRecord.covariance."
        )
    full_theta = est.reconstruct_params(est.params_convg)
    return loaded, fit_report, full_theta, saved_diag, est


def run_design_workflow(
    *,
    record_path: Path = cal.DEFAULT_RECORD_PATH,
    case_data: cal.ChoCaseData | None = None,
    fit_report: IdentifiabilityReport | None = None,
    full_theta: np.ndarray | None = None,
    calibration_residuals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the complete WP3.3 ``#363`` MBDoE workflow (primary, BLOD-masked, AR(1), augmented).

    Parameters
    ----------
    record_path : pathlib.Path, optional
        Saved ``CalibrationRecord`` JSON used when ``fit_report`` is omitted.
    case_data : ChoCaseData, optional
        Pre-loaded dataset.
    fit_report : IdentifiabilityReport, optional
        Pre-computed MSE-scaled core identifiability report.
    full_theta : numpy.ndarray, optional
        Pre-computed 11-element ``log10`` parameter vector.
    calibration_residuals : mapping, optional
        Pre-computed calibration residual diagnostics supplying empirical AR(1)
        correlations.

    Returns
    -------
    dict
        Complete MBDoE bundle with native ``ExperimentDesignReport`` objects
        (primary full-schedule, BLOD-masked availability-aware, AR(1)
        correlated-noise, and augmented rank-repair), formatted tables,
        shared ``sensitivity_cache``, and experimental validation contrast.
    """
    if fit_report is None or full_theta is None:
        loaded, fit_report, full_theta, saved_diag, _ = rebuild_fit_from_record(
            record_path, case_data=case_data
        )
        if calibration_residuals is None:
            calibration_residuals = saved_diag.get("calibration_residuals")
    else:
        loaded = cal.load_case_data() if case_data is None else case_data

    if calibration_residuals is None:
        calibration_residuals = cal.evaluate_runs_diagnostics(
            loaded, full_theta, cal.CALIBRATION_RUNS
        )
    holdout_residuals = cal.evaluate_runs_diagnostics(
        loaded, full_theta, cal.HOLDOUT_RUNS
    )

    sens_cache: dict[tuple[Any, ...], dict[str, np.ndarray]] = {}
    nom_cache: dict[tuple[Any, ...], np.ndarray] = {}
    primary_report, primary_summary = rank_primary_experiments(
        loaded,
        fit_report,
        full_theta,
        rho_by_channel=None,
        sensitivity_cache=sens_cache,
        nominal_cache=nom_cache,
    )
    blod_masked_report, blod_masked_summary, blod_mask_audits = (
        rank_blod_masked_experiments(
            loaded,
            fit_report,
            full_theta,
            rho_by_channel=None,
            glucose_censor_floor_g_l=GLUCOSE_CENSOR_FLOOR_G_L,
            sensitivity_cache=sens_cache,
            nominal_cache=nom_cache,
        )
    )
    ar1_rhos = empirical_ar1_correlations(calibration_residuals)
    ar1_report, ar1_summary = rank_primary_experiments(
        loaded,
        fit_report,
        full_theta,
        rho_by_channel=ar1_rhos,
        sensitivity_cache=sens_cache,
        nominal_cache=nom_cache,
    )
    augmented_fit = build_augmented_rank_deficient_fit(
        loaded, full_theta, output_rtol=float(fit_report.output_rtol)
    )
    augmented_report, augmented_summary = rank_augmented_rank_repair(
        loaded, augmented_fit, full_theta, sensitivity_cache=sens_cache
    )

    return {
        "case_data": loaded,
        "fit_report": fit_report,
        "full_theta": full_theta,
        "primary_report": primary_report,
        "primary_summary": primary_summary,
        "blod_censor_floor_g_l": GLUCOSE_CENSOR_FLOOR_G_L,
        "blod_mask_audits": blod_mask_audits,
        "blod_masked_report": blod_masked_report,
        "blod_masked_summary": blod_masked_summary,
        "ar1_rhos": ar1_rhos,
        "ar1_report": ar1_report,
        "ar1_summary": ar1_summary,
        "augmented_fit": augmented_fit,
        "augmented_report": augmented_report,
        "augmented_summary": augmented_summary,
        "sensitivity_cache": sens_cache,
        "holdout_validation": {
            "runs": list(cal.HOLDOUT_RUNS),
            "residuals": holdout_residuals,
            "note": (
                "Held-out EXP011_R01 (independent, intervened out-of-campaign "
                "TCX6D run with precautionary antibiotics and modified lower "
                "impeller) provides empirical out-of-campaign predictive "
                "validation of the calibrated model, distinct from the local "
                "linearized Fisher forecasts reported for prospective MBDoE plans."
            ),
        },
        "forecast_disclaimer": FORECAST_DISCLAIMER,
    }


def print_design_summary(bundle: Mapping[str, Any]) -> None:
    """Print readable primary, BLOD-masked, AR(1), and augmented MBDoE ranking tables.

    Parameters
    ----------
    bundle : mapping
        Output of ``run_design_workflow``.
    """
    print("=== WP3.3 (#363) CHO-K1 D-Optimal MBDoE Summary ===")
    print(f"Note: {bundle['forecast_disclaimer']}")
    censor_floor = bundle.get("blod_censor_floor_g_l", GLUCOSE_CENSOR_FLOOR_G_L)
    for title, key in (
        (
            "Primary Full-Rank D-Optimal (Full Schedule, Independent Noise, relative_noise=True)",
            "primary_summary",
        ),
        (
            f"Availability-Aware (BLOD-Masked glucose < {censor_floor:.2f} g/L empirical floor)",
            "blod_masked_summary",
        ),
        (
            f"AR(1) Dense-SPD Robustness (rho={ {k: round(v, 3) for k, v in bundle['ar1_rhos'].items()} })",
            "ar1_summary",
        ),
        (
            f"Augmented (p-1)-Rank Diagnostic (baseline_rank={bundle['augmented_report'].baseline_rank}/7)",
            "augmented_summary",
        ),
    ):
        print(f"\n--- {title} ---")
        print(
            f"{'Candidate':30s} {'Status':14s} {'cRank':>5s} {'pRank':>5s} "
            f"{'Gain':>8s} {'VolRat':>8s} {'Vmax_L':>7s} {'Diagnostic'}"
        )
        for row in bundle[key]:
            gain_s = "--" if row["log_information_gain"] is None else f"{row['log_information_gain']:8.4f}"
            vr_s = (
                "--"
                if row["predicted_uncertainty_volume_ratio"] is None
                else f"{row['predicted_uncertainty_volume_ratio']:8.4f}"
            )
            cr = "--" if row["candidate_rank"] is None else f"{row['candidate_rank']:5d}"
            pr = "--" if row["combined_rank"] is None else f"{row['combined_rank']:5d}"
            diag = row["diagnostic"] or ""
            if key == "blod_masked_summary" and row.get("n_masked_glucose_obs"):
                extra = f"[masked {row['n_masked_glucose_obs']}/{row['n_total_obs']} glc]"
                diag = f"{extra} {diag}".strip()
            print(
                f"{row['name']:30s} {row['status']:14s} {cr} {pr} "
                f"{gain_s} {vr_s} {row['peak_volume_l']:7.3f} {diag}"
            )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for CHO-K1 MBDoE ranking and augmented diagnostics.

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
        description="WP3.3 (#363) CHO-K1 D-optimal MBDoE ranking and diagnostics."
    )
    parser.add_argument(
        "--record-path",
        type=Path,
        default=cal.DEFAULT_RECORD_PATH,
        help="Path to accepted CalibrationRecord JSON.",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print machine-readable JSON ranking summary.",
    )
    args = parser.parse_args(argv)
    bundle = run_design_workflow(record_path=args.record_path)
    if args.json_summary:
        payload = {
            "primary_baseline_rank": bundle["primary_report"].baseline_rank,
            "primary": bundle["primary_summary"],
            "blod_censor_floor_g_l": bundle["blod_censor_floor_g_l"],
            "blod_mask_audits": bundle["blod_mask_audits"],
            "blod_masked": bundle["blod_masked_summary"],
            "ar1_rhos": bundle["ar1_rhos"],
            "ar1": bundle["ar1_summary"],
            "augmented_baseline_rank": bundle["augmented_report"].baseline_rank,
            "augmented_zero_information": list(bundle["augmented_fit"].zero_information),
            "augmented": bundle["augmented_summary"],
            "holdout_validation": bundle["holdout_validation"],
            "forecast_disclaimer": bundle["forecast_disclaimer"],
        }
        print(json.dumps(payload, indent=2))
    else:
        print_design_summary(bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
