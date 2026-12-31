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
   0.80 L vessel working-volume limit is exceeded).
2. AR(1) dense-SPD correlated-noise robustness rerun derived from the empirical
   lag-1 calibration residual autocorrelations.
3. Augmented ``(p - 1)``-rank diagnostic (adding the Arrhenius temperature-shift
   sensitivity ``responses.alpha_T`` [1/K] that has exact zero information under
   isothermal 37 degC calibration), exercising both ``status == 'rank_deficient'``
   on isothermal candidates and rank repair to ``status == 'ranked'`` on a
   33 degC hypothermic temperature-shift fed-batch candidate.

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
from PharmaPy.jac_module import numerical_jac_central

if __package__:
    from . import cho_calibration as cal
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cho_calibration as cal  # type: ignore[no-redef]


# Parallel bioreactor working-volume physical ceiling documented in
# Uhlendorff et al. (2026) Zenodo metadata ("0.55 - 0.8 L scale").
MAX_VESSEL_VOLUME_L = 0.80  # [L]
# Reference temperature of the isothermal TCX6D calibration runs (~37 degC).
REFERENCE_TEMP_K = 310.15  # [K]
# Nominal CHO Arrhenius growth-rate temperature sensitivity near 37 degC
# (Q10 ~ 1.8 => ln(1.8) / 10 K = 0.0588 1/K; Yoon et al., Biotechnol. Bioeng.
# 2003, 82(3), 289-298; Fox et al., Biotechnol. Bioeng. 2004, 85(2), 177-184).
NOMINAL_ALPHA_T_PER_K = 0.059  # [1/K]
# Bounds for augmented temperature-sensitivity parameter [1/K] (Q10 in [1.0, 4.5]).
ALPHA_T_LOWER_PER_K = 0.0  # [1/K]
ALPHA_T_UPPER_PER_K = 0.15  # [1/K]
# Upper cap on empirical AR(1) lag-1 correlation [-] for SPD robustness check
# (design choice: retains strong positive correlation while avoiding singular rho -> 1).
AR1_MAX_RHO = 0.85  # [-]
# Reference offline sampling spacing [h] in TCX6D calibration (~219 h / 15 intervals).
REFERENCE_SAMPLE_DT_H = 14.6  # [h]
# Feed and base solution density [kg/L] matching data/provenance.json.
CANDIDATE_STOCK_DENSITY_KG_L = 1.0  # [kg/L]
# Standard Sartorius/Xell Basic Feed glucose concentration [g/L].
BASIC_FEED_GLUCOSE_G_L = 20.0  # [g/L]
# Enriched glucose feed concentration [g/L] for the lactate-lever candidate
# (within standard industrial CHO glucose feed range 20-50 g/L).
HIGH_FEED_GLUCOSE_G_L = 35.0  # [g/L]
# Central-difference step in log10 units for candidate sensitivity matrices,
# matched to WORKING_RTOL**(1/3) (same scaling as calibration check_derivatives).
CANDIDATE_FD_STEP_LOG10 = cal.FD_CENTRAL_REL_STEP  # [log10 units]
# Central-difference step [1/K] for alpha_T in the augmented 7-parameter design
# (1e-3 /K is ~1.7% of NOMINAL_ALPHA_T_PER_K and well above solver tolerance).
CANDIDATE_FD_STEP_ALPHA_T = 1.0e-3  # [1/K]
# Characteristic parameter scale [1/K] for alpha_T in trust-region and SVD
# conditioning (~1.7x NOMINAL_ALPHA_T_PER_K; matches decade order of magnitude).
ALPHA_T_PARAM_SCALE = 0.1  # [1/K]
# Conservative Jacobian relative error floor [-] used for the augmented
# rank-deficient baseline where alpha_T has exact zero sensitivity on isothermal runs.
AUGMENTED_JACOBIAN_RTOL = 1.0e-3  # [-]

FORECAST_DISCLAIMER = (
    "Local linearized Gauss-Newton Fisher forecast conditioned on accepted "
    "theta_hat and fixed covariance; experimental execution is required to "
    "validate predicted uncertainty reductions."
)


# Seven primary candidate experiment designs spanning baseline replication,
# early depletion, delayed step feeding, elevated lactate inhibition,
# transition-dense sampling, minimal VCD-only late sampling, and vessel overfill.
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
            (48.0, 120.0, 0.0029, BASIC_FEED_GLUCOSE_G_L),
            (120.0, 216.0, 0.0006, BASIC_FEED_GLUCOSE_G_L),
        ],
        "base_segments": [
            (48.0, 120.0, 0.00068),
        ],
        "sample_volume_l": 0.005,  # [L] per offline sample
        "sample_times_h": {
            ch: [16.0, 24.0, 40.0, 48.0, 72.0, 90.0, 112.0, 120.0, 136.0, 144.0, 160.0, 168.0, 184.0, 192.0, 216.0]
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
        "feed_segments": [],
        "base_segments": [],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            ch: [12.0, 24.0, 36.0, 44.0, 52.0, 60.0, 68.0, 76.0, 84.0, 92.0, 100.0, 112.0, 124.0, 136.0, 144.0]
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
            (72.0, 136.0, 0.0040, BASIC_FEED_GLUCOSE_G_L),
        ],
        "base_segments": [
            (72.0, 136.0, 0.0005),
        ],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            ch: [18.0, 36.0, 54.0, 66.0, 72.0, 84.0, 96.0, 108.0, 120.0, 136.0, 152.0, 168.0, 184.0, 200.0, 216.0]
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
            (36.0, 168.0, 0.0022, HIGH_FEED_GLUCOSE_G_L),
        ],
        "base_segments": [
            (36.0, 168.0, 0.00045),
        ],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            ch: [16.0, 36.0, 52.0, 68.0, 84.0, 100.0, 116.0, 132.0, 148.0, 164.0, 176.0, 188.0, 196.0, 206.0, 216.0]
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
            (48.0, 120.0, 0.0029, BASIC_FEED_GLUCOSE_G_L),
            (120.0, 216.0, 0.0006, BASIC_FEED_GLUCOSE_G_L),
        ],
        "base_segments": [
            (48.0, 120.0, 0.00068),
        ],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            ch: [
                24.0, 48.0, 72.0, 84.0, 90.0, 96.0, 102.0, 108.0, 114.0, 120.0,
                126.0, 132.0, 138.0, 144.0, 150.0, 156.0, 168.0, 184.0, 200.0, 216.0,
            ]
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
            (48.0, 120.0, 0.0029, BASIC_FEED_GLUCOSE_G_L),
            (120.0, 216.0, 0.0006, BASIC_FEED_GLUCOSE_G_L),
        ],
        "base_segments": [
            (48.0, 120.0, 0.00068),
        ],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            "viable_cells": [168.0, 192.0, 216.0],
        },
    },
    "overfill_feed_infeasible": {
        "description": "Infeasible high-rate feed exceeding the 0.80 L vessel working-volume limit (must return status='failed').",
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
            (36.0, 180.0, 0.0035, BASIC_FEED_GLUCOSE_G_L),
        ],
        "base_segments": [
            (36.0, 180.0, 0.0005),
        ],
        "sample_volume_l": 0.005,  # [L]
        "sample_times_h": {
            ch: [24.0, 48.0, 72.0, 96.0, 120.0, 144.0, 168.0, 192.0, 216.0]
            for ch in cal.FIELD_NAMES
        },
    },
}

# Hypothermic 33 degC candidate (delta_T_K = -4.0 K) for augmented rank repair.
AUGMENTED_TEMP_SHIFT_PLAN: dict[str, Any] = {
    "description": "Hypothermic 33 degC (delta_T_K = -4.0 K) TCX6D fed-batch protocol repairing rank of alpha_T.",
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
        (48.0, 120.0, 0.0029, BASIC_FEED_GLUCOSE_G_L),
        (120.0, 216.0, 0.0006, BASIC_FEED_GLUCOSE_G_L),
    ],
    "base_segments": [
        (48.0, 120.0, 0.00068),
    ],
    "sample_volume_l": 0.005,  # [L]
    "sample_times_h": {
        ch: [16.0, 24.0, 40.0, 48.0, 72.0, 90.0, 112.0, 120.0, 136.0, 144.0, 160.0, 168.0, 184.0, 192.0, 216.0]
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
        """Return total inlet flow rate [L/h] at midpoint time [h]."""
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
        raise ValueError(
            f"Candidate {plan_name!r} violates vessel working-volume limit: "
            f"peak V = {v_max_l:.3f} L exceeds {max_volume_l:.2f} L."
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
        if next_start is None or abs(next_start - float(t_end)) > 1.0e-9:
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
        if next_start is None or abs(next_start - float(t_end)) > 1.0e-9:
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


def _make_candidate_experiment(
    case_data: cal.ChoCaseData,
    plan_name: str,
    plan: Mapping[str, Any],
    *,
    parameter_names: Sequence[str],
    fd_steps: Sequence[float],
    fixed_theta_full: np.ndarray,
    rho_by_channel: Mapping[str, float] | None = None,
    sensitivity_cache: dict[tuple[str, tuple[float, ...]], dict[str, np.ndarray]] | None = None,
) -> CandidateExperiment:
    """Construct one ``CandidateExperiment`` supplying raw prediction derivatives.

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
        Central finite-difference step per parameter in ``parameter_names`` order.
    fixed_theta_full : numpy.ndarray
        Full 11-element baseline ``log10`` vector supplying fixed parameters.
    rho_by_channel : mapping of str to float, optional
        Optional per-channel AR(1) correlations [-].
    sensitivity_cache : dict, optional
        Optional memoization mapping ``(plan_name, estimates_tuple)`` to raw
        sensitivity dictionaries so independent and AR(1) noise comparisons
        reuse identical raw model derivatives without redundant ODE solves.

    Returns
    -------
    CandidateExperiment
        Candidate ready for ``PharmaPy.ExperimentDesign.rank_experiments`` with
        ``relative_noise=True``.
    """
    cov = candidate_noise_covariance(
        plan, case_data.noise_tcx6d.sigma_bio, rho_by_channel=rho_by_channel
    )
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
    steps_arr = np.asarray(fd_steps, dtype=float)  # [parameter units]
    all_name_to_idx = {name: i for i, name in enumerate(cal.ALL_PARAMETER_NAMES)}

    def sensitivities_callback(
        estimates: Mapping[str, float],
    ) -> dict[str, np.ndarray]:
        """Compute raw prediction derivatives [obs unit / param unit] at estimates."""
        # Vessel working-volume constraint is checked here so infeasible plans
        # propagate cleanly as status == 'failed' in rank_experiments.
        case_doc = build_candidate_case_document(case_data, plan_name, plan)
        point = np.array([float(estimates[name]) for name in parameter_names], dtype=float)
        cache_key = (plan_name, tuple(float(v) for v in point))
        if sensitivity_cache is not None and cache_key in sensitivity_cache:
            return {k: v.copy() for k, v in sensitivity_cache[cache_key].items()}

        def eval_stacked(param_vec: np.ndarray) -> np.ndarray:
            """Evaluate stacked raw predictions across sampled fields and times."""
            full_11 = fixed_theta_full.copy()
            extra_names: list[str] = []
            extra_vals: list[float] = []
            for name, val in zip(parameter_names, param_vec):
                if name in all_name_to_idx:
                    full_11[all_name_to_idx[name]] = float(val)
                else:
                    extra_names.append(name)
                    extra_vals.append(float(val))
            sim_names = list(cal.ALL_PARAMETER_NAMES) + extra_names
            sim_params = np.concatenate((full_11, np.asarray(extra_vals, dtype=float)))
            pred_matrix = cal.simulate_bioreactor_measurements(
                sim_params,
                union_times_s,
                case=case_doc,
                parameter_names=sim_names,
                declaration=sub_decl,
                thermo_path=case_data.thermo_path,
            )
            stacked_parts = [
                pred_matrix[field_row_indices[field], col_idx]
                for col_idx, field in enumerate(sampled_fields)
            ]
            return np.concatenate(stacked_parts)

        # Raw central finite-difference Jacobian [observation unit / parameter unit].
        jac = numerical_jac_central(eval_stacked, point, dx=steps_arr)
        result = {
            name: jac[:, idx].copy() for idx, name in enumerate(parameter_names)
        }
        if sensitivity_cache is not None:
            sensitivity_cache[cache_key] = {k: v.copy() for k, v in result.items()}
        return result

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
                        p: float(100.0 * (1.0 - post / pre))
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
    sensitivity_cache: dict[tuple[str, tuple[float, ...]], dict[str, np.ndarray]] | None = None,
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


def _predict_augmented_run(
    parameters: Sequence[float] | np.ndarray,
    time_s: Sequence[float] | np.ndarray,
    run_id: str,
    *,
    declaration: Mapping[str, Any],
    source_data: Mapping[str, Any] | None = None,
    case_data: cal.ChoCaseData,
) -> np.ndarray:
    """Predict one reactor with the 11 isothermal parameters plus ``responses.alpha_T``.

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
        Retained source data (unused).
    case_data : ChoCaseData
        Loaded dataset.

    Returns
    -------
    numpy.ndarray
        Predicted concentrations of shape ``(n_times, n_fields)``.
    """
    del source_data
    case_doc = cal.build_run_case_document(case_data, run_id, delta_t_k=0.0)
    names_12 = (*cal.ALL_PARAMETER_NAMES, "responses.alpha_T")
    return cal.simulate_bioreactor_measurements(
        parameters,
        time_s,
        case=case_doc,
        parameter_names=names_12,
        declaration=declaration,
        thermo_path=case_data.thermo_path,
    )


def build_augmented_rank_deficient_fit(
    case_data: cal.ChoCaseData,
    core_full_theta: np.ndarray,
    *,
    output_rtol: float = 1.0e-5,
) -> IdentifiabilityReport:
    """Build a genuine ``(p - 1)``-rank 7-parameter ``IdentifiabilityReport``.

    Augments the 6 identifiable core parameters with the Arrhenius
    temperature-shift coefficient ``responses.alpha_T`` [1/K]. Because the
    calibration runs ``EXP012_R01`` and ``EXP012_R02`` are isothermal at
    37 degC (``delta_T_K == 0.0 K``), ``responses.alpha_T`` has exact zero
    sensitivity on the calibration data, yielding ``baseline_rank == 6 < 7``
    with ``responses.alpha_T`` in ``zero_information``.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    core_full_theta : numpy.ndarray
        Accepted 11-element ``log10`` parameter vector from the core fit.
    output_rtol : float, optional
        Certified solver output relative error [-] (default ``1e-5``).

    Returns
    -------
    IdentifiabilityReport
        Converged 7-parameter report (``include_mse=True``) whose baseline
        Fisher rank is 6 (``identifiable == False``).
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
        method="scipy",
        bounds=(lb_7, ub_7),
        optim_options={
            "x_scale": aug_scales,
            "max_nfev": 20,
            "ftol": cal.OPTIMIZER_FTOL,
            "xtol": cal.OPTIMIZER_XTOL,
            "gtol": cal.OPTIMIZER_GTOL,
        },
        verbose=False,
    )
    if not status.get("success", False):
        raise RuntimeError(
            f"Augmented 7-parameter baseline evaluation did not converge: {status.get('message')}"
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
) -> tuple[ExperimentDesignReport, list[dict[str, Any]]]:
    """Run the augmented ``(p - 1)``-rank MBDoE diagnostic exercising rank repair.

    Compares:
    - ``baseline_repeat_fedbatch`` (isothermal 37 degC -> ``status == 'rank_deficient'``);
    - ``temp_shift_33c_fedbatch`` (hypothermic 33 degC -> rank repaired to ``status == 'ranked'``);
    - ``overfill_feed_infeasible`` (exceeds 0.80 L -> ``status == 'failed'``).

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset.
    augmented_fit : IdentifiabilityReport
        7-parameter report with ``baseline_rank == 6`` from
        ``build_augmented_rank_deficient_fit``.
    core_full_theta : numpy.ndarray
        Accepted 11-element ``log10`` parameter vector.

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
    aug_steps = [*([CANDIDATE_FD_STEP_LOG10] * len(cal.CORE_PARAMETER_NAMES)), CANDIDATE_FD_STEP_ALPHA_T]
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
) -> tuple[cal.ChoCaseData, IdentifiabilityReport, np.ndarray, dict[str, Any]]:
    """Rebuild the accepted MSE-scaled ``IdentifiabilityReport`` from a saved record.

    Seeds the estimator at the saved optimum so convergence confirms the
    recorded point in one trust-region step and produces a genuine
    ``IdentifiabilityReport`` with exact Jacobian and ``residual_mean_square``.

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
    """
    loaded = cal.load_case_data() if case_data is None else case_data
    record = CalibrationRecord.load(record_path)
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
    est, _, _ = cal.fit_core_model(loaded, initial_seed=full_seed, max_nfev=15)
    deriv_err = (
        saved_diag.get("derivative_check", {}).get("relative_error")
        or [1.0e-3] * len(cal.CORE_PARAMETER_NAMES)
    )
    bounded_jac_rtol, _ = cal._sanitize_jacobian_rtol(np.asarray(deriv_err, dtype=float))
    cert_output_rtol = float(
        saved_diag.get("tolerance_refinement", {}).get(
            "certified_output_rtol", cal.WORKING_RTOL * 100.0
        )
    )
    fit_report = est.get_identifiability(
        include_mse=True,
        output_rtol=cert_output_rtol,
        jacobian_rtol=bounded_jac_rtol,
        param_scale=cal.PARAM_SCALE_DECADE,
    )
    full_theta = est.reconstruct_params(est.params_convg)
    return loaded, fit_report, full_theta, saved_diag


def run_design_workflow(
    *,
    record_path: Path = cal.DEFAULT_RECORD_PATH,
    case_data: cal.ChoCaseData | None = None,
    fit_report: IdentifiabilityReport | None = None,
    full_theta: np.ndarray | None = None,
    calibration_residuals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the complete WP3.3 ``#363`` MBDoE workflow (primary, AR(1), augmented).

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
        Complete MBDoE bundle with native ``ExperimentDesignReport`` objects,
        formatted tables, AR(1) correlation parameters, augmented rank-repair
        diagnostics, and experimental validation contrast.
    """
    if fit_report is None or full_theta is None:
        loaded, fit_report, full_theta, saved_diag = rebuild_fit_from_record(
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

    sens_cache: dict[tuple[str, tuple[float, ...]], dict[str, np.ndarray]] = {}
    primary_report, primary_summary = rank_primary_experiments(
        loaded,
        fit_report,
        full_theta,
        rho_by_channel=None,
        sensitivity_cache=sens_cache,
    )
    ar1_rhos = empirical_ar1_correlations(calibration_residuals)
    ar1_report, ar1_summary = rank_primary_experiments(
        loaded,
        fit_report,
        full_theta,
        rho_by_channel=ar1_rhos,
        sensitivity_cache=sens_cache,
    )
    augmented_fit = build_augmented_rank_deficient_fit(
        loaded, full_theta, output_rtol=float(fit_report.output_rtol)
    )
    augmented_report, augmented_summary = rank_augmented_rank_repair(
        loaded, augmented_fit, full_theta
    )

    return {
        "case_data": loaded,
        "fit_report": fit_report,
        "full_theta": full_theta,
        "primary_report": primary_report,
        "primary_summary": primary_summary,
        "ar1_rhos": ar1_rhos,
        "ar1_report": ar1_report,
        "ar1_summary": ar1_summary,
        "augmented_fit": augmented_fit,
        "augmented_report": augmented_report,
        "augmented_summary": augmented_summary,
        "holdout_validation": {
            "runs": list(cal.HOLDOUT_RUNS),
            "residuals": holdout_residuals,
            "note": (
                "Held-out EXP011_R01 provides empirical out-of-campaign predictive "
                "validation of the calibrated model, distinct from the local "
                "linearized Fisher forecasts reported for prospective MBDoE plans."
            ),
        },
        "forecast_disclaimer": FORECAST_DISCLAIMER,
    }


def _print_design_summary(bundle: Mapping[str, Any]) -> None:
    """Print readable primary, AR(1), and augmented MBDoE ranking tables.

    Parameters
    ----------
    bundle : mapping
        Output of ``run_design_workflow``.
    """
    print("=== WP3.3 (#363) CHO-K1 D-Optimal MBDoE Summary ===")
    print(f"Note: {bundle['forecast_disclaimer']}")
    for title, key in (
        ("Primary Full-Rank D-Optimal (Independent Noise, relative_noise=True)", "primary_summary"),
        (f"AR(1) Dense-SPD Robustness (rho={ {k: round(v, 3) for k, v in bundle['ar1_rhos'].items()} })", "ar1_summary"),
        (f"Augmented (p-1)-Rank Diagnostic (baseline_rank={bundle['augmented_report'].baseline_rank}/7)", "augmented_summary"),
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
        _print_design_summary(bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
