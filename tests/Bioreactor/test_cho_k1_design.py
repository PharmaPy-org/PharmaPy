"""Core (Assimulo-free) tests for WP3.3 (#363) CHO-K1 MBDoE ranking workflow.

Covers ``examples/bioreactors/cho_k1_fed_batch/cho_design.py`` without mocks:

- continuous-time Ornstein-Uhlenbeck AR(1) SPD covariance arithmetic on both
  uniform and unequally spaced grids (explicitly ruling out index-based AR(1))
  plus domain rejection;
- asymmetric multi-channel block-diagonal covariance and sensitivity ordering;
- vessel working-volume feasibility envelope (0.80 L conservative design limit
  vs 1.00 L equipment maximum working volume);
- verification of the exact analytical constant-temperature ``responses.alpha_T``
  chain rule against a real finite-difference ODE solver perturbation;
- deterministic ``PharmaPy.ExperimentDesign.rank_experiments`` ordering across
  all seven primary candidates (reusing ``sensitivity_cache`` for reversed-order
  determinism);
- availability-aware (BLOD-masked) MBDoE sensitivity with symmetric masking of
  sensitivity rows and covariance rows/columns;
- AR(1) dense-SPD correlated-noise robustness rerun;
- augmented ``(p - 1)``-rank diagnostic verifying ``temp_shift_33c_fedbatch``
  has ``candidate_rank == 6`` alone and repairs pooled rank ``6 -> 7``
  (``status == 'ranked'``), while ``baseline_repeat_fedbatch`` remains
  ``candidate_rank == 6``, ``combined_rank == 6`` (``status == 'rank_deficient'``).
"""

from __future__ import annotations

from copy import deepcopy
import numpy as np
import pytest

from examples.bioreactors.cho_k1_fed_batch import (
    cho_calibration as cal,
    cho_design as design,
)
from PharmaPy.Records import CalibrationRecord


# Finite-difference perturbation [1/K] used to verify the analytical alpha_T chain rule.
ALPHA_T_ORACLE_FD_STEP = 1.0e-4  # [1/K]


@pytest.mark.unit
def test_ar1_time_covariance_matches_hand_values_and_rejects_invalid_inputs() -> None:
    sigma = 2.0  # [observation unit], variance = 4 exact
    times = np.array([0.0, 10.0, 20.0], dtype=float)  # [h]
    expected = np.array(
        [[4.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 4.0]], dtype=float
    )  # [observation unit**2]
    actual = design.ar1_time_covariance(sigma, times, 0.5, dt_ref_h=10.0)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=0.0)

    # Zero correlation gives exact diagonal.
    diag = design.ar1_time_covariance(sigma, times, 0.0, dt_ref_h=10.0)
    np.testing.assert_array_equal(diag, 4.0 * np.eye(3))

    # Unequal spacing must match exact continuous-time OU formula (not index-based rho**|i-j|).
    # Independently hand-computed for sigma=2.0, rho=0.5, dt_ref=10.0 h, t=[0, 10, 30] h:
    # lags are 10 h (0.5^1), 20 h (0.5^2), 30 h (0.5^3) => cov = [[4, 2, 0.5], [2, 4, 1], [0.5, 1, 4]].
    uneven = np.array([0.0, 10.0, 30.0], dtype=float)  # [h]
    sigma_u = 2.0  # [observation unit]
    rho_u = 0.5  # [-]
    dt_ref_u = 10.0  # [h]
    cov_uneven = design.ar1_time_covariance(sigma_u, uneven, rho_u, dt_ref_h=dt_ref_u)
    expected_uneven = np.array(
        [[4.0, 2.0, 0.5], [2.0, 4.0, 1.0], [0.5, 1.0, 4.0]],
        dtype=float,
    )  # [observation unit**2]
    np.testing.assert_array_equal(cov_uneven, cov_uneven.T)
    np.testing.assert_allclose(cov_uneven, expected_uneven, rtol=1.0e-12, atol=0.0)
    # Explicitly verify lag-based (0, 2) entry (0.5) differs from naive discrete index-based AR(1) (1.0).
    assert not np.isclose(cov_uneven[0, 2], (sigma_u ** 2) * (rho_u ** 2), rtol=1.0e-3)
    chol = np.linalg.cholesky(cov_uneven)
    assert np.isfinite(chol).all()

    with pytest.raises(ValueError, match="sigma must be finite and positive"):
        design.ar1_time_covariance(0.0, times, 0.5)
    with pytest.raises(ValueError, match=r"rho must lie in \[0, 1\)"):
        design.ar1_time_covariance(1.0, times, 1.0)
    with pytest.raises(ValueError, match=r"rho must lie in \[0, 1\)"):
        design.ar1_time_covariance(1.0, times, -0.1)
    with pytest.raises(ValueError, match="strictly increasing"):
        design.ar1_time_covariance(1.0, [10.0, 10.0, 20.0], 0.5)


@pytest.mark.unit
def test_candidate_volume_envelopes_and_vessel_overfill_guard() -> None:
    case_data = cal.load_case_data()
    for name, plan in design.CANDIDATE_PLANS.items():
        vmin, vmax = design.plan_volume_profile(plan)
        assert vmin > 0.0
        if name == "overfill_feed_infeasible":
            assert vmax > design.MAX_VESSEL_VOLUME_L
            assert vmax > design.EQUIPMENT_MAX_VESSEL_VOLUME_L
            with pytest.raises(ValueError, match="0.80 L"):
                design.build_candidate_case_document(case_data, name, plan)
        else:
            assert vmax <= design.MAX_VESSEL_VOLUME_L
            doc = design.build_candidate_case_document(case_data, name, plan)
            assert doc["schema_version"] == 3

    vmin_t, vmax_t = design.plan_volume_profile(design.AUGMENTED_TEMP_SHIFT_PLAN)
    assert 0.0 < vmin_t <= vmax_t <= design.MAX_VESSEL_VOLUME_L


@pytest.mark.integration
def test_asymmetric_multichannel_covariance_and_sensitivity_ordering() -> None:
    """Verify exact block ordering when channels have unequal counts and distinct grids."""
    case_data = cal.load_case_data()
    sigma = case_data.noise_tcx6d.sigma_bio
    asym_plan = {
        "description": "Asymmetric multi-channel schedule for ordering verification.",
        "mode": "batch",
        "initial_volume_l": 0.550,  # [L]
        "runtime_h": 100.0,  # [h]
        "delta_t_k": 0.0,  # [K]
        "initial_concentrations": {
            "viable_cells": 0.45,  # [10^6 cells/mL]
            "dead_cells": 0.05,  # [10^6 cells/mL]
            "glucose": 6.50,  # [g/L]
            "lactate": 0.0,  # [g/L]
            "ammonium": 0.0,  # [mmol/L]
        },
        "feed_segments": [],
        "base_segments": [],
        "sample_volume_l": 0.005,  # [L]
        # Intentionally declared out of cal.FIELD_NAMES order with unequal lengths
        # and omitted dead_cells to catch ordering or block-alignment bugs.
        "sample_times_h": {
            "ammonium": [48.0],  # [h], 1 point
            "glucose": [12.0, 30.0, 50.0, 80.0],  # [h], 4 points
            "lactate": [36.0, 60.0, 96.0],  # [h], 3 points
            "viable_cells": [24.0, 72.0],  # [h], 2 points
        },
    }
    rhos = {
        "viable_cells": 0.60,  # [-]
        "glucose": 0.25,  # [-]
        "lactate": 0.45,  # [-]
        "ammonium": 0.10,  # [-]
    }
    cov = design.candidate_noise_covariance(asym_plan, sigma, rho_by_channel=rhos)
    assert cov.shape == (10, 10)
    # Expected channel block order follows cal.FIELD_NAMES: viable_cells(2), glucose(4), lactate(3), ammonium(1).
    slices = [
        ("viable_cells", slice(0, 2)),
        ("glucose", slice(2, 6)),
        ("lactate", slice(6, 9)),
        ("ammonium", slice(9, 10)),
    ]
    expected_cov = np.zeros((10, 10), dtype=float)
    for ch, slc in slices:
        expected_cov[slc, slc] = design.ar1_time_covariance(
            sigma[ch], asym_plan["sample_times_h"][ch], rhos[ch]
        )
    np.testing.assert_allclose(cov, expected_cov, rtol=1.0e-12, atol=0.0)

    # Verify sensitivity rows match independent per-channel finite differences at matching times.
    param_names = ("log10_mu_max", "log10_Y_LS")
    fd_step = design.CANDIDATE_FD_STEP_LOG10  # [log10 units]
    cand = design._make_candidate_experiment(
        case_data,
        "asym_order_probe",
        asym_plan,
        parameter_names=param_names,
        fd_steps=[fd_step, fd_step],
        fixed_theta_full=cal.ALL_PARAMETER_SEEDS,
        rho_by_channel=rhos,
    )
    estimates = {
        "log10_mu_max": float(cal.ALL_PARAMETER_SEEDS[0]),
        "log10_Y_LS": float(cal.ALL_PARAMETER_SEEDS[8]),
    }
    sens = cand.sensitivities(estimates)
    assert sens["log10_mu_max"].shape == (10,)
    assert sens["log10_Y_LS"].shape == (10,)

    # Independent forward-FD check across ALL 4 blocks (viable_cells, glucose,
    # lactate, ammonium) at their distinct timestamps so any block ordering or
    # axis transposition mistake fails immediately. Note that viable_cells has
    # non-zero negative sensitivity to Y_LS via lactate growth inhibition.
    case_doc = design.build_candidate_case_document(case_data, "asym_order_probe", asym_plan)
    theta_plus = cal.ALL_PARAMETER_SEEDS.copy()
    theta_plus[8] += fd_step
    lin_0, paths = cal.log10_params_to_schema3(cal.ALL_PARAMETER_SEEDS)
    lin_p, _ = cal.log10_params_to_schema3(theta_plus)
    union_times_h = sorted(
        {float(t) for ch, _ in slices for t in asym_plan["sample_times_h"][ch]}
    )  # [h]
    union_times_s = np.asarray(union_times_h, dtype=float) * cal.SECONDS_PER_HOUR  # [s]
    y_0_all = cal.simulate_bioreactor_measurements(
        lin_0, union_times_s, case=case_doc, parameter_names=paths,
        declaration=case_data.declaration, thermo_path=case_data.thermo_path,
    )
    y_p_all = cal.simulate_bioreactor_measurements(
        lin_p, union_times_s, case=case_doc, parameter_names=paths,
        declaration=case_data.declaration, thermo_path=case_data.thermo_path,
    )
    time_to_row = {t_h: row for row, t_h in enumerate(union_times_h)}
    expected_blocks: list[np.ndarray] = []
    for ch, _ in slices:
        col_idx = cal.FIELD_NAMES.index(ch)
        row_idx = [time_to_row[float(t)] for t in asym_plan["sample_times_h"][ch]]
        expected_blocks.append((y_p_all[row_idx, col_idx] - y_0_all[row_idx, col_idx]) / fd_step)
    expected_yls = np.concatenate(expected_blocks)
    # Lactate responds strongly positively to Y_LS; viable_cells responds negatively via inhibition.
    assert np.all(expected_yls[6:9] > 0.5)
    assert np.all(expected_yls[0:2] < 0.0)
    np.testing.assert_allclose(sens["log10_Y_LS"], expected_yls, rtol=1.0e-6, atol=1.0e-6)


@pytest.mark.integration
def test_constant_temperature_alpha_t_chain_rule_matches_real_ode_fd() -> None:
    """Verify exact analytical ``responses.alpha_T`` chain rule vs numerical ODE perturbation."""
    case_data = cal.load_case_data()
    record = CalibrationRecord.load(cal.DEFAULT_RECORD_PATH)
    full_theta = np.array(
        [
            float(p.fitted if p.optimized and p.fitted is not None else p.seed)
            for p in record.parameters
        ],
        dtype=float,
    )
    pair_names = ("log10_mu_max", "responses.alpha_T")
    pair_steps = [design.CANDIDATE_FD_STEP_LOG10, design.CANDIDATE_FD_STEP_ALPHA_T]
    estimates = {
        "log10_mu_max": float(full_theta[0]),
        "responses.alpha_T": design.NOMINAL_ALPHA_T_PER_K,
    }

    # 1. Isothermal 37 degC candidate: exact zero alpha_T sensitivity.
    iso_cand = design._make_candidate_experiment(
        case_data,
        "baseline_repeat_fedbatch",
        design.CANDIDATE_PLANS["baseline_repeat_fedbatch"],
        parameter_names=pair_names,
        fd_steps=pair_steps,
        fixed_theta_full=full_theta,
    )
    iso_sens = iso_cand.sensitivities(estimates)
    np.testing.assert_array_equal(iso_sens["responses.alpha_T"], 0.0)

    # 2. Constant-temperature 33 degC candidate (delta_T_K = -4.0 K): exact chain rule
    # agrees with real central-FD ODE solver perturbation within rtol < 1e-3.
    plan = design.AUGMENTED_TEMP_SHIFT_PLAN
    shift_cand = design._make_candidate_experiment(
        case_data,
        "temp_shift_33c_fedbatch",
        plan,
        parameter_names=pair_names,
        fd_steps=pair_steps,
        fixed_theta_full=full_theta,
    )
    shift_sens = shift_cand.sensitivities(estimates)
    analytical_alpha = shift_sens["responses.alpha_T"]  # [obs unit * K]
    delta_t_k = float(plan["delta_t_k"])  # [K]
    np.testing.assert_allclose(
        analytical_alpha,
        (delta_t_k / np.log(10.0)) * shift_sens["log10_mu_max"],
        rtol=0.0,
        atol=0.0,
    )

    # Real numerical central-FD perturbation of responses.alpha_T through the ODE solver.
    case_doc = design.build_candidate_case_document(case_data, "temp_shift_33c_fedbatch", plan)
    times_h = np.asarray(plan["sample_times_h"]["viable_cells"], dtype=float)  # [h]
    times_s = times_h * cal.SECONDS_PER_HOUR  # [s]
    names_12 = (*cal.ALL_PARAMETER_NAMES, "responses.alpha_T")
    theta_p = np.r_[full_theta, design.NOMINAL_ALPHA_T_PER_K + ALPHA_T_ORACLE_FD_STEP]
    theta_m = np.r_[full_theta, design.NOMINAL_ALPHA_T_PER_K - ALPHA_T_ORACLE_FD_STEP]
    lin_p, paths_12 = cal.log10_params_to_schema3(theta_p, names_12)
    lin_m, _ = cal.log10_params_to_schema3(theta_m, names_12)
    pred_p = cal.simulate_bioreactor_measurements(
        lin_p, times_s, case=case_doc, parameter_names=paths_12,
        declaration=case_data.declaration, thermo_path=case_data.thermo_path,
    )
    pred_m = cal.simulate_bioreactor_measurements(
        lin_m, times_s, case=case_doc, parameter_names=paths_12,
        declaration=case_data.declaration, thermo_path=case_data.thermo_path,
    )
    numeric_alpha = np.concatenate(
        [(pred_p[:, col] - pred_m[:, col]) / (2.0 * ALPHA_T_ORACLE_FD_STEP) for col in range(len(cal.FIELD_NAMES))]
    )  # [obs unit * K]
    rel_err = float(
        np.linalg.norm(analytical_alpha - numeric_alpha) / np.linalg.norm(numeric_alpha)
    )  # [-]
    assert rel_err < 1.0e-3, f"Analytical alpha_T chain rule mismatch vs ODE FD: {rel_err:.3e}"


@pytest.mark.integration
@pytest.mark.slow
def test_primary_blod_ar1_and_augmented_rank_repair_mbdoe_workflow() -> None:
    bundle = design.run_design_workflow(record_path=cal.DEFAULT_RECORD_PATH)
    primary = bundle["primary_report"]
    primary_rows = {row["name"]: row for row in bundle["primary_summary"]}

    # Primary full-rank ranking assertions.
    assert primary.criterion == "D-optimal"
    assert primary.baseline_rank == len(cal.CORE_PARAMETER_NAMES)
    assert primary_rows["overfill_feed_infeasible"]["status"] == "failed"
    assert "0.80 L" in (primary_rows["overfill_feed_infeasible"]["diagnostic"] or "")

    ranked_names = [
        entry.name for entry in primary.candidates if entry.status == "ranked"
    ]
    assert len(ranked_names) == 6
    # vcd_only_late_sampling has only 3 observations => candidate_rank <= 3 < 6,
    # and must rank below every full-channel feasible candidate.
    vcd_only = primary_rows["vcd_only_late_sampling"]
    assert vcd_only["status"] == "ranked"
    assert vcd_only["candidate_rank"] <= 3
    assert ranked_names[-1] == "vcd_only_late_sampling"

    for name in ranked_names:
        row = primary_rows[name]
        assert row["log_information_gain"] > 0.0
        assert 0.0 < row["predicted_uncertainty_volume_ratio"] < 1.0
        assert row["predicted_se_reduction_pct"] is not None
        assert all(val >= 0.0 for val in row["predicted_se_reduction_pct"].values())

    # Deterministic ordering reusing sensitivity_cache (avoids redundant ODE solves).
    reversed_plans = dict(reversed(list(design.CANDIDATE_PLANS.items())))
    rev_report, _ = design.rank_primary_experiments(
        bundle["case_data"],
        bundle["fit_report"],
        bundle["full_theta"],
        plans=reversed_plans,
        sensitivity_cache=bundle["sensitivity_cache"],
    )
    assert [c.name for c in rev_report.candidates] == [c.name for c in primary.candidates]

    # Availability-aware (BLOD-masked) MBDoE assertions:
    # dropping glucose observations below the 0.10 g/L empirical censoring floor
    # must preserve SPD covariance and cannot increase D-optimal information gain.
    blod_report = bundle["blod_masked_report"]
    blod_rows = {row["name"]: row for row in bundle["blod_masked_summary"]}
    assert [c.status for c in blod_report.candidates].count("ranked") == 6
    assert blod_rows["overfill_feed_infeasible"]["status"] == "failed"
    assert any(
        audit["n_masked_glucose_obs"] > 0 for audit in bundle["blod_mask_audits"].values()
    )
    for name in ranked_names:
        assert blod_rows[name]["status"] == "ranked"
        assert (
            blod_rows[name]["log_information_gain"]
            <= primary_rows[name]["log_information_gain"] + 1.0e-9
        )

    # AR(1) dense-SPD robustness check: strictly positive definite off-diagonal blocks.
    ar1_rhos = bundle["ar1_rhos"]
    assert any(rho > 0.0 for rho in ar1_rhos.values())
    sample_cov = design.candidate_noise_covariance(
        design.CANDIDATE_PLANS["baseline_repeat_fedbatch"],
        bundle["case_data"].noise_tcx6d.sigma_bio,
        rho_by_channel=ar1_rhos,
    )
    assert np.any(np.abs(sample_cov - np.diag(np.diag(sample_cov))) > 0.0)
    np.linalg.cholesky(sample_cov)
    ar1_report = bundle["ar1_report"]
    assert [c.status for c in ar1_report.candidates].count("ranked") == 6
    assert [c.status for c in ar1_report.candidates].count("failed") == 1

    # Augmented (p - 1)-rank diagnostic with exact analytical alpha_T chain rule:
    # temp_shift_33c_fedbatch MUST have candidate_rank == 6 alone and repair
    # pooled rank 6 -> 7; baseline_repeat_fedbatch MUST have 6/6 rank_deficient.
    aug_fit = bundle["augmented_fit"]
    aug_report = bundle["augmented_report"]
    aug_rows = {row["name"]: row for row in bundle["augmented_summary"]}
    n_core = len(cal.CORE_PARAMETER_NAMES)
    assert aug_fit.identifiable is False
    assert "responses.alpha_T" in aug_fit.zero_information
    assert aug_report.baseline_rank == n_core
    assert aug_rows["baseline_repeat_fedbatch"]["status"] == "rank_deficient"
    assert aug_rows["baseline_repeat_fedbatch"]["candidate_rank"] == n_core
    assert aug_rows["baseline_repeat_fedbatch"]["combined_rank"] == n_core
    assert aug_rows["temp_shift_33c_fedbatch"]["status"] == "ranked"
    assert aug_rows["temp_shift_33c_fedbatch"]["candidate_rank"] == n_core
    assert aug_rows["temp_shift_33c_fedbatch"]["combined_rank"] == n_core + 1
    assert aug_rows["overfill_feed_infeasible"]["status"] == "failed"

    # Same-name, changed-plan cache reuse regression (R2-B2):
    # altering baseline_repeat_fedbatch initial VCD 0.40 -> 0.15 million cells/mL
    # under the identical candidate name must bypass stale sensitivity/nominal caches
    # and match a fresh calculation on both D-optimal gain and masked glucose count.
    altered_plan = deepcopy(design.CANDIDATE_PLANS["baseline_repeat_fedbatch"])
    altered_plan["initial_concentrations"]["viable_cells"] = 0.15  # [10^6 cells/mL]
    altered_plans = {"baseline_repeat_fedbatch": altered_plan}

    # Populate a nominal_cache with the unmodified 0.40 baseline plan first.
    shared_nom_cache: dict = {}
    _, orig_summary, orig_audits = design.rank_blod_masked_experiments(
        bundle["case_data"],
        bundle["fit_report"],
        bundle["full_theta"],
        plans={"baseline_repeat_fedbatch": design.CANDIDATE_PLANS["baseline_repeat_fedbatch"]},
        sensitivity_cache=bundle["sensitivity_cache"],
        nominal_cache=shared_nom_cache,
    )
    _, reused_summary, reused_audits = design.rank_blod_masked_experiments(
        bundle["case_data"],
        bundle["fit_report"],
        bundle["full_theta"],
        plans=altered_plans,
        sensitivity_cache=bundle["sensitivity_cache"],
        nominal_cache=shared_nom_cache,
    )
    _, fresh_summary, fresh_audits = design.rank_blod_masked_experiments(
        bundle["case_data"],
        bundle["fit_report"],
        bundle["full_theta"],
        plans=altered_plans,
        sensitivity_cache=None,
        nominal_cache=None,
    )
    assert reused_summary[0]["log_information_gain"] == pytest.approx(
        fresh_summary[0]["log_information_gain"], rel=1.0e-12, abs=1.0e-12
    )
    assert (
        reused_audits["baseline_repeat_fedbatch"]["n_masked_glucose_obs"]
        == fresh_audits["baseline_repeat_fedbatch"]["n_masked_glucose_obs"]
    )
    assert not np.isclose(
        reused_summary[0]["log_information_gain"],
        orig_summary[0]["log_information_gain"],
        rtol=1.0e-2,
    )
    assert (
        reused_audits["baseline_repeat_fedbatch"]["n_masked_glucose_obs"]
        != orig_audits["baseline_repeat_fedbatch"]["n_masked_glucose_obs"]
    )
