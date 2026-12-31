"""Core (Assimulo-free) tests for WP3.3 (#363) CHO-K1 MBDoE ranking workflow.

Covers ``examples/bioreactors/cho_k1_fed_batch/cho_design.py`` without mocks:

- AR(1) continuous-time SPD covariance arithmetic and domain rejection;
- vessel working-volume feasibility envelope (0.80 L limit);
- deterministic ``PharmaPy.ExperimentDesign.rank_experiments`` ordering across
  all seven primary candidates (``ranked`` + low-rank ``vcd_only_late_sampling``
  + ``failed`` ``overfill_feed_infeasible``);
- AR(1) dense-SPD correlated-noise robustness rerun;
- augmented ``(p - 1)``-rank diagnostic directly exercising both
  ``status == 'rank_deficient'`` (isothermal candidate) and rank repair to
  ``status == 'ranked'`` (33 degC hypothermic temperature-shift candidate).
"""

from __future__ import annotations

import numpy as np
import pytest

from examples.bioreactors.cho_k1_fed_batch import (
    cho_calibration as cal,
    cho_design as design,
)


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

    # Unequal spacing remains strictly symmetric positive definite.
    uneven = np.array([12.0, 18.5, 42.0, 48.0, 95.0], dtype=float)  # [h]
    cov_uneven = design.ar1_time_covariance(0.35, uneven, 0.80, dt_ref_h=14.6)
    np.testing.assert_array_equal(cov_uneven, cov_uneven.T)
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
            with pytest.raises(ValueError, match="0.80 L"):
                design.build_candidate_case_document(case_data, name, plan)
        else:
            assert vmax <= design.MAX_VESSEL_VOLUME_L
            doc = design.build_candidate_case_document(case_data, name, plan)
            assert doc["schema_version"] == 3

    vmin_t, vmax_t = design.plan_volume_profile(design.AUGMENTED_TEMP_SHIFT_PLAN)
    assert 0.0 < vmin_t <= vmax_t <= design.MAX_VESSEL_VOLUME_L


@pytest.mark.integration
def test_primary_ar1_and_augmented_rank_repair_mbdoe_workflow() -> None:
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

    # Deterministic ordering: reversing candidate input order preserves exact output order.
    reversed_plans = dict(reversed(list(design.CANDIDATE_PLANS.items())))
    rev_report, _ = design.rank_primary_experiments(
        bundle["case_data"],
        bundle["fit_report"],
        bundle["full_theta"],
        plans=reversed_plans,
    )
    assert [c.name for c in rev_report.candidates] == [c.name for c in primary.candidates]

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

    # Augmented (p - 1)-rank diagnostic: rank_deficient on isothermal + rank repair on 33 C!
    aug_fit = bundle["augmented_fit"]
    aug_report = bundle["augmented_report"]
    aug_rows = {row["name"]: row for row in bundle["augmented_summary"]}
    assert aug_fit.identifiable is False
    assert "responses.alpha_T" in aug_fit.zero_information
    assert aug_report.baseline_rank == len(cal.CORE_PARAMETER_NAMES)
    assert aug_rows["baseline_repeat_fedbatch"]["status"] == "rank_deficient"
    assert aug_rows["baseline_repeat_fedbatch"]["combined_rank"] == len(cal.CORE_PARAMETER_NAMES)
    assert aug_rows["temp_shift_33c_fedbatch"]["status"] == "ranked"
    assert aug_rows["temp_shift_33c_fedbatch"]["combined_rank"] == len(cal.CORE_PARAMETER_NAMES) + 1
    assert aug_rows["overfill_feed_infeasible"]["status"] == "failed"
