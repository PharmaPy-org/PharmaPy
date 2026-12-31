"""Core (Assimulo-free) tests for the WP3.3 CHO-K1 fed-batch calibration workflow.

Covers ``examples/bioreactors/cho_k1_fed_batch`` contracts without mocks or
monkeypatching:

- LF-normalized SHA-256 provenance integrity and tamper rejection;
- empirical biological replicate noise derivation (explicit ``NaN`` exclusion,
  no zero-filling, rejection of invalid variances);
- native working-volume closure (< 2%) across all five extracted fed-batch runs,
  including ``EXP010`` bleeds and ``EXP012_R01``'s continuous raw feed across
  the aligned-CSV gap;
- independent ``scipy.integrate.solve_ivp(..., method='Radau')`` concentration-
  balance oracle cross-check against PharmaPy's ``simulate_bioreactor_measurements``;
- field-reordering, repeated-timestamp, and ``event_side`` invariance;
- ``CalibrationRecord`` round-trip, tamper detection (``RerunMismatchError``),
  ``check_derivatives`` with ``scipy.optimize.Bounds``, 100x tolerance
  refinement, and multi-start repeatability;
- Jupyter notebook structure and headless execution under ``MPLBACKEND=Agg``.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from examples.bioreactors.cho_k1_fed_batch import (
    cho_calibration as cal,
    extract_zenodo_subset as extractor,
)
from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.ParamEstim import ParameterEstimation
from PharmaPy.Records import CalibrationRecord, RerunMismatchError


EXAMPLE_DIR = cal.EXAMPLE_DIR
NOTEBOOK_PATH = EXAMPLE_DIR / "calibration_and_design.ipynb"


def _independent_cho_radau_oracle(
    case_data: cal.ChoCaseData,
    run_id: str,
    full_theta: np.ndarray,
    query_times_h: np.ndarray,
) -> np.ndarray:
    """Solve the CHO-K1 concentration and volume balances independently with Radau.

    Evaluates the model equations directly from linear kinetic coefficients and
    piecewise-constant recipe events without invoking PharmaPy's rule graph.

    Parameters
    ----------
    case_data : ChoCaseData
        Loaded CHO-K1 dataset providing initial conditions and recipe events.
    run_id : str
        Physical reactor identifier.
    full_theta : numpy.ndarray
        Full 11-element ``log10`` parameter vector in ``ALL_PARAMETER_NAMES`` order.
    query_times_h : numpy.ndarray
        Sorted distinct query timestamps [h] at which pre-event concentrations
        are returned.

    Returns
    -------
    numpy.ndarray
        Predicted concentrations of shape ``(len(query_times_h), 5)`` in
        ``FIELD_NAMES`` order: ``viable_cells`` [10^6 cells/mL],
        ``dead_cells`` [10^6 cells/mL], ``glucose`` [g/L], ``lactate`` [g/L],
        ``ammonium`` [mmol/L].
    """
    linear = 10.0 ** np.asarray(full_theta, dtype=float)  # [linear kinetic units]
    (
        mu_max,
        k_s,
        k_il,
        k_ia,
        k_d0,
        k_ds,
        y_xs,
        m_s,
        y_ls,
        y_ax,
        m_a,
    ) = linear
    k_ds_half = cal.FIXED_K_DS_G_L  # [g/L]
    recipe = case_data.runs[run_id].recipe
    ic = recipe["initial_concentrations"]
    v0_l = float(recipe["initial_volume_l"])  # [L]
    runtime_h = float(recipe["runtime_h"])  # [h]

    y_cur = np.array(
        [
            float(ic["viable_cells_million_per_ml"]),
            float(ic["dead_cells_million_per_ml"]),
            float(ic["glucose_g_l"]),
            float(ic["lactate_g_l"]),
            float(ic["ammonium_mmol_l"]),
            v0_l,
        ],
        dtype=float,
    )  # [10^6/mL, 10^6/mL, g/L, g/L, mmol/L, L]

    events = recipe["events"]
    events_by_time: dict[float, list[dict]] = {}
    for ev in events:
        events_by_time.setdefault(float(ev["time"]), []).append(ev)
    boundaries = sorted({0.0, runtime_h, *events_by_time.keys()})  # [h]

    inlet_flows = {"feed": (0.0, 0.0), "base": (0.0, 0.0)}  # (L/h, g/L glucose)
    pre_values: dict[float, np.ndarray] = {0.0: y_cur[:5].copy()}
    out = np.full((query_times_h.size, 5), np.nan, dtype=float)

    for start_h, end_h in zip(boundaries[:-1], boundaries[1:]):
        for ev in events_by_time.get(start_h, []):
            if ev["event_type"] == "flow":
                q_val = float(ev["volume_flow"]["value"])  # [L/h]
                c_glc = (
                    float(ev.get("concentrations", {}).get("values", {}).get("glucose", 0.0))
                    if q_val > 0.0
                    else 0.0
                )  # [g/L]
                inlet_flows[ev["inlet"]] = (q_val, c_glc)
            elif ev["event_type"] == "sample":
                # Well-mixed withdrawal changes volume without altering concentrations.
                y_cur[5] -= float(ev["volume"]["value"])  # [L]

        q_feed, c_feed = inlet_flows["feed"]  # [L/h], [g/L]
        q_base, _ = inlet_flows["base"]  # [L/h]
        q_tot = q_feed + q_base  # [L/h]

        def rhs(_t: float, state: np.ndarray) -> np.ndarray:
            """Return concentration [assay unit/h] and volume [L/h] derivatives."""
            xv = max(state[0], 0.0)  # [10^6 cells/mL]
            s = max(state[2], 0.0)  # [g/L]
            lac = max(state[3], 0.0)  # [g/L]
            amm = max(state[4], 0.0)  # [mmol/L]
            vol = state[5]  # [L]
            monod_s = s / (k_s + s)  # [-]
            mu = mu_max * monod_s / (1.0 + lac / k_il) / (1.0 + amm / k_ia)  # [1/h]
            kd = k_d0 + k_ds * (k_ds_half / (k_ds_half + s))  # [1/h]
            q_s = mu / y_xs + m_s * monod_s  # [g/(10^9 cells h)]
            r_xv = (mu - kd) * xv  # [10^6 cells/(mL h)]
            r_xd = kd * xv  # [10^6 cells/(mL h)]
            r_s = -q_s * xv  # [g/(L h)]
            r_l = y_ls * q_s * xv  # [g/(L h)]
            r_a = (y_ax * mu + m_a) * xv  # [mmol/(L h)]
            dil = q_tot / vol  # [1/h]
            return np.array(
                [
                    r_xv - dil * state[0],
                    r_xd - dil * state[1],
                    r_s + (q_feed * c_feed - q_tot * state[2]) / vol,
                    r_l - dil * state[3],
                    r_a - dil * state[4],
                    q_tot,
                ],
                dtype=float,
            )

        sol = solve_ivp(
            rhs,
            (start_h, end_h),
            y_cur,
            method="Radau",
            rtol=1.0e-10,
            atol=1.0e-13,
            max_step=1.0,
            dense_output=True,
        )
        assert sol.success, sol.message
        mask = (query_times_h > start_h) & (query_times_h <= end_h)
        if mask.any():
            out[mask] = sol.sol(query_times_h[mask])[:5].T
        y_cur = sol.y[:, -1].copy()
        pre_values[end_h] = y_cur[:5].copy()

    zero_mask = query_times_h == 0.0
    if zero_mask.any():
        out[zero_mask] = pre_values[0.0]
    return out


@pytest.mark.unit
def test_curated_provenance_sha256_integrity_and_tamper_rejection(tmp_path: Path) -> None:
    verified = extractor.verify_curated_data(cal.DATA_DIR)
    assert set(verified) >= {
        "EXP010_R01_offline.csv",
        "EXP010_R02_offline.csv",
        "EXP011_R01_offline.csv",
        "EXP012_R01_offline.csv",
        "EXP012_R02_offline.csv",
        "recipes_extracted.json",
        "observations_declaration.json",
        "ATTRIBUTION.md",
    }
    # LF normalization gives identical digests for CRLF and LF bytes.
    sample_lf = b"a,b\n1,2\n"
    sample_crlf = b"a,b\r\n1,2\r\n"
    assert extractor.lf_sha256_bytes(sample_lf) == extractor.lf_sha256_bytes(sample_crlf)

    # Tampering with a single byte in a copied data/ folder must fail explicitly.
    copied = tmp_path / "data"
    copytree(cal.DATA_DIR, copied)
    target = copied / "EXP012_R01_offline.csv"
    original_text = target.read_text(encoding="utf-8")
    target.write_text(original_text.replace("6.966", "6.967", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        extractor.verify_curated_data(copied)


@pytest.mark.unit
def test_empirical_noise_preserves_nans_and_rejects_invalid_inputs() -> None:
    case_data = cal.load_case_data()
    # Raw .xlsx BLOD cells must stay NaN (not zero-filled to 0.0).
    r01 = case_data.runs["EXP012_R01"]
    r02 = case_data.runs["EXP012_R02"]
    r11 = case_data.runs["EXP011_R01"]
    assert np.isnan(r01.values["lactate"][0])
    assert np.isnan(r01.values["ammonium"][0])
    assert np.isnan(r01.values["glucose"][r01.times_h >= 120.0]).all()
    assert np.isnan(r11.values["lactate"][:2]).all()
    assert np.isnan(r11.values["ammonium"][:2]).all()

    # Independent hand calculation of pooled replicate variance on EXP012_R01 vs R02.
    noise = case_data.noise_tcx6d
    expected_counts = {
        "viable_cells": 16,
        "dead_cells": 16,
        "glucose": 7,
        "lactate": 15,
        "ammonium": 15,
    }
    assert noise.pair_counts == expected_counts
    for channel in cal.FIELD_NAMES:
        y1 = r01.values[channel]
        y2 = r02.values[channel]
        mask = np.isfinite(y1) & np.isfinite(y2)
        expected_sd = float(np.sqrt(np.mean((y1[mask] - y2[mask]) ** 2) / 2.0))
        assert noise.sigma_bio[channel] == pytest.approx(expected_sd, rel=1.0e-12)
        assert noise.sigma_bio[channel] > 0.0
    assert noise.cedex_vcd_sem_median > 0.0
    assert noise.cedex_tcd_sem_median > 0.0

    # Zero-variance identical runs must be rejected.
    identical = {"A": r01, "B": r01}
    with pytest.raises(ValueError, match="finite and positive"):
        cal.compute_empirical_noise(identical, [("A", "B")])

    # Missing or non-positive empirical uncertainty must be rejected by build_run_experiment.
    bad_sigma = dict(noise.sigma_bio)
    bad_sigma["glucose"] = 0.0
    with pytest.raises(ValueError, match="finite and positive"):
        cal.build_run_experiment(case_data, "EXP012_R01", bad_sigma)
    missing_sigma = {k: v for k, v in noise.sigma_bio.items() if k != "lactate"}
    with pytest.raises(ValueError, match="Missing empirical uncertainty"):
        cal.build_run_experiment(case_data, "EXP012_R01", missing_sigma)


@pytest.mark.integration
@pytest.mark.parametrize("run_id", cal.ALL_EXTRACTED_RUNS)
def test_native_working_volume_closure_within_two_percent(run_id: str) -> None:
    case_data = cal.load_case_data()
    case_doc = cal.build_run_case_document(case_data, run_id)
    assembly = build_bioreactor(case_doc, thermo_path=case_data.thermo_path)
    assert assembly.input_audit()["feed_composition"] == "COMPLETE"

    audit = case_data.runs[run_id].recipe["volume_closure_audit"]
    checkpoints = audit["checkpoints"]
    report_s = np.unique([float(cp["time_h"]) * cal.SECONDS_PER_HOUR for cp in checkpoints])  # [s]
    histories = assembly.solve(report_times=report_s)

    # Concatenate post-event rows (last occurrence of each checkpoint time).
    all_t = np.concatenate([h.time for h in histories])  # [s]
    all_v_l = np.concatenate([np.asarray(h.vessel_vol, dtype=float) for h in histories]) * 1000.0  # [L]
    max_rel_pct = 0.0  # [%]
    for cp in checkpoints:
        t_s = float(cp["time_h"]) * cal.SECONDS_PER_HOUR  # [s]
        matches = np.flatnonzero(np.isclose(all_t, t_s, rtol=0.0, atol=1.0e-6))
        assert matches.size >= 1
        v_post_l = float(all_v_l[matches[-1]])  # [L]
        v_logged_l = float(cp["logged_inline_l"])  # [L]
        rel_pct = 100.0 * abs(v_post_l - v_logged_l) / v_logged_l  # [%]
        max_rel_pct = max(max_rel_pct, rel_pct)
    assert max_rel_pct < 2.0, f"{run_id}: volume closure {max_rel_pct:.3f}% >= 2.0%"


@pytest.mark.integration
def test_native_bridge_matches_independent_radau_concentration_oracle() -> None:
    case_data = cal.load_case_data()
    run_id = "EXP012_R01"
    times_h = case_data.runs[run_id].times_h[1:]  # [h], post-inoculation grid
    times_s = times_h * cal.SECONDS_PER_HOUR  # [s]
    case_doc = cal.build_run_case_document(case_data, run_id)

    native = cal.simulate_bioreactor_measurements(
        cal.ALL_PARAMETER_SEEDS,
        times_s,
        case=case_doc,
        parameter_names=cal.ALL_PARAMETER_NAMES,
        declaration=case_data.declaration,
        thermo_path=case_data.thermo_path,
    )
    oracle = _independent_cho_radau_oracle(
        case_data, run_id, cal.ALL_PARAMETER_SEEDS, times_h
    )
    assert native.shape == (times_h.size, len(cal.FIELD_NAMES))
    # Compare across all 5 channels (formal cell units, g/L, mmol/L) within 1e-4.
    np.testing.assert_allclose(native, oracle, rtol=1.0e-4, atol=1.0e-4)


@pytest.mark.integration
def test_field_reordering_repeated_timestamps_and_event_side_invariance() -> None:
    case_data = cal.load_case_data()
    run_id = "EXP012_R01"
    case_doc = cal.build_run_case_document(case_data, run_id)
    # Unsorted with repeated timestamps including a discrete 5 mL sample event at 48 h.
    times_h = np.array([120.0, 48.0, 16.0, 48.0, 219.0], dtype=float)  # [h]
    times_s = times_h * cal.SECONDS_PER_HOUR  # [s]

    baseline = cal.simulate_bioreactor_measurements(
        cal.ALL_PARAMETER_SEEDS,
        times_s,
        case=case_doc,
        parameter_names=cal.ALL_PARAMETER_NAMES,
        declaration=case_data.declaration,
        thermo_path=case_data.thermo_path,
    )
    # Repeated 48 h rows must match identically.
    np.testing.assert_array_equal(baseline[1], baseline[3])

    # Reverse declared field order and assert exact column permutation (values + order).
    rev_fields = list(reversed(cal.FIELD_NAMES))
    rev_decl = {
        "schema_version": 1,
        "time_unit": "h",
        "fields": {name: deepcopy(case_data.declaration["fields"][name]) for name in rev_fields},
    }
    reordered = cal.simulate_bioreactor_measurements(
        cal.ALL_PARAMETER_SEEDS,
        times_s,
        case=case_doc,
        parameter_names=cal.ALL_PARAMETER_NAMES,
        declaration=rev_decl,
        thermo_path=case_data.thermo_path,
    )
    np.testing.assert_allclose(reordered, baseline[:, ::-1], rtol=1.0e-12, atol=1.0e-12)

    # Well-mixed discrete sample withdrawal preserves concentrations across pre vs post sides.
    post_decl = deepcopy(case_data.declaration)
    for field_cfg in post_decl["fields"].values():
        field_cfg["event_side"] = "post"
    post_vals = cal.simulate_bioreactor_measurements(
        cal.ALL_PARAMETER_SEEDS,
        times_s,
        case=case_doc,
        parameter_names=cal.ALL_PARAMETER_NAMES,
        declaration=post_decl,
        thermo_path=case_data.thermo_path,
    )
    np.testing.assert_allclose(post_vals, baseline, rtol=1.0e-10, atol=1.0e-10)


@pytest.mark.integration
def test_committed_calibration_record_integrity_and_tamper_detection(tmp_path: Path) -> None:
    case_data = cal.load_case_data()
    record = CalibrationRecord.load(cal.DEFAULT_RECORD_PATH)
    assert record.case == cal.CASE_ID
    assert record.model.name == cal.MODEL_NAME
    assert len(record.parameters) == len(cal.ALL_PARAMETER_NAMES)
    assert [p.name for p in record.parameters if p.optimized] == list(cal.CORE_PARAMETER_NAMES)
    assert record.covariance is not None
    assert np.isfinite(record.covariance).all()
    assert record.covariance_include_mse is True
    # Experiment args/kwargs and full record must serialize cleanly as strict JSON.
    record_dict = record.to_dict()
    json.dumps(record_dict, allow_nan=False)
    exp_dicts = {entry["name"]: entry for entry in record_dict["experiments"]}
    for run_id in cal.CALIBRATION_RUNS:
        exp = record.experiments[run_id]
        assert exp.args == (run_id,)
        json.dumps(exp_dicts[run_id]["kwargs"], allow_nan=False)

    # Perturbing one fitted parameter in a relocated record must raise RerunMismatchError.
    tampered_path = tmp_path / "tampered_record.json"
    doc = json.loads(cal.DEFAULT_RECORD_PATH.read_text(encoding="utf-8"))
    for param in doc["parameters"]:
        if param["name"] == "log10_mu_max":
            param["fitted"] = float(param["fitted"]) + 0.08  # [log10(1/h)]
    tampered_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tampered = CalibrationRecord.load(tampered_path)

    # Rebuild estimator initialized right at the true optimum so rerun takes ~1 step.
    true_full = np.array(
        [
            float(p.fitted if p.optimized and p.fitted is not None else p.seed)
            for p in record.parameters
        ],
        dtype=float,
    )
    est, _, _ = cal.fit_core_model(case_data, initial_seed=true_full, max_nfev=15)
    # True record passes check_rerun tightly; tampered record raises RerunMismatchError.
    diffs = record.check_rerun(est, rtol=1.0e-3, atol=1.0e-4)
    assert float(np.max(diffs)) < 1.0e-4
    with pytest.raises(RerunMismatchError):
        tampered.check_rerun(est, rtol=1.0e-3, atol=1.0e-4)


@pytest.mark.integration
def test_derivative_check_with_bounds_and_tolerance_refinement() -> None:
    case_data = cal.load_case_data()
    record = CalibrationRecord.load(cal.DEFAULT_RECORD_PATH)
    true_full = np.array(
        [
            float(p.fitted if p.optimized and p.fitted is not None else p.seed)
            for p in record.parameters
        ],
        dtype=float,
    )
    est, experiments, _ = cal.fit_core_model(case_data, initial_seed=true_full, max_nfev=15)
    deriv = cal.verify_derivatives(est)
    assert np.isfinite(deriv.relative_error).all()
    assert float(np.max(deriv.relative_error)) < 5.0e-3

    # Check 100x tolerance refinement on EXP012_R01 at the accepted optimum.
    ref_single = cal.audit_tolerance_refinement(
        case_data, deriv, experiments={"EXP012_R01": experiments["EXP012_R01"]}
    )
    assert ref_single["certified_output_rtol"] < 1.0e-4

    bounded_jac, _ = cal._sanitize_jacobian_rtol(deriv.relative_error)
    report_mse = est.get_identifiability(
        include_mse=True,
        output_rtol=ref_single["certified_output_rtol"],
        jacobian_rtol=bounded_jac,
        param_scale=cal.PARAM_SCALE_DECADE,
    )
    report_abs = est.get_identifiability(
        include_mse=False,
        output_rtol=ref_single["certified_output_rtol"],
        jacobian_rtol=bounded_jac,
        param_scale=cal.PARAM_SCALE_DECADE,
    )
    assert report_mse.identifiable is True
    assert report_abs.identifiable is True
    assert report_mse.active_bounds == ()
    assert report_mse.unresolved_parameters == ()
    assert np.isfinite(report_mse.standard_errors).all()


@pytest.mark.integration
@pytest.mark.slow
def test_multistart_repeatability_and_full_record_replay() -> None:
    case_data = cal.load_case_data()
    record, rerun_est, diffs = cal.verify_record_replay(
        cal.DEFAULT_RECORD_PATH, case_data=case_data
    )
    assert float(np.max(diffs)) < 1.0e-4
    ref_est = np.asarray(rerun_est.params_convg, dtype=float)
    ref_se = np.sqrt(np.diag(record.covariance))
    # Shifted interior seed must converge to the same optimum within 0.01 * SE.
    core_indices = [i for i, f in enumerate(cal.CORE_OPTIMIZE_FLAGS) if f]
    shifted_seed = cal.ALL_PARAMETER_SEEDS.copy()
    for pos, (full_idx, delta) in enumerate(
        zip(core_indices, cal.MULTISTART_CORE_OFFSETS["high_shifted"])
    ):
        shifted_seed[full_idx] = float(
            np.clip(
                shifted_seed[full_idx] + delta,
                cal.CORE_LOWER_BOUNDS[pos] + 0.05,
                cal.CORE_UPPER_BOUNDS[pos] - 0.05,
            )
        )
    alt_est, _, _ = cal.fit_core_model(case_data, initial_seed=shifted_seed)
    spread = np.max(np.abs(np.asarray(alt_est.params_convg) - ref_est) / ref_se)
    assert float(spread) <= cal.MULTISTART_MAX_SE_SPREAD


@pytest.mark.integration
def test_notebook_structure_and_headless_execution(tmp_path: Path) -> None:
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook {NOTEBOOK_PATH}"
    nb_doc = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb_doc.get("nbformat") == 4
    cells = nb_doc["cells"]
    assert len(cells) >= 5
    cell_ids = [cell["id"] for cell in cells]
    assert all(isinstance(cid, str) and cid.strip() for cid in cell_ids)
    assert len(set(cell_ids)) == len(cell_ids)

    # Execute all code cells in an isolated subprocess with MPLBACKEND=Agg.
    repo_root = EXAMPLE_DIR.parents[2]
    runner = tmp_path / "run_notebook.py"
    runner.write_text(
        "import json, sys\n"
        f"sys.meta_path = [f for f in sys.meta_path if 'pharmapy' not in repr(f).lower()]\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        f"nb = json.loads(open({str(NOTEBOOK_PATH)!r}, encoding='utf-8').read())\n"
        "ns = {'__name__': '__notebook__'}\n"
        "for idx, cell in enumerate(nb['cells']):\n"
        "    if cell['cell_type'] == 'code':\n"
        "        code = ''.join(cell['source'])\n"
        "        exec(compile(code, f'cell_{idx}', 'exec'), ns)\n"
        "print('NOTEBOOK_EXEC_OK')\n",
        encoding="utf-8",
    )
    child_env = os.environ.copy()
    child_env["MPLBACKEND"] = "Agg"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=str(repo_root),
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Notebook execution failed:\n{proc.stderr}\n{proc.stdout}"
    assert "NOTEBOOK_EXEC_OK" in proc.stdout
