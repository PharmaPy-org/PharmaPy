"""Assimulo-backend verification for the WP3.3 CHO-K1 fed-batch prototype.

Verifies Core (``ScipyBackend LSODA``) vs Assimulo (``AssimuloBackend CVode``)
trajectory and sensitivity parity, bleed volume closure under CVode, and
``nbformat`` schema validation of ``calibration_and_design.ipynb`` without mocks.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

# Optional Assimulo dependency must be guarded before importing or invoking CVode.
pytest.importorskip("assimulo")

from examples.bioreactors.cho_k1_fed_batch import cho_calibration as cal
from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.Bioreactors.input_format import NUMERICAL_FIELDS
from PharmaPy.Records import CalibrationRecord
from PharmaPy.jac_module import numerical_jac_central


pytestmark = pytest.mark.assimulo

ASSIMULO_OVERRIDES = {
    "backend": "assimulo",
    "relative_tolerance": cal.WORKING_RTOL,
    "absolute_tolerance": cal.WORKING_ATOL,
    "maximum_step": {"unit": "h", "value": 2.0},
    "jacobian_relative_step": None,
    "jacobian_state_scale": None,
}


def test_core_vs_assimulo_trajectory_and_derivative_parity() -> None:
    case_data = cal.load_case_data()
    record = CalibrationRecord.load(cal.DEFAULT_RECORD_PATH)
    theta_full = np.array(
        [
            float(p.fitted if p.optimized and p.fitted is not None else p.seed)
            for p in record.parameters
        ],
        dtype=float,
    )

    run_id = "EXP012_R01"
    times_h = case_data.runs[run_id].times_h[1:]  # [h]
    times_s = times_h * cal.SECONDS_PER_HOUR  # [s]

    # Verify schema-3 Assimulo numerical block retains all 7 NUMERICAL_FIELDS keys.
    assimulo_doc = cal.build_run_case_document(
        case_data, run_id, numerical_overrides=ASSIMULO_OVERRIDES
    )
    assert set(assimulo_doc["numerical"].keys()) == set(NUMERICAL_FIELDS)
    assert assimulo_doc["numerical"]["jacobian_relative_step"] is None
    assert assimulo_doc["numerical"]["jacobian_state_scale"] is None
    assert assimulo_doc["numerical"]["maximum_step"] is not None

    # Trajectory parity across all 5 channels at the accepted optimum.
    pred_scipy = cal.predict_cho_run(
        theta_full,
        times_s,
        run_id,
        declaration=case_data.declaration,
        case_data=case_data,
    )
    pred_assimulo = cal.predict_cho_run(
        theta_full,
        times_s,
        run_id,
        declaration=case_data.declaration,
        case_data=case_data,
        numerical_overrides=ASSIMULO_OVERRIDES,
    )
    np.testing.assert_allclose(pred_assimulo, pred_scipy, rtol=1.0e-5, atol=1.0e-5)

    # Central-difference sensitivity parity across all 6 core parameters.
    core_indices = [i for i, flag in enumerate(cal.CORE_OPTIMIZE_FLAGS) if flag]
    core_point = theta_full[core_indices].copy()  # [log10 units]
    fd_step = np.full(core_point.size, cal.FD_CENTRAL_REL_STEP, dtype=float)

    def _eval_vec(core_vals: np.ndarray, *, overrides: dict | None) -> np.ndarray:
        """Flatten 5-channel predictions for central-difference Jacobian comparison."""
        full = theta_full.copy()
        full[core_indices] = core_vals
        return cal.predict_cho_run(
            full,
            times_s,
            run_id,
            declaration=case_data.declaration,
            case_data=case_data,
            numerical_overrides=overrides,
        ).ravel()

    jac_scipy = numerical_jac_central(
        lambda x: _eval_vec(x, overrides=None), core_point, dx=fd_step
    )
    jac_assimulo = numerical_jac_central(
        lambda x: _eval_vec(x, overrides=ASSIMULO_OVERRIDES), core_point, dx=fd_step
    )
    for col_idx in range(core_point.size):
        rel_diff = float(
            np.linalg.norm(jac_assimulo[:, col_idx] - jac_scipy[:, col_idx])
            / np.linalg.norm(jac_scipy[:, col_idx])
        )  # [-]
        assert rel_diff < 1.0e-3, (
            f"Parameter {cal.CORE_PARAMETER_NAMES[col_idx]} sensitivity mismatch "
            f"between SciPy and Assimulo: {rel_diff:.3e}"
        )


def test_assimulo_bleed_volume_closure_on_exp010_r01() -> None:
    case_data = cal.load_case_data()
    case_doc = cal.build_run_case_document(
        case_data, "EXP010_R01", numerical_overrides=ASSIMULO_OVERRIDES
    )
    assembly = build_bioreactor(case_doc, thermo_path=case_data.thermo_path)
    checkpoints = case_data.runs["EXP010_R01"].recipe["volume_closure_audit"]["checkpoints"]
    report_s = np.unique([float(cp["time_h"]) * cal.SECONDS_PER_HOUR for cp in checkpoints])
    histories = assembly.solve(report_times=report_s)
    all_t = np.concatenate([h.time for h in histories])  # [s]
    all_v_l = np.concatenate([np.asarray(h.vessel_vol, dtype=float) for h in histories]) * 1000.0  # [L]
    for cp in checkpoints:
        t_s = float(cp["time_h"]) * cal.SECONDS_PER_HOUR  # [s]
        matches = np.flatnonzero(np.isclose(all_t, t_s, rtol=0.0, atol=1.0e-6))
        v_post_l = float(all_v_l[matches[-1]])  # [L]
        v_logged_l = float(cp["logged_inline_l"])  # [L]
        rel_pct = 100.0 * abs(v_post_l - v_logged_l) / v_logged_l  # [%]
        assert rel_pct < 2.0


def test_notebook_nbformat_schema_validation() -> None:
    nbformat = pytest.importorskip("nbformat")
    notebook_path = cal.EXAMPLE_DIR / "calibration_and_design.ipynb"
    assert notebook_path.is_file()
    doc = json.loads(notebook_path.read_text(encoding="utf-8"))
    ids = [cell["id"] for cell in doc["cells"]]
    assert len(set(ids)) == len(ids)
    nbformat.validate(doc)
