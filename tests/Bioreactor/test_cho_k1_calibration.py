"""Core (Assimulo-free) tests for the WP3.3 CHO-K1 fed-batch calibration workflow.

Covers ``examples/bioreactors/cho_k1_fed_batch`` contracts without mocks or
monkeypatching:

- OOXML ``inlineStr`` worksheet parsing and header validation;
- LF-normalized SHA-256 provenance integrity and tamper rejection;
- empirical biological replicate noise derivation (explicit ``NaN`` exclusion,
  no zero-filling, rejection of invalid variances, Countstar BioTech SEMs);
- native checkpoint (< 2%) and full-resolution inline (< 3.5%) working-volume
  closure plus simulation-window feed/NaOH mass closure across all five
  extracted fed-batch runs;
- independent ``scipy.integrate.solve_ivp(..., method='Radau')`` concentration-
  balance oracle cross-check against the ``#551``-compatible
  ``simulate_bioreactor_measurements`` bridge (dotted linear schema-3 paths only);
- field-reordering, repeated-timestamp, well-mixed ``sample`` invariance, and
  concentration-changing discrete ``feed`` bolus ``event_side`` mass-balance check;
- direct ``PharmaPy.Bioreactors.predict_measurements`` compatibility of
  ``record.experiments`` (``basis='concentration'``);
- centralized ``verify_record_integrity`` rejection of tampered ``input_sha256_lf``,
  reordered parameters, invalid ``model.revision``, and ``RerunMismatchError``;
- ``check_derivatives`` with ``scipy.optimize.Bounds``, 100x tolerance
  refinement, and multi-start repeatability;
- Jupyter notebook JSON/AST syntax validation (with optional ``nbformat``
  schema check when installed; full headless execution lives in
  ``test_cho_k1_assimulo.py``).
"""

from __future__ import annotations

import ast
from copy import deepcopy
from functools import partial
import io
import json
from pathlib import Path
from shutil import copytree
import zipfile

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from examples.bioreactors.cho_k1_fed_batch import (
    cho_calibration as cal,
    extract_zenodo_subset as extractor,
)
from PharmaPy.Bioreactors import build_bioreactor, predict_measurements, sampling_times
from PharmaPy.ParamEstim import ParameterEstimation
from PharmaPy.Records import CalibrationRecord, RerunMismatchError


EXAMPLE_DIR = cal.EXAMPLE_DIR
NOTEBOOK_PATH = EXAMPLE_DIR / "calibration_and_design.ipynb"

# Discrete bolus feed fixture for non-vacuous pre/post event_side testing [h, L, g/L, kg/L].
BOLUS_TIME_H = 48.0  # [h]
BOLUS_VOLUME_L = 0.050  # [L]
BOLUS_GLUCOSE_G_L = 20.0  # [g/L]
BOLUS_DENSITY_KG_L = 1.0  # [kg/L]
# Stencil indices (optimum + +step on log10_mu_max, largest derivative error)
# verified in Core tolerance-refinement tests; full 13-point audit runs in CLI.
CORE_REFINEMENT_STENCIL_INDICES: tuple[int, ...] = (0, 1)
# Alternating +/-0.25*SE dispersed seed multipliers [-] (Euclidean distance
# sqrt(6)*0.25 = 0.61*SE across all 6 core parameters) optimized with PharmaPy's
# native Levenberg-Marquardt solver (cross-checking both multi-start repeatability
# and independent-optimizer agreement against the bounded SciPy fit within
# <= 0.01*SE; full wide-offset 3-seed SciPy multi-start runs in CLI).
MULTISTART_TEST_SE_SHIFT = 0.25  # [-]
MULTISTART_LM_MAX_FEV = 15  # [-]
MULTISTART_LM_TOL = 1.0e-4  # [-]
MULTISTART_LM_STEP_TOL = 1.0e-3  # [-]
MULTISTART_LM_MU = 1.0e-4  # [-], small initial damping near interior optimum


@pytest.fixture(scope="module")
def accepted_calibration_bundle():
    """Run one real cold-start ``CalibrationRecord`` replay shared across tests.

    Returns
    -------
    tuple
        ``(case_data, record, rerun_est, experiments, full_theta, replay_diffs)``
        so integrity/tamper, derivative, refinement, and multi-start checks all
        reuse one genuine cold-start optimization from the recorded initial seeds.
    """
    case_data = cal.load_case_data()
    record, rerun_est, replay_diffs = cal.verify_record_replay(
        cal.DEFAULT_RECORD_PATH, case_data=case_data
    )
    experiments, _ = cal.build_calibration_experiments(case_data, cal.CALIBRATION_RUNS)
    full_theta = rerun_est.reconstruct_params(rerun_est.params_convg)
    return case_data, record, rerun_est, experiments, full_theta, replay_diffs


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
            """Evaluate CHO-K1 fed-batch concentration and working-volume derivatives.

            Parameters
            ----------
            _t : float
                Current cultivation time [h] (unused; autonomous within each segment).
            state : numpy.ndarray
                State vector ``[Xv, Xd, S, L, A, V]`` in units
                ``[10^6 cells/mL, 10^6 cells/mL, g/L, g/L, mmol/L, L]``.

            Returns
            -------
            numpy.ndarray
                Time derivatives ``d(state)/dt`` in matching per-hour units.
            """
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
def test_ooxml_inline_str_parser_reads_headers_without_v_element() -> None:
    """Verify OOXML ``t='inlineStr'`` cells parse ``<is><t>`` rather than returning ``None``."""
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="TestSheet" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1">'
        '<c r="A1" t="inlineStr"><is><t>Time (h)</t></is></c>'
        '<c r="B1" t="inlineStr"><is><r><t>Glucose </t></r><r><t>(g/L)</t></r></is></c>'
        "</row>"
        '<row r="2">'
        '<c r="A2"><v>12.5</v></c>'
        '<c r="B2"/>'
        "</row>"
        "</sheetData>"
        "</worksheet>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)

    parsed = extractor._read_xlsx_sheets(buf.getvalue(), {"TestSheet"})
    assert parsed["TestSheet"] == [["Time (h)", "Glucose (g/L)"], [12.5, None]]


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
    assert noise.countstar_vcd_sem_median > 0.0
    assert noise.countstar_tcd_sem_median > 0.0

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


@pytest.mark.unit
def test_simulate_bioreactor_measurements_551_validation_parity() -> None:
    """Verify ``#551`` bridge validation parity for ``definition``, ``parameter_names``,
    ``parameters``, scalar targets, duplicate/equivalent paths, and ``source_data``."""
    case_data = cal.load_case_data()
    case_doc = cal.build_run_case_document(case_data, "EXP012_R01")
    linear_seeds, schema3_paths = cal.log10_params_to_schema3(
        cal.ALL_PARAMETER_SEEDS, cal.ALL_PARAMETER_NAMES
    )
    query_t_s = np.array([24.0 * cal.SECONDS_PER_HOUR], dtype=float)  # [s]

    # Positive path: definition=None with valid source_data succeeds.
    valid_source = {
        field_name: {
            field_cfg["time_key"]: np.array([0.0, 24.0], dtype=float),  # [h]
            field_cfg["value_key"]: np.array([1.0, 1.5], dtype=float),  # [field unit]
        }
        for field_name, field_cfg in case_data.declaration["fields"].items()
    }
    pred_ok = cal.simulate_bioreactor_measurements(
        linear_seeds,
        query_t_s,
        case=case_doc,
        parameter_names=schema3_paths,
        declaration=case_data.declaration,
        thermo_path=case_data.thermo_path,
        definition=None,
        source_data=valid_source,
    )
    assert pred_ok.shape == (1, len(cal.FIELD_NAMES))
    assert np.isfinite(pred_ok).all()

    # Non-dotted / log10 names rejected.
    with pytest.raises(ValueError, match="dotted schema-3 parameter path"):
        cal.simulate_bioreactor_measurements(
            cal.ALL_PARAMETER_SEEDS,
            query_t_s,
            case=case_doc,
            parameter_names=cal.ALL_PARAMETER_NAMES,
            declaration=case_data.declaration,
            thermo_path=case_data.thermo_path,
        )

    # Separate definition mapping rejected verbatim per #551.
    with pytest.raises(
        ValueError,
        match="separate bioreactor inputs are unsupported; supply one canonical combined case",
    ):
        cal.simulate_bioreactor_measurements(
            linear_seeds,
            query_t_s,
            case=case_doc,
            parameter_names=schema3_paths,
            declaration=case_data.declaration,
            thermo_path=case_data.thermo_path,
            definition={},
        )

    # Invalid source_data rejected via read_observations (mismatched time/value lengths).
    bad_source = deepcopy(valid_source)
    glc_value_key = case_data.declaration["fields"]["glucose"]["value_key"]
    bad_source["glucose"][glc_value_key] = np.array([1.0], dtype=float)
    with pytest.raises(ValueError, match="observations for 'glucose' need equal nonempty"):
        cal.simulate_bioreactor_measurements(
            linear_seeds,
            query_t_s,
            case=case_doc,
            parameter_names=schema3_paths,
            declaration=case_data.declaration,
            thermo_path=case_data.thermo_path,
            source_data=bad_source,
        )

    # String passed as parameter_names rejected.
    with pytest.raises(ValueError, match="not a string"):
        cal.simulate_bioreactor_measurements(
            np.array([0.045], dtype=float),
            query_t_s,
            case=case_doc,
            parameter_names="rates.mu_max",  # type: ignore[arg-type]
            declaration=case_data.declaration,
            thermo_path=case_data.thermo_path,
        )

    # Empty parameter vector / names rejected.
    with pytest.raises(ValueError, match="nonempty"):
        cal.simulate_bioreactor_measurements(
            np.array([], dtype=float),
            query_t_s,
            case=case_doc,
            parameter_names=(),
            declaration=case_data.declaration,
            thermo_path=case_data.thermo_path,
        )

    # Duplicate parameter paths rejected.
    with pytest.raises(ValueError, match="duplicate"):
        cal.simulate_bioreactor_measurements(
            np.array([0.045, 0.045], dtype=float),
            query_t_s,
            case=case_doc,
            parameter_names=("rates.mu_max", "rates.mu_max"),
            declaration=case_data.declaration,
            thermo_path=case_data.thermo_path,
        )

    # Equivalent list indices ("0" vs "00") targeting the same scalar rejected.
    list_doc = deepcopy(case_doc)
    list_doc["parameters"]["extra_vec"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="same scalar twice"):
        cal._apply_parameters_to_document(
            list_doc,
            np.array([1.5, 1.6], dtype=float),
            ("extra_vec.0", "extra_vec.00"),
        )

    # Non-scalar / str / bool targets rejected.
    bad_target_doc = deepcopy(case_doc)
    bad_target_doc["parameters"]["meta"] = {"label": "cho", "flag": True, "nested": [1.0]}
    for bad_path in ("meta.label", "meta.flag", "meta.nested"):
        with pytest.raises(ValueError, match="numeric scalar"):
            cal._apply_parameters_to_document(
                bad_target_doc, np.array([1.0], dtype=float), (bad_path,)
            )

    # Signed list indices rejected (require unsigned ASCII decimal indices).
    with pytest.raises(ValueError, match="Invalid list index"):
        cal._apply_parameters_to_document(
            list_doc, np.array([1.5], dtype=float), ("extra_vec.+0",)
        )

    # Mixed bool/numeric and numeric-string parameters rejected before coercion.
    two_paths = ("rates.mu_max", "rates.k_d0")
    for bad_params in ([0.04, True], ["0.04", 0.0008]):
        with pytest.raises(ValueError, match="parameter vector must be a one-dimensional vector of finite numbers"):
            cal.simulate_bioreactor_measurements(
                bad_params,
                query_t_s,
                case=case_doc,
                parameter_names=two_paths,
                declaration=case_data.declaration,
                thermo_path=case_data.thermo_path,
            )

    # Mixed bool/numeric timestamps rejected before coercion.
    with pytest.raises(ValueError, match=r"requested times \[s\] must be a one-dimensional vector of finite numbers"):
        cal.simulate_bioreactor_measurements(
            linear_seeds,
            [0.0, True],
            case=case_doc,
            parameter_names=schema3_paths,
            declaration=case_data.declaration,
            thermo_path=case_data.thermo_path,
        )

    # Invalid declaration rejected even when source_data is None.
    bad_time_unit_decl = deepcopy(case_data.declaration)
    bad_time_unit_decl["time_unit"] = "weeks"
    bad_schema_decl = deepcopy(case_data.declaration)
    bad_schema_decl["schema_version"] = 999
    for bad_decl, match_msg in (
        (bad_time_unit_decl, "measurement time_unit must be s, min, h or day"),
        (bad_schema_decl, "unsupported measurement schema_version"),
        ({}, "measurement declaration requires exactly"),
    ):
        with pytest.raises(ValueError, match=match_msg):
            cal.simulate_bioreactor_measurements(
                linear_seeds,
                query_t_s,
                case=case_doc,
                parameter_names=schema3_paths,
                declaration=bad_decl,
                thermo_path=case_data.thermo_path,
                source_data=None,
            )


@pytest.mark.integration
def test_predict_cho_run_honors_in_memory_case_data_edits() -> None:
    """Verify forward-solve cache keys on effective in-memory ``case_data`` inputs."""
    case_data = cal.load_case_data()
    run_id = "EXP012_R01"
    times_s = np.array([0.0, 24.0 * cal.SECONDS_PER_HOUR], dtype=float)  # [s]
    glc_idx = cal.FIELD_NAMES.index("glucose")

    # Warm the cache with unmodified on-disk case_data.
    pred_base = cal.predict_cho_run(
        cal.ALL_PARAMETER_SEEDS,
        times_s,
        run_id,
        declaration=case_data.declaration,
        case_data=case_data,
    )
    orig_glc_g_l = float(
        case_data.runs[run_id].recipe["initial_concentrations"]["glucose_g_l"]
    )  # [g/L]
    assert pred_base[0, glc_idx] == pytest.approx(orig_glc_g_l, rel=1.0e-12, abs=1.0e-12)

    # Copy case_data in memory and alter initial glucose to 4.0 g/L without touching disk.
    edited_glc_g_l = 4.0  # [g/L]
    edited_case = deepcopy(case_data)
    edited_case.runs[run_id].recipe["initial_concentrations"]["glucose_g_l"] = edited_glc_g_l
    pred_edited = cal.predict_cho_run(
        cal.ALL_PARAMETER_SEEDS,
        times_s,
        run_id,
        declaration=edited_case.declaration,
        case_data=edited_case,
    )
    assert pred_edited[0, glc_idx] == pytest.approx(edited_glc_g_l, rel=1.0e-12, abs=1.0e-12)

    # Must match direct bridge call on the edited in-memory case document.
    linear_seeds, schema3_paths = cal.log10_params_to_schema3(
        cal.ALL_PARAMETER_SEEDS, cal.ALL_PARAMETER_NAMES
    )
    direct_edited = cal.simulate_bioreactor_measurements(
        linear_seeds,
        times_s,
        case=cal.build_run_case_document(edited_case, run_id),
        parameter_names=schema3_paths,
        declaration=edited_case.declaration,
        thermo_path=edited_case.thermo_path,
    )
    np.testing.assert_allclose(pred_edited, direct_edited, rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.integration
@pytest.mark.parametrize("run_id", cal.ALL_EXTRACTED_RUNS)
def test_native_working_volume_and_mass_closure(run_id: str) -> None:
    case_data = cal.load_case_data()
    recipe = case_data.runs[run_id].recipe
    case_doc = cal.build_run_case_document(case_data, run_id)
    assembly = build_bioreactor(case_doc, thermo_path=case_data.thermo_path)
    assert assembly.input_audit()["feed_composition"] == "COMPLETE"

    audit = recipe["volume_closure_audit"]
    assert audit["full_resolution_inline_points"] > 10000
    assert audit["full_resolution_max_rel_err_pct"] < extractor.MAX_FULLRES_VOLUME_CLOSURE_PCT
    assert abs(recipe["integrated_feed_g"] - recipe["window_total_feed_g"]) <= extractor.MASS_CLOSURE_ATOL_G
    assert abs(recipe["integrated_naoh_g"] - recipe["window_total_naoh_g"]) <= extractor.MASS_CLOSURE_ATOL_G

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
    assert max_rel_pct < extractor.MAX_CHECKPOINT_VOLUME_CLOSURE_PCT, (
        f"{run_id}: checkpoint volume closure {max_rel_pct:.3f}% >= 2.0%"
    )


@pytest.mark.integration
def test_native_bridge_matches_independent_radau_concentration_oracle() -> None:
    case_data = cal.load_case_data()
    run_id = "EXP012_R01"
    times_h = case_data.runs[run_id].times_h[1:]  # [h], post-inoculation grid
    times_s = times_h * cal.SECONDS_PER_HOUR  # [s]
    case_doc = cal.build_run_case_document(case_data, run_id)
    linear_seeds, schema3_paths = cal.log10_params_to_schema3(
        cal.ALL_PARAMETER_SEEDS, cal.ALL_PARAMETER_NAMES
    )

    native = cal.simulate_bioreactor_measurements(
        linear_seeds,
        times_s,
        case=case_doc,
        parameter_names=schema3_paths,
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
def test_field_reordering_repeated_timestamps_and_event_side_contracts() -> None:
    """Verify column permutation, duplicate timestamps, sample invariance, and bolus dilution."""
    case_data = cal.load_case_data()
    run_id = "EXP012_R01"
    case_doc = cal.build_run_case_document(case_data, run_id)
    linear_seeds, schema3_paths = cal.log10_params_to_schema3(
        cal.ALL_PARAMETER_SEEDS, cal.ALL_PARAMETER_NAMES
    )
    # Unsorted with repeated timestamps including a discrete 5 mL sample event at 48 h.
    times_h = np.array([120.0, 48.0, 16.0, 48.0, 219.0], dtype=float)  # [h]
    times_s = times_h * cal.SECONDS_PER_HOUR  # [s]

    baseline = cal.simulate_bioreactor_measurements(
        linear_seeds,
        times_s,
        case=case_doc,
        parameter_names=schema3_paths,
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
        linear_seeds,
        times_s,
        case=case_doc,
        parameter_names=schema3_paths,
        declaration=rev_decl,
        thermo_path=case_data.thermo_path,
    )
    np.testing.assert_allclose(reordered, baseline[:, ::-1], rtol=1.0e-12, atol=1.0e-12)

    # Well-mixed discrete sample withdrawal preserves concentrations across pre vs post sides.
    post_decl = deepcopy(case_data.declaration)
    for field_cfg in post_decl["fields"].values():
        field_cfg["event_side"] = "post"
    post_sample = cal.simulate_bioreactor_measurements(
        linear_seeds,
        times_s,
        case=case_doc,
        parameter_names=schema3_paths,
        declaration=post_decl,
        thermo_path=case_data.thermo_path,
    )
    np.testing.assert_allclose(post_sample, baseline, rtol=1.0e-10, atol=1.0e-10)

    # Concentration-changing discrete feed bolus at 48.0 h MUST separate pre vs post sides
    # by exact dilution/addition mass balance (so ignoring event_side fails).
    bolus_doc = deepcopy(case_doc)
    bolus_doc["operation"]["runtime"] = {"unit": "h", "value": BOLUS_TIME_H}
    bolus_events = [
        ev
        for ev in bolus_doc["recipes"][run_id]
        if float(ev["time"]) <= BOLUS_TIME_H + 1.0e-9
        and not (
            ev["event_type"] == "sample"
            and abs(float(ev["time"]) - BOLUS_TIME_H) < 1.0e-9
        )
    ]
    bolus_events.append(
        {
            "time": BOLUS_TIME_H,
            "event_type": "feed",
            "volume": {"unit": "L", "value": BOLUS_VOLUME_L},
            "concentrations": {"unit": "g/L", "values": {"glucose": BOLUS_GLUCOSE_G_L}},
            "density": {"unit": "kg/L", "value": BOLUS_DENSITY_KG_L},
            "composition": "supplied",
            "volume_basis": "solution",
        }
    )
    bolus_events.sort(key=lambda ev: float(ev["time"]))
    bolus_doc["recipes"][run_id] = bolus_events

    bolus_t_s = np.array([BOLUS_TIME_H * cal.SECONDS_PER_HOUR], dtype=float)  # [s]
    pre_bolus = cal.simulate_bioreactor_measurements(
        linear_seeds,
        bolus_t_s,
        case=bolus_doc,
        parameter_names=schema3_paths,
        declaration=case_data.declaration,
        thermo_path=case_data.thermo_path,
    )[0]
    post_bolus = cal.simulate_bioreactor_measurements(
        linear_seeds,
        bolus_t_s,
        case=bolus_doc,
        parameter_names=schema3_paths,
        declaration=post_decl,
        thermo_path=case_data.thermo_path,
    )[0]

    # Recover exact pre-event working volume from the solved assembly for hand balance check.
    updated_bolus = cal._apply_parameters_to_document(bolus_doc, linear_seeds, schema3_paths)
    bolus_asm = build_bioreactor(updated_bolus, thermo_path=case_data.thermo_path)
    bolus_hist = bolus_asm.solve(report_times=bolus_t_s)
    all_t = np.concatenate([h.time for h in bolus_hist])  # [s]
    all_v_l = np.concatenate([np.asarray(h.vessel_vol, dtype=float) for h in bolus_hist]) * 1000.0  # [L]
    matches = np.flatnonzero(np.isclose(all_t, bolus_t_s[0], rtol=0.0, atol=1.0e-6))
    assert matches.size >= 2
    v_pre_l = float(all_v_l[matches[0]])  # [L]
    v_post_l = float(all_v_l[matches[-1]])  # [L]
    assert v_post_l == pytest.approx(v_pre_l + BOLUS_VOLUME_L, rel=1.0e-10)

    expected_post = pre_bolus * (v_pre_l / v_post_l)  # [field units], pure dilution
    glc_idx = cal.FIELD_NAMES.index("glucose")
    expected_post[glc_idx] = (
        pre_bolus[glc_idx] * v_pre_l + BOLUS_GLUCOSE_G_L * BOLUS_VOLUME_L
    ) / v_post_l  # [g/L], glucose addition + dilution
    assert post_bolus[glc_idx] > pre_bolus[glc_idx] + 0.5
    assert post_bolus[0] < pre_bolus[0]
    np.testing.assert_allclose(post_bolus, expected_post, rtol=1.0e-10, atol=1.0e-10)


@pytest.mark.integration
def test_committed_calibration_record_integrity_and_tamper_detection(
    accepted_calibration_bundle, tmp_path: Path
) -> None:
    case_data, record, est, _, full_theta, replay_diffs = accepted_calibration_bundle
    assert float(np.max(replay_diffs)) < 1.0e-4
    assert record.case == cal.CASE_ID
    assert record.model.name == cal.MODEL_NAME
    assert len(record.parameters) == len(cal.ALL_PARAMETER_NAMES)
    assert [p.name for p in record.parameters if p.optimized] == list(cal.CORE_PARAMETER_NAMES)
    assert record.covariance is not None
    assert np.isfinite(record.covariance).all()
    assert record.covariance_include_mse is True

    # Multi-source transformation symmetry: one entry per calibration run + pooled entry.
    trans_sources = [t.source for t in record.transformations]
    assert "EXP012_R01_offline.csv" in trans_sources
    assert "EXP012_R02_offline.csv" in trans_sources
    assert None in trans_sources

    # Direct PharmaPy.Bioreactors.predict_measurements compatibility (basis == 'concentration').
    exp_r01 = record.experiments["EXP012_R01"]
    assert all(m.basis == "concentration" for m in exp_r01.measurements.values())
    linear_opt, schema3_paths = cal.log10_params_to_schema3(full_theta, cal.ALL_PARAMETER_NAMES)
    case_doc = cal._apply_parameters_to_document(
        cal.build_run_case_document(case_data, "EXP012_R01"),
        linear_opt,
        schema3_paths,
    )
    asm = build_bioreactor(case_doc, thermo_path=case_data.thermo_path)
    hist = asm.solve(report_times=sampling_times(exp_r01))
    direct_pred = predict_measurements(asm, hist, exp_r01.kwargs["declaration"], exp_r01)
    assert tuple(direct_pred.measurements.keys()) == cal.FIELD_NAMES

    # Strict JSON round-trip.
    record_dict = record.to_dict()
    json.dumps(record_dict, allow_nan=False)
    exp_dicts = {entry["name"]: entry for entry in record_dict["experiments"]}
    for run_id in cal.CALIBRATION_RUNS:
        exp = record.experiments[run_id]
        assert exp.args == (run_id,)
        json.dumps(exp_dicts[run_id]["kwargs"], allow_nan=False)

    # True record passes check_rerun tightly.
    diffs = record.check_rerun(est, rtol=1.0e-3, atol=1.0e-4)
    assert float(np.max(diffs)) < 1.0e-4

    # 1. Perturbing a fitted value raises RerunMismatchError.
    base_doc = json.loads(cal.DEFAULT_RECORD_PATH.read_text(encoding="utf-8"))
    doc_fit = deepcopy(base_doc)
    for param in doc_fit["parameters"]:
        if param["name"] == "log10_mu_max":
            param["fitted"] = float(param["fitted"]) + 0.08  # [log10(1/h)]
    fit_path = tmp_path / "tampered_fitted.json"
    fit_path.write_text(json.dumps(doc_fit, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(RerunMismatchError):
        CalibrationRecord.load(fit_path).check_rerun(est, rtol=1.0e-3, atol=1.0e-4)

    # 2. Replacing input_sha256_lf with 64 zeroes raises ValueError in integrity & replay.
    doc_input = deepcopy(base_doc)
    patched_digest = False
    for trans in doc_input["transformations"]:
        params = trans.get("parameters") or {}
        if "input_sha256_lf" in params:
            params["input_sha256_lf"]["inputs/mechanism_template.json"] = "0" * 64
            patched_digest = True
    assert patched_digest
    input_path = tmp_path / "tampered_input_sha.json"
    input_path.write_text(json.dumps(doc_input, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="input_sha256_lf"):
        cal.verify_record_integrity(CalibrationRecord.load(input_path), case_data)
    with pytest.raises(ValueError, match="input_sha256_lf"):
        cal.verify_record_replay(input_path, case_data=case_data)

    # 3. Reordering parameter names raises ValueError in integrity & replay.
    doc_reorder = deepcopy(base_doc)
    doc_reorder["parameters"][0], doc_reorder["parameters"][1] = (
        doc_reorder["parameters"][1],
        doc_reorder["parameters"][0],
    )
    reorder_path = tmp_path / "tampered_reorder.json"
    reorder_path.write_text(json.dumps(doc_reorder, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="parameter names/order"):
        cal.verify_record_integrity(CalibrationRecord.load(reorder_path), case_data)
    with pytest.raises(ValueError, match="parameter names/order"):
        cal.verify_record_replay(reorder_path, case_data=case_data)

    # 4. Invalid model.revision raises ValueError.
    doc_rev = deepcopy(base_doc)
    doc_rev["model"]["revision"] = "unknown"
    rev_path = tmp_path / "tampered_rev.json"
    rev_path.write_text(json.dumps(doc_rev, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model.revision"):
        cal.verify_record_integrity(CalibrationRecord.load(rev_path), case_data)

    # 5. Setting covariance to null (including with shifted fitted value) raises ValueError.
    doc_null_cov = deepcopy(base_doc)
    doc_null_cov["covariance"] = None
    for param in doc_null_cov["parameters"]:
        if param["name"] == "log10_mu_max":
            param["fitted"] = float(param["fitted"]) + 0.08  # [log10(1/h)]
    null_cov_path = tmp_path / "tampered_null_cov.json"
    null_cov_path.write_text(json.dumps(doc_null_cov, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="covariance must be present"):
        cal.verify_record_integrity(CalibrationRecord.load(null_cov_path), case_data)

    # 6. Reversing embedded declaration field order raises ValueError.
    doc_decl_order = deepcopy(base_doc)
    for exp_entry in doc_decl_order["experiments"]:
        orig_fields = exp_entry["kwargs"]["declaration"]["fields"]
        exp_entry["kwargs"]["declaration"]["fields"] = dict(
            reversed(list(orig_fields.items()))
        )
    decl_order_path = tmp_path / "tampered_decl_order.json"
    decl_order_path.write_text(
        json.dumps(doc_decl_order, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="declaration field order"):
        cal.verify_record_integrity(CalibrationRecord.load(decl_order_path), case_data)

    # 7. Reversing output_names independently raises ValueError.
    doc_out_order = deepcopy(base_doc)
    doc_out_order["output_names"] = list(reversed(doc_out_order["output_names"]))
    out_order_path = tmp_path / "tampered_output_names.json"
    out_order_path.write_text(
        json.dumps(doc_out_order, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="output_names"):
        cal.verify_record_integrity(CalibrationRecord.load(out_order_path), case_data)

    # 8. Altering a parameter unit string raises ValueError.
    doc_unit = deepcopy(base_doc)
    doc_unit["parameters"][0]["units"] = "1/h"
    unit_path = tmp_path / "tampered_unit.json"
    unit_path.write_text(json.dumps(doc_unit, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unit"):
        cal.verify_record_integrity(CalibrationRecord.load(unit_path), case_data)

    # 9. Setting a fitted parameter outside its recorded bounds raises ValueError.
    doc_oob = deepcopy(base_doc)
    for param in doc_oob["parameters"]:
        if param["name"] == "log10_mu_max":
            param["fitted"] = float(param["upper"]) + 0.25  # [log10(1/h)]
    oob_path = tmp_path / "tampered_oob.json"
    oob_path.write_text(json.dumps(doc_oob, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside recorded bounds"):
        cal.verify_record_integrity(CalibrationRecord.load(oob_path), case_data)


@pytest.mark.integration
def test_derivative_check_with_bounds_and_tolerance_refinement(
    accepted_calibration_bundle,
) -> None:
    case_data, _, est, experiments, _, _ = accepted_calibration_bundle
    deriv = cal.verify_derivatives(est)
    assert np.isfinite(deriv.relative_error).all()
    assert float(np.max(deriv.relative_error)) < 5.0e-3

    # Check 100x tolerance refinement on EXP012_R01 at optimum + +/-step on log10_mu_max.
    ref_single = cal.audit_tolerance_refinement(
        case_data,
        deriv,
        experiments={"EXP012_R01": experiments["EXP012_R01"]},
        stencil_indices=CORE_REFINEMENT_STENCIL_INDICES,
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
def test_multistart_repeatability_and_full_record_replay(
    accepted_calibration_bundle,
) -> None:
    case_data, record, rerun_est, _, full_theta, replay_diffs = (
        accepted_calibration_bundle
    )
    assert float(np.max(replay_diffs)) < 1.0e-4
    ref_est = np.asarray(rerun_est.params_convg, dtype=float)  # [log10 units]
    ref_se = np.sqrt(np.diag(record.covariance))  # [log10 units]
    # Dispersed interior seed displaced +/-MULTISTART_TEST_SE_SHIFT*SE in
    # alternating directions on every fitted parameter must contract >65x back
    # to the same interior optimum within 0.01*SE using an independent solver
    # (native Levenberg-Marquardt vs bounded SciPy trust-region).
    core_indices = [i for i, f in enumerate(cal.CORE_OPTIMIZE_FLAGS) if f]
    signs = (+1.0, -1.0, +1.0, -1.0, +1.0, -1.0)
    shifted_seed = full_theta.copy()
    for pos, (full_idx, sign) in enumerate(zip(core_indices, signs)):
        delta = sign * MULTISTART_TEST_SE_SHIFT * float(ref_se[pos])  # [log10 units]
        shifted_seed[full_idx] = float(
            np.clip(
                shifted_seed[full_idx] + delta,
                cal.CORE_LOWER_BOUNDS[pos] + cal.MULTISTART_BOUND_MARGIN,
                cal.CORE_UPPER_BOUNDS[pos] - cal.MULTISTART_BOUND_MARGIN,
            )
        )
    experiments, _ = cal.build_calibration_experiments(case_data, cal.CALIBRATION_RUNS)
    alt_est = ParameterEstimation(
        partial(cal.predict_cho_run, case_data=case_data),
        shifted_seed,
        experiments=experiments,
        name_params=list(cal.ALL_PARAMETER_NAMES),
        optimize_flags=list(cal.CORE_OPTIMIZE_FLAGS),
        output_names=list(cal.FIELD_NAMES),
        dx_finitediff=cal.FD_FORWARD_STEP,
    )
    _, _, lm_status = alt_est.optimize_fn(
        method="LM",
        optim_options={
            "max_fun_eval": MULTISTART_LM_MAX_FEV,
            "eps_1": MULTISTART_LM_TOL,
            "eps_2": MULTISTART_LM_STEP_TOL,
            "tol_fun": MULTISTART_LM_TOL,
            "mu": MULTISTART_LM_MU,
        },
        verbose=False,
    )
    assert lm_status.get("success", False)
    spread = np.max(np.abs(np.asarray(alt_est.params_convg) - ref_est) / ref_se)  # [-]
    assert float(spread) <= cal.MULTISTART_MAX_SE_SPREAD


@pytest.mark.unit
def test_notebook_structure_and_code_cell_ast_syntax() -> None:
    """Validate nbformat v4 structure, unique cell IDs, and Python AST syntax."""
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook {NOTEBOOK_PATH}"
    nb_doc = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb_doc.get("nbformat") == 4
    cells = nb_doc["cells"]
    assert len(cells) >= 5
    cell_ids = [cell["id"] for cell in cells]
    assert all(isinstance(cid, str) and cid.strip() for cid in cell_ids)
    assert len(set(cell_ids)) == len(cell_ids)
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    assert len(code_cells) >= 3
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"{NOTEBOOK_PATH.name}:cell_{idx}")


@pytest.mark.unit
def test_notebook_nbformat_schema_validation() -> None:
    """Validate notebook schema with ``nbformat`` when the optional package is installed."""
    nbformat = pytest.importorskip("nbformat")
    nb_doc = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    nbformat.validate(nb_doc)
