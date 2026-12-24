"""Hexamine WP1 adoption tests: provenance, replay, diagnostics, and design.

Covers core (Assimulo-free) contracts for ``examples.pat.hexamine_m6``:

- Figure 4 working solubility/ramp recovery and 5-min observation loading across
  both ``lognormal`` and ``measured`` seed treatments;
- ``measurement_diagnostics`` residual metrics and shape/finiteness/empty guards;
- derivative-disagreement sanitization before ``get_identifiability``;
- ``verify_source`` clean-checkout enforcement including untracked module
  shadowing under ``PharmaPy/`` and ``examples/pat/`` (via real temp Git repos);
- ``replay_hexamine`` rejection of tampered on-disk CSVs, tampered or reordered
  embedded ``Experiment`` observations, conflicting ``--seed`` flags, and
  mismatched CVode settings;
- line-ending independent input digests, the standard-error replay tolerance, and
  the record being saved when summary diagnostics are undefined;
- the observed supersaturation maximum against the digitized Figure 4 curves.

Assimulo-marked integration tests verify native 3-parameter handoff, CVode
``solver_options`` sensitivity, end-to-end ``fit -> check_derivatives ->
observable_refinement -> get_identifiability -> capture_record -> save/load ->
replay -> design_experiments``, a full refit of one published record (minutes), and
the joint 3-parameter nucleation screen.
"""
from __future__ import annotations

import json
from pathlib import Path
from shutil import copytree
from subprocess import run as run_process
from types import SimpleNamespace

import numpy as np
import pytest

from examples.pat import hexamine_m6
from PharmaPy.Records import (
    CalibrationRecord,
    DataSource,
    ModelRevision,
    ParameterRecord,
    RerunMismatchError,
    SolverSettings,
    Transformation,
)


def _init_temp_git_repo(repo: Path) -> str:
    """Create a real minimal Git repository with tracked PharmaPy layout files."""
    (repo / "PharmaPy").mkdir(parents=True)
    (repo / "examples" / "pat").mkdir(parents=True)
    (repo / "PharmaPy" / "stub_module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "examples" / "pat" / "stub_case.py").write_text("CASE = 1\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname = 'stub'\n", encoding="utf-8")
    (repo / "pixi.lock").write_text("version: 6\n", encoding="utf-8")
    run_process(["git", "init", "-q"], cwd=repo, check=True)
    run_process(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    run_process(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    run_process(["git", "add", "."], cwd=repo, check=True)
    run_process(["git", "commit", "-q", "-m", "Initial fixture"], cwd=repo, check=True)
    return run_process(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _make_record_fixture(
    case_dir: Path, revision: str, seed_model: str = "lognormal"
) -> CalibrationRecord:
    """Build a valid CalibrationRecord fixture for core tampering boundary tests."""
    case_data = hexamine_m6.load_case(case_dir, seed_model)
    experiments = hexamine_m6.build_experiments(case_data)
    measurements, model_inputs = hexamine_m6.case_inputs(case_dir)
    # Representative interior growth estimates [log10(m/s), -] and fixed
    # negligible nucleation [log10(1/m**3/s)] matching the hexamine schema.
    params = (
        ParameterRecord(
            "log10_G_ref",
            "log10(m/s)",
            hexamine_m6.GROWTH_INITIAL_THETA[0],
            lower=hexamine_m6.JOINT_LOWER_BOUNDS[0],
            upper=hexamine_m6.JOINT_UPPER_BOUNDS[0],
            optimized=True,
            fitted=-7.45,
        ),
        ParameterRecord(
            "g",
            "1",
            hexamine_m6.GROWTH_INITIAL_THETA[1],
            lower=hexamine_m6.JOINT_LOWER_BOUNDS[1],
            upper=hexamine_m6.JOINT_UPPER_BOUNDS[1],
            optimized=True,
            fitted=1.54,
        ),
        ParameterRecord(
            "log10_J_ref",
            "log10(1/m^3/s)",
            hexamine_m6.FIXED_LOG10_J_REF,
            optimized=False,
        ),
    )
    solver = SolverSettings(
        method="scipy",
        options={"x_scale": list(hexamine_m6.GROWTH_X_SCALE), "max_nfev": 60},
        derivatives={"jacobian": "finite_difference", "dx_finitediff": "default"},
        outcome={"success": True, "message": "fixture"},
        model_solver={
            "name": "Assimulo CVode",
            **hexamine_m6.CVODE_OPTIONS,
            "inventory_rtol": hexamine_m6.BALANCE_RTOL,
        },
    )
    return CalibrationRecord(
        hexamine_m6.CASE_ID,
        experiments,
        params,
        [
            DataSource(name, "literature", hexamine_m6.SHARING_STATEMENT, sha256=digest)
            for name, digest in measurements.items()
        ],
        ModelRevision(hexamine_m6.MODEL_NAME, revision=revision),
        transformations=[
            Transformation(
                "Hexamine fixture provenance.",
                fields=("concentration", "size"),
                parameters={"seed_model": seed_model, "source_sha256": model_inputs},
            )
        ],
        solver=solver,
        output_names=hexamine_m6.OUTPUT_NAMES,
    )


@pytest.mark.unit
def test_load_case_recovers_solubility_ramps_and_preserves_digitized_observations():
    case_lognormal = hexamine_m6.load_case(hexamine_m6.CASE, "lognormal")
    case_measured = hexamine_m6.load_case(hexamine_m6.CASE, "measured")

    assert tuple(case_lognormal.runs) == ("A", "B", "C", "D", "E")
    # Working solubility recovered from Figure 4 matches the paper's text points:
    # 0.0267 kg/kg at 15 C and ~0.0507 kg/kg near 42 C, with RMSE < 2e-4 kg/kg.
    assert case_lognormal.solubility.rmse_kg_per_kg < hexamine_m6.SOLUBILITY_RECOVERY_MAX_RMSE
    sat_15 = float(case_lognormal.solubility.saturated_ratio(15.0 + hexamine_m6.ZERO_CELSIUS))
    sat_42 = float(case_lognormal.solubility.saturated_ratio(42.0 + hexamine_m6.ZERO_CELSIUS))
    assert sat_15 == pytest.approx(0.0267, abs=5.0e-4)
    assert sat_42 == pytest.approx(hexamine_m6.SOLUTE_MASS / hexamine_m6.SOLVENT_MASS, abs=1.0e-3)

    # Cooling rates recovered from Figure 4 without hard-coding (SI Table S4:
    # runs A, B, C at 0.20 C/min; runs D, E at 0.30 C/min).
    for name, expected_rate in (("A", 0.20), ("B", 0.20), ("C", 0.20), ("D", 0.30), ("E", 0.30)):
        _, rate_c_min = case_lognormal.solubility.ramps[name]  # [C/min]
        assert rate_c_min == pytest.approx(expected_rate, abs=0.015)

    # Independent interpolation check against raw digitized CSVs and NaN size mask.
    for name in hexamine_m6.ALL_RUNS:
        run = case_lognormal.runs[name]
        raw = np.genfromtxt(
            hexamine_m6.CASE / "digitized" / f"run_{name.lower()}_concentration.csv",
            delimiter=",",
            skip_header=2,
        )
        expected_grid = np.arange(
            hexamine_m6.SAMPLE_STEP_S, float(raw[-1, 0]), hexamine_m6.SAMPLE_STEP_S
        )  # [s]
        expected_conc = np.interp(expected_grid, raw[:, 0], raw[:, 1])  # [kg/kg]
        np.testing.assert_array_equal(run.concentration.x, expected_grid)
        np.testing.assert_array_equal(run.concentration.values, expected_conc)
        assert run.concentration.units == "kg/kg"
        assert run.concentration.x_units == "s"
        assert np.all(run.concentration.uncertainty == hexamine_m6.SIGMA_CONCENTRATION)
        assert np.isnan(run.size.values[:-1]).all()
        assert run.size.values[-1] == hexamine_m6.RUN_SPECS[name]["product_um"]
        assert run.size.units == "um"
        assert np.all(run.size.uncertainty == hexamine_m6.SIGMA_SIZE)

    assert not np.array_equal(
        case_lognormal.runs["A"].concentration.x,
        case_lognormal.runs["D"].concentration.x,
    )
    # Measured seed has a fine crystal tail, giving a much larger seed count mu_0.
    assert case_measured.runs["A"].seed_moments[0] > case_lognormal.runs["A"].seed_moments[0]
    with pytest.raises(ValueError, match="Choose a seed model"):
        hexamine_m6.load_case(hexamine_m6.CASE, "invalid_seed")


@pytest.mark.unit
def test_measurement_diagnostics_nominal_and_invalid_boundaries():
    case_data = hexamine_m6.load_case(hexamine_m6.CASE, "lognormal")
    conc_obs = case_data.runs["A"].concentration
    size_obs = case_data.runs["A"].size

    # Known alternating-plus-offset residual pattern: bias = +0.0005, alternating +/-0.0005.
    deltas = np.where(np.arange(conc_obs.values.size) % 2 == 0, 0.0010, 0.0000)  # [kg/kg]
    metrics = hexamine_m6.measurement_diagnostics(conc_obs, conc_obs.values + deltas)
    assert metrics["count"] == conc_obs.values.size
    assert metrics["bias"] == pytest.approx(float(np.mean(deltas)), rel=1e-12)
    assert metrics["rmse"] == pytest.approx(float(np.sqrt(np.mean(deltas ** 2))), rel=1e-12)
    assert metrics["variance_vs_stated"] == pytest.approx(
        float(np.mean((deltas / hexamine_m6.SIGMA_CONCENTRATION) ** 2)), rel=1e-12
    )
    assert metrics["adjacent_residual_correlation"] == pytest.approx(-1.0, abs=1e-12)

    # Single observed point (filtered product size): undefined autocorrelation & sign changes.
    size_pred = np.full(size_obs.values.shape, 437.0)  # [um]
    size_metrics = hexamine_m6.measurement_diagnostics(size_obs, size_pred)
    assert size_metrics["count"] == 1
    assert size_metrics["bias"] == pytest.approx(437.0 - size_obs.values[-1], rel=1e-12)
    assert size_metrics["adjacent_residual_correlation"] is None
    assert size_metrics["sign_changes"] is None

    # Shape guard: reject (n, 1) that would silently broadcast into (n, n),
    # and reject empty predictions.
    with pytest.raises(ValueError, match="1-D with shape"):
        hexamine_m6.measurement_diagnostics(conc_obs, conc_obs.values[:, None])
    with pytest.raises(ValueError, match="1-D with shape"):
        hexamine_m6.measurement_diagnostics(conc_obs, np.array([], dtype=float))

    # Non-finite prediction at an observed row must fail explicitly.
    bad_pred = conc_obs.values.copy()
    bad_pred[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        hexamine_m6.measurement_diagnostics(conc_obs, bad_pred)

    # Measurement itself rejects all-NaN observation series at construction.
    with pytest.raises(ValueError, match="all NaN"):
        hexamine_m6.Measurement(
            "size",
            size_obs.x,
            np.full_like(size_obs.values, np.nan),
            uncertainty=hexamine_m6.SIGMA_SIZE,
            units="um",
            x_units="s",
        )


@pytest.mark.unit
def test_sanitize_jacobian_rtol_guards_large_and_nan_disagreements():
    raw = np.array([1.2e-3, 6.15, np.nan, 0.0], dtype=float)  # [-]
    bounded, clamped = hexamine_m6._sanitize_jacobian_rtol(raw)
    assert bounded.shape == raw.shape
    assert np.all((bounded > 0.0) & (bounded < 1.0))
    assert bounded[0] == pytest.approx(1.2e-3)
    assert bounded[1] == hexamine_m6.MAX_VALID_JACOBIAN_RTOL
    assert bounded[2] == hexamine_m6.MAX_VALID_JACOBIAN_RTOL
    assert bounded[3] == float(np.finfo(float).eps)
    assert clamped == {"1": 6.15, "2": None}


@pytest.mark.unit
def test_verify_source_rejects_untracked_shadowing_and_tracked_edits(tmp_path):
    repo = tmp_path / "repo"
    head = _init_temp_git_repo(repo)

    assert hexamine_m6.verify_source(head, root=repo) == repo.resolve()
    with pytest.raises(ValueError, match="current full Git revision"):
        hexamine_m6.verify_source("0" * 40, root=repo)

    # Untracked package directory under PharmaPy/ could shadow tracked imports.
    shadow_dir = repo / "PharmaPy" / "shadow_pkg"
    shadow_dir.mkdir()
    shadow_file = shadow_dir / "__init__.py"
    shadow_file.write_text("# shadow\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tracked and untracked edits"):
        hexamine_m6.verify_source(head, root=repo)

    shadow_file.unlink()
    shadow_dir.rmdir()
    assert hexamine_m6.verify_source(head, root=repo) == repo.resolve()

    # Tracked modification under examples/pat/ must also fail verification.
    (repo / "examples" / "pat" / "stub_case.py").write_text("CASE = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tracked and untracked edits"):
        hexamine_m6.verify_source(head, root=repo)


@pytest.mark.unit
def test_replay_rejects_tampered_source_file_before_solver(tmp_path):
    case = copytree(hexamine_m6.CASE, tmp_path / "hexamine")
    revision = "fixture_revision"
    record_path = tmp_path / "hexamine.json"
    _make_record_fixture(case, revision).save(record_path)

    # Append a newline to keep the CSV valid while changing its SHA-256 digest.
    csv_path = case / "digitized" / "run_a_concentration.csv"
    with csv_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")

    with pytest.raises(ValueError, match="run_a_concentration.csv: the bytes differ"):
        hexamine_m6.replay_hexamine(
            case,
            CalibrationRecord.load(record_path),
            revision,
            verify_checkout=False,
        )


@pytest.mark.unit
def test_replay_rejects_tampered_or_reordered_embedded_observations(tmp_path):
    case = copytree(hexamine_m6.CASE, tmp_path / "hexamine")
    revision = "fixture_revision"
    record_path = tmp_path / "hexamine.json"
    _make_record_fixture(case, revision).save(record_path)
    base_payload = json.loads(record_path.read_text(encoding="utf-8"))

    # 1. Tamper an embedded concentration value while on-disk files stay untouched.
    tampered_value = json.loads(json.dumps(base_payload))
    tampered_value["experiments"][0]["measurements"][0]["values"][0] += 0.005
    p_val = tmp_path / "tampered_value.json"
    p_val.write_text(json.dumps(tampered_value), encoding="utf-8")
    with pytest.raises(ValueError, match="embedded observation values differ"):
        hexamine_m6.replay_hexamine(
            case, CalibrationRecord.load(p_val), revision, verify_checkout=False
        )

    # 2. Tamper an embedded uncertainty value while on-disk files stay untouched.
    tampered_unc = json.loads(json.dumps(base_payload))
    tampered_unc["experiments"][0]["measurements"][0]["uncertainty"][0] *= 2.0
    p_unc = tmp_path / "tampered_unc.json"
    p_unc.write_text(json.dumps(tampered_unc), encoding="utf-8")
    with pytest.raises(ValueError, match="embedded uncertainties differ"):
        hexamine_m6.replay_hexamine(
            case, CalibrationRecord.load(p_unc), revision, verify_checkout=False
        )

    # 3. Reorder embedded experiments (D before A) while on-disk files stay untouched.
    reordered = json.loads(json.dumps(base_payload))
    reordered["experiments"] = list(reversed(reordered["experiments"]))
    p_ord = tmp_path / "reordered.json"
    p_ord.write_text(json.dumps(reordered), encoding="utf-8")
    with pytest.raises(ValueError, match="Record experiment keys"):
        hexamine_m6.replay_hexamine(
            case, CalibrationRecord.load(p_ord), revision, verify_checkout=False
        )

    # 4. Swap output_names column mapping while on-disk files stay untouched.
    swapped_out = json.loads(json.dumps(base_payload))
    swapped_out["output_names"] = list(reversed(swapped_out["output_names"]))
    p_swap = tmp_path / "swapped_outputs.json"
    p_swap.write_text(json.dumps(swapped_out), encoding="utf-8")
    with pytest.raises(ValueError, match="Record output_names"):
        hexamine_m6.replay_hexamine(
            case, CalibrationRecord.load(p_swap), revision, verify_checkout=False
        )


@pytest.mark.unit
def test_cli_seed_default_and_replay_seed_or_solver_conflict(tmp_path):
    parsed = hexamine_m6.parse_args(["--revision", "abc", "--replay", "rec.json"])
    assert parsed.seed is None

    case = copytree(hexamine_m6.CASE, tmp_path / "hexamine")
    revision = "fixture_revision"
    record_path = tmp_path / "hexamine.json"
    _make_record_fixture(case, revision, seed_model="lognormal").save(record_path)
    loaded = CalibrationRecord.load(record_path)

    with pytest.raises(ValueError, match="conflicts with record seed_model"):
        hexamine_m6.replay_hexamine(
            case, loaded, revision, seed="measured", verify_checkout=False
        )

    # Altered solver rtol must be rejected before replay.
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    payload["solver"]["model_solver"]["rtol"] = 1e-4
    bad_solver = tmp_path / "bad_solver.json"
    bad_solver.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="model solver settings differ"):
        hexamine_m6.replay_hexamine(
            case, CalibrationRecord.load(bad_solver), revision, verify_checkout=False
        )


@pytest.mark.unit
def test_replay_allow_revision_change_default_and_guard(tmp_path):
    assert (
        hexamine_m6.parse_args(["--revision", "abc", "--replay", "r.json"]).allow_revision_change
        is False
    )
    assert (
        hexamine_m6.parse_args(
            ["--revision", "abc", "--replay", "r.json", "--allow-revision-change"]
        ).allow_revision_change
        is True
    )

    case = copytree(hexamine_m6.CASE, tmp_path / "hexamine")
    record_path = tmp_path / "hexamine.json"
    _make_record_fixture(case, "earlier_commit_sha", seed_model="lognormal").save(record_path)
    loaded = CalibrationRecord.load(record_path)

    # Default strict replay rejects a different checkout revision.
    with pytest.raises(ValueError, match="source revision recorded by the hexamine fit"):
        hexamine_m6.replay_hexamine(
            case, loaded, "later_commit_sha", verify_checkout=False
        )

    # allow_revision_change=True skips only the commit-hash equality check and
    # still rejects conflicting seed models and tampered source bytes.
    with pytest.raises(ValueError, match="conflicts with record seed_model"):
        hexamine_m6.replay_hexamine(
            case,
            loaded,
            "later_commit_sha",
            seed="measured",
            verify_checkout=False,
            allow_revision_change=True,
        )


@pytest.mark.unit
def test_published_hexamine_records_match_case_sources_and_observations():
    measurements, model_inputs = hexamine_m6.case_inputs(hexamine_m6.CASE)
    expected_hashes = measurements | model_inputs
    expected_fits = {
        "lognormal": (-7.44949, 1.54005, 4.09e4),
        "measured": (-7.61429, 1.66770, 7.66e4),
    }  # (log10_G_ref [log10(m/s)], g [-], nominal 95% upper J_ref [1/m**3/s])

    for seed_model, (exp_log_g, exp_order, exp_j_upper) in expected_fits.items():
        path = hexamine_m6.PUBLISHED_RECORDS_DIR / f"hexamine_{seed_model}.json"
        assert path.is_file(), f"Missing published calibration record {path}"
        record = CalibrationRecord.load(path)
        assert record.case == hexamine_m6.CASE_ID
        assert record.model.name == hexamine_m6.MODEL_NAME
        assert len(record.model.revision) == 40
        assert tuple(record.output_names or ()) == hexamine_m6.OUTPUT_NAMES
        assert tuple(p.name for p in record.parameters) == tuple(hexamine_m6.PARAMETER_UNITS)
        assert tuple(p.optimized for p in record.parameters) == (True, True, False)
        assert record.parameters[2].seed == hexamine_m6.FIXED_LOG10_J_REF
        assert record.parameters[0].fitted == pytest.approx(exp_log_g, abs=5.0e-4)
        assert record.parameters[1].fitted == pytest.approx(exp_order, abs=5.0e-3)

        assert len(record.transformations) == 1
        params = record.transformations[0].parameters
        assert params["seed_model"] == seed_model
        recorded_hashes = {src.name: src.sha256 for src in record.sources}
        recorded_hashes.update(params["source_sha256"])
        assert recorded_hashes == expected_hashes

        case_data = hexamine_m6.load_case(hexamine_m6.CASE, seed_model)
        hexamine_m6._verify_embedded_experiments(record, case_data)

        model_solver = record.solver.model_solver
        assert model_solver["rtol"] == hexamine_m6.CVODE_OPTIONS["rtol"]
        assert model_solver["atol"] == hexamine_m6.CVODE_OPTIONS["atol"]
        assert model_solver["inventory_rtol"] == hexamine_m6.BALANCE_RTOL
        diag = model_solver["diagnostics"]
        assert diag["numerical_directions_resolved"] is True
        assert diag["nucleation_profile"]["joint_identifiable"] is False
        assert "log10_J_ref" in diag["nucleation_profile"]["joint_unresolved_parameters"]
        assert diag["nucleation_profile"]["nominal_95_upper_J_ref_1_m3_s"] == pytest.approx(
            exp_j_upper, rel=2.0e-2
        )
        design = diag["experiment_design"]
        assert list(design.keys())[0] == "low_seed_fast_cool"
        assert design["low_seed_fast_cool"]["within_observed_supersaturation_envelope"] is False
        assert design["high_seed_slow_cool"]["within_observed_supersaturation_envelope"] is True


@pytest.mark.unit
def test_observed_maximum_supersaturation_matches_digitized_curves():
    peaks = {}  # [kg/kg]
    for name in hexamine_m6.ALL_RUNS:
        conc, sat = (
            np.genfromtxt(
                hexamine_m6.CASE / "digitized" / f"run_{name.lower()}_{kind}.csv",
                delimiter=",",
                skip_header=2,
            )
            for kind in ("concentration", "saturation")
        )  # columns [s], [kg/kg]
        overlap = (conc[:, 0] >= sat[0, 0]) & (conc[:, 0] <= sat[-1, 0])
        sat_ratio = np.interp(conc[overlap, 0], sat[:, 0], sat[:, 1])  # [kg/kg]
        peaks[name] = float(np.max(conc[overlap, 1] - sat_ratio))
    assert max(peaks, key=peaks.get) == "D"
    # 1e-4 kg/kg is the reading error of the digitized curves.
    assert hexamine_m6.OBSERVED_MAX_SUPERSATURATION == pytest.approx(peaks["D"], abs=1.0e-4)


@pytest.mark.unit
def test_saturation_temperature_inverts_the_recovered_solubility():
    solubility = hexamine_m6.load_case(hexamine_m6.CASE, "lognormal").solubility
    # The paper states saturation of 0.0267 kg/kg at 15 C.
    assert float(solubility.saturation_temperature_c(0.0267)) == pytest.approx(15.0, abs=0.5)
    temps_c = np.array([7.0, 23.0, 40.0])  # [C]
    ratios = solubility.saturated_ratio(temps_c + hexamine_m6.ZERO_CELSIUS)  # [kg/kg]
    np.testing.assert_allclose(solubility.saturation_temperature_c(ratios), temps_c, rtol=1e-10)


@pytest.mark.unit
def test_input_digests_do_not_depend_on_line_endings(tmp_path):
    case = copytree(hexamine_m6.CASE, tmp_path / "hexamine")
    for path in [case / "compounds.json", *(case / "digitized").glob("*.csv")]:
        text = path.read_bytes().replace(b"\r\n", b"\n")
        path.write_bytes(text.replace(b"\n", b"\r\n"))
    assert b"\r\n" in (case / "digitized" / "run_a_concentration.csv").read_bytes()

    record = CalibrationRecord.load(
        hexamine_m6.PUBLISHED_RECORDS_DIR / "hexamine_lognormal.json"
    )
    recorded = {source.name: source.sha256 for source in record.sources}
    recorded.update(record.transformations[0].parameters["source_sha256"])
    measurements, model_inputs = hexamine_m6.case_inputs(case)
    assert measurements | model_inputs == recorded


@pytest.mark.unit
@pytest.mark.parametrize(
    ("shift_in_se", "failing"),
    [
        ((0.005, -0.005), None),
        # 0.02 SE of log10_G_ref is smaller than 0.01 SE of g in absolute terms,
        # so only a per-parameter comparison catches it.
        ((0.02, 0.0), "log10_G_ref"),
        ((0.0, 0.02), "g"),
    ],
)
def test_replay_tolerance_is_a_fraction_of_each_standard_error(
    monkeypatch, shift_in_se, failing
):
    record = CalibrationRecord.load(
        hexamine_m6.PUBLISHED_RECORDS_DIR / "hexamine_lognormal.json"
    )
    # Published conditional standard errors [log10(m/s), -] from the README table.
    refit = record.fitted_values + np.array(shift_in_se) * np.array([0.0187, 0.140])

    def rerun(self, func, *, rtol, atol):
        """Apply the record's own check to a refit with known shifts."""
        if np.any(np.abs(refit - self.fitted_values) > atol + rtol * abs(self.fitted_values)):
            raise RerunMismatchError("g: outside the tolerance passed to rerun")
        return SimpleNamespace(params_convg=refit)

    monkeypatch.setattr(CalibrationRecord, "rerun", rerun)

    def replay():
        """Replay the published record through the public entry point."""
        return hexamine_m6.replay_hexamine(
            hexamine_m6.CASE,
            record,
            "later_commit",
            verify_checkout=False,
            allow_revision_change=True,
        )

    if failing is None:
        np.testing.assert_array_equal(replay().params_convg, refit)
    else:
        with pytest.raises(RerunMismatchError, match=f"{failing}: "):
            replay()


@pytest.mark.unit
def test_replay_cli_names_environment_differences_before_refitting(monkeypatch, capsys):
    path = hexamine_m6.PUBLISHED_RECORDS_DIR / "hexamine_lognormal.json"
    recorded = CalibrationRecord.load(path).solver.model_solver["environment"]
    monkeypatch.setattr(hexamine_m6, "verify_source", lambda revision: Path())
    monkeypatch.setattr(
        hexamine_m6, "environment_identity", lambda root: {**recorded, "scipy": "0.0.1"}
    )

    def stop(*args, **kwargs):
        """Stand in for the refit, which must start after the report."""
        raise RuntimeError("refit started")

    monkeypatch.setattr(hexamine_m6, "replay_hexamine", stop)
    with pytest.raises(RuntimeError, match="refit started"):
        hexamine_m6.main(["--revision", "abc", "--replay", str(path)])
    printed = capsys.readouterr().out
    assert f"scipy 0.0.1 (recorded {recorded['scipy']})" in printed
    assert "numpy" not in printed


@pytest.mark.unit
def test_record_is_saved_when_summary_diagnostics_are_undefined(monkeypatch, tmp_path, capsys):
    # Stubs replace the solver-backed steps; the summary printing and the save
    # that follows it are the real code of main.
    fit = SimpleNamespace(
        identifiable=True,
        active_bounds=(),
        convergence={"message": "stub"},
        parameter_names=("log10_G_ref", "g"),
        standard_errors=np.array([0.02, 0.1]),
        correlation=np.eye(2),
        residual_mean_square=1.0,
    )
    derivatives = SimpleNamespace(
        relative_error=np.array([1e-3, 1e-3]), rel_step=np.array([2e-3, 2e-3])
    )
    estimator = SimpleNamespace(
        params_convg=np.array([-7.45, 1.54]),
        check_derivatives=lambda **kwargs: derivatives,
        get_identifiability=lambda **kwargs: fit,
    )

    def simulate(case_data, *, times, **kwargs):
        """Return finite curves with the shapes of ``simulate_profile``."""
        ramp = np.linspace(0.05, 0.03, times.size)  # [kg/kg]
        return ramp, 400.0 + times / times[-1], np.ones(times.size), 0.003

    plan = {
        "below_metastable_zone": True,
        "log_information_gain": None,
        "predicted_uncertainty_volume_ratio": None,
        "peak_supersaturation_kg_per_kg": 0.003,
        "peak_undercooling_c": 3.0,
    }
    report = SimpleNamespace(
        candidates=[SimpleNamespace(name="plan", status="rank_deficient")]
    )
    profile = {
        "joint_identifiable": False,
        "joint_unresolved_parameters": ["log10_J_ref"],
        "nominal_95_upper_J_ref_1_m3_s": None,
    }
    stubs = {
        "verify_source": lambda revision: Path(),
        "environment_identity": lambda root: {},
        "fit_hexamine": lambda case_data: (estimator, {}),
        "observable_refinement": lambda *args: {"A": {"max": 1e-7}},
        "simulate_profile": simulate,
        "assess_nucleation_limit": lambda case_data: profile,
        "design_experiments": lambda *args: (report, {"plan": plan}),
        "capture_record": lambda *args: SimpleNamespace(
            save=lambda path: path.write_text("saved", encoding="utf-8")
        ),
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(hexamine_m6, name, stub)

    output = tmp_path / "record.json"
    hexamine_m6.main(["--revision", "abc", "--record", str(output)])
    assert output.read_text(encoding="utf-8") == "saved"
    printed = capsys.readouterr().out
    assert "J_ref <= n/a" in printed
    assert "gain = n/a, vol_ratio = n/a" in printed


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.slow
def test_published_record_replays_with_the_current_code():
    pytest.importorskip("assimulo")
    record = CalibrationRecord.load(
        hexamine_m6.PUBLISHED_RECORDS_DIR / "hexamine_lognormal.json"
    )
    replayed = hexamine_m6.replay_hexamine(
        hexamine_m6.CASE,
        record,
        "current checkout",
        verify_checkout=False,
        allow_revision_change=True,
    )
    # A real refit moved off the starting guess to the published optimum.
    assert replayed.params_convg[1] == pytest.approx(1.540, abs=2.0e-3)


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.parametrize(
    ("slot", "perturbed_value"),
    [
        (0, -7.15),  # faster growth rate -> lower dissolved concentration
        (1, 1.25),   # lower growth order -> faster growth below dC_ref, slower above
        (2, 6.5),    # active nucleation -> smaller mean size & more crystals
    ],
    ids=["log10_G_ref", "growth_order", "log10_J_ref"],
)
def test_predict_run_handoff_uses_all_three_kinetic_coordinates(slot, perturbed_value):
    pytest.importorskip("assimulo")
    case_data = hexamine_m6.load_case(hexamine_m6.CASE, "lognormal")
    run = case_data.runs["A"]
    times = run.concentration.x[[0, run.concentration.x.size // 2, -1]]  # [s]

    baseline = np.array([-7.45, 1.54, 0.0], dtype=float)  # [log10(m/s), -, log10(1/m**3/s)]
    perturbed = baseline.copy()
    perturbed[slot] = perturbed_value

    base_out = hexamine_m6.predict_run(baseline, times, "A", case_data=case_data)
    pert_out = hexamine_m6.predict_run(perturbed, times, "A", case_data=case_data)
    assert base_out.shape == (3, 2)
    assert pert_out.shape == (3, 2)
    assert not np.allclose(base_out, pert_out, rtol=1e-4, atol=0.0)

    # Physical sign checks at the final sample point.
    if slot == 0:
        assert pert_out[-1, 0] < base_out[-1, 0]
    elif slot == 2:
        assert pert_out[-1, 1] < base_out[-1, 1]


@pytest.mark.assimulo
@pytest.mark.integration
def test_solver_options_control_cvode_integration():
    pytest.importorskip("assimulo")
    case_data = hexamine_m6.load_case(hexamine_m6.CASE, "lognormal")
    run = case_data.runs["A"]
    times = run.concentration.x[[0, run.concentration.x.size // 2, -1]]  # [s]
    params = np.array([-7.45, 1.54, 0.0], dtype=float)

    tight = hexamine_m6.predict_run(
        params, times, "A", case_data=case_data, solver_options=hexamine_m6.CVODE_OPTIONS
    )
    loose = hexamine_m6.predict_run(
        params,
        times,
        "A",
        case_data=case_data,
        solver_options={"rtol": 1.0e-3, "atol": 1.0e-5},
    )
    # Loose vs tight CVode options must produce distinct numerical outputs while
    # remaining physically consistent on the same trajectory.
    assert np.max(np.abs(tight - loose)) > 0.0
    np.testing.assert_allclose(tight, loose, rtol=1.0e-2, atol=0.0)


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.slow
def test_public_calibration_refinement_replay_and_design_end_to_end(tmp_path):
    pytest.importorskip("assimulo")
    case_data = hexamine_m6.load_case(hexamine_m6.CASE, "lognormal")
    revision = "end_to_end_fixture"

    # Start near the converged growth point to keep Assimulo CI runtime modest
    # while still exercising full SciPy convergence, Jacobian, record, and replay.
    estimator, experiments = hexamine_m6.fit_hexamine(
        case_data, initial_theta=(-7.46, 1.56, hexamine_m6.FIXED_LOG10_J_REF)
    )
    assert tuple(estimator.name_params) == ("log10_G_ref", "g")
    assert tuple(estimator.name_params_total) == ("log10_G_ref", "g", "log10_J_ref")

    derivatives = estimator.check_derivatives(
        rel_step=hexamine_m6.CENTRAL_RELATIVE_STEP,
        param_scale=list(hexamine_m6.GROWTH_PARAM_SCALE),
        bounds=hexamine_m6.GROWTH_BOUNDS,
    )
    assert np.all(derivatives.relative_error < 2.0e-2)

    refinement = hexamine_m6.observable_refinement(derivatives, case_data)
    assert set(refinement) == {"A", "D"}
    for run_metrics in refinement.values():
        assert run_metrics["max"] < 1.0e-5

    bounded_rtol, clamped = hexamine_m6._sanitize_jacobian_rtol(derivatives.relative_error)
    assert clamped == {}
    output_scale = max(
        max(entry["max"] for entry in refinement.values()),
        float(np.finfo(float).eps),
    )
    fit = estimator.get_identifiability(
        include_mse=True,
        output_rtol=output_scale,
        jacobian_rtol=bounded_rtol,
        param_scale=list(hexamine_m6.GROWTH_PARAM_SCALE),
    )
    assert fit.identifiable is True
    assert fit.active_bounds == ()
    assert np.all(fit.standard_errors > 0.0)

    # Experiment design over three contrasting plans spanning observed & high dC.
    subset_plans = {
        key: hexamine_m6.CANDIDATE_PLANS[key]
        for key in ("baseline_repeat_a", "high_seed_slow_cool", "low_seed_fast_cool")
    }
    report, summaries = hexamine_m6.design_experiments(
        fit, case_data, plans=subset_plans
    )
    assert all(entry.status == "ranked" for entry in report.candidates)
    assert report.candidates[0].name == "low_seed_fast_cool"
    assert (
        summaries["low_seed_fast_cool"]["log_information_gain"]
        > summaries["baseline_repeat_a"]["log_information_gain"]
        > 0.0
    )
    assert summaries["high_seed_slow_cool"]["within_observed_supersaturation_envelope"] is True
    assert summaries["low_seed_fast_cool"]["within_observed_supersaturation_envelope"] is False
    # Peak undercooling [C] recomputed outside the module at the published fit.
    assert summaries["low_seed_fast_cool"]["peak_undercooling_c"] == pytest.approx(6.74, abs=0.05)
    assert summaries["high_seed_slow_cool"]["peak_undercooling_c"] == pytest.approx(1.72, abs=0.05)
    assert summaries["low_seed_fast_cool"]["below_metastable_zone"] is False
    assert summaries["high_seed_slow_cool"]["below_metastable_zone"] is True
    for info in summaries.values():
        assert info["predicted_uncertainty_volume_ratio"] == pytest.approx(
            np.exp(-0.5 * info["log_information_gain"]), rel=1e-12
        )

    # Record -> save -> load -> deterministic replay round-trip using the exact
    # CLI diagnostics payload builder so JSON serialization is exercised end-to-end.
    full_params = np.array(
        [
            estimator.params_convg[0],
            estimator.params_convg[1],
            hexamine_m6.FIXED_LOG10_J_REF,
        ],
        dtype=float,
    )
    run_a = case_data.runs["A"]
    pred_a = hexamine_m6.predict_run(full_params, run_a.concentration.x, "A", case_data=case_data)
    diagnostics = hexamine_m6.build_diagnostics(
        derivatives=derivatives,
        refinement=refinement,
        output_scale=output_scale,
        clamped_indices=clamped,
        residuals={
            "A": {
                "concentration": hexamine_m6.measurement_diagnostics(
                    run_a.concentration, pred_a[:, 0]
                ),
                "size": hexamine_m6.measurement_diagnostics(run_a.size, pred_a[:, 1]),
            }
        },
        fit=fit,
        design_summary=summaries,
    )
    record = hexamine_m6.capture_record(
        case_data,
        revision,
        experiments,
        estimator,
        diagnostics=diagnostics,
        environment={"python": "fixture"},
    )
    record_path = tmp_path / "hexamine_fit.json"
    record.save(record_path)
    loaded = CalibrationRecord.load(record_path)
    replayed = hexamine_m6.replay_hexamine(
        hexamine_m6.CASE,
        loaded,
        revision,
        seed="lognormal",
        verify_checkout=False,
    )
    np.testing.assert_allclose(
        replayed.params_convg,
        estimator.params_convg,
        rtol=1.0e-8,  # [-] one process and environment: far tighter than a replay
        atol=0.0,
    )


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.slow
def test_joint_three_parameter_screen_flags_nucleation_unresolved_and_bounds_upper_limit():
    pytest.importorskip("assimulo")
    case_data = hexamine_m6.load_case(hexamine_m6.CASE, "lognormal")
    result = hexamine_m6.assess_nucleation_limit(
        case_data,
        initial_theta=(-7.45, 1.54, 1.0),
        profile_values=(0.0, 4.0, 5.0),
    )
    assert result["joint_identifiable"] is False
    assert "log10_J_ref" in result["joint_unresolved_parameters"]
    assert result["profile_all_converged"] is True
    lower_nom, upper_nom = result["nominal_95_interval_log10_J_ref"]
    assert lower_nom is None
    assert upper_nom is not None and 4.0 < upper_nom < 5.0
