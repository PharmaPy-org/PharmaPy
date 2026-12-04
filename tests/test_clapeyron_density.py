"""Backend-free validation of the exploratory Clapeyron density query.

Covers scalar and composition validation, lazy import behavior, isolated
subprocess verification of the missing-wrapper ``ImportError`` guidance, and
isolated subprocess boundary-contract checks of the single-volume density
arithmetic and invalid-root guards.
"""

from importlib.util import find_spec
import json
from math import fsum
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from PharmaPy._clapeyron_density import single_phase_density


pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]
# IAPWS R6-95(2018), Table 7, first liquid water condition. Convert MPa to Pa.
WATER_TEMPERATURE = 300.0  # [K]
WATER_PRESSURE = 99_241.8352  # [Pa]
# Synthetic positive molar volumes used in the boundary-contract stub tests:
# 2.0e-2 m^3/mol is representative of an ambient-pressure hydrocarbon vapor,
# and 1.807e-5 m^3/mol is representative of liquid water near 300 K.
STUB_VAPOR_VOLUME = 2.0e-2  # [m^3] for sum(z) mol
STUB_LIQUID_WATER_VOLUME = 1.807e-5  # [m^3] for sum(z) mol
# Standard molar masses [g/mol] for boundary-stub molecular_weight parity
# (IUPAC atomic weights; IAPWS R6-95(2018), Table 1 for water).
STUB_MOLAR_MASSES_G_PER_MOL = {
    "ethane": 30.07,  # [g/mol]
    "methane": 16.04,  # [g/mol]
    "water": 18.015268,  # [g/mol]
}
GRAMS_TO_KILOGRAMS = 1.0e-3  # [kg/g], exact SI prefix conversion
# Float64 relative tolerance (~4.5 * eps) for independent ratio parity
# (mass_density = mixture_mass / V and molar_density = fsum(z) / V).
DENSITY_RTOL = 1.0e-15  # [-]
SETUP_GUIDE_URL = (
    "https://github.com/PharmaPy-org/PharmaPy/blob/master/"
    "doc/online_docs/examples/clapeyron_density/README.md"
)


@pytest.mark.parametrize(
    ("model", "components", "phase", "error"),
    [
        ("unknown", ("water",), "liquid", "model must"),
        ("IAPWS95", ("ethanol",), "liquid", "IAPWS95 requires"),
        ("PR", ("ethane", "ethane"), "vapor", "PR requires"),
        ("PR", ("methane", "propane"), "vapor", "PR requires"),
        ("IAPWS95", ("water",), "stable", "phase must"),
        (np.array(["IAPWS95"]), ("water",), "liquid", "model must"),
        ("IAPWS95", np.array([["water"]]), "liquid", "components must"),
        ("IAPWS95", ("water",), np.array(["liquid"]), "phase must"),
    ],
)
def test_model_component_and_phase_choices(model, components, phase, error):
    with pytest.raises(ValueError, match=error):
        single_phase_density(
            model, components, WATER_TEMPERATURE, WATER_PRESSURE, [1.0], phase=phase,
        )


@pytest.mark.parametrize("components", [{"methane", "ethane"}, {"methane": 0, "ethane": 1}, None])
def test_density_requires_an_ordered_component_sequence(components):
    """Reject inputs that cannot establish component-to-fraction identity."""
    with pytest.raises(ValueError, match="components must be an ordered sequence"):
        single_phase_density(
            "PR", components, WATER_TEMPERATURE, WATER_PRESSURE, [0.2, 0.8],
            phase="vapor",
        )


def test_density_rejects_masked_composition():
    """A masked fraction leaves the physical composition unknown."""
    fractions = np.ma.array([0.2, 0.8], mask=[True, False])  # [-]
    with pytest.raises(ValueError, match="mole_fractions.*masked"):
        single_phase_density(
            "PR", ("methane", "ethane"), WATER_TEMPERATURE, WATER_PRESSURE,
            fractions, phase="vapor",
        )


@pytest.mark.parametrize("quantity", ["temperature", "pressure"])
@pytest.mark.parametrize(
    "invalid", [0.0, -1.0, np.nan, np.inf, [300.0], np.array(300.0), True],
)
def test_state_requires_finite_positive_scalars(quantity, invalid):
    """Reject nonphysical, profile-shaped and boolean states at the boundary."""
    state = {"temperature": WATER_TEMPERATURE, "pressure": WATER_PRESSURE}  # [K], [Pa]
    state[quantity] = invalid  # Same units as the input under test.
    with pytest.raises(ValueError, match=rf"{quantity} .*finite, positive real scalar"):
        single_phase_density("IAPWS95", ("water",), mole_fractions=[1.0], phase="liquid", **state)


@pytest.mark.parametrize("quantity", ["temperature", "pressure"])
@pytest.mark.parametrize("time_unit", ["s", "ns"])
def test_state_rejects_time_interval_scalars(quantity, time_unit):
    """Reject a duration even when its magnitude resembles an absolute state."""
    state = {"temperature": WATER_TEMPERATURE, "pressure": WATER_PRESSURE}  # [K], [Pa]
    duration = np.timedelta64(int(state[quantity]), time_unit)  # [s] or [ns]
    state[quantity] = duration  # [s] or [ns], deliberately incompatible
    with pytest.raises(ValueError, match=rf"{quantity} .*finite, positive real scalar"):
        single_phase_density(
            "IAPWS95", ("water",), mole_fractions=[1.0], phase="liquid", **state,
        )


@pytest.mark.parametrize(
    ("fractions", "error"),
    [
        (1.0, "one real value per component"),
        ([[1.0]], "one real value per component"),
        ([], "one real value per component"),
        ([1.0, 0.0], "one real value per component"),
        ([1.0 + 0.0j], "one real value per component"),
        (["1.0"], "one real value per component"),
        ([np.inf], "finite values"),
        ([np.nan], "finite values"),
        ([-0.1], "finite values"),
        ([1.1], "finite values"),
        ([0.9], "sum to one"),
    ],
)
def test_mole_fractions_require_one_normalized_vector(fractions, error):
    """Reject dimensionless inputs outside the per-component mole basis."""
    with pytest.raises(ValueError, match=error):
        single_phase_density(
            "IAPWS95", ("water",), WATER_TEMPERATURE, WATER_PRESSURE, fractions,
            phase="liquid",
        )


def test_density_module_import_is_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import PharmaPy._clapeyron_density; "
            "assert 'pyclapeyron' not in sys.modules and 'juliacall' not in sys.modules",
        ],
        check=True,
    )


@pytest.mark.skipif(find_spec("pyclapeyron") is not None, reason="requires a backend-free environment")
def test_missing_wrapper_reports_how_to_configure_backend():
    """Verify the ImportError points installed users to DEPENDENCIES.md and GitHub."""
    expected = (
        r"requires optional pyclapeyron, JuliaCall, and a configured Julia "
        r"runtime \(see DEPENDENCIES\.md and " + re.escape(SETUP_GUIDE_URL) + r"\)\."
    )
    with pytest.raises(ImportError, match=expected):
        single_phase_density(
            "IAPWS95", ("water",), WATER_TEMPERATURE, WATER_PRESSURE, [1.0],
            phase="liquid",
        )


def test_missing_wrapper_fallback_in_isolated_subprocess():
    """Exercise the missing-pyclapeyron error even if pyclapeyron is installed."""
    script = textwrap.dedent(
        """
        import sys
        from PharmaPy._clapeyron_density import single_phase_density

        class _BlockPyClapeyron:
            '''Block pyclapeyron imports inside this isolated subprocess.'''

            @staticmethod
            def find_spec(fullname, path=None, target=None):
                '''Raise ModuleNotFoundError when importing pyclapeyron.

                Parameters
                ----------
                fullname : str
                    Fully qualified module name requested by import machinery.
                path : sequence of str or None, optional
                    Parent package search path, unused by this hook.
                target : module or None, optional
                    Existing module object during reload, unused by this hook.

                Returns
                -------
                None
                    Delegates all other module lookups to subsequent finders.

                Raises
                ------
                ModuleNotFoundError
                    Always raised when ``fullname == "pyclapeyron"``.
                '''
                if fullname == "pyclapeyron":
                    raise ModuleNotFoundError("pyclapeyron blocked", name=fullname)
                return None

        sys.meta_path.insert(0, _BlockPyClapeyron())
        expected_url = sys.argv[1]
        temperature, pressure = map(float, sys.argv[2:4])  # [K], [Pa]
        try:
            single_phase_density(
                "IAPWS95", ("water",), temperature, pressure, [1.0], phase="liquid",
            )
        except ImportError as error:
            message = str(error)
            assert "DEPENDENCIES.md" in message
            assert expected_url in message
        else:
            raise AssertionError("single_phase_density succeeded without pyclapeyron")
        """
    )
    subprocess.run(
        [
            sys.executable, "-c", script, SETUP_GUIDE_URL,
            str(WATER_TEMPERATURE), str(WATER_PRESSURE),
        ],
        check=True,
    )


_PYCLAPEYRON_BOUNDARY_STUB = textwrap.dedent(
    """
    '''Minimal hand-written pyclapeyron boundary contract for isolated CI tests.

    Emulates only the Clapeyron.jl v0.6.21 / pyclapeyron 0.1.1 call surface used
    by ``PharmaPy._clapeyron_density.single_phase_density``:
    ``IAPWS95()``, ``PR(components)``, ``jl.Symbol(phase)``,
    ``volume(model, p, T, z, phase=root)``, and
    ``jl.Clapeyron.molecular_weight(model, z)``. The real Julia/Clapeyron
    collaborator is exercised in the manual isolated backend lane
    ``doc/online_docs/examples/clapeyron_density/test_backend.py``.
    '''

    import math


    MOLAR_MASSES_G_PER_MOL = {}  # species -> [g/mol]
    GRAMS_TO_KILOGRAMS = 1.0e-3  # [kg/g], exact SI conversion
    NEXT_VOLUME = None  # [m^3] for sum(z) mol
    NEXT_MOLECULAR_WEIGHT = None  # [kg] for sum(z) mol, optional override
    CALL_LOG = []


    def reset(volume_m3, molar_masses_g_per_mol, molecular_weight_kg=None):
        '''Configure deterministic boundary return values and clear recorded calls.'''
        global NEXT_VOLUME, NEXT_MOLECULAR_WEIGHT
        MOLAR_MASSES_G_PER_MOL.clear()
        MOLAR_MASSES_G_PER_MOL.update(molar_masses_g_per_mol)
        NEXT_VOLUME = volume_m3  # [m^3]
        NEXT_MOLECULAR_WEIGHT = molecular_weight_kg  # [kg] or None
        CALL_LOG.clear()


    def IAPWS95():
        '''Record IAPWS95 model construction and return an equation descriptor.'''
        equation = {"model": "IAPWS95", "components": ["water"]}
        CALL_LOG.append({"fn": "IAPWS95", "components": ["water"]})
        return equation


    def PR(components):
        '''Record Peng-Robinson component order and return an equation descriptor.'''
        ordered = list(components)
        equation = {"model": "PR", "components": ordered}
        CALL_LOG.append({"fn": "PR", "components": ordered})
        return equation


    def volume(equation, pressure, temperature, fractions, *, phase):
        '''Record Clapeyron (model, p, T, z, phase=root) call and return volume [m^3].'''
        CALL_LOG.append(
            {
                "fn": "volume",
                "equation": equation,
                "pressure": float(pressure),
                "temperature": float(temperature),
                "fractions": [float(value) for value in fractions],
                "phase": phase,
            }
        )
        return NEXT_VOLUME


    class _ClapeyronNamespace:
        '''Namespace exposing Clapeyron.molecular_weight(model, z).'''

        @staticmethod
        def molecular_weight(equation, fractions):
            '''Return mixture mass [kg] for sum(z) mol matching Clapeyron.jl.'''
            CALL_LOG.append(
                {
                    "fn": "molecular_weight",
                    "equation": equation,
                    "fractions": [float(value) for value in fractions],
                }
            )
            if NEXT_MOLECULAR_WEIGHT is not None:
                return NEXT_MOLECULAR_WEIGHT
            components = equation["components"]
            mass_grams = math.fsum(
                float(z_i) * MOLAR_MASSES_G_PER_MOL[name]
                for name, z_i in zip(components, fractions)
            )  # [g] for sum(z) mol
            return GRAMS_TO_KILOGRAMS * mass_grams  # [kg] for sum(z) mol


    class _JuliaNamespace:
        '''Namespace exposing jl.Symbol and jl.Clapeyron.'''

        Clapeyron = _ClapeyronNamespace

        @staticmethod
        def Symbol(name):
            '''Record Julia symbol construction and return a tagged pair.'''
            symbol = ("Symbol", str(name))
            CALL_LOG.append({"fn": "Symbol", "name": str(name)})
            return symbol


    jl = _JuliaNamespace
    """
)


def _run_density_with_boundary_stub(tmp_path: Path, cases: list[dict]) -> list[dict]:
    """Execute ``single_phase_density`` against a hand-written stub in a child process.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated pytest directory where ``pyclapeyron.py`` is staged on the
        child process ``PYTHONPATH`` so parent import state remains untouched.
    cases : list of dict
        Ordered call specifications, each providing ``model``, ``components``,
        ``temperature`` [K], ``pressure`` [Pa], ``mole_fractions`` [-],
        ``dtype`` (optional NumPy dtype name), ``phase``, ``stub_volume`` [m^3],
        and optional ``stub_molecular_weight`` [kg].

    Returns
    -------
    list of dict
        Per-case outcome dictionaries containing either ``mass_density``
        [kg/m^3] and ``molar_density`` [mol/m^3], or ``error_type`` and
        ``error_message``, together with the recorded backend ``calls``.

    Notes
    -----
    ``pyclapeyron``, ``JuliaCall``, and Julia 1.10 are optional external
    dependencies absent from CI. This isolated subprocess stages a minimal
    hand-written boundary-contract module to verify the public
    ``single_phase_density`` call handoff, single-volume density arithmetic,
    and invalid-root ``RuntimeError`` guards in the backend-free CI lane.
    The real Julia/Clapeyron collaborator is exercised in
    ``doc/online_docs/examples/clapeyron_density/test_backend.py``.
    """
    stub_file = tmp_path / "pyclapeyron.py"
    stub_file.write_text(_PYCLAPEYRON_BOUNDARY_STUB, encoding="utf-8")

    driver = textwrap.dedent(
        """
        import json
        from pathlib import Path
        import sys

        import numpy as np
        import pyclapeyron
        import PharmaPy._clapeyron_density as clapeyron_density

        stub_path = Path(sys.argv[1]).resolve()
        expected_module_path = (
            Path(sys.argv[2]).resolve() / "PharmaPy" / "_clapeyron_density.py"
        )
        assert Path(pyclapeyron.__file__).resolve() == stub_path, (
            f"loaded unexpected pyclapeyron: {pyclapeyron.__file__}"
        )
        assert Path(clapeyron_density.__file__).resolve() == expected_module_path, (
            f"loaded unexpected _clapeyron_density: {clapeyron_density.__file__}"
        )

        molar_masses = json.loads(sys.argv[3])
        cases = json.loads(sys.argv[4])
        results = []
        for case in cases:
            stub_volume = float(case["stub_volume"])  # [m^3]
            raw_mw = case.get("stub_molecular_weight")
            stub_mw = None if raw_mw is None else float(raw_mw)  # [kg] or None
            pyclapeyron.reset(stub_volume, molar_masses, stub_mw)

            fractions = case["mole_fractions"]  # [-]
            if "dtype" in case:
                fractions = np.array(fractions, dtype=np.dtype(case["dtype"]))  # [-]

            try:
                density = clapeyron_density.single_phase_density(
                    case["model"],
                    tuple(case["components"]),
                    case["temperature"],
                    case["pressure"],
                    fractions,
                    phase=case["phase"],
                )
            except Exception as error:
                results.append(
                    {
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "calls": list(pyclapeyron.CALL_LOG),
                    }
                )
            else:
                results.append(
                    {
                        "mass_density": density.mass_density,
                        "molar_density": density.molar_density,
                        "calls": list(pyclapeyron.CALL_LOG),
                    }
                )
        print(json.dumps(results))
        """
    )

    child_env = os.environ.copy()
    existing_pythonpath = child_env.get("PYTHONPATH")
    pythonpath_entries = [str(tmp_path), str(REPO_ROOT)]
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    child_env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

    # 60 s subprocess bound: boundary-stub Python startup and evaluation finish
    # in well under 1 s; a generous ceiling avoids CI load flakes.
    subprocess_timeout_s = 60  # [s]
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            driver,
            str(stub_file),
            str(REPO_ROOT),
            json.dumps(STUB_MOLAR_MASSES_G_PER_MOL),
            json.dumps(cases),
        ],
        cwd=REPO_ROOT,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=subprocess_timeout_s,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_single_phase_density_pr_boundary_handoff_and_basis(tmp_path: Path) -> None:
    """Verify PR component order, single volume solve, and mass/molar bases in CI."""
    asymmetric_fractions = [0.8, 0.2]  # [-], ordered as (ethane, methane)
    float32_fractions = np.array(asymmetric_fractions, dtype=np.float32)  # [-]
    float32_sum = fsum(np.asarray(float32_fractions, dtype=float))  # [mol]
    assert float32_sum != 1.0  # confirms float32 rounding exposes total-amount basis

    results = _run_density_with_boundary_stub(
        tmp_path,
        [
            {
                "model": "PR",
                "components": ["ethane", "methane"],
                "temperature": WATER_TEMPERATURE,
                "pressure": WATER_PRESSURE,
                "mole_fractions": asymmetric_fractions,
                "phase": "vapor",
                "stub_volume": STUB_VAPOR_VOLUME,
            },
            {
                "model": "PR",
                "components": ["ethane", "methane"],
                "temperature": WATER_TEMPERATURE,
                "pressure": WATER_PRESSURE,
                "mole_fractions": asymmetric_fractions,
                "dtype": "float32",
                "phase": "vapor",
                "stub_volume": STUB_VAPOR_VOLUME,
            },
        ],
    )

    float64_result, float32_result = results
    assert "error_type" not in float64_result
    expected_molar = 1.0 / STUB_VAPOR_VOLUME  # [mol/m^3]
    expected_mass = (
        GRAMS_TO_KILOGRAMS
        * (
            asymmetric_fractions[0] * STUB_MOLAR_MASSES_G_PER_MOL["ethane"]
            + asymmetric_fractions[1] * STUB_MOLAR_MASSES_G_PER_MOL["methane"]
        )
        / STUB_VAPOR_VOLUME
    )  # [kg/m^3]
    assert float64_result["molar_density"] == pytest.approx(
        expected_molar, rel=DENSITY_RTOL, abs=0.0
    )
    assert float64_result["mass_density"] == pytest.approx(
        expected_mass, rel=DENSITY_RTOL, abs=0.0
    )

    calls = float64_result["calls"]
    assert [call["fn"] for call in calls] == [
        "PR", "Symbol", "volume", "molecular_weight"
    ]
    assert calls[0]["components"] == ["ethane", "methane"]
    assert calls[1]["name"] == "vapor"
    assert calls[2]["pressure"] == pytest.approx(WATER_PRESSURE, rel=0.0, abs=0.0)
    assert calls[2]["temperature"] == pytest.approx(WATER_TEMPERATURE, rel=0.0, abs=0.0)
    assert calls[2]["fractions"] == asymmetric_fractions
    assert calls[2]["phase"] == ["Symbol", "vapor"]
    assert calls[3]["fractions"] == asymmetric_fractions

    assert "error_type" not in float32_result
    expected_f32_molar = float32_sum / STUB_VAPOR_VOLUME  # [mol/m^3]
    expected_f32_mass = (
        GRAMS_TO_KILOGRAMS
        * (
            float(float32_fractions[0]) * STUB_MOLAR_MASSES_G_PER_MOL["ethane"]
            + float(float32_fractions[1]) * STUB_MOLAR_MASSES_G_PER_MOL["methane"]
        )
        / STUB_VAPOR_VOLUME
    )  # [kg/m^3]
    assert float32_result["molar_density"] == pytest.approx(
        expected_f32_molar, rel=DENSITY_RTOL, abs=0.0
    )
    assert float32_result["molar_density"] != expected_molar
    assert float32_result["mass_density"] == pytest.approx(
        expected_f32_mass, rel=DENSITY_RTOL, abs=0.0
    )


def test_single_phase_density_iapws95_boundary_handoff(tmp_path: Path) -> None:
    """Verify IAPWS95 model selection, phase symbol, and liquid density basis."""
    (result,) = _run_density_with_boundary_stub(
        tmp_path,
        [
            {
                "model": "IAPWS95",
                "components": ["water"],
                "temperature": WATER_TEMPERATURE,
                "pressure": WATER_PRESSURE,
                "mole_fractions": [1.0],
                "phase": "liquid",
                "stub_volume": STUB_LIQUID_WATER_VOLUME,
            }
        ],
    )

    assert "error_type" not in result
    expected_molar = 1.0 / STUB_LIQUID_WATER_VOLUME  # [mol/m^3]
    expected_mass = (
        GRAMS_TO_KILOGRAMS
        * STUB_MOLAR_MASSES_G_PER_MOL["water"]
        / STUB_LIQUID_WATER_VOLUME
    )  # [kg/m^3]
    assert result["molar_density"] == pytest.approx(
        expected_molar, rel=DENSITY_RTOL, abs=0.0
    )
    assert result["mass_density"] == pytest.approx(
        expected_mass, rel=DENSITY_RTOL, abs=0.0
    )

    calls = result["calls"]
    assert [call["fn"] for call in calls] == [
        "IAPWS95", "Symbol", "volume", "molecular_weight"
    ]
    assert calls[1]["name"] == "liquid"
    assert calls[2]["pressure"] == pytest.approx(WATER_PRESSURE, rel=0.0, abs=0.0)
    assert calls[2]["temperature"] == pytest.approx(WATER_TEMPERATURE, rel=0.0, abs=0.0)
    assert calls[2]["phase"] == ["Symbol", "liquid"]


def test_single_phase_density_rejects_invalid_backend_volume_and_density(
    tmp_path: Path,
) -> None:
    """Verify RuntimeError guards on invalid volumes, overflow, and invalid mass."""
    # Positive subnormal volume whose reciprocal (1 / V) overflows float64 to +inf.
    overflow_volume = 1.0e-320  # [m^3] for 1 mol
    # Synthetic negative mixture mass probing the non-positive mass_density guard.
    invalid_negative_mass = -1.0e-3  # [kg] for sum(z) mol
    invalid_volume_cases = [
        {"stub_volume": 0.0},
        {"stub_volume": -STUB_VAPOR_VOLUME},
        {"stub_volume": "nan"},
        {"stub_volume": "inf"},
    ]
    invalid_density_cases = [
        {"stub_volume": overflow_volume},
        {"stub_volume": STUB_VAPOR_VOLUME, "stub_molecular_weight": 0.0},
        {
            "stub_volume": STUB_VAPOR_VOLUME,
            "stub_molecular_weight": invalid_negative_mass,
        },
        {"stub_volume": STUB_VAPOR_VOLUME, "stub_molecular_weight": "nan"},
        {"stub_volume": STUB_VAPOR_VOLUME, "stub_molecular_weight": "inf"},
    ]

    base_case = {
        "model": "PR",
        "components": ["ethane", "methane"],
        "temperature": WATER_TEMPERATURE,
        "pressure": WATER_PRESSURE,
        "mole_fractions": [0.8, 0.2],
        "phase": "vapor",
    }
    cases = [{**base_case, **override} for override in invalid_volume_cases] + [
        {**base_case, **override} for override in invalid_density_cases
    ]
    results = _run_density_with_boundary_stub(tmp_path, cases)

    expected_message = "PR returned an invalid density for the vapor root."
    volume_results = results[: len(invalid_volume_cases)]
    density_results = results[len(invalid_volume_cases) :]

    for result in volume_results:
        assert result["error_type"] == "RuntimeError"
        assert result["error_message"] == expected_message
        # Early volume guard must fire before invoking molecular_weight or dividing.
        assert [call["fn"] for call in result["calls"]] == ["PR", "Symbol", "volume"]

    for result in density_results:
        assert result["error_type"] == "RuntimeError"
        assert result["error_message"] == expected_message
        assert [call["fn"] for call in result["calls"]] == [
            "PR", "Symbol", "volume", "molecular_weight"
        ]
