"""Backend-free validation of the exploratory Clapeyron density query.

Covers scalar and composition validation, lazy import behavior, and isolated
subprocess verification of the missing-wrapper ``ImportError`` guidance.
"""

from importlib.util import find_spec
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from PharmaPy._clapeyron_density import single_phase_density


pytestmark = pytest.mark.unit

# IAPWS R6-95(2018), Table 7, first liquid water condition. Convert MPa to Pa.
WATER_TEMPERATURE = 300.0  # [K]
WATER_PRESSURE = 99_241.8352  # [Pa]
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
