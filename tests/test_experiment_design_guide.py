"""Execute the experiment-design guide and verify its claims (#355).

Scope: ``doc/online_docs/examples/experiment_design.rst``. Its ``testcode``
directives run in document order in one namespace; each directive's printed
output must equal the ``testoutput`` directive that follows it, so the
documented ranking (``['middle', 'late', 'early']``, winning schedule
``(1.5, 2.5) s``, and predicted uncertainty volume ratio ``0.769``) cannot
drift silently from ``ParamEstim``, ``StatsModule``, or ``ExperimentDesign``.
The printed ranking and volume ratio are also checked against an independent
``scipy.optimize.least_squares`` fit and closed-form Fisher calculation of the
one-parameter first-order decay stand-in. The optional PyDex continuation
``code-block`` stays outside the core execution path. Core lane; under a
second.
"""

from pathlib import Path
import re
import textwrap

import numpy as np
import pytest
from scipy.optimize import least_squares

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'doc/online_docs/examples/experiment_design.rst'
INDEX = ROOT / 'doc/online_docs/examples/index.rst'
# Executable doctest pair in the guide: decay fit + rank_experiments printout.
NUM_BLOCKS = 1  # [-]
# Independent guide fixture values from the documented decay example.
HOT_INITIAL = 2.0  # [mol/L]
COLD_INITIAL = 1.0  # [mol/L]
HOT_TIMES = np.array([0.0, 1.0, 2.0, 4.0])  # [s]
HOT_CONC = np.array([2.010, 1.200, 0.750, 0.265])  # [mol/L]
HOT_STD = 0.02  # [mol/L]
COLD_TIMES = np.array([0.5, 3.0])  # [s], observed times (1.5 s entry is NaN)
COLD_CONC = np.array([0.785, 0.220])  # [mol/L]
COLD_STD = np.array([0.01, 0.02])  # [mol/L]
SEED_RATE = 0.3  # [1/s]
REFERENCE_TOL = 1e-12  # [-], tight least-squares convergence tolerance
SCHEDULES = {
    'early': np.array([0.5, 1.0]),  # [s]
    'middle': np.array([1.5, 2.5]),  # [s]
    'late': np.array([3.0, 4.0]),  # [s]
}
# The guide's estimator uses default forward-difference sensitivities, whose
# relative truncation error on this decay fit is O(1e-3); allow 2e-3 when
# comparing the guide's volume ratio against the analytic-Jacobian reference.
FD_RATIO_RTOL = 2e-3  # [-]


def _blocks(directive: str) -> tuple[str, ...]:
    """Extract the page's indented directives of one kind.

    Parameters
    ----------
    directive : str
        ``'testcode'``, ``'testoutput'``, or ``'code-block'``.

    Returns
    -------
    tuple of str
        Dedented directive contents in document order, with trailing
        whitespace removed from every line and option lines (``:name:``)
        dropped, matching sibling guide drivers.
    """
    text = PAGE.read_text(encoding='utf-8').expandtabs()
    blocks = []
    for match in re.finditer(rf"^( *)\.\. {directive}::.*\n", text,
                             re.MULTILINE):
        indentation = len(match.group(1))
        lines = []
        for line in text[match.end():].splitlines():
            if line.strip() and len(line) - len(line.lstrip()) <= indentation:
                break
            lines.append(line.rstrip())
        block = textwrap.dedent("\n".join(lines)).strip("\n")
        blocks.append("\n".join(line for line in block.splitlines()
                                 if not re.match(r"^:\w[\w-]*:", line)))
    return tuple(blocks)


def _text() -> str:
    """Return the page text with line breaks folded to single spaces.

    Returns
    -------
    str
        Collapsed page text for prose and cross-reference assertions.
    """
    return re.sub(r"\s+", " ", PAGE.read_text(encoding='utf-8'))


def _weighted_residuals(rate_vec: np.ndarray) -> np.ndarray:
    """Return standardized concentration residuals [-] for the decay stand-in.

    Parameters
    ----------
    rate_vec : numpy.ndarray
        Single-element rate parameter ``[k]`` [1/s].

    Returns
    -------
    numpy.ndarray
        Six observed weighted residuals ``(model - data) / sigma`` [-].
    """
    rate = float(rate_vec[0])  # [1/s]
    hot_res = (HOT_INITIAL * np.exp(-rate * HOT_TIMES) - HOT_CONC) / HOT_STD  # [-]
    cold_res = (COLD_INITIAL * np.exp(-rate * COLD_TIMES) - COLD_CONC) / COLD_STD  # [-]
    return np.concatenate((hot_res, cold_res))


CODE = _blocks('testcode')
OUTPUT = _blocks('testoutput')
OPTIONAL_BLOCKS = _blocks('code-block')


def test_page_has_matching_code_and_output_blocks():
    """Keep an empty or renamed directive extraction from passing vacuously."""
    assert len(CODE) == len(OUTPUT) == NUM_BLOCKS
    assert len(OPTIONAL_BLOCKS) == 1
    assert 'pydex_prior' in OPTIONAL_BLOCKS[0]
    assert 'hot_std**2 * fit.residual_mean_square' in OPTIONAL_BLOCKS[0]


def test_documented_experiment_design_output_and_independent_values(capsys):
    """Run the guide's testcode and independently verify its ranking and ratio."""
    namespace = {'__name__': '__experiment_design_page__'}
    for source, expected in zip(CODE, OUTPUT):
        exec(compile(source, f"{PAGE.name}:testcode", 'exec'), namespace)
        printed = "\n".join(
            line.rstrip()
            for line in capsys.readouterr().out.strip("\n").splitlines())
        assert printed == expected

    # Independent fit and closed-form Fisher information for the decay case.
    ref_fit = least_squares(
        _weighted_residuals, [SEED_RATE],
        xtol=REFERENCE_TOL, ftol=REFERENCE_TOL, gtol=REFERENCE_TOL)
    rate = float(ref_fit.x[0])  # [1/s]
    residuals = _weighted_residuals(ref_fit.x)  # [-]
    dof = len(residuals) - 1  # [-], 6 observed points minus 1 parameter
    mse = float((residuals @ residuals) / dof)  # [-]
    hot_sens = -HOT_TIMES * HOT_INITIAL * np.exp(-rate * HOT_TIMES) / HOT_STD  # [s]
    cold_sens = -COLD_TIMES * COLD_INITIAL * np.exp(-rate * COLD_TIMES) / COLD_STD  # [s]
    baseline_fisher = float((hot_sens @ hot_sens + cold_sens @ cold_sens) / mse)  # [s**2]

    added_fisher = {}  # [s**2]
    for name, times in SCHEDULES.items():
        sens = -times * HOT_INITIAL * np.exp(-rate * times) / HOT_STD  # [s]
        # Candidates use relative_noise=True, scaling variance by estimated mse.
        added_fisher[name] = float((sens @ sens) / mse)  # [s**2]
    expected_order = sorted(added_fisher, key=added_fisher.get, reverse=True)
    guide_order = [plan.name for plan in namespace['design'].candidates]
    assert guide_order == expected_order == ['middle', 'late', 'early']
    assert OUTPUT[0].splitlines()[0] == str(expected_order)

    expected_ratio = float(
        np.sqrt(baseline_fisher / (baseline_fisher + added_fisher['middle']))
    )  # [-]
    best = namespace['best']
    guide_ratio = float(np.exp(-best.log_information_gain / 2))  # [-]
    assert guide_ratio == pytest.approx(expected_ratio, rel=FD_RATIO_RTOL, abs=0)
    assert f"Predicted local uncertainty volume ratio: {expected_ratio:.3f}" in OUTPUT[0]


def test_page_states_stand_in_status_adoption_links_and_index_membership():
    """Verify stand-in disclaimers, WP2/WP3 references, and examples index entry."""
    text = _text()
    assert 'synthetic first-order decay stand-in' in text
    assert 'resolution_floor' in text
    assert 'pydex_prior' in text
    for issue in ('#359', '#360', '#362', '#363'):
        assert issue in text, issue
    entries = INDEX.read_text(encoding='utf-8').split()
    assert 'experiment_design' in entries
