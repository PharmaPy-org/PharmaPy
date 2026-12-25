"""Analytic projection, piecewise balances and standalone population example checks."""

from .input_helpers import build_case, read_input_json

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).parents[2]
EXAMPLE_TIMEOUT_S = 60  # [s], bounded example-process watchdog; not a solver setting
EXAMPLE = ROOT / 'tests/Bioreactor/fixtures/reconciliation/analytic_balances'


# Real fixture construction and independent qualification helpers.
def load(variant):
    """Read a synthetic analytical fixture without changing its inputs.

    Parameters
    ----------
    variant : str
        Consistent, conflicting, or depletion case directory.

    Returns
    -------
    tuple
        Case mapping, mechanism mapping, and thermodynamic input path.
    """
    folder = EXAMPLE / 'inputs' / variant
    return (read_input_json(folder/'case.json'),
            read_input_json(folder/'mechanism.json'), folder/'thermo.json')


def reference(histories, initial, rate, feed_concentration=2.):
    """Exact continuous balances for the documented feeds and material events.

    Parameters
    ----------
    histories : sequence
        Native history segments with sampling times [s].
    initial : float
        Initial nutrient inventory [mmol].
    rate : float
        Uptake [mmol/(million cells day)].
    feed_concentration : float, optional
        Nutrient feed concentration [mmol/L].

    Returns
    -------
    list of ndarray
        Per-segment rows: nutrient [mmol], product [g], viable cells [million
        cells], volume [L], and exposure [million cell day/mL].

    Notes
    -----
    The synthetic fixture prescribes feed changes at 0.5 day, a 0.1 L sample
    at 0.75 day, and a 0.1 L bolus with 0.3 mmol nutrient at 1 day. Product
    yield is 0.1 g/mmol. No production graph or event handler is used.
    """
    state = np.array([initial, 0., 1., 1., 0.])  # [mmol, g, million cells, L, million cell day/mL]
    predictions = []
    flow = .1  # [L/day]
    for history in histories:
        start = history.time[0]/86400.  # [day], 86400 s/day
        if np.isclose(start, .5):
            flow = .2  # [L/day]
        elif np.isclose(start, .75):
            state[:3] *= 1. - .1/state[3]
            state[3] -= .1
        elif np.isclose(start, 1.):
            flow = 0.  # [L/day]
            state[0] += .3
            state[3] += .1
        rows = []
        for time in history.time/86400.:
            dt = time-start  # [day]
            supplied = flow*feed_concentration*dt  # [mmol]
            consumed = min(state[0]+supplied, rate*state[2]*dt)  # [mmol]
            volume = state[3]+flow*dt  # [L]
            exposure = (np.log(volume/state[3])/flow if flow else dt/state[3])  # [day/L]
            rows.append([state[0]+supplied-consumed, state[1]+.1*consumed, state[2], volume,
                         state[4]+state[2]/1000.*exposure])
        state = np.array(rows[-1])
        predictions.append(np.array(rows))
    return predictions


def observed(assembly, history):
    """Convert native results to the analytical reference's column bases.

    Parameters
    ----------
    assembly : BioreactorAssembly
        Native assembly providing species ordering.
    history : DynamicResult
        One solved segment with native inventories [kg] and volume [m3].

    Returns
    -------
    ndarray
        Nutrient [mmol], product [g], viable cells [million cells], volume [L],
        exposure [million cell day/mL]. The fixture nutrient is 100 g/mol,
        hence 10000 mmol/kg; volume converts with 1000 L/m3.
    """
    index = list(assembly.phase.name_species).index('nutrient')
    return np.column_stack((history.mass_j_liquid0[:, index]*10000.,
                            history.product_g_liquid0, history.viable_cells_million_liquid0,
                            np.asarray(history.vessel_vol).reshape(-1)*1000.,
                            history.ivcd_million_cell_day_per_ml_liquid0))


# Public-path regressions, independent balances, and failure qualification.
@pytest.mark.parametrize('variant, targets, expected', [
    ('consistent', (2., 2.), 2.), ('conflicting', (4., 2.), 3.),
])
def test_unique_reconciliation_projection(variant, targets, expected):
    assembly = build_case(load(variant))
    parameters = load(variant)[1]['parameters']['rates']
    assert (parameters['uptake_target'], parameters['product_target']) == targets
    solution = assembly.mechanism._solve(dict(zip(('uptake', 'secretion'), targets)))
    np.testing.assert_allclose(solution.fluxes, expected, atol=1e-9, rtol=0.)
    matrix = np.array([[1., -1., 0.], [0., 1., -1.]])
    np.testing.assert_allclose(matrix @ solution.fluxes, 0., atol=1e-10)
    # Analytic KKT stationarity along the sole feasible direction.
    assert abs(2.*expected-sum(targets)) < 1e-12


@pytest.mark.parametrize('variant, initial, rate', [
    ('consistent', 10., 2.), ('conflicting', 10., 3.), ('depletion', .12, 3.),
])
def test_fed_batch_matches_independent_piecewise_solution(variant, initial, rate):
    assembly = build_case(load(variant))
    histories = assembly.solve()
    expected = reference(histories, initial, rate, 0. if variant == 'depletion' else 2.)
    for history, exact in zip(histories, expected):
        actual = observed(assembly, history)
        assert np.isfinite(actual).all() and actual.min() >= -1e-9
        np.testing.assert_allclose(actual[:, :4], exact[:, :4], atol=1e-10, rtol=1e-10)
        # The explicit fixed-step exposure integral has first-order quadrature error.
        np.testing.assert_allclose(actual[:, 4], exact[:, 4], atol=2e-6, rtol=0.)
        # Nutrient/product interconversion conserves their formal molecular amount.
        np.testing.assert_allclose(actual[:, 0]+actual[:, 1]*10.,
                                   exact[:, 0]+exact[:, 1]*10., atol=1e-10, rtol=1e-10)
    if variant == 'depletion':
        first = observed(assembly, histories[0])
        assert first[-1, 0] < 1e-8
        resumed = observed(assembly, histories[-1])
        assert resumed[-1, 1] > resumed[0, 1]
        assert resumed[-1, 0] < 1e-8
        assert histories[0].time[np.flatnonzero(first[:, 0] < 1e-10)[0]]/86400. == pytest.approx(.04)
        assert histories[-1].time[np.flatnonzero(resumed[:, 0] < 1e-10)[0]]/86400. == pytest.approx(1.11)


def test_known_answer_exposure_converges_with_step_refinement():
    errors = []
    for step in (.01, .005):
        case, config, thermo = load('conflicting')
        case['numerics']['step']['value'] = step
        assembly = build_case((case, config, thermo))
        histories = assembly.solve()
        exact = reference(histories, 10., 3.)[-1][-1, 4]
        errors.append(abs(observed(assembly, histories[-1])[-1, 4]-exact))
    assert errors[1] < .55*errors[0]


# Verify the standalone command against closed-form population balances.
@pytest.mark.integration
def test_reconciled_example_executes_with_analytical_population_outputs():
    """Constant declared rates have exponential viable/dead/product solutions."""
    result = subprocess.run(
        [sys.executable, '-m', 'examples.bioreactors.reconciled_culture.run'],
        cwd=ROOT, capture_output=True, text=True, timeout=EXAMPLE_TIMEOUT_S)
    assert result.returncode == 0, result.stdout + result.stderr
    observed = {line.split(': ')[0]: float(line.split(': ')[1].split()[0])
                for line in result.stdout.splitlines() if ': ' in line}
    duration = .1  # [day], the canonical example's declared runtime
    growth = .4  # [1/day], the synthetic chain's stated specific growth
    death = .1  # [1/day], the explicitly assumed death rate
    product_rate = .016  # [g/(million cells day)], .16 mmol times 100 g/mol / 1000
    net_growth = growth - death  # [1/day]
    population_exposure = np.expm1(net_growth*duration)/net_growth  # [million cells day], initial 1 million
    expected = {
        'Final time': duration*86400.,  # [s], exact day-to-second conversion
        'viable_cells_million_liquid0': np.exp(net_growth*duration),  # [million cells]
        'dead_cells_million_liquid0': death*population_exposure,  # [million cells]
        'product_g_liquid0': product_rate*population_exposure,  # [g]
    }
    # The example prints eight significant digits (at most 5e-8 relative
    # rounding); 1e-7 also covers its declared 1e-10 adaptive integration budget.
    for name, value in expected.items():
        assert observed[name] == pytest.approx(value, rel=1e-7, abs=0.)
