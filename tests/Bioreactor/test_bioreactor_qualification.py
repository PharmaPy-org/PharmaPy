"""Independent population, network, constraint, operation and coupled-model checks."""

from .input_helpers import build_case, read_input_json


from functools import partial
from operator import itemgetter
import cProfile
import json
import os
import sys
import time
from copy import deepcopy
from decimal import Decimal, localcontext
from itertools import combinations
from pathlib import Path
from .warm_start import fixed_flux_solution

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar

from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.Bioreactors.culture import CultureSnapshot
from PharmaPy.Metabolic.closures.base import MetabolicInfeasibleError, MetabolicNumericalError
from .reconciliation_reference import (
    compare, CASES as COUPLED_CASES, Reference, load as coupled_load,
    network_matrix, quadratic_program,
)


# Population qualification

POPULATION_BASE = Path(__file__).parents[2] / 'tests/Bioreactor/fixtures/reconciliation/population_dynamics'
# Characteristic synthetic-fixture magnitudes normalize errors without changing
# any state: [mmol, 10^6 cells, 10^6 cells, g, L, 10^6 cell day/mL].
POPULATION_SCALES = np.array([10., 1., .2, .1, 1., .001])


# These are existing qualification limits, not model parameters or solver settings.
OPERATION_TIMEOUT_S = 60.  # [s], campaign watchdog for small synthetic systems
OPERATION_FEASIBILITY_TOLERANCE = 1e-8  # [-], strict returned-flux qualification bound


# Network qualification

NETWORK_BASE = Path(__file__).parents[2] / 'tests/Bioreactor/fixtures/reconciliation/network_structure'
NETWORK_FIELDS = ['nutrient_a_mmol', 'nutrient_b_mmol', 'byproduct_mmol', 'product_g',
          'viable_cells_million', 'dead_cells_million', 'volume_l', 'ivcd_million_cell_day_per_ml']
# Characteristic synthetic-fixture magnitudes, in NETWORK_FIELDS order:
# [mmol, mmol, mmol, g, 10^6 cells, 10^6 cells, L, 10^6 cell day/mL].
NETWORK_SCALES = np.array([10., 10., 2., .1, 1., .1, 1., .001])
NETWORK_VARIANTS = ['compatible', 'conflicting', 'switching', 'growth', 'nonunique']


# Constraint qualification

CONSTRAINT_BASE = Path(__file__).parents[2]/'tests/Bioreactor/fixtures/reconciliation/optimization_constraints'
CONSTRAINT_CASES = ['relative', 'relaxed', 'untargeted', 'normalization', 'near_zero',
         'redundant', 'equivalent_units']
CONSTRAINT_IDS = ['ua', 'ub', 'p', 'q', 'g']
# [-], exact coordinate map implied by the synthetic network balances.
CONSTRAINT_MAPPING = np.array([[1., 1.], [0., 1.], [1., 0.], [0., 2.], [0., 0.]])


# Operation qualification

OPERATION_BASE = Path(__file__).parents[2]/'tests/Bioreactor/fixtures/reconciliation/operating_transitions'
# Operating-transition fixture magnitudes, in NETWORK_FIELDS order:
# [mmol, mmol, mmol, g, 10^6 cells, 10^6 cells, L, 10^6 cell day/mL].
OPERATION_SCALES = np.array([1.,1.,1.,.1,1.,1.,1.,.0001])
# Real fixture construction and independent qualification helpers.


class _ClosureObserver:
    """Observe real solver returns without altering the solver or its inputs.

    Python profiling is needed because the last accepted solution omits earlier
    optimizer returns, including trial integration stages. All are qualified.
    The full campaign tests exercise the real PharmaPy/HiGHS/SLSQP handoff.
    """

    def __init__(self, closure, start, report):
        """Configure the observer for one real closure and its output report.

        Parameters
        ----------
        closure : RateReconciledMFAClosure
            Actual closure instance used by the native campaign.
        start : float
            Monotonic start time [s].
        report : dict
            Mutable counts [-], scaled feasibility [-], and elapsed time [s].
        """
        self.closure = closure
        self.code = closure.solve.__func__.__code__
        self.start = start  # [s]
        self.report = report

    def __call__(self, frame, event, result):
        """Check elapsed time and qualify each actual closure return.

        Parameters
        ----------
        frame : frame
            Frame supplied by Python's standard profiling API.
        event : str
            Profiling event name.
        result : object
            Actual returned value for a return event; None on an exception.

        Raises
        ------
        TimeoutError
            The campaign exceeds its wall-time budget [s].
        AssertionError
            An actual flux result exceeds the scaled feasibility limit [-].
        """
        _check_operation_budget(time.perf_counter() - self.start)
        if event != 'return' or frame.f_code is not self.code or result is None:
            return
        if frame.f_locals.get('self') is not self.closure:
            return
        self.report['closure_calls'] += 1
        scale = max(1., max(abs(result.fluxes)))  # [model flux unit], existing normalization
        error = max(result.mass_balance_residual_inf, result.bound_violation_inf) / scale  # [-]
        availability = frame.f_locals.get('availability')
        if availability is not None:
            error = max(error, -np.min(availability.residual(result.fluxes)))  # [-]
        self.report['max_scaled_feasibility'] = max(self.report['max_scaled_feasibility'], float(error))
        assert error <= OPERATION_FEASIBILITY_TOLERANCE


def _projection_error(z, *, mapping, target):
    """Evaluate an independent coordinate-projection residual.

    Parameters
    ----------
    z : ndarray
        Reduced flux coordinates in the synthetic fixture's declared model flux basis.
    mapping : ndarray
        Linear coordinate map [-], with one row per physical flux.
    target : ndarray
        Target vector in the corresponding model coordinate units.

    Returns
    -------
    float
        Squared mismatch in the supplied target's squared units.
    """
    return np.sum((mapping @ z - target) ** 2)


def _population_rhs(t, state, *, variant, flow, death):
    """Evaluate the independent six-state population balances.

    Parameters
    ----------
    t : float
        Integration time [day].
    state : ndarray
        Ordered state vector; component units and order are specified in Notes.
    variant : str
        Named synthetic qualification case or coordinate conversion.
    flow : float
        Inlet volume flow [L/day].
    death : float
        Specific death coefficient [1/day].

    Returns
    -------
    list of float
        Derivatives in each state component unit per day.

    Notes
    -----
    Population states contain nutrient [mmol], viable/dead populations
    [10^6 cells], product [g], volume [L], and integrated viable concentration
    [10^6 cell day/mL]. Operating-transition states use NETWORK_FIELDS.
    The independent time basis is day.
    """
    amount, viable, dead, product, volume, exposure = state
    mu = (.44*(amount/volume)/(1.+amount/volume) if variant == 'monod'
          else .25 if variant == 'constrained_growth' else .4)
    return [2.*flow-2.4*mu*viable, (mu-death)*viable, death*viable,
            .04*mu*viable, flow, viable/(1000.*volume)]


def _network_rhs(t, y, *, ua, ub, q, p, g):
    """Evaluate the independent eight-state network balances.

    Parameters
    ----------
    t : float
        Integration time [day].
    y : ndarray
        Ordered state vector; component units and order are specified in Notes.
    ua : float
        First uptake rate [mmol/(10^6 cell day)].
    ub : float
        Second uptake rate [mmol/(10^6 cell day)].
    q : float
        Byproduct formation rate [mmol/(10^6 cell day)].
    p : float
        Product formation [mmol/(10^6 cell day)]; fixture MW=100 g/mol converts it to g.
    g : float
        Growth-coordinate value in the input-declared model basis; conversion to [1/day] follows the fixture.

    Returns
    -------
    list of float
        Derivatives in NETWORK_FIELDS component units per day.

    Notes
    -----
    States follow NETWORK_FIELDS: three amounts [mmol], product [g],
    viable/dead populations [10^6 cells], volume [L], and integrated viable
    concentration [10^6 cell day/mL]. The time basis is day.
    """
    return [-ua*y[4], -ub*y[4], q*y[4], .1*p*y[4],
            (g/2.-.05)*y[4], .05*y[4], .1, y[4]/(1000.*y[6])]


def _rename_network_inputs(value, *, rename):
    """Rename identities and reverse field order without changing values.

    Parameters
    ----------
    value : object
        JSON-compatible content; numeric physical values are preserved.
    rename : dict of str
        Original-to-new identifier mapping; numeric physical values are unchanged.

    Returns
    -------
    object
        Renamed, reordered input content with all numeric values preserved.
    """
    if isinstance(value, dict):
        return {rename.get(k,k):_rename_network_inputs(v, rename=rename) for k,v in reversed(list(value.items()))}
    if isinstance(value, list):
        return [_rename_network_inputs(v, rename=rename) for v in value]
    return rename.get(value, value) if isinstance(value, str) else value


def population_load(variant):
    """Read one population qualification input set.

    Parameters
    ----------
    variant : str
        Named synthetic qualification case or coordinate conversion.

    Returns
    -------
    tuple
        Case, biological mappings with explicit units, and thermophysical JSON path.
    """
    p = POPULATION_BASE/'inputs'/variant
    return read_input_json(p/'case.json'), read_input_json(p/'mechanism.json'), p/'thermo.json'


def population_observed(a, h):
    """Read native histories into the population reference order.

    Parameters
    ----------
    a : BioreactorAssembly
        Real assembly defining species identities and native phase order.
    h : DynamicResult
        Native saved histories with masses [kg], time [s], and declared biological auxiliary states.

    Returns
    -------
    ndarray
        Columns: mmol, 10^6 viable cells, 10^6 dead cells, g product, L, and 10^6 cell day/mL.
    """
    j = list(a.phase.name_species).index('nutrient')
    return np.column_stack((h.mass_j_liquid0[:, j]*10000., h.viable_cells_million_liquid0,
                            h.dead_cells_million_liquid0, h.product_g_liquid0,
                            np.asarray(h.vessel_vol).reshape(-1)*1000.,
                            h.ivcd_million_cell_day_per_ml_liquid0))


def population_reference(histories, variant):
    """Independent ODE; constant-rate cases additionally checked analytically below.

    Parameters
    ----------
    histories : sequence of DynamicResult
        Native segment histories; time [s], masses [kg], and declared biological auxiliary states.
    variant : str
        Named synthetic qualification case or coordinate conversion.

    Returns
    -------
    list of ndarray
        Six-state reference samples for each segment, in population_observed component order and units.
    """
    y = np.array([10., 1., 0., 0., 1., 0.])
    answer = []
    for h in histories:
        start, end = h.time[[0, -1]]/86400.
        flow = .1 if start < .5 else .2 if start < 1. else 0.
        if np.isclose(start, .75):
            y[:4] *= 1.-.1/y[4]
            y[4] -= .1
        if np.isclose(start, 1.):
            y[0] += .3
            y[4] += .1
        death = 0. if variant == 'growth' else .1

        rhs = partial(_population_rhs, variant=variant, flow=flow, death=death)

        solution = solve_ivp(rhs, (start, end), y, t_eval=h.time/86400.,
                             method='DOP853', rtol=2e-13, atol=2e-15, max_step=.0025)
        assert solution.success
        rows = solution.y.T
        if variant != 'monod':
            mu = .25 if variant == 'constrained_growth' else .4
            dt = h.time/86400.-start
            total = y[1]*np.expm1((mu-death)*dt)/(mu-death)
            analytic = np.column_stack((y[0]+2.*flow*dt-2.4*mu*total,
                                        y[1]*np.exp((mu-death)*dt), y[2]+death*total,
                                        y[3]+.04*mu*total, y[4]+flow*dt))
            np.testing.assert_allclose(rows[:, :5], analytic, atol=2e-12, rtol=2e-12)
        answer.append(rows)
        y = rows[-1].copy()
    return answer


def network_load(variant):
    """Read one network-structure qualification input set.

    Parameters
    ----------
    variant : str
        Named synthetic qualification case or coordinate conversion.

    Returns
    -------
    tuple
        Case, biological mappings with explicit units, and thermophysical JSON path.
    """
    folder = NETWORK_BASE/'inputs'/variant
    return (read_input_json(folder/'case.json'),
            read_input_json(folder/'mechanism.json'), folder/'thermo.json')


def network_projection(variant, limits=(np.inf, np.inf)):
    """Enumerate all possible active sets in an independently reduced 2-D QP.

    Parameters
    ----------
    variant : str
        Named synthetic qualification case or coordinate conversion.
    limits : ndarray or None
        Optional uptake-rate bounds [mmol/(10^6 cell day)], in nutrient order.

    Returns
    -------
    tuple
        Reduced coordinates, full model fluxes, and independently minimized squared projection error.
    """
    b = .2 if variant == 'growth' else 0.
    mapping = np.array([[1., 1.], [0., 1.], [1.-b, 0.], [0., 2.-b], [b, b]])
    target = np.array([4., 1., 1., 4., 0.] if variant == 'conflicting'
                      else [1.5, .5, 1.-b, (2.-b)*.5, 1.5*b])
    constraints = np.vstack((-np.eye(2), mapping, [1., 1.], [0., 1.]))
    bounds = np.array([0., 0., 10., 10., 10., 10., 10., *limits])
    finite = np.isfinite(bounds)
    constraints, bounds = constraints[finite], bounds[finite]
    hessian, linear = mapping.T@mapping, mapping.T@target
    candidates = []
    for size in range(3):
        for subset in combinations(range(len(bounds)), size):
            rows = constraints[list(subset)]
            system = np.block([[hessian, rows.T], [rows, np.zeros((size, size))]])
            if np.linalg.matrix_rank(system) < len(system):
                continue
            solution = np.linalg.solve(system, np.r_[linear, bounds[list(subset)]])
            z = solution[:2]
            if np.max(constraints@z-bounds) <= 1e-9 and np.all(solution[2:] >= -1e-9):
                candidates.append(z)
    assert candidates
    z = min(candidates, key=partial(_projection_error, mapping=mapping, target=target))
    return z, mapping@z, float(np.sum((mapping@z-target)**2))


def network_observed(assembly, history, names=('nutrient_a', 'nutrient_b', 'byproduct')):
    """Read native histories into the network reference order.

    Parameters
    ----------
    assembly : BioreactorAssembly
        Actual input-built biological model and native reactor.
    history : DynamicResult
        Native saved histories with masses [kg], time [s], and declared biological auxiliary states.
    names : dict of str or sequence of str
        Consistent renaming map, or ordered requested species identifiers for observation extraction.

    Returns
    -------
    ndarray
        Columns in NETWORK_FIELDS order: mmol, mmol, mmol, g, 10^6 cells, 10^6 cells, L, 10^6 cell day/mL.
    """
    indexes = [list(assembly.phase.name_species).index(n) for n in names]
    return np.column_stack((history.mass_j_liquid0[:, indexes]*10000.,
                            history.product_g_liquid0, history.viable_cells_million_liquid0,
                            history.dead_cells_million_liquid0,
                            np.asarray(history.vessel_vol).reshape(-1)*1000.,
                            history.ivcd_million_cell_day_per_ml_liquid0))


def network_reference(histories, variant, continuous=False):
    """Exact finite-step balances for zero growth; independent ODE for growth.

    Parameters
    ----------
    histories : sequence of DynamicResult
        Native segment histories; time [s], masses [kg], and declared biological auxiliary states.
    variant : str
        Named synthetic qualification case or coordinate conversion.
    continuous : bool
        Use the independent continuous ODE; False uses the original finite-step equations.

    Returns
    -------
    list of ndarray
        Reference samples per segment in NETWORK_FIELDS order and its documented physical component units.
    """
    state = np.array([.6, .1, 0., 0., 1., 0., 1., 0.] if variant == 'switching'
                     else [10., 10., 0., 0., 1., 0., 1., 0.])
    answer = []
    for history in histories:
        times = history.time/86400.
        if np.isclose(times[0], .5):
            state[:2] += [.6, .2]
            state[6] += .1
        if np.isclose(times[0], .75):
            state[:6] *= 1.-.1/state[6]
            state[6] -= .1
        if variant == 'growth':
            _, fluxes, _ = network_projection(variant)
            ua, ub, p, q, g = fluxes
            rhs = partial(_network_rhs, ua=ua, ub=ub, q=q, p=p, g=g)
            result = solve_ivp(rhs, (times[0], times[-1]), state, t_eval=times,
                               method='DOP853', rtol=2e-13, atol=2e-15, max_step=.0025)
            assert result.success
            rows = result.y.T
        else:
            rows = [state.copy()]
            for dt in np.diff(times):
                remaining = dt
                while remaining > 1e-13:
                    limits = (np.where(state[:2] > 1e-10, np.inf, 0.) if continuous
                              else np.maximum(state[:2], 0.)/(state[4]*remaining))
                    _, fluxes, _ = network_projection(variant, limits)
                    ua, ub, p, q, _ = fluxes
                    consumption = state[4]*np.array([ua, ub])
                    duration = remaining
                    if continuous:
                        positive = consumption > 1e-10
                        duration = min(duration, np.min(state[:2][positive]/consumption[positive], initial=np.inf))
                    state[:4] += duration*state[4]*np.array([-ua, -ub, q, .1*p])
                    state[7] += (state[4]/100.*np.log1p(.1*duration/state[6]) if continuous
                                 else duration*state[4]/(1000.*state[6]))
                    state[6] += .1*duration
                    remaining -= duration
                rows.append(state.copy())
            rows = np.asarray(rows)
        answer.append(rows)
        state = rows[-1].copy()
    return answer


# Public-path regressions, independent balances, and failure qualification.
@pytest.mark.parametrize('variant', ['growth', 'growth_death', 'constrained_growth', 'monod'])
def test_population_adaptive_trajectories(variant):
    a = build_case(population_load(variant))
    histories = a.solve()
    expected = population_reference(histories, variant)
    for h, exact in zip(histories, expected):
        actual = population_observed(a, h)
        assert np.isfinite(actual).all() and actual.min() >= -1e-10
        assert np.max(abs(actual-exact)/POPULATION_SCALES) < 1e-6
        total = actual[:, 0]+10.*actual[:, 3]+2.*(actual[:, 1]+actual[:, 2])
        exact_total = exact[:, 0]+10.*exact[:, 3]+2.*(exact[:, 1]+exact[:, 2])
        np.testing.assert_allclose(total, exact_total, atol=1e-7, rtol=0.)
    for previous, following in zip(histories[:-1], histories[1:]):
        if np.isclose(following.time[0]/86400., .75):
            before, after = population_observed(a, previous)[-1], population_observed(a, following)[0]
            np.testing.assert_allclose(after[:4]/after[4], before[:4]/before[4], rtol=1e-12, atol=1e-12)
            assert after[5] == pytest.approx(before[5], abs=1e-14)


def test_negative_basal_death_is_rejected_before_inventory_checks():
    case, config, thermo = population_load('growth_death')
    # A nonempty dead pool would otherwise hide an invalid reverse transfer.
    config['state']['dead_cells_million'] = 1.  # [10^6 cells]
    config['parameters']['rates']['death'] *= -1.  # [1/day] reverse the valid fixture
    assembly = build_case((case, config, thermo))
    with pytest.raises(ValueError, match="basal death"):
        assembly.solve()


@pytest.mark.parametrize('variant, expected', [('growth', [.96, .8, .16, .8]),
                                              ('constrained_growth', [.6, .5, .1, .5])])
def test_population_growth_flux_projection(variant, expected):
    a = build_case(population_load(variant))
    solution = a.mechanism._solve({'uptake':.96, 'growth_sink':.8, 'secretion':.16})
    np.testing.assert_allclose(solution.fluxes, expected, atol=1e-9, rtol=0.)
    assert a.mechanism.unit_converter.growth_scale == .5


@pytest.mark.parametrize('variant', ['growth', 'growth_death', 'constrained_growth', 'monod'])
def test_population_fixed_step_convergence(variant):
    errors = []
    for step in (.02, .01, .005):
        case, config, thermo = population_load(variant)
        case['numerics'] = {k: (v if k == 'step' else 'fixed-step' if k == 'backend' else None)
                            for k, v in case['numerics'].items()}
        case['numerics']['step']['value'] = step
        a = build_case((case, config, thermo))
        histories = a.solve()
        exact = population_reference(histories, variant)
        errors.append(np.max(np.concatenate([abs(population_observed(a,h)-r)/POPULATION_SCALES for h,r in zip(histories,exact)])))
    assert errors[1] < .65*errors[0] and errors[2] < .65*errors[1]


@pytest.mark.parametrize('boundary', ['zero_cells', 'zero_nutrient'])
def test_population_zero_inventory_boundary(boundary):
    case, config, thermo = population_load('growth_death')
    case['operation']['runtime'] = dict(unit='day', value=.01)
    config['recipes']['benchmark'] = []
    if boundary == 'zero_cells':
        config['state']['viable_cells_million'] = 0.
    else:
        config['state']['species']['amounts']['nutrient'] = 0.
    a = build_case((case, config, thermo))
    result, = a.solve()
    actual = population_observed(a, result)
    np.testing.assert_allclose(actual[:, 0], actual[0, 0], atol=1e-9)
    np.testing.assert_allclose(actual[:, 3], 0., atol=1e-10)
    expected = 0. if boundary == 'zero_cells' else np.exp(-.1*.01)
    assert actual[-1, 1] == pytest.approx(expected, abs=1e-8)


def test_population_equivalent_molecular_rate_basis():
    case, config, thermo = population_load('constrained_growth')
    original = build_case((case, config, thermo)).solve()
    config = deepcopy(config)
    config['parameters']['coefficients']['biomass_amount_per_million_cells'] *= 1000.
    for name, declaration in config['model']['kinetics']['flux_basis'].items():
        declaration['amount_unit'] = 'umol'
        if name == 'growth':
            declaration['amount_per_million_cells'] *= 1000.
    for name in ('uptake', 'growth_flux', 'product'):
        config['rate_provider']['output_units'][name] = 'umol/(10^6 cell day)'
    for reaction in config['network']['reactions']:
        reaction['lower'] *= 1000.
        reaction['upper'] *= 1000.
    a = build_case((case, config, thermo))
    converted = a.solve()
    for x, y in zip(original, converted):
        assert np.max(abs(population_observed(a, x)-population_observed(a, y))/POPULATION_SCALES) < 1e-6


def test_population_equivalent_specific_growth_basis():
    case, config, thermo = population_load('constrained_growth')
    original = build_case((case, config, thermo)).solve()
    kinetics = config['model']['kinetics']
    kinetics['flux_basis']['growth'] = dict(amount_unit='1', normalization='none', time_unit='day')
    kinetics['kinetic_outputs']['exchange_fluxes']['growth_sink'] = 'growth'
    del config['rate_provider']['output_units']['growth_flux']
    for reaction in config['network']['reactions']:
        if reaction['identifier'] == 'growth_sink':
            reaction['stoichiometry']['B'] *= 2.
            reaction['upper'] /= 2.
    a = build_case((case, config, thermo))
    converted = a.solve()
    for x, y in zip(original, converted):
        assert np.max(abs(population_observed(a, x)-population_observed(a, y))/POPULATION_SCALES) < 1e-6


@pytest.mark.parametrize('policy', ['unweighted', 'relative-regularized'])
def test_reconciliation_copy_preserves_policy(policy):
    case, config, thermo = network_load('compatible')
    config['model']['reconciliation']['reconciliation_policy'] = policy
    if policy == 'relative-regularized':
        config['model']['reconciliation'].update(reconciliation_relative_bound=1.,
                                                reconciliation_bound_increment=.5)
    original = build_case((case, config, thermo)).mechanism
    original.closure.tolerance = 5e-8  # [-]
    copied = deepcopy(original)
    assert copied.closure is not original.closure
    assert copied.closure.internal_reaction_ids == original.closure.internal_reaction_ids
    assert copied.closure.tolerance == original.closure.tolerance
    targets = {name:config['parameters']['rates'][name] for name in ('ua', 'ub', 'p', 'q', 'g')}
    np.testing.assert_allclose(copied._solve(targets).fluxes, original._solve(targets).fluxes,
                               atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize('variant', NETWORK_VARIANTS)
def test_network_trajectories(variant):
    assembly = build_case(network_load(variant))
    histories = assembly.solve()
    for history, expected in zip(histories, network_reference(histories, variant)):
        actual = network_observed(assembly, history)
        assert np.isfinite(actual).all() and actual.min() >= -1e-9
        assert np.max(abs(actual-expected)/NETWORK_SCALES) < 1e-6
        weights = np.array([1., 1., 1., 10., 2., 2., 0., 0.])
        np.testing.assert_allclose(actual@weights, expected@weights, atol=1e-7, rtol=0.)
    for before, after in zip(histories, histories[1:]):
        if np.isclose(after.time[0]/86400., .75):
            x, y = network_observed(assembly, before)[-1], network_observed(assembly, after)[0]
            np.testing.assert_allclose(x[:6]/x[6], y[:6]/y[6], atol=1e-12)
            assert x[7] == pytest.approx(y[7], abs=1e-14)


@pytest.mark.parametrize('variant', NETWORK_VARIANTS)
def test_network_optimum(variant):
    case, config, thermo = network_load(variant)
    a = build_case((case, config, thermo))
    targets = {n:config['parameters']['rates'][n] for n in ('ua', 'ub', 'p', 'q', 'g')}
    result = a.mechanism._solve(targets)
    flux = dict(zip(result.reaction_ids, result.fluxes))
    z, expected, objective = network_projection(variant)
    actual = np.array([flux[n] for n in targets])
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0.)
    assert np.sum((actual-np.array(list(targets.values())))**2) == pytest.approx(objective, abs=1e-9)
    assert result.mass_balance_residual_inf < 1e-9 and result.bound_violation_inf < 1e-9
    assert flux['x']+flux.get('x_copy', 0.) == pytest.approx(z[0], abs=2e-6)
    assert flux['y'] == pytest.approx(z[1], abs=2e-6)
    if variant == 'nonunique':
        # Every split of total x between identical columns preserves balances and objective.
        reactions = config['network']['reactions']
        matrix = np.array([[r['stoichiometry'].get(s, 0.) for r in reactions]
                           for s in config['network']['internal_metabolites']])
        ids = [r['identifier'] for r in reactions]
        for fraction in (0., .5, 1.):
            candidate = np.array([flux[n] for n in ids])
            candidate[ids.index('x')], candidate[ids.index('x_copy')] = fraction*z[0], (1.-fraction)*z[0]
            np.testing.assert_allclose(matrix@candidate, 0., atol=2e-6)
            assert candidate.min() >= -1e-9 and candidate.max() <= 10.


@pytest.mark.parametrize('variant', ['conflicting', 'switching', 'growth', 'nonunique'])
def test_network_rename_and_permute(variant, tmp_path):
    case, config, thermo = network_load(variant)
    a = build_case((case, config, thermo))
    original = a.solve()
    names = ['nutrient_a', 'nutrient_b', 'byproduct']
    identifiers = names+config['network']['internal_metabolites']+[r['identifier'] for r in config['network']['reactions']]
    rename = {name:'renamed_'+str(i) for i,name in enumerate(identifiers)}
    transform = partial(_rename_network_inputs, rename=rename)
    config, thermo = transform(config), transform(read_input_json(thermo))
    for key in ('reactions', 'internal_metabolites', 'exchange_reactions'):
        config['network'][key].reverse()
    config['model']['kinetics']['extracellular_species'].reverse()
    # Parameter paths are strings in the general rule language, not species identities.
    for rule in config['model']['kinetics']['rule_graph']:
        path = rule['expression']['parameter'].split('.')
        rule['expression']['parameter'] = '.'.join(rename.get(part, part) for part in path)
    thermo_path = tmp_path/'thermo.json'
    thermo_path.write_text(json.dumps(thermo))
    b = build_case((case, config, thermo_path))
    changed = b.solve()
    assert len(original) == len(changed)
    for x, y in zip(original, changed):
        assert np.max(abs(network_observed(a,x)-network_observed(b,y,tuple(rename[n] for n in names)))/NETWORK_SCALES) < 1e-6


def test_network_switching_and_replenishment():
    a = build_case(network_load('switching'))
    h = a.solve()
    rows = np.concatenate([network_observed(a,x) for x in h])
    time = np.concatenate([x.time/86400. for x in h])
    # B depletes first; the A-only branch continues, then stops until the bolus.
    for day, empty in ((.25, [False, True]), (.49, [True, True]), (.6, [False, False])):
        row = rows[np.argmin(abs(time-day))]
        assert list(row[:2] < 1e-8) == empty
    assert rows[np.argmin(abs(time-.49)), 3] > rows[np.argmin(abs(time-.25)), 3]
    for column, start, expected in ((1, 0., .2), (0, 0., .44), (0, .5, .9), (1, .5, .9)):
        depleted = (time >= start) & (rows[:, column] < 1e-8)
        if start:
            depleted &= time > start
        assert time[depleted][0] == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize('variant', ['switching', 'growth'])
def test_network_continuous_reference_convergence(variant):
    errors = []
    for step in (.01, .005, .0025):
        case, config, thermo = network_load(variant)
        case['numerics'] = {k:(v if k == 'step' else 'fixed-step' if k == 'backend' else None)
                            for k,v in case['numerics'].items()}
        case['numerics']['step']['value'] = step
        a = build_case((case, config, thermo))
        histories = a.solve()
        errors.append(max(np.max(abs(network_observed(a,h)-r)/NETWORK_SCALES)
                          for h,r in zip(histories, network_reference(histories, variant, continuous=True))))
    assert errors[1] < .65*errors[0] and errors[2] < .65*errors[1]


@pytest.mark.parametrize('change', ['tolerance', 'maximum_step'])
def test_network_adaptive_refinement(change):
    case, config, thermo = network_load('growth')
    if change == 'tolerance':
        case['numerics']['relative_tolerance'] /= 10.
        case['numerics']['absolute_tolerance'] /= 10.
    else:
        case['numerics']['maximum_step']['value'] /= 2.
    a = build_case((case, config, thermo))
    histories = a.solve()
    assert max(np.max(abs(network_observed(a,h)-r)/NETWORK_SCALES)
               for h,r in zip(histories, network_reference(histories, 'growth'))) < 1e-6


# Compare both solvers with the same continuous material supply.
@pytest.mark.parametrize('backend', ['fixed-step', 'scipy'])
def test_operation_pathway_receives_native_continuous_supply(backend):
    """An empty pool consumes exactly the incoming supply.

    Parameters
    ----------
    backend : str
        Fixed-step or adaptive integration of the same unit-volume fixture.
    """
    folder = Path(__file__).parents[2] / 'examples/bioreactors/generic_fed_batch/inputs'
    config = json.loads((folder / 'mechanism.json').read_text())
    config['operation'].update(runtime={'value': .06, 'unit': 'h'}, volume_policy='working-volume')
    config['model']['pathways']['pathway_bound_rules'] = []
    config['state']['species']['amounts']['nutrient'] = 0.  # [mol], no stored supply
    config['recipes']['fed_batch'] = [dict(
        time={'value': 0., 'unit': 'h'}, event_type='flow',
        volume_flow={'value': .1, 'unit': 'L/h'}, composition='supplied',
        concentrations={'unit': 'mmol/L', 'values': {'nutrient': 1.}})]
    # Resolve 60 intervals. Keep adaptive error below the inventory audit budget.
    config['numerical'] = dict(
        backend=backend, step={'value': .001, 'unit': 'h'}, relative_tolerance=None,
        absolute_tolerance=None, maximum_step=None, jacobian_relative_step=None,
        jacobian_state_scale=None)
    if backend == 'scipy':
        config['numerical'].update(
            relative_tolerance=1e-10, absolute_tolerance=1e-15,  # [-, native state units]
            maximum_step={'value': .002, 'unit': 'day'},
            jacobian_relative_step=1e-5, jacobian_state_scale=1e-6)  # [-, native state units]
    assembly = build_bioreactor(config, thermo_path=folder / 'thermo.json')
    history = assembly.solve()[0]
    hours = history.time / 3600.  # [h], convert solver seconds
    # 0.1 L/h × 1 mmol/L × 0.1 kgDW/mol gives 1e-5 kgDW/h.
    expected = 1e-4 + 1e-5 * hours  # [kgDW], fixture initial mass plus supplied growth
    index = list(assembly.phase.name_species).index('nutrient')
    np.testing.assert_allclose(history.biomass_kg_liquid0, expected, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(history.mass_j_liquid0[:, index], 0., atol=1e-12, rtol=0.)
    volume = np.asarray(history.vessel_vol).reshape(-1) * 1000.  # [L] from m3
    np.testing.assert_allclose(volume, 1. + .1 * hours, atol=1e-9, rtol=0.)
