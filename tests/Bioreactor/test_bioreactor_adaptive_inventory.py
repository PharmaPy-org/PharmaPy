"""Native adaptive solvers on analytical sequential reactions and empty pools.

Real phases, mechanisms and vessels isolate generic depletion handling from
experimental parameter assumptions. CVode cases require the real Assimulo lane.
"""

from functools import partial
from pathlib import Path
import json

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.DataClasses import IntraPhaseProcess, PhaseRef, StateEvent, StateKey, TransferResult
from PharmaPy.IntegratorBackends import AssimuloBackend, ScipyBackend
from PharmaPy.Mechanisms import Mechanism
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import LiquidPhase
from tests.Bioreactor.test_bioreactor_thermal import thermal_case

from .input_helpers import canonical_input


# Synthetic first-order networks have closed-form, independently derived states.
THERMO = Path(__file__).parents[1] / 'fixtures/native_four_species.json'
EXAMPLE = Path(__file__).parent / 'fixtures/analytical_conversion'
RATE = 4.  # [1/s]; fast enough to exhaust a pool within the unrelated default 1 s limiter horizon


class SequentialReaction(Mechanism):
    """Equal-mass A -> B -> C with equal first-order rates, or an invalid sink."""

    def __init__(self, constant=None):
        """Configure the analytical fixture.

        Parameters
        ----------
        constant : float, optional
            Replace the sequential network with a constant A to B rate [kg/s].
        """
        super().__init__()
        self.constant = constant  # [kg/s]

    def get_overrides(self, name=None):
        """Use the real phase's thermodynamics without overrides.

        Parameters
        ----------
        name : str, optional
            Requested property name.

        Returns
        -------
        dict or None
            Empty mapping or no property override.
        """
        return {} if name is None else None

    def get_solver_state_rates(self, process, phase, **kwargs):
        """Return conservative sequential reaction rates.

        Parameters
        ----------
        process : IntraPhaseProcess
            Native owning phase reference.
        phase : LiquidPhase
            Current component masses [kg].
        **kwargs : dict
            Additional native arguments, unused.

        Returns
        -------
        TransferResult
            Component derivatives [kg/s], with zero external mass supply.
        """
        first = RATE * phase.mass_j[0] if self.constant is None else self.constant  # [kg/s]
        second = RATE * phase.mass_j[1] if self.constant is None else 0.  # [kg/s]
        return TransferResult({StateKey('mass_j', process.phaseref):
                               np.array([-first, first-second, second, 0.])}, {}, 0.)



class ParallelDecay(SequentialReaction):
    """Two independent sinks feed a common product until each pool empties."""

    def get_solver_state_rates(self, process, phase, **kwargs):
        """Use first-order decay or the specified constant uptake above zero.

        Parameters
        ----------
        process : IntraPhaseProcess
            Owner of the mass state.
        phase : LiquidPhase
            Four component masses [kg].
        **kwargs : dict
            Unused balance inputs.

        Returns
        -------
        TransferResult
            Conservative component rates [kg/s] with no heat release [W].
        """
        coefficient = 1.  # [1/s], equal one-second time constants
        if self.constant is None:
            first, second = coefficient * phase.mass_j[:2]  # [kg/s]
        else:
            first, second = np.where(phase.mass_j[:2] > 0., self.constant, 0.)  # [kg/s]
        rates = np.array([-first, -second, first + second, 0.])  # [kg/s]
        return TransferResult({StateKey('mass_j', process.phaseref): rates}, {}, 0.)


def reactant_threshold(time, state, unit, *, threshold=1e-6):
    """Locate a positive inventory close to exhaustion.

    Parameters
    ----------
    time : float
        Solver time [s].
    state : dict
        Native masses [kg].
    unit : MultiPhaseVessel
        Event owner.

    threshold : float, optional
        Switch inventory [kg], by default one part per million of the initial kilogram.

    Returns
    -------
    float
        Mass above the switch inventory [kg].
    """
    return state[StateKey('mass_j', PhaseRef('liquid', 0))][0] - threshold


def vessel(backend, invalid=False, mechanism=None):
    """Build a real native vessel with equal-mass conversion and inert carrier.

    Parameters
    ----------
    backend : IntegratorBackend
        Native adaptive solver.
    invalid : bool
        Start with empty A and a deliberately infeasible constant sink.
    mechanism : Mechanism, optional
        Alternative analytical balance.

    Returns
    -------
    MultiPhaseVessel
        Isothermal vessel containing 1 kg carrier and optionally 1 kg A.
    """
    masses = np.array([0. if invalid else 1., 0., 0., 1.])  # [kg]; initially absent intermediates/products
    phase = LiquidPhase(THERMO, mass=masses.sum(), mass_frac=masses/masses.sum(), verbose=False)
    if mechanism is None:
        mechanism = SequentialReaction(1. if invalid else None)  # [kg/s], empty-pool sink
    phase.mechanisms = mechanism
    unit = MultiPhaseVessel(isothermal=True, integrator=backend)
    unit.Phases = phase
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), mechanism)]
    unit.compile_structure()
    return unit


def configured_case(backend, method=None):
    """Declare a fast first-order equal-mass conversion through ordinary JSON.

    Parameters
    ----------
    backend : str
        Native adaptive backend name.
    method : str, optional
        SciPy method; omitted retains BDF.

    Returns
    -------
    dict
        Batch case with 1 g biomass converted to substrate over 2 s at 4/s.
        Formal 1000 g/mol species make mmol/L equal to kg/m3 in this fixture.
    """
    case = json.loads((EXAMPLE/'mechanism.json').read_text())
    case['operation'].update(mode='batch', runtime={'unit':'s','value':2.},
                             recipe={'name':'batch','require_complete_inputs':True,'time_unit':'s'})
    case['recipes'] = {'batch':[]}
    case['state']['species']['amounts'] = {'biomass':1., 'substrate':0., 'product':0.}  # [g]
    case['parameters']['rates']['decay'] = RATE  # [1/s]; same analytical coefficient
    case['model']['kinetics'] = {
        'rule_graph':[
            {'identifier':'loss','expression':{'op':'multiply','args':[
                {'parameter':'rates.decay'}, {'concentration':'biomass'}]}},
            {'identifier':'negative','expression':{'op':'multiply','args':[-1.,{'ref':'loss'}]}}],
        'species_mass_rates':{'biomass':'negative','substrate':'loss'},
        'rate_unit':'kg/(m3 s)', 'constants':{}}
    case['rate_provider'] = None
    case['numerical'].update({'backend':backend,'step':{'unit':'s','value':.1},
                         'relative_tolerance':1e-8,'absolute_tolerance':1e-13,
                         'maximum_step':{'unit':'s','value':.1}})  # [s], [-], [kg,m3]; 20 reports and 1e-10 relative initial-mass budget
    if method is not None:
        case['numerical']['method'] = method
    return case


# Public solver paths are checked against physical solutions, not event layout.
@pytest.mark.integration
def test_scipy_default_and_empty_budgets_return_identical_inventories():
    """Omitting limits must preserve the same signed RK45 output as an empty map."""
    fraction = 1.e-10  # [-], trace reactant mass fraction
    charge = 1.  # [kg], unit charge to isolate trace-scale depletion
    grid = np.linspace(0., 10., 501)  # [s], 40 reaction times with dense late depletion output
    # Resolve the initial reactant mass to a thousandth while allowing signed
    # interpolation residuals near depletion. Their sign is solver dependent.
    options = {"rtol": 1.e-7, "atol": charge * fraction / 1000.}  # [-], [kg], same relative tolerance as the sequential case
    results = []
    for limits in (None, {}):
        unit = vessel(ScipyBackend(options, method="RK45", inventory_boundaries=True,
                                   inventory_limits=limits))
        unit.Phases[0].updatePhase(mass_frac=np.array([fraction, 0., 0., 1.-fraction]), mass=charge)
        _, states = unit.solve_unit(time_grid=grid, verbose=False)  # [s], [kg]
        results.append(states)
    # Identical integration inputs require identical reported values, including roundoff.
    np.testing.assert_array_equal(results[0], results[1])


@pytest.mark.integration
def test_scipy_sequential_reaction_conserves_and_resolves_transient():
    """B starts empty, grows, and decays; compare with t*exp(-t) exactly."""
    backend = ScipyBackend({'rtol':1e-7, 'atol':1e-12}, inventory_boundaries=True)
    unit = vessel(backend)
    times, states = unit.solve_unit(time_grid=np.linspace(0., 20., 101), verbose=False)  # [s], [kg]; resolves rise and near-depletion
    times = np.asarray(times)  # [s]; native backends may return a list
    remaining = np.exp(-RATE*times)  # [kg]; initial A=1 kg
    intermediate = RATE*times*remaining  # [kg]; equal sequential rate constants
    np.testing.assert_allclose(states[:,0], remaining, atol=1e-7, rtol=1e-6)  # [kg]; tighter than experiment-derived reporting budget
    np.testing.assert_allclose(states[:,1], intermediate, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(states[:,:3].sum(axis=1), 1., atol=1e-9, rtol=0.)  # [kg]; independent total reactive inventory
    # The signed history must resolve every pool above the numerical floor.
    assert np.all(states[remaining > backend.options['atol'], 0] > 0.)
    assert np.min(unit.create_solver_init_states()) >= 0.


@pytest.mark.integration
def test_scipy_rejects_consumption_of_empty_inventory():
    """Preserve genuine infeasibility; do not fix failures by zeroing a sink."""
    unit = vessel(ScipyBackend({'rtol':1e-7,'atol':1e-12}, inventory_boundaries=True), invalid=True)
    with pytest.raises(RuntimeError, match='negative rate at empty inventory'):
        unit.solve_unit(time_grid=np.array([0., 1.]), verbose=False)  # [s]


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.parametrize('duration', [5., 10., 20., 30., 40., 50.])
def test_cvode_adaptive_contract_resolves_fast_sequential_reaction(duration):
    """A one-second feasibility horizon must not limit adaptive kinetics.

    Parameters
    ----------
    duration : float
        Integration horizon [s], spanning 20 to 200 time constants.
    """
    pytest.importorskip('assimulo')
    backend = AssimuloBackend({'rtol':1e-8, 'atol':1e-12}, inventory_boundaries=True)
    unit = vessel(backend)
    samples = 26 if duration == 5. else 101  # Original short grid and review regression grid.
    times, states = unit.solve_unit(time_grid=np.linspace(0., duration, samples), verbose=False)  # [s], [kg]
    times = np.asarray(times)  # [s]; native backends may return a list
    remaining = np.exp(-RATE*times)  # [kg]; exact unit initial mass
    np.testing.assert_allclose(states[:,0], remaining, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(states[:,1], RATE*times*remaining, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(states[:,:3].sum(axis=1), 1., atol=1e-9, rtol=0.)
    assert backend._inventory_rates is None


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.parametrize("reporting, rtol", [(None, 1e-6), (False, 1e-6), (False, 5e-7), (True, 1e-6)])
def test_cvode_reports_full_grid_within_inventory_budget(reporting, rtol):
    """Check requested rows and restoration after the last CVode step.

    Parameters
    ----------
    reporting : bool or None
        Explicit continuous reporting option, or None for the backend default.
    rtol : float
        Relative tolerance [-]. The default and its half exercise different final step sizes.
    """
    pytest.importorskip('assimulo')
    atol = 1e-12  # [kg], one trillionth of the initial reactant charge
    options = {'atol': atol, 'rtol': rtol}
    if reporting is not None:
        options['report_continuously'] = reporting
    solver = AssimuloBackend(options, inventory_boundaries=True)
    unit = vessel(solver)
    grid = np.linspace(0., 30., 101)  # [s], 120 reaction times including the depleted tail
    times, states = unit.solve_unit(time_grid=grid, verbose=False)  # [s], [kg]
    np.testing.assert_array_equal(times, grid)
    assert np.min(states) >= -atol
    # Analytical intermediate for sequential decay of a unit charge.
    mass_budget = 1e-6  # [kg], original one ppm of the 1 kg charge for both local settings
    np.testing.assert_allclose(states[:, 1], RATE * grid * np.exp(-RATE * grid), atol=mass_budget, rtol=0.)
    assert solver._solver.report_continuously == bool(reporting)


@pytest.mark.assimulo
@pytest.mark.integration
def test_cvode_empty_inventory_remains_infeasible():
    """Reject a real invalid sink before the optional solver can wrap its error."""
    pytest.importorskip('assimulo')
    backend = AssimuloBackend({'rtol':1e-8,'atol':1e-12}, inventory_boundaries=True)
    unit = vessel(backend, invalid=True)
    with pytest.raises(RuntimeError, match='negative rate at empty inventory'):
        unit.solve_unit(time_grid=np.array([0.,1.]), verbose=False)  # [s]
    assert backend._inventory_rates is None


@pytest.mark.assimulo
@pytest.mark.unit
def test_cvode_derivative_does_not_alias_reused_native_buffer():
    """Later real vessel evaluations must not mutate CVode's saved derivative."""
    pytest.importorskip('assimulo')
    backend = AssimuloBackend()
    unit = vessel(backend)
    unit.positivity_horizon = .01  # [s]; explicit fixture horizon avoids default-mode feasibility rejection
    state = backend.compile_integrator(unit, verbose=False)  # [kg]
    first = backend._problem.rhs(0., state)  # [kg/s]
    saved = first.copy()  # [kg/s]
    changed = state.copy()  # [kg]
    changed[0] *= .5  # [-]; asymmetric physical state change
    second = backend._problem.rhs(0., changed)  # [kg/s]
    np.testing.assert_array_equal(first, saved)
    assert not np.shares_memory(first, second)
    assert second[0] == pytest.approx(.5*saved[0])


@pytest.mark.integration
@pytest.mark.parametrize('method', [None, 'BDF', 'Radau', 'LSODA', 'RK45', 'RK23', 'DOP853'])
def test_json_method_preserves_analytical_conversion(method):
    """Pass solver choice through normalization, construction and native solve.

    Parameters
    ----------
    method : str or None
        Existing native solver method, or unchanged BDF default.
    """
    assembly = build_bioreactor(canonical_input(configured_case('scipy', method)), thermo_path=EXAMPLE/'thermo.json')
    history, = assembly.solve()
    biomass = assembly.phase.name_species.index('biomass')
    substrate = assembly.phase.name_species.index('substrate')
    expected = .001*np.exp(-RATE*history.time)  # [kg]; 1 g initial mass
    np.testing.assert_allclose(history.mass_j_liquid0[:,biomass], expected, atol=1e-10, rtol=1e-6)
    np.testing.assert_allclose(history.mass_j_liquid0[:,[biomass,substrate]].sum(axis=1), .001, atol=1e-12, rtol=0.)
    assert assembly.unit.integrator.method == (method or 'BDF')


@pytest.mark.assimulo
@pytest.mark.integration
def test_json_cvode_preserves_analytical_conversion():
    """The optional solver must work through the user JSON, not manual swapping."""
    pytest.importorskip('assimulo')
    assembly = build_bioreactor(canonical_input(configured_case('assimulo')), thermo_path=EXAMPLE/'thermo.json')
    history, = assembly.solve()
    biomass = assembly.phase.name_species.index('biomass')
    expected = .001*np.exp(-RATE*history.time)  # [kg]; same independent analytical oracle
    np.testing.assert_allclose(history.mass_j_liquid0[:,biomass], expected, atol=1e-10, rtol=1e-6)
    assert assembly.unit.integrator.inventory_boundaries


@pytest.mark.unit
def test_unknown_method_is_rejected_before_solving():
    """A misspelling must not silently select a different numerical algorithm."""
    with pytest.raises(ValueError, match='scipy method must be'):
        build_bioreactor(canonical_input(configured_case('scipy','radau')), thermo_path=EXAMPLE/'thermo.json')


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.parametrize('with_feed', [False, True])
def test_cvode_preserves_thermal_balance_and_feed_restart(thermal_case, with_feed):
    """Verify reaction heat and a discontinuous cold feed with native CVode.

    Parameters
    ----------
    thermal_case : tuple
        Existing real constant-Cp fixture: 1 kg, 1000 J/(kg K), 300 K,
        0.01 kg substrate, 0.01/s conversion, and 2000 J full-conversion heat.
    with_feed : bool
        Add 0.5 kg of nutrient-free liquid at 270 K after 50 s.
    """
    pytest.importorskip('assimulo')
    document, path = thermal_case
    document['numerical']['backend'] = 'assimulo'
    if with_feed:
        document['operation']['mode'] = 'fed-batch'
        document['recipes']['continuous'] = [{
            'time': 50., 'event_type': 'feed', 'volume': {'value': .5, 'unit': 'L'},
            'concentrations': {'values': {}, 'unit': 'mmol/L'}, 'composition': 'nutrient-free',
            'temperature_k': 270.}]  # [s], [L], [mmol/L], [K]; fixture density 1 kg/L
    assembly = build_bioreactor(document, thermo_path=path)
    histories = assembly.solve()
    assert len(histories) == (2 if with_feed else 1)
    substrate = assembly.phase.name_species.index('substrate')
    for segment, history in enumerate(histories):
        remaining = np.exp(-.01*history.time)  # [-]; exact first-order retained fraction
        expected_temperature = 300. + 2.*(1.-remaining)  # [K]; heat/Cp before any feed
        if segment:
            expected_temperature = 290. + (2./1.5)*(1.-remaining)  # [K]; (1*300+0.5*270)/1.5, with reaction heat over 1.5 kg
        np.testing.assert_allclose(np.asarray(history.global_temp).reshape(-1),
                                   expected_temperature, atol=1e-6, rtol=0.)  # [K]; existing independent thermal budget
        np.testing.assert_allclose(history.mass_j_liquid0[:, substrate],
                                   .01*remaining, atol=1e-9, rtol=1e-6)  # [kg]; feed contributes no substrate


@pytest.mark.integration
@pytest.mark.parametrize('backend', ['scipy', pytest.param('assimulo', marks=pytest.mark.assimulo)])
def test_acceptance_never_authorizes_empty_pool_consumption(backend):
    """Even a deliberately permissive 1 kg output budget cannot authorize a sink."""
    limits = {StateKey('mass_j', PhaseRef('liquid', 0)): 1.}  # [kg]; tests separation, not recommended accuracy
    if backend == 'assimulo':
        pytest.importorskip('assimulo')
        integrator = AssimuloBackend({'rtol': 1e-8, 'atol': 1e-12}, inventory_boundaries=True,
                                     inventory_limits=limits)  # [-], [kg]
    else:
        integrator = ScipyBackend({'rtol': 1e-8, 'atol': 1e-12}, inventory_boundaries=True,
                                  inventory_limits=limits)  # [-], [kg]
    unit = vessel(integrator, invalid=True)
    with pytest.raises(RuntimeError, match='negative rate at empty inventory'):
        unit.solve_unit(time_grid=np.array([0., 1.]), verbose=False)  # [s]



@pytest.mark.unit
def test_limits_cannot_be_silently_disabled():
    with pytest.raises(ValueError, match='inventory_boundaries=True'):
        ScipyBackend(inventory_limits={})


@pytest.mark.assimulo
def test_cvode_limits_cannot_be_silently_disabled():
    """CVode rejects even an empty mapping when inventory checks are off."""
    pytest.importorskip('assimulo')
    with pytest.raises(ValueError, match='inventory_boundaries=True'):
        AssimuloBackend(inventory_limits={})


# Boundary checks use real balances on the shared native four-species fixture.
@pytest.mark.integration
@pytest.mark.parametrize('backend', [ScipyBackend, pytest.param(AssimuloBackend, marks=pytest.mark.assimulo)])
def test_inventory_endpoint_and_terminal_surface(backend):
    """A constant 1 kg/s conversion keeps all positive mass through the stop.

    Parameters
    ----------
    backend : type
        SciPy or CVode solver.
    """
    if backend is AssimuloBackend:
        pytest.importorskip('assimulo')
    # Positive endpoint, positive root and exact depletion [kg].
    for stop, remaining in [(False, 2e-7), (True, 1e-6), (True, 0.)]:
        # The first step spans half the initial inventory.
        solver = backend({'inith': .5}, inventory_boundaries=True)  # [s]
        unit = vessel(solver, mechanism=SequentialReaction(1.))  # [kg/s]
        if stop:
            surface = partial(reactant_threshold, threshold=remaining)
            unit.state_event_list = [StateEvent('stop', surface, -1, True)]
        end = 2. if stop else 1. - remaining  # [s], twice the exhaustion time or just before it
        times, states = unit.solve_unit(time_grid=[0., end], verbose=False)  # [s], [kg]
        # Linear balances are exact up to root location and arithmetic.
        assert times[-1] == pytest.approx(1. - remaining, abs=1e-12, rel=0.)
        np.testing.assert_allclose(states[-1, :2], [remaining, 1. - remaining],
                                   atol=1e-12, rtol=0.)


@pytest.mark.integration
@pytest.mark.parametrize('backend', [ScipyBackend, pytest.param(AssimuloBackend, marks=pytest.mark.assimulo)])
def test_inventory_retry_and_continuation(backend):
    """Invalid limits cannot advance the solve or invalidate a subsequent segment.

    Parameters
    ----------
    backend : type
        SciPy or CVode solver.
    """
    if backend is AssimuloBackend:
        pytest.importorskip('assimulo')
    key = StateKey('mass_j', PhaseRef('liquid', 0))
    solver = backend(inventory_boundaries=True, inventory_limits={key: -1.})
    unit = vessel(solver)
    initial = unit.create_solver_init_states()  # [kg]
    with pytest.raises(ValueError, match='finite and nonnegative'):
        unit.solve_unit(runtime=1., verbose=False)
    np.testing.assert_array_equal(unit.create_solver_init_states(), initial)
    assert unit.elapsed_time == 0.
    solver.inventory_limits = {}
    # Eighty time constants drive the two intermediates below solver resolution.
    times, states = unit.solve_unit(time_grid=np.linspace(0., 20., 101), verbose=False)
    assert np.min(states) >= -1e-6  # [kg], default absolute tolerance at zero
    origin = np.maximum(states[-1], 0.)  # [kg], restart from physical inventories only
    later, restarted = unit.solve_unit(runtime=1., verbose=False)
    assert later[0] == pytest.approx(times[-1])
    np.testing.assert_allclose(restarted[0], origin, rtol=1e-12, atol=0.)
    assert solver._inventory_rates is None


@pytest.mark.integration
def test_inventory_failure_rolls_back_and_releases_callback():
    """A constant sink beyond 1 s must fail without spending the initial charge."""
    solver = ScipyBackend({'inith': .5}, inventory_boundaries=True)  # [s], half the charge
    unit = vessel(solver, mechanism=SequentialReaction(1.))  # [kg/s]
    with pytest.raises(RuntimeError, match='negative rate at empty inventory'):
        unit.solve_unit(runtime=2., verbose=False)
    assert unit.integrator._inventory_rates is None
    np.testing.assert_array_equal(unit.create_solver_init_states(), [1., 0., 0., 1.])
    _, states = unit.solve_unit(runtime=.5, verbose=False)  # [s], [kg], half the charge
    np.testing.assert_allclose(states[-1, :2], [.5, .5], rtol=0., atol=1e-12)


@pytest.mark.integration
@pytest.mark.parametrize('method', ['BDF', 'Radau', 'RK45', 'LSODA'])
def test_equal_pools_keep_mass_and_strict_runtime_order(method):
    """Equal reactants cross the solver error scale together without a reset.

    Parameters
    ----------
    method : str
        Implicit or explicit SciPy method.
    """
    # At nine time constants each reactant falls below the 1 g error scale.
    solver = ScipyBackend({'rtol': 1e-3, 'atol': 1e-3, 'maxh': .05},
                          method=method, inventory_boundaries=True)
    unit = vessel(solver, mechanism=ParallelDecay())
    unit.Phases[0].updatePhase(mass=2., mass_frac=[.5, .5, 0., 0.])  # [kg], [-]
    switch = partial(reactant_threshold, threshold=.5)  # [kg], half the initial charge
    unit.state_event_list = [StateEvent('switch', switch, -1, False)]
    times, states = unit.solve_unit(runtime=9., verbose=False)  # [s], [kg]
    assert solver.statistics['nrestarts'] > 0
    assert np.all(np.diff(times) > 0.)
    assert np.all(states[-1, :2] > 0.)
    # Conservation is algebraic, independent of the coarse trajectory tolerance.
    np.testing.assert_allclose(states.sum(axis=1), 2., rtol=0., atol=1e-12)
    np.testing.assert_allclose(states[:, 0], states[:, 1], rtol=0., atol=1e-12)


@pytest.mark.integration
@pytest.mark.parametrize('empty', [False, True])
def test_trace_conversion_preserves_both_sides(empty):
    """Half an absolute tolerance of transfer must be conserved or rejected.

    Parameters
    ----------
    empty : bool
        Remove the initial reactant to make the constant sink infeasible.
    """
    rate = 5e-7  # [kg/s], half the default absolute tolerance over one second
    unit = vessel(ScipyBackend(inventory_boundaries=True), invalid=empty,
                  mechanism=SequentialReaction(rate))
    if empty:
        with pytest.raises(RuntimeError, match='negative rate at empty inventory'):
            unit.solve_unit(runtime=1., verbose=False)
        return
    _, states = unit.solve_unit(runtime=1., verbose=False)  # [s], [kg]
    # A constant RHS integrates exactly apart from double precision roundoff.
    np.testing.assert_allclose(states[-1, :2], [1. - rate, rate], rtol=0., atol=1e-14)


@pytest.mark.integration
@pytest.mark.parametrize('method', ['BDF', 'RK45', 'LSODA', 'Radau'])
def test_simultaneous_finite_exhaustion(method):
    """Resolve equal finite-time sinks without clipping either product yield.

    Parameters
    ----------
    method : str
        Adaptive SciPy method.
    """
    solver = ScipyBackend(method=method, inventory_boundaries=True)
    unit = vessel(solver, mechanism=ParallelDecay(1.))  # [kg/s] per reactant
    unit.Phases[0].updatePhase(mass=2., mass_frac=[.5, .5, 0., 0.])  # [kg], [-]
    # Each 1 kg charge runs out at 1 s. No additional product can form.
    times, states = unit.solve_unit(runtime=2., verbose=False)  # [s], [kg]
    assert np.all(np.diff(times) > 0.)
    assert solver.statistics['nrestarts'] > 0
    # The material invariant is independent of the accuracy of root timing.
    np.testing.assert_allclose(states.sum(axis=1), 2., rtol=0., atol=1e-12)
    np.testing.assert_allclose(states[-1], [0., 0., 2., 0.], rtol=0., atol=1e-12)


@pytest.mark.integration
def test_empty_pool_jacobian_stays_on_inactive_branch():
    """The numerical Jacobian must not manufacture a finite sink at zero."""
    # The empty-pool probe spans 1 microgram at zero, well above machine precision.
    options = {'jacobian_relative_step': 1e-6, 'jacobian_state_scale': 1e-3}  # [-], [kg]
    solver = ScipyBackend(options, inventory_boundaries=True)
    unit = vessel(solver, mechanism=ParallelDecay(1.))  # [kg/s] for positive reactants
    initial = solver.compile_integrator(unit, verbose=False)  # [kg], B is absent
    _, states = unit.solve_unit(runtime=.5, verbose=False)  # [s], [kg], half the A charge
    np.testing.assert_allclose(states[-1], [.5, 0., .5, 1.], rtol=0., atol=1e-12)
    jacobian = solver.controlled_jacobian(initial.size)
    matrix = jacobian(0., initial)  # [1/s], mass rate per mass
    np.testing.assert_array_equal(matrix[:, 1], 0.)

    # First-order uptake is smooth and has a nonzero slope even at zero.
    solver = ScipyBackend(options, inventory_boundaries=True)
    unit = vessel(solver, mechanism=ParallelDecay())
    initial = solver.compile_integrator(unit, verbose=False)  # [kg]
    matrix = solver.controlled_jacobian(initial.size)(0., initial)  # [1/s]
    np.testing.assert_allclose(matrix[:, 1], [0., -1., 1., 0.], atol=0., rtol=1e-6)


@pytest.mark.integration
@pytest.mark.parametrize('backend', [ScipyBackend, pytest.param(AssimuloBackend, marks=pytest.mark.assimulo)])
def test_fast_solve_leaves_phases_at_reported_endpoint(backend):
    """Do not expose a solver probe as the final physical phase.

    Parameters
    ----------
    backend : type
        SciPy or CVode solver.
    """
    if backend is AssimuloBackend:
        pytest.importorskip('assimulo')
    solver = backend(inventory_boundaries=True)
    unit = vessel(solver)
    solver.compile_integrator(unit, verbose=False)
    # One reaction time gives three resolved nonzero component masses.
    _, states = solver.fast_solve(unit, time_grid=[0., 1. / RATE], verbose=False)  # [s], [kg]
    # Allow roundoff only in the native phase's mass-fraction round trip.
    np.testing.assert_allclose(unit.create_solver_init_states(), states[-1],
                               rtol=4 * np.finfo(float).eps, atol=0.)


# Independent boundary challenges with analytic equal-mass balances.
class Intermediate(SequentialReaction):
    """A feeds B at twice the unit inverse time while B drains at a fixed capacity."""

    def get_solver_state_rates(self, process, phase, **kwargs):
        """Keep the second sink feasible at an empty intermediate.

        Parameters
        ----------
        process : IntraPhaseProcess
            Native phase owner.
        phase : LiquidPhase
            Inventories [kg].
        **kwargs : dict
            Unused solver context.

        Returns
        -------
        TransferResult
            Balanced source vector [kg/s].
        """
        first = 2. * phase.mass_j[0]  # [kg/s], initial supply twice capacity
        capacity = 1.  # [kg/s], selected to produce a fill-drain cycle
        second = capacity if phase.mass_j[1] > 0. else min(first, capacity)  # [kg/s]
        return TransferResult({StateKey('mass_j', process.phaseref):
                               np.array([-first, first - second, second, 0.])}, {}, 0.)


@pytest.mark.parametrize('method', ['BDF', 'RK45', 'Radau', 'LSODA'])
def test_initially_empty_intermediate_drains(method):
    """B grows then drains before one second since B(t) = 1-exp(-2t)-t while positive.

    Parameters
    ----------
    method : str
        SciPy solver.
    """
    unit = vessel(ScipyBackend(method=method, inventory_boundaries=True), mechanism=Intermediate())
    _, states = unit.solve_unit(time_grid=[0., .25, 1., 2.], verbose=False)  # [s], [kg]
    assert states[1, 1] == pytest.approx(.75 - np.exp(-.5), abs=1e-3)  # [kg], default rtol times charge
    np.testing.assert_allclose(states[-2:, 1], 0., atol=1e-6)  # [kg], default atol
    np.testing.assert_allclose(states.sum(axis=1), 2., atol=1e-12, rtol=0.)


@pytest.mark.parametrize('method, charges', [
    (method, charges) for method in ('BDF', 'RK45', 'Radau', 'LSODA')
    for charges in ((1., 1., 1.), tuple(range(1, 9)))
] + [('RK45', (1., 3., 5.))])  # [kg] per pool
def test_coincident_pools_near_end(method, charges):
    """Equal roots share a restart. Distinct numerical crossings must make progress.

    Parameters
    ----------
    method : str
        SciPy solver.
    charges : tuple
        Mass per reactant [kg]. Each phase drains both pools in one second.
    """
    # Eight pairs exceed the default short-segment guard if every newly
    # depleted pool counts as chatter. Keep the one-restart check for equal roots.
    limits = {'max_restarts': 1} if len(charges) == 3 else {}
    solver = ScipyBackend({'first_step': .5}, method=method, inventory_boundaries=True,
                          **limits)  # [s], imposed step longer than remaining interval
    unit = MultiPhaseVessel(isothermal=True, integrator=solver)
    phases = []
    processes = []
    for index, charge in enumerate(charges):
        phase = LiquidPhase(THERMO, mass=2. * charge, mass_frac=[.5, .5, 0., 0.], verbose=False)  # [kg], [-]
        sink = ParallelDecay(charge)  # [kg/s], one second to empty each pool
        phase.mechanisms = sink
        phases.append(phase)
        processes.append(IntraPhaseProcess(PhaseRef('liquid', index), sink))
    unit.Phases = phases
    unit.intraphase_processes = processes
    unit.compile_structure()
    times, states = unit.solve_unit(runtime=1.1, verbose=False)  # [s], [kg]
    assert np.all(np.diff(times) > 0.)
    assert times[-1] == pytest.approx(1.1, rel=0., abs=np.spacing(1.1))
    expected = [[0., 0., 2. * mass, 0.] for mass in charges]  # [kg], both pools become product
    # Allow arithmetic error only for each linear mass balance.
    budget = 1e-12  # [kg], one trillionth of the smallest charge
    inventory = states.reshape(len(times), -1, 4)  # [kg], time by phase by component
    np.testing.assert_allclose(inventory[-1], expected, atol=budget, rtol=0.)
    np.testing.assert_allclose(inventory.sum(axis=2) - 2. * np.asarray(charges), 0.,
                               atol=budget, rtol=0.)


def test_separate_crossings_preserve_trace_carrier():
    """Only the declining pools cross zero, at half and three quarters of a second."""
    solver = ScipyBackend(method='RK45', inventory_boundaries=True)
    unit = vessel(solver, mechanism=ParallelDecay(1.))  # [kg/s] per reactant
    trace = np.finfo(float).eps  # [kg], one spacing at the unit mass
    charges = np.array([.5, .75, 0., trace])  # [kg], last component is inert
    unit.Phases[0].updatePhase(mass=charges.sum(), mass_frac=charges / charges.sum())
    _, states = unit.solve_unit(time_grid=[0., .625, 1.], verbose=False)  # [s], [kg]
    assert solver.statistics['nrestarts'] == 2
    np.testing.assert_allclose(states[:, 3], trace, atol=0., rtol=np.finfo(float).eps)
    np.testing.assert_allclose(states[1, :2], [0., .125], atol=1e-6, rtol=0.)  # [kg], default atol


class _EmptyRoundedBalance(SequentialReaction):
    """Balanced empty pool whose decimal supply and withdrawals differ by one ulp."""

    def get_solver_state_rates(self, process, phase, **kwargs):
        """Return signed cancellation error covered by the declared source budget.

        Parameters
        ----------
        process : IntraPhaseProcess
            Owner of the component masses [kg].
        phase : LiquidPhase
            Phase with an initially empty first component.
        **kwargs : dict
            Unused solver context.

        Returns
        -------
        TransferResult
            Component rates and absolute cancellation allowances [kg/s].
        """
        key = StateKey('mass_j', process.phaseref)
        supply = 0.3  # [kg/s], rounded independently of two decimal withdrawals
        residual = supply - (0.1 + 0.2)  # [kg/s], zero in exact decimal arithmetic
        rates = np.array([residual, -residual, 0., 0.])  # [kg/s]
        budget = np.array([np.spacing(supply), 0., 0., 0.])  # [kg/s], one ulp
        return TransferResult({key: rates}, {'material_rate_error_budget': {key: budget}}, 0.)


@pytest.mark.parametrize('backend_kind', [
    'BDF', 'RK45', 'Radau', 'LSODA',
    pytest.param('CVode', marks=pytest.mark.assimulo),
])
def test_balanced_empty_pool_does_not_stall(backend_kind):
    """Admissible roundoff on an initially empty pool must not stall restarts.

    Parameters
    ----------
    backend_kind : str
        Adaptive SciPy method name or ``'CVode'``.
    """
    if backend_kind == 'CVode':
        pytest.importorskip('assimulo')
        solver = AssimuloBackend(inventory_boundaries=True)
    else:
        solver = ScipyBackend(method=backend_kind, inventory_boundaries=True)
    unit = vessel(solver, mechanism=_EmptyRoundedBalance())
    unit.Phases[0].updatePhase(mass=1., mass_frac=[0., 0.5, 0., 0.5])  # [kg], [-]
    times, states = unit.solve_unit(time_grid=[0., 1.], verbose=False)  # [s], [kg]
    assert times[-1] == pytest.approx(1., abs=0., rel=0.)
    np.testing.assert_allclose(states[-1], [0., 0.5, 0., 0.5], atol=1e-12, rtol=0.)  # [kg]
    if backend_kind != 'CVode':
        assert solver.statistics['nrestarts'] == 0


class _ConstantPairedSink(SequentialReaction):
    """Constant stoichiometric sink exhausting components 0 and 1 together."""

    def __init__(self, rate: float) -> None:
        """Store the constant per-reactant consumption rate.

        Parameters
        ----------
        rate : float
            Constant consumption rate for components 0 and 1 [kg/s].
        """
        super().__init__(constant=rate)

    def get_solver_state_rates(self, process, phase, **kwargs):
        """Return unconditional constant rates [-rate, -rate, 2*rate, 0].

        Parameters
        ----------
        process : IntraPhaseProcess
            Owner of the component masses [kg].
        phase : LiquidPhase
            Native phase supplying species ordering.
        **kwargs : dict
            Unused solver context.

        Returns
        -------
        TransferResult
            Component mass rates [kg/s].
        """
        rate = self.constant  # [kg/s]
        rates = np.array([-rate, -rate, 2. * rate, 0.])  # [kg/s]
        return TransferResult({StateKey('mass_j', process.phaseref): rates}, {}, 0.)


@pytest.mark.parametrize('inventory_boundaries', [False, True])
@pytest.mark.parametrize('backend_kind', [
    'Radau',
    pytest.param('CVode', marks=pytest.mark.assimulo),
])
def test_paired_exact_zero_stop_with_inventory_boundaries(inventory_boundaries, backend_kind):
    """Co-depleting equal reactants stop cleanly at zero under both inventory modes.

    Parameters
    ----------
    inventory_boundaries : bool
        Enable opt-in inventory-boundary checking.
    backend_kind : str
        ``'Radau'`` or ``'CVode'``.
    """
    if backend_kind == 'CVode':
        pytest.importorskip('assimulo')
        solver = AssimuloBackend(inventory_boundaries=inventory_boundaries)
    else:
        solver = ScipyBackend(method='Radau', inventory_boundaries=inventory_boundaries)
    charge, rate = 0.3, 1.0  # [kg], [kg/s]
    unit = vessel(solver, mechanism=_ConstantPairedSink(rate))
    inert = 0.4  # [kg]
    total = 2. * charge + inert  # [kg]
    unit.Phases[0].updatePhase(mass=total, mass_frac=[charge / total, charge / total, 0., inert / total])
    key = StateKey('mass_j', PhaseRef('liquid', 0))
    unit.state_event_list = [
        StateEvent('stop_a', lambda t, s, u: float(s[key][0]), -1, True),
        StateEvent('stop_b', lambda t, s, u: float(s[key][1]), -1, True),
    ]
    times, states = unit.solve_unit(time_grid=[0., 0.6], verbose=False)  # [s], [kg]
    assert times[-1] == pytest.approx(charge / rate, abs=1e-12, rel=0.)  # [s]
    np.testing.assert_allclose(states[-1, :3], [0., 0., 2. * charge], atol=1e-12, rtol=0.)  # [kg]


class _TraceIntermediate(SequentialReaction):
    """Fill initially empty species 1 at 5e-7 kg/s until 1 s, then drain it."""

    def __init__(self, halt_when_empty: bool = False) -> None:
        """Configure whether consumption halts at zero inventory.

        Parameters
        ----------
        halt_when_empty : bool, optional
            Stop consuming species 1 once it reaches zero.
        """
        super().__init__(constant=5e-7)  # [kg/s], peaks at 5e-7 kg (< 1e-6 default atol)
        self.halt_when_empty = halt_when_empty

    def get_solver_state_rates(self, process, phase, **kwargs):
        """Evaluate staged transfer ``A -> B`` then ``B -> C`` [kg/s].

        Parameters
        ----------
        process : IntraPhaseProcess
            Process carrying species masses [kg].
        phase : LiquidPhase
            Native phase reference.
        **kwargs : dict
            Solver context providing ``time`` [s] and ``completed_state`` [kg].

        Returns
        -------
        TransferResult
            Component mass rates [kg/s].
        """
        key = StateKey('mass_j', process.phaseref)
        time_s = float(kwargs['time'])  # [s]
        mass = np.asarray(kwargs['completed_state'][key], dtype=float)  # [kg]
        rate = self.constant  # [kg/s]
        if time_s < 1.:
            rates = np.array([-rate, rate, 0., 0.])  # [kg/s]
        elif not self.halt_when_empty or mass[1] > 0.:
            rates = np.array([0., -rate, rate, 0.])  # [kg/s]
        else:
            rates = np.zeros(4)  # [kg/s]
        return TransferResult({key: rates}, {}, 0.)


@pytest.mark.parametrize('method', ['BDF', 'RK45', 'Radau', 'LSODA'])
def test_trace_intermediate_below_atol_arms_depletion_and_respects_tight_limit(method):
    """Initially empty pools peaking below atol still catch depletion and tighter limits.

    Parameters
    ----------
    method : str
        SciPy integration method.
    """
    solver = ScipyBackend(method=method, options={'max_step': 0.1}, inventory_boundaries=True)
    unit = vessel(solver, mechanism=_TraceIntermediate(halt_when_empty=False))
    unit.Phases[0].updatePhase(mass=2., mass_frac=[0.5, 0., 0., 0.5])  # [kg], [-]
    with pytest.raises(RuntimeError, match='negative|depletion|nonnegative'):
        unit.solve_unit(time_grid=[0., 1., 2., 3.], verbose=False)  # [s]

    key = StateKey('mass_j', PhaseRef('liquid', 0))
    for limit_kg in (1e-10, 1e-9):  # [kg], tighter than default 1e-6 atol
        halt_solver = ScipyBackend(
            method=method,
            options={'max_step': 0.1},
            inventory_boundaries=True,
            inventory_limits={key: limit_kg},
        )
        halt_unit = vessel(halt_solver, mechanism=_TraceIntermediate(halt_when_empty=True))
        halt_unit.Phases[0].updatePhase(mass=2., mass_frac=[0.5, 0., 0., 0.5])  # [kg], [-]
        times, states = halt_unit.solve_unit(time_grid=[0., 1., 2., 3.], verbose=False)  # [s]
        assert times[-1] == pytest.approx(3., abs=0., rel=0.)  # [s]
        assert states[-1, 1] >= -limit_kg  # [kg]
        assert halt_solver.statistics['nrestarts'] == 1
        # Unannounced t=1 s switch adds up to max_step * rate = 0.1 * 5e-7 = 5e-8 kg error.
        assert states[-1, 2] == pytest.approx(5e-7, abs=5e-8, rel=0.)  # [kg]
        assert states[-1, :3].sum() == pytest.approx(1., abs=1e-12, rel=0.)  # [kg]


@pytest.mark.parametrize('limit_kg', [1e-10, 1e-9])
def test_large_unrelated_carrier_does_not_suppress_trace_intermediate_arming(limit_kg):
    """A 1e6 kg inert carrier must not suppress arming of a 2e-9 kg/s trace intermediate.

    Parameters
    ----------
    limit_kg : float
        Explicit negative-inventory tolerance [kg] tighter than default atol.
    """
    class _SmallHalt(_TraceIntermediate):
        """Staged 2e-9 kg/s transfer halting once species 1 hits zero."""

        def __init__(self) -> None:
            """Store the 2e-9 kg/s transfer rate."""
            super().__init__(halt_when_empty=True)
            self.constant = 2e-9  # [kg/s]

    key = StateKey('mass_j', PhaseRef('liquid', 0))
    solver = ScipyBackend(
        method='BDF',
        options={'max_step': 0.1},
        inventory_boundaries=True,
        inventory_limits={key: limit_kg},
    )
    unit = vessel(solver, mechanism=_SmallHalt())
    carrier = 1e6  # [kg], six orders of magnitude larger than the reactant
    total = 1. + carrier  # [kg]
    unit.Phases[0].updatePhase(mass=total, mass_frac=[1. / total, 0., 0., carrier / total])
    times, states = unit.solve_unit(time_grid=[0., 1., 2., 3.], verbose=False)  # [s]
    assert times[-1] == pytest.approx(3., abs=0., rel=0.)  # [s]
    assert states[-1, 1] == pytest.approx(0., abs=limit_kg, rel=0.)  # [kg]
    assert solver.statistics['nrestarts'] == 1


@pytest.mark.parametrize('options, limit_kg', [
    ({}, None),
    ({}, 1e-9),  # [kg], tighter than default 1e-6 atol
    ({'rtol': 1e-8, 'atol': 1e-9}, None),  # [-], [kg]; ping-pong case before initial arm_level guard
    ({'rtol': 1e-8, 'atol': 1e-9}, 1e-9),  # [-], [kg]
    ({'rtol': 1e-9, 'atol': 1e-10}, 1e-9),  # [-], [kg]; alternating depletion case before fix
    ({'rtol': 1e-8, 'atol': 1e-10}, 0.),  # [kg], tight tolerance with zero reporting limit
])
def test_stiff_reversible_equilibrium_rearms_without_restart_chatter(options, limit_kg):
    """LSODA completes stiff reversible A<->B->C without hitting max_restarts.

    Parameters
    ----------
    options : dict
        SciPy solver tolerance options.
    limit_kg : float or None
        Optional explicit negative-inventory reporting limit [kg].
    """
    class _StiffReversible(SequentialReaction):
        """Reversible ``A <-> B -> C`` with rates 100, 1e4, and 50 [1/s]."""

        def get_solver_state_rates(self, process, phase, **kwargs):
            """Evaluate mass-conserving reversible rates [kg/s]."""
            key = StateKey('mass_j', process.phaseref)
            mass = np.asarray(kwargs['completed_state'][key], dtype=float)  # [kg]
            forward = 100. * mass[0] - 1e4 * mass[1]  # [kg/s]
            drain = 50. * mass[1]  # [kg/s]
            return TransferResult({key: np.array([-forward, forward - drain, drain, 0.])}, {}, 0.)

    key = StateKey('mass_j', PhaseRef('liquid', 0))
    solver = ScipyBackend(
        options=options,
        method='LSODA',
        inventory_boundaries=True,
        inventory_limits=None if limit_kg is None else {key: limit_kg},
    )
    unit = vessel(solver, mechanism=_StiffReversible(constant=1.))
    unit.Phases[0].updatePhase(mass=2., mass_frac=[0.5, 0., 0., 0.5])  # [kg], [-]
    if limit_kg == 0.:
        # Integration completes without chatter (<=2 restarts); strict zero-limit reporting may reject ~1e-15 kg roundoff.
        try:
            times, states = unit.solve_unit(time_grid=np.linspace(0., 60., 21), verbose=False)  # [s]
        except RuntimeError as exc:
            assert 'nonnegative inventory constraint' in str(exc)
            assert solver.statistics['nrestarts'] <= 2
            return
        assert times[-1] == pytest.approx(60., abs=0., rel=0.)  # [s]
        assert solver.statistics['nrestarts'] <= 2
        assert float(np.min(states)) >= 0.  # [kg]
        return
    times, states = unit.solve_unit(time_grid=np.linspace(0., 60., 21), verbose=False)  # [s]
    assert times[-1] == pytest.approx(60., abs=0., rel=0.)  # [s]
    assert solver.statistics['nrestarts'] == 2
    assert np.all(states.sum(axis=1) == pytest.approx(2., abs=1e-10, rel=0.))  # [kg]


@pytest.mark.parametrize('method', ['BDF', 'RK45', 'Radau', 'LSODA'])
@pytest.mark.parametrize('inventory_boundaries', [False, True])
def test_user_conversion_terminal_event_takes_precedence_over_depletion_restart(method, inventory_boundaries):
    """Equivalent upward conversion event stops cleanly without preemptive restart.

    Parameters
    ----------
    method : str
        SciPy integration method.
    inventory_boundaries : bool
        Enable opt-in inventory-boundary checking.
    """
    charge = 0.7  # [kg]
    solver = ScipyBackend(method=method, inventory_boundaries=inventory_boundaries)
    unit = vessel(solver, mechanism=SequentialReaction(constant=1.))  # [kg/s]
    inert = 1.  # [kg]
    total = charge + inert  # [kg]
    unit.Phases[0].updatePhase(mass=total, mass_frac=[charge / total, 0., 0., inert / total])
    key = StateKey('mass_j', PhaseRef('liquid', 0))
    unit.state_event_list = [
        StateEvent('conversion_done', lambda t, s, u: 1. - float(s[key][0]) / charge - 1., 1, True),
    ]
    times, states = unit.solve_unit(time_grid=[0., 2.], verbose=False)  # [s]
    assert times[-1] == pytest.approx(charge, abs=1e-12, rel=0.)  # [s]
    assert states[-1, 0] == pytest.approx(0., abs=1e-12, rel=0.)  # [kg]


@pytest.mark.parametrize('method', ['BDF', 'RK45', 'Radau', 'LSODA'])
def test_composite_zero_surface_with_inventory_boundaries(method):
    """Equal co-depleting sinks stop cleanly on ``A + B == 0`` with boundary checks."""
    solver = ScipyBackend(method=method, inventory_boundaries=True)
    charge, rate = 0.1, 0.37  # [kg], [kg/s]
    unit = vessel(solver, mechanism=_ConstantPairedSink(rate))
    inert = 1.  # [kg]
    total = 2. * charge + inert  # [kg]
    unit.Phases[0].updatePhase(mass=total, mass_frac=[charge / total, charge / total, 0., inert / total])
    key = StateKey('mass_j', PhaseRef('liquid', 0))
    unit.state_event_list = [
        StateEvent('sum_zero', lambda t, s, u: float(s[key][0] + s[key][1]), -1, True),
    ]
    times, states = unit.solve_unit(time_grid=[0., 2. * charge / rate], verbose=False)  # [s]
    assert times[-1] == pytest.approx(charge / rate, abs=1e-12, rel=0.)  # [s]
    np.testing.assert_allclose(states[-1, :3], [0., 0., 2. * charge], atol=1e-12, rtol=0.)  # [kg]
