"""Independent balances for direct-only batch, feed and continuous examples."""

import json
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.DataClasses import StateEvent


EXAMPLES = Path(__file__).parents[2] / 'examples/bioreactors/direct_kinetics'
# The declared absolute solver tolerance is 1e-12 kg; allow ten accumulated
# local-error units in the small first-order verification trajectory.
MASS_ATOL = 1.e-11  # [kg], independently compared species-inventory budget
VOLUME_ATOL = 1.e-12  # [m3], one solver absolute-error unit for volume
FLOW_ATOL = 1.e-12  # [m3/s], same 1e-12 numerical budget applied to volumetric flow


# These analytical balances are independent of the configured rule evaluator.
@pytest.mark.integration
@pytest.mark.parametrize('mode, policy', [
    ('batch', None), ('fed-batch', None), ('continuous', None),
    ('continuous', 'native'), ('continuous', 'working-volume'),
])
def test_direct_examples_follow_independent_balances(mode, policy, tmp_path):
    """Check inventories and well-mixed stream concentrations against the analytical solution.

    Parameters
    ----------
    mode : str
        Native batch, fed-batch or continuous example.
    policy : str or None
        Volume policy for the density challenge, or None for the unmodified example.
    tmp_path : pathlib.Path
        Isolated directory for the contrasting pure-component properties.
    """
    folder = EXAMPLES / mode.replace('-', '_') / 'inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    thermo_path = folder / 'thermo.json'
    if policy is not None:
        # A twofold contrast exposes accidental use of pure densities for the mixture.
        thermo = json.loads(thermo_path.read_text())
        for species in thermo.values():
            species['rho_liq'] = 2000.  # [kg/m3], twice the declared 1 kg/L
        thermo_path = tmp_path / 'thermo.json'
        thermo_path.write_text(json.dumps(thermo))
        document['operation'].update(volume_policy=policy,
                                     density=dict(mode='constant-mixture', value=1., unit='kg/L'))
    assembly = build_bioreactor(document, thermo_path=thermo_path)
    histories = assembly.solve()
    history = histories[-1]
    time_h = history.time / 3600.  # [h], seconds per hour is exact
    initial_mass = .001  # [kg], declared 1 g nutrient
    conversion = 1.  # [1/h], declared first-order rate
    feed_rate = .0001  # [kg/h], 0.1 L/h times 1 g/L
    initial_volume = .001  # [m3], declared one-litre inventory
    volume_flow = .0001  # [m3/h], declared 0.1 L/h
    if mode == 'batch':
        expected_mass = initial_mass * np.exp(-conversion * time_h)  # [kg]
        expected_volume = np.full_like(time_h, initial_volume)  # [m3]
    else:
        dilution = volume_flow / initial_volume if mode == 'continuous' else 0.  # [1/h]
        effective_rate = conversion + dilution  # [1/h]
        stationary_mass = feed_rate / effective_rate  # [kg]
        expected_mass = stationary_mass + (initial_mass - stationary_mass) * np.exp(-effective_rate * time_h)  # [kg]
        expected_volume = initial_volume + (volume_flow * time_h if mode == 'fed-batch' else np.zeros_like(time_h))  # [m3]
    position = assembly.phase.name_species.index('nutrient')
    np.testing.assert_allclose(history.mass_j_liquid0[:, position], expected_mass,
                               rtol=0., atol=MASS_ATOL)
    np.testing.assert_allclose(history.vessel_vol, expected_volume,
                               rtol=0., atol=VOLUME_ATOL)
    if mode == 'continuous':
        # Nutrient and water sum to the declared density. The outlet tracks the vessel.
        density = 1000.  # [kg/m3], 1 kg/L
        inlet = feed_rate / volume_flow  # [kg/m3]
        outlet = expected_mass[-1] / initial_volume  # [kg/m3]
        tolerance = MASS_ATOL / initial_volume  # [kg/m3], same inventory budget
        np.testing.assert_allclose(assembly.unit.inlet_connections[0].stream.mass_conc,
                                   [inlet, density - inlet], rtol=0., atol=tolerance)
        np.testing.assert_allclose(assembly.unit.Outlet.mass_conc,
                                   [outlet, density - outlet], rtol=0., atol=tolerance)


@pytest.mark.unit
def test_direct_input_rejects_unknown_mechanism():
    folder = EXAMPLES / 'batch' / 'inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    document['mechanism'] = 'misspelled'
    with pytest.raises(ValueError, match='unsupported biological mechanism'):
        build_bioreactor(document, thermo_path=folder / 'thermo.json')


# Fixed steps support scheduled feeds, but cannot locate state-event roots.
@pytest.fixture
def fixed_continuous():
    """Build the continuous example on its declared fixed time grid.

    Returns
    -------
    NativeBioreactorAssembly
        Unsolved vessel with the example's feed and volume controller.
    """
    folder = EXAMPLES / 'continuous' / 'inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    numerics = document['numerical']
    document['numerical'] = dict.fromkeys(numerics)
    document['numerical'].update(backend='fixed-step', step=numerics['step'])
    return build_bioreactor(document, thermo_path=folder / 'thermo.json')


def stop_surface(time, state, unit):
    """Locate the end of the second step in the half-hour example.

    Parameters
    ----------
    time : float
        Elapsed time [s].
    state, unit : object
        Native state and vessel, unused for a time-only surface.

    Returns
    -------
    float
        Signed time from the stop [s].
    """
    return time - 720.  # [s], two 360 s steps


@pytest.mark.integration
def test_fixed_step_continuous_rejects_user_event(fixed_continuous):
    """A caller's terminal event must reach the native fixed-step guard."""
    event = StateEvent('stop', stop_surface, terminal=True)
    fixed_continuous.unit.state_event_list = [event]
    with pytest.raises(NotImplementedError, match='FixedStepBackend cannot locate state events'):
        fixed_continuous.solve()


@pytest.mark.integration
def test_fixed_step_continuous_balance(fixed_continuous):
    """A controlled outlet removes solute while the scheduled feed replenishes it."""
    assembly = fixed_continuous
    history = assembly.solve()[-1]
    # Feed adds 0.0001 kg/h. Conversion and dilution remove 1.1/h,
    # so each 0.1 h Euler step retains 89% of the deviation from equilibrium.
    steady_mass = .0001 / 1.1  # [kg]
    steps = np.arange(6)  # five steps over the example's half hour
    expected = steady_mass + (.001 - steady_mass) * .89**steps  # [kg], initially 1 g
    nutrient = assembly.phase.name_species.index('nutrient')
    np.testing.assert_array_equal(history.time, 360 * steps)  # [s], exact grid
    np.testing.assert_allclose(history.mass_j_liquid0[:, nutrient], expected,
                               rtol=0., atol=MASS_ATOL)
    np.testing.assert_allclose(history.vessel_vol, .001, rtol=0., atol=VOLUME_ATOL)


# Terminal events and physical recipe clocks are independent of the report grid.
@pytest.mark.integration
@pytest.mark.parametrize('backend', ['scipy', pytest.param('assimulo', marks=pytest.mark.assimulo)])
@pytest.mark.parametrize('feed_s, terminal', [(1800., True), (720., True), (720., False)])
def test_terminal_surface_prevents_later_feed(backend, feed_s, terminal):
    """Only a terminal root at 720 s preempts a coincident or later feed.

    Parameters
    ----------
    backend : str
        Native adaptive solver.
    feed_s : float
        Feed time [s] at the root or the batch endpoint.
    terminal : bool
        Whether the root stops the batch.
    """
    if backend == 'assimulo':
        pytest.importorskip('assimulo')
    folder = EXAMPLES / 'batch/inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    document['numerical']['backend'] = backend
    # A 0.2 L solvent feed at 1 kg/L adds 0.2 kg to the 1 kg batch.
    document['recipes']['batch'] = [dict(time=dict(value=feed_s, unit='s'), event_type='feed',
                                       volume=dict(value=.2, unit='L'),
                                       concentrations=dict(unit='g/L', values={}))]
    assembly = build_bioreactor(document, thermo_path=folder / 'thermo.json')
    assembly.unit.state_event_list = [StateEvent('stop', stop_surface, terminal=terminal)]
    histories = assembly.solve()
    assert len(histories) == (1 if terminal else 2)
    # A nanosecond exceeds root-location roundoff on this half-hour clock.
    assert histories[-1].time[-1] == pytest.approx(720. if terminal else 1800., rel=0., abs=1.e-9)
    assert assembly.phase.mass == pytest.approx(1. if terminal else 1.2, rel=0., abs=MASS_ATOL)


@pytest.mark.integration
def test_flow_switch_and_recipe_time_basis():
    folder = EXAMPLES / 'continuous/inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    events = document['recipes']['batch']
    events.append(dict(events[0], time=.5, volume_flow=dict(value=.5, unit='L/h')))
    first = build_bioreactor(document, thermo_path=folder / 'thermo.json')
    reference, final = first.solve()
    assert final.outlet_vol_flow[0] == pytest.approx(.0005 / 3600., abs=FLOW_ATOL)
    document['numerical']['step'] = dict(value=360., unit='s')  # [s], 0.1 h
    repeated = build_bioreactor(document, thermo_path=folder / 'thermo.json')
    history, snapshot = repeated.solve()
    np.testing.assert_array_equal(history.time, reference.time)
    np.testing.assert_allclose(history.mass_j_liquid0, reference.mass_j_liquid0, atol=MASS_ATOL, rtol=0.)
    np.testing.assert_array_equal(snapshot.time, final.time)
    del document['operation']['recipe']['time_unit']
    with pytest.raises(ValueError, match='time_unit'):
        build_bioreactor(document, thermo_path=folder / 'thermo.json')


@pytest.mark.integration
def test_solution_feed_matches_integrated_flow():
    folder = EXAMPLES / 'fed_batch/inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    document['parameters']['rates']['conversion'] = 0.  # [1/h], isolate addition
    flow = document['recipes']['batch'][0]
    flow['concentrations']['values']['nutrient'] = 100.  # [g/L], ten percent solute
    history = build_bioreactor(document, thermo_path=folder / 'thermo.json').solve()[-1]
    del flow['volume_flow']
    flow.update(event_type='feed', volume=dict(value=.05, unit='L'))  # [L], 0.1 L/h for half an hour
    bolus = build_bioreactor(document, thermo_path=folder / 'thermo.json').solve()[-1]
    for result in (history, bolus):
        np.testing.assert_allclose(result.mass_j_liquid0[-1], [.006, 1.044], atol=MASS_ATOL, rtol=0.)
        assert result.vessel_vol[-1] == pytest.approx(.00105, abs=VOLUME_ATOL)


def test_inlet_validation_does_not_depend_on_delivery():
    folder = EXAMPLES / 'fed_batch/inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    flow = document['recipes']['batch'][0]
    document['operation'].update(volume_policy='native',
                                 density=dict(mode='constant-mixture', value=1., unit='kg/L'))
    flow['density']['value'] = 1.1  # [kg/L], 10% more mass than the declared volume permits
    with pytest.raises(ValueError, match='density disagrees'):
        build_bioreactor(document, thermo_path=folder / 'thermo.json')
    flow['volume_flow']['value'] = 0.  # [L/h], an inlet stop
    flow['density']['value'] = -1.  # [kg/L], impossible even when stopped
    with pytest.raises(ValueError, match='density must be positive'):
        build_bioreactor(document, thermo_path=folder / 'thermo.json')
    flow['density']['value'] = 1.  # [kg/L], valid solution
    flow['time'] = .25  # [h], midway through the run
    flow['inlet'] = 'unknown'
    with pytest.raises(ValueError, match='unknown inlet'):
        build_bioreactor(document, thermo_path=folder / 'thermo.json')
    # Declaration order differs from clock order. Stop and restart at the same instant.
    start = dict(flow, time=0., volume_flow=dict(value=.1, unit='L/h'))
    document['recipes']['batch'].extend([start, dict(start, time=.25)])
    assembly = build_bioreactor(document, thermo_path=folder / 'thermo.json')
    assembly.solve()
    assert assembly.phase.mass == pytest.approx(1.05, abs=MASS_ATOL, rel=0.)  # 1 kg + 0.1 kg/h for 0.5 h
    # Zero-flow stop declarations must still satisfy solution-density bounds at build time.
    impossible_stop = dict(flow, volume_flow=dict(value=0., unit='L/h'),
                           concentrations=dict(unit='g/L', values={'nutrient': 1100.}))  # [g/L] > 1 kg/L
    document['recipes']['batch'] = [start, impossible_stop]
    with pytest.raises(ValueError, match='invalid inlet concentrations or solution density'):
        build_bioreactor(document, thermo_path=folder / 'thermo.json')


@pytest.mark.integration
@pytest.mark.parametrize('backend', ['scipy', pytest.param('assimulo', marks=pytest.mark.assimulo)])
@pytest.mark.parametrize('mode', ['batch', 'fed_batch'])
def test_continuation_after_coincident_terminal_event(backend, mode):
    """Continue a window stopped by a terminal StateEvent at a scheduled event time.

    Parameters
    ----------
    backend : str
        Native adaptive solver (SciPy or Assimulo CVode).
    mode : {'batch', 'fed_batch'}
        Batch bolus feed or fed-batch inlet start/stop schedule.
    """
    if backend == 'assimulo':
        pytest.importorskip('assimulo')
    folder = EXAMPLES / mode / 'inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    document['numerical']['backend'] = backend
    stop_time_s = 720.  # [s], 0.2 h boundary matching stop_surface
    end_time_s = 1800.  # [s], declared 0.5 h runtime
    if mode == 'batch':
        # 0.2 L nutrient-free solvent at 1 kg/L adds 0.2 kg at 0.2 h (720 s).
        document['recipes']['batch'] = [dict(
            time=dict(value=stop_time_s, unit='s'),
            event_type='feed',
            volume=dict(value=.2, unit='L'),
            concentrations=dict(unit='g/L', values={}),
        )]
        expected_final_mass = 1.2  # [kg], 1.0 kg initial + 0.2 kg bolus
    else:
        # Start 0.1 L/h at 0.2 h (720 s) and stop at 0.4 h (1440 s): 0.02 kg added.
        start_event = dict(document['recipes']['batch'][0], time=.2)  # [h]
        stop_event = dict(start_event, time=.4, volume_flow=dict(value=0., unit='L/h'))  # [h]
        document['recipes']['batch'] = [start_event, stop_event]
        expected_final_mass = 1.02  # [kg], 1.0 kg initial + 0.1 kg/h * 0.2 h
    assembly = build_bioreactor(document, thermo_path=folder / 'thermo.json')
    assert assembly.unit.stopped_by_event is False
    assembly.unit.state_event_list = [StateEvent('stop', stop_surface, terminal=True)]
    first = assembly.solve()
    elapsed_s = assembly.unit.elapsed_time  # [s]
    assert assembly.unit.stopped_by_event is True
    assert elapsed_s == pytest.approx(stop_time_s, rel=0., abs=1.e-9)
    assert first[-1].mass_j_liquid0[-1].sum() == pytest.approx(1., rel=0., abs=MASS_ATOL)
    assert len(assembly.unit.inlet_connections) == 0

    # Continue from the event-stopped endpoint without recompiling (which calls unit.reset()).
    assembly.time_grid = np.r_[elapsed_s, assembly.time_grid[assembly.time_grid > elapsed_s]]  # [s]
    second = assembly.solve()
    assert second[0].time[0] == pytest.approx(elapsed_s, rel=0., abs=1.e-9)
    assert second[-1].time[-1] == pytest.approx(end_time_s, rel=0., abs=1.e-9)
    assert second[-1].mass_j_liquid0[-1].sum() == pytest.approx(expected_final_mass, rel=0., abs=MASS_ATOL)
    assert len(assembly.unit.inlet_connections) == 0

    assembly.reset()
    assembly.time_grid = np.array([0., end_time_s])  # [s]
    assembly.solve()
    assert assembly.unit.stopped_by_event is True
    assembly.reset()
    assert assembly.unit.stopped_by_event is False


@pytest.mark.integration
def test_adjacent_windows_do_not_double_apply_boundary_event():
    """Apply a terminal bolus feed exactly once across adjacent completed windows."""
    folder = EXAMPLES / 'batch' / 'inputs'
    document = json.loads((folder / 'mechanism.json').read_text())
    boundary_time_s = 720.  # [s], 0.2 h split between adjacent windows
    # 0.2 L nutrient-free solvent at 1 kg/L adds 0.2 kg once at 720 s.
    document['recipes']['batch'] = [dict(
        time=dict(value=boundary_time_s, unit='s'),
        event_type='feed',
        volume=dict(value=.2, unit='L'),
        concentrations=dict(unit='g/L', values={}),
    )]
    assembly = build_bioreactor(document, thermo_path=folder / 'thermo.json')
    full_grid = assembly.time_grid.copy()  # [s]
    assembly.time_grid = full_grid[full_grid <= boundary_time_s]  # [s]
    first = assembly.solve()
    assert first[-1].mass_j_liquid0[-1].sum() == pytest.approx(1.2, rel=0., abs=MASS_ATOL)
    assembly.time_grid = full_grid[full_grid >= boundary_time_s]  # [s]
    second = assembly.solve()
    assert second[-1].time[-1] == pytest.approx(1800., rel=0., abs=1.e-9)
    assert second[-1].mass_j_liquid0[-1].sum() == pytest.approx(1.2, rel=0., abs=MASS_ATOL)
