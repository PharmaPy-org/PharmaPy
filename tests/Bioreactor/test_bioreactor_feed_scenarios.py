"""Explicit feed scenarios preserve kinetics, timing and the original inputs.

Synthetic stock masses make the integrated glucose dose and liquid volume
independently calculable. Oxygen diagnostics have independent exact-time and
driving-force checks. Full nominal equivalence uses two native SciPy solves
per source run. No experimental density or uncertainty is inferred.
"""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from examples.bioreactors.ecoli_ye_fed_batch.applicability import feed_scenario


INPUTS = Path(__file__).parents[2]/'examples/bioreactors/ecoli_ye_fed_batch/reconciliation/inputs'


@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_stock_scenario_preserves_scope_and_integrated_dose(run):
    """A 100 g, 60% stock at 1 kg/L delivers exactly 60 g in 0.1 L."""
    path = INPUTS/('mechanism.json' if run == 'F10' else 'F11/mechanism.json')
    config = json.loads(path.read_text())
    snapshot = deepcopy(config)
    scenario = feed_scenario(config, 100., .6, 1.)  # [g], [-], [kg/L]; exact synthetic stock case.
    assert config == snapshot
    original_events = config['recipes'][run]
    changed_events = scenario['recipes'][run]
    assert len(original_events) == len(changed_events)
    for original, changed in zip(original_events, changed_events):
        if original['event_type'] != 'flow':
            assert original == changed
        else:
            unchanged = deepcopy(changed)
            for key in ('volume_flow', 'density', 'concentrations'):
                unchanged[key] = original[key]
            assert unchanged == original
    independent = deepcopy(scenario)
    independent['recipes'] = config['recipes']
    assert independent == config
    flows = [event for event in changed_events if event['event_type'] == 'flow']
    boundaries = [event['time'] for event in flows]+[config['operation']['runtime']['value']]  # [h].
    durations = np.diff(boundaries)  # [h].
    volumes = durations*np.array([event['volume_flow']['value'] for event in flows])  # [L].
    masses = volumes*np.array([event['concentrations']['values']['glucose'] for event in flows])  # [g].
    # [L], [g]; rounding budgets for the finite schedule sum and unit conversions.
    assert sum(volumes) == pytest.approx(.1, rel=0., abs=1e-14)  # [L]; 100 g / (1000 g/L).
    assert sum(masses) == pytest.approx(60., rel=0., abs=1e-12)  # [g]; 60% of the 100 g stock.


@pytest.mark.parametrize('mass, fraction, density', [(0., .6, 1.), (100., 1.1, 1.), (100., .6, 0.), (100., np.nan, 1.)])
def test_stock_scenario_rejects_invalid_physical_inputs(mass, fraction, density):
    """Invalid mass [g], mass fraction [-] or density [kg/L] fails explicitly."""
    config = json.loads((INPUTS/'mechanism.json').read_text())
    with pytest.raises(ValueError, match='Stock mass/density'):
        feed_scenario(config, mass, fraction, density)


def test_initial_biomass_assumption_is_not_scored_as_a_measurement():
    """Keep raw data intact and exclude only the documented seeded biomass row."""
    from examples.bioreactors.ecoli_ye_fed_batch.applicability import measured_points
    reference = {'measurements': {
        'biomass': {'time_h': [0., 2.], 'g_l': [.1, .3]},
        'glucose': {'time_h': [0., 2.], 'g_l': [4., 3.]}}}  # [h], [g/L]; asymmetric source-record fixture.
    original = deepcopy(reference)
    time, values = measured_points(reference, 'biomass')  # [h], [g/L].
    np.testing.assert_array_equal(time, [2.])
    np.testing.assert_array_equal(values, [.3])
    time, values = measured_points(reference, 'glucose')  # [h], [g/L].
    np.testing.assert_array_equal(time, [0., 2.])
    np.testing.assert_array_equal(values, [4., 3.])
    assert reference == original


@pytest.mark.unit
def test_oxygen_transfer_preserves_observation_order_and_rejects_undefined_driving_forces():
    """Independent transfer values cover percent conversion and post-event demand."""
    from examples.bioreactors.ecoli_ye_fed_batch.applicability import oxygen_transfer
    rows = np.array([[0., 4.], [1., 6.], [1., 10.], [2., 12.]])  # [h], [g O2/(L h)]; two sides at hour one.
    times = np.array([2., 0., 1., 2., 0., 1., 2., 0., 1.])  # [h]; reordered and repeated observations.
    percent = np.array([25., 50., 0., 100., 125., -5., np.nan, np.inf, 50.])  # [% air saturation].
    original_rows, original_percent = rows.copy(), percent.copy()  # Rows [h, g O2/(L h)]; DOT [% air saturation].
    fraction, demand, valid, product = oxygen_transfer(rows, times, percent)  # [-], [g O2/(L h)], flags, [g O2/(L h)].
    np.testing.assert_array_equal(fraction, [.25, .5, 0., 1., 1.25, -.05, np.nan, np.inf, .5])
    np.testing.assert_array_equal(demand, [12., 4., 10., 12., 4., 10., 12., 4., 10.])
    np.testing.assert_array_equal(valid, [True, True, True, False, False, False, False, False, True])
    # [g O2/(L h)]; e.g. 12/(3/4)=16, 4/(1/2)=8, post-event 10/(1/2)=20.
    np.testing.assert_allclose(product, [16., 8., 10., np.nan, np.nan, np.nan, np.nan, np.nan, 20.],
                               rtol=0., atol=1e-14, equal_nan=True)  # Arithmetic roundoff only.
    np.testing.assert_array_equal(rows, original_rows)
    np.testing.assert_array_equal(percent, original_percent)


@pytest.mark.unit
# Coordinates [h] and DOT [% air saturation]; deliberately malformed shapes/times.
@pytest.mark.parametrize('times, percent', [([0., 1.], [50.]), ([[0.]], [[50.]]), ([], []), ([np.nan], [50.])])
def test_oxygen_transfer_requires_aligned_finite_observation_times(times, percent):
    """Misaligned or invalid observation coordinates must not broadcast silently."""
    from examples.bioreactors.ecoli_ye_fed_batch.applicability import oxygen_transfer
    rows = np.array([[0., 4.], [1., 8.]])  # [h], [g O2/(L h)]; asymmetric native-report contract data.
    with pytest.raises(ValueError, match='aligned one-dimensional'):
        oxygen_transfer(rows, times, percent)


@pytest.mark.unit
def test_oxygen_transfer_does_not_interpolate_missing_report_times():
    """The declared exact-time policy cannot silently replace a requested sample."""
    from examples.bioreactors.ecoli_ye_fed_batch.applicability import oxygen_transfer
    rows = np.array([[0., 4.], [1., 8.]])  # [h], [g O2/(L h)].
    with pytest.raises(KeyError, match='0.5'):
        oxygen_transfer(rows, [.5], [50.])  # [h], [% air saturation]; absent native reporting coordinate.


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize('run', ['F10', 'F11'])
def test_nominal_applicability_workflow_matches_full_native_baseline(run):
    """Full maintained recipes retain native states, event sides, units and inputs."""
    from PharmaPy.Bioreactors import build_bioreactor
    from examples.bioreactors.ecoli_ye_fed_batch.applicability import SPECIES, solve_rows, at_times
    path = INPUTS/('mechanism.json' if run == 'F10' else 'F11/mechanism.json')
    config = json.loads(path.read_text())
    original = deepcopy(config)
    runtime = config['operation']['runtime']['value']  # [h]; unchanged maintained horizon.
    times = np.unique([0., runtime, *[event['time'] for event in config['recipes'][run]]])  # [h]; include every event boundary.
    actual = solve_rows(config, times)  # Columns: [h], five [g/L], [L], [g O2/(gDW h)], [g O2/(L h)].
    baseline = build_bioreactor(original, thermo_path=INPUTS.parent.parent/'inputs/thermo.json')
    histories = baseline.solve(report_times=times*3600., verbose=False)  # [s]; exact 3600 s/h.
    native_time = np.concatenate([history.time for history in histories])  # [s].
    native_volume = np.concatenate([history.vessel_vol.reshape(-1) for history in histories])  # [m3].
    native_mass = np.concatenate([history.mass_j_liquid0 for history in histories])  # [kg].
    np.testing.assert_array_equal(actual[:, 0], native_time/3600.)
    for column, species in enumerate(SPECIES, start=1):
        index = baseline.phase.name_species.index(species)
        np.testing.assert_array_equal(actual[:, column], native_mass[:, index]/native_volume)  # [kg/m3] = [g/L].
    np.testing.assert_array_equal(actual[:, 6], native_volume*1000.)  # [L]; exact 1000 L/m3.
    for column, field in ((7, 'specific_oxygen_uptake_liquid0'), (8, 'oxygen_uptake_liquid0')):
        expected = np.concatenate([getattr(history, field).reshape(-1) for history in histories])  # [g O2/(gDW h)], [g O2/(L h)].
        np.testing.assert_array_equal(actual[:, column], expected)
    # Compare duplicate event sides before testing the workflow's post-event selection.
    assert np.any(np.diff(native_time) == 0.)
    requested = times[::-1]  # [h]; nonmonotonic requests must retain their order.
    selected = at_times(actual, requested)  # Columns: [h], five [g/L], [L], [g O2/(gDW h)], [g O2/(L h)].
    for row, time_h in zip(selected, requested):
        matches = np.flatnonzero(native_time == time_h*3600.)
        assert matches.size > 0
        np.testing.assert_array_equal(row, actual[matches[-1]])
    assert config == original
    assert json.loads(path.read_text()) == original
