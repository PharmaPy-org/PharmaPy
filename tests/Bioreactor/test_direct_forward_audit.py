"""Direct native inventory, refinement, validity and event-observation checks."""

from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
from PharmaPy.Bioreactors import build_bioreactor, read_observations, sampling_times
from PharmaPy.Bioreactors.diagnostics import (inventory_report, refinement_report, validity_report, observation_report)
from PharmaPy.Bioreactors.observations import predict_measurements
from PharmaPy.Bioreactors.verification import run_convergence
from .direct_helpers import native_case

pytestmark = pytest.mark.integration
DIRECT_INPUTS = Path(__file__).parents[2] / 'examples/bioreactors/direct_kinetics/batch/inputs'


# Compare fresh numerical trials against a closed-form material balance.
@pytest.mark.parametrize('conserved_mass', [None, 1.])  # [kg]; optional known closed-batch total.
def test_convergence_trials_preserve_analytical_solution_and_failed_settings(conserved_mass):
    """First-order batch conversion conserves 1 kg; a bad method stays failed."""
    case = json.loads((DIRECT_INPUTS / 'mechanism.json').read_text())
    original = deepcopy(case)
    times = np.array([0., 900., 1800.])  # [s]; initial, intermediate and terminal states.
    settings = [{}, {'relative_tolerance': 1e-10}, {'method': 'invalid-method'}]  # [-]; tenfold refinement.
    records = run_convergence(
        case, DIRECT_INPUTS / 'thermo.json', settings, report_times=times,
        reference_index=1, conserved_mass_kg=conserved_mass,
    )
    assert [record['status'] for record in records] == ['succeeded', 'succeeded', 'failed']
    assert records[2]['error_type'] == 'ValueError'
    assert records[2]['error'] == 'scipy method must be BDF, Radau, LSODA, RK45, RK23 or DOP853'
    assert records[2]['comparison'] is None
    assert 'mass_kg' not in records[2]
    expected_nutrient = .001*np.exp(-times/3600.)  # [kg]; 1 g initially, first-order constant 1/h.
    for record in records[:2]:
        nutrient = record['species'].index('nutrient')
        np.testing.assert_array_equal(record['times_s'], times)
        # [kg]; 1e-10 absolute budget exceeds the declared 1e-12 local error control.
        np.testing.assert_allclose(record['mass_kg'][:, nutrient], expected_nutrient, rtol=0., atol=1e-10)
        np.testing.assert_allclose(record['mass_kg'].sum(axis=1), 1., rtol=0., atol=1e-12)  # [kg]; closed total.
        if conserved_mass is None:
            assert record['conservation_error_kg'] is None
        else:
            assert record['conservation_error_kg'] <= 1e-12  # [kg]; accumulation roundoff.
    assert records[0]['comparison']['mass_kg'] <= 1e-10  # [kg]; same independent solution budget.
    assert records[1]['comparison'] == dict(mass_kg=0., volume_m3=0., temperature_k=0.)
    assert case == original


def test_native_inventory_ledger_accounts_for_feed_and_sample_without_mutation():
    assembly = native_case(flow=True)
    histories = assembly.solve()
    saved = [h.mass_j_liquid0.copy() for h in histories]
    names = list(assembly.phase.name_species)
    feed = np.array([.0001 if name == 'nutrient' else .0999 for name in names])/3600.  # [kg/s]
    ledger = {kind: [np.zeros_like(h.mass_j_liquid0) for h in histories]
              for kind in ('inlet', 'outlet', 'transfer', 'biological')}
    ledger['inlet'] = [np.tile(feed, (len(h.time), 1)) for h in histories]
    initial = np.array([.001 if name == 'nutrient' else .999 for name in names])  # [kg]
    jump = -(initial + feed*900.) * (.05/1.025)  # [kg]; exact well-mixed sample at 0.25 h
    budget = np.full(len(names), 1e-10)  # [kg]; much tighter than physical inventories, above ODE roundoff
    error = np.zeros(len(names))  # [kg]; constant rates integrate exactly
    with pytest.raises(ValueError, match='real numbers'):
        inventory_report(assembly, histories, ledger=ledger, jumps_kg=[[0., 0.]],
                         budget_kg=[True, True], quadrature_error_kg=error)
    with pytest.raises(ValueError, match='scalar'):
        assembly.balance_report(histories, ledger=ledger, jumps_kg=[jump],
                                invariants={'mass': dict.fromkeys(names, [1.])})  # [kg/kg], invalid vectors
    result = inventory_report(assembly, histories, ledger=ledger, jumps_kg=[jump],
        budget_kg=budget, quadrature_error_kg=error,
        invariants={'mass': dict.fromkeys(names, 1.)}, invariant_budget={'mass': 1e-10})
    assert result['status'] == 'passed'
    assert result['invariants']['mass']['status'] == 'passed'
    wrong_jump = [np.zeros_like(jump)]  # [kg]; intentionally omits the real sample.
    incorrect = inventory_report(assembly, histories, ledger=ledger, jumps_kg=wrong_jump,
        budget_kg=budget, quadrature_error_kg=error,
        invariants={'mass': dict.fromkeys(names, 1.)}, invariant_budget={'mass': 1e-10})
    assert incorrect['status'] == 'failed'
    assert incorrect['invariants']['mass']['status'] == 'failed'
    bad = deepcopy(ledger)
    bad['inlet'][0][:, names.index('nutrient')] *= 2.
    assert inventory_report(assembly, histories, ledger=bad, jumps_kg=[jump],
                            budget_kg=budget, quadrature_error_kg=error)['status'] == 'failed'
    assert inventory_report(assembly, histories)['status'] == 'not_assessable'
    assert inventory_report(assembly, histories, ledger=ledger)['status'] == 'not_assessable'
    assert inventory_report(assembly, histories, ledger=ledger, jumps_kg=[jump],
        budget_kg=budget, quadrature_error_kg=np.ones(len(names)))['status'] == 'unresolved_quadrature'
    for before, history in zip(saved, histories):
        np.testing.assert_array_equal(before, history.mass_j_liquid0)


def test_refinement_compares_real_fixed_step_native_solutions():
    runs = [native_case(rate=1., step=step, fixed=True).solve() for step in (.1, .05, .025)]
    # First-order discretization of n'=-n: refinement shrinks the actual error.
    scales = {'mass_j_liquid0': [.001, 1.]}  # [kg], initial nutrient and water scales
    report = refinement_report(*runs, scales=scales, tolerance=.1)  # [-], 10% relative budget
    assert report['passed']
    assert report['fields']['mass_j_liquid0']['decreasing']
    assert not refinement_report(*runs, scales=scales, tolerance=1e-8)['passed']  # [-], tight budget
    expected = .001*np.exp(-.5)  # [kg], independent exact concentration conversion at constant volume
    errors = [abs(run[-1].mass_j_liquid0[-1, 0]-expected) for run in runs]  # [kg]
    assert errors[2] < errors[1] < errors[0]
    incompatible = deepcopy(runs[2])
    for history in incompatible:
        history.mass_j_liquid0 = history.mass_j_liquid0[:, :1]
    with pytest.raises(ValueError, match='column order and count'):
        refinement_report(runs[0], runs[1], incompatible,
                          scales={'mass_j_liquid0': [.001, 1.]}, tolerance=.1)


def test_validity_retains_intermediate_violation_and_does_not_mutate_provider():
    assembly = native_case(rate=4., pulse=True, domain=True)
    histories = assembly.solve()
    provider = assembly.mechanism.last_provider_result
    assert provider.inside_validity_domain
    report = validity_report(assembly, histories)
    assert report['status'] == 'outside'
    assert any(item['time_s'] == 900. for item in report['violations'])
    assert assembly.mechanism.last_provider_result is provider
    plain = native_case()
    assert validity_report(plain, plain.solve())['status'] == 'unspecified'


def test_observation_report_matches_times_and_keeps_unobserved_tail_unscored():
    assembly = native_case(rate=1.)
    declaration = {'schema_version': 1, 'time_unit': 'h', 'fields': {'substrate': {
        'species': 'nutrient', 'quantity': 'concentration', 'unit': 'g/L', 'event_side': 'pre',
        'time_key': 't', 'value_key': 'y'}}}
    observations = read_observations(declaration, {'substrate': {'t': [0., .25], 'y': [1., np.exp(-.25)]}})
    histories = assembly.solve(report_times=[0., 900.])
    report = observation_report(assembly, histories, declaration, observations,
                                windows={'late': (1200., 1800.)})
    field = report['fields']['substrate']
    assert field['metrics']['all']['rmse'] < 1e-8  # [g/L], well above 1e-12 kg solver atol over 1 L
    assert field['metrics']['late']['status'] == 'no_observations'
    assert field['unobserved_tail']
    assert report['statistical_acceptance'] == 'not_assessed'
    with pytest.raises(ValueError, match="'all' is reserved"):
        observation_report(assembly, histories, declaration, observations, windows={'all': (0., 1.)})


@pytest.mark.parametrize('side, expected', [('pre', 1.), ('post', 3./1.1)])
@pytest.mark.parametrize('time_h', [.25, .07])  # [h], same-unit control and mixed-unit pulse
def test_observation_report_preserves_event_side(side, expected, time_h):
    """Verify a 1 g charge before and a 3 g charge after the same pulse.

    Parameters
    ----------
    side : str
        Sample immediately before or after the event.
    expected : float
        Nutrient concentration [g/L] from the independent mixing balance.
    time_h : float
        Observation time [h].
    """
    assembly = native_case(pulse=True)
    if time_h == .07:
        assembly.events[0]['time'] = {'value': 252., 'unit': 's'}  # [s], exactly 0.07 h
    declaration = {'schema_version': 1, 'time_unit': 'h', 'fields': {'substrate': {
        'species': 'nutrient', 'quantity': 'concentration', 'unit': 'g/L', 'event_side': side,
        'time_key': 't', 'value_key': 'y'}}}
    # 1 g in 1 L before; add 2 g in 0.1 L, then 3 g in 1.1 L after.
    observations = read_observations(declaration, {'substrate': {'t': [time_h], 'y': [expected]}})
    histories = assembly.solve(report_times=sampling_times(observations))
    field = observation_report(assembly, histories, declaration, observations)['fields']['substrate']
    assert field['event_side'] == side
    assert field['metrics']['all']['rmse'] < 1e-8  # [g/L], well above 1e-12 kg solver atol over 1 L
    assert field['unobserved_head'] and field['unobserved_tail']


@pytest.mark.parametrize("column", ["t", "", None])
def test_measurement_requires_separate_columns(column):
    """Reject reused or missing concentration columns.

    Parameters
    ----------
    column : str or None
        Invalid value key paired with the time column t.
    """
    field = dict(species='nutrient', quantity='concentration', unit='g/L',
                 event_side='pre', time_key='t', value_key=column)
    declaration = dict(schema_version=1, time_unit='h', fields={'substrate': field})
    with pytest.raises(ValueError, match='distinct nonempty'):
        read_observations(declaration, {'substrate': {'t': [1.]}})  # [h], time only


def test_refinement_distinguishes_adjacent_representable_times():
    assembly = native_case()
    adjacent = np.nextafter(assembly.time_grid[1], np.inf)  # [s] smallest distinct later time
    histories = assembly.solve(report_times=[adjacent])
    scales = {'mass_j_liquid0': [.001, 1.]}  # [kg] initial nutrient and total mass
    budget = np.finfo(float).eps  # [-] identical accepted rows agree to machine precision
    assert refinement_report(histories, histories, histories, scales=scales, tolerance=budget)['passed']
    missing = native_case().solve()
    with pytest.raises(ValueError, match='every coarser time'):
        refinement_report(histories, missing, missing, scales=scales, tolerance=budget)


def test_refinement_rejects_one_step_gap_between_event_sides():
    histories = native_case(pulse=True).solve()
    histories[1].time[0] = np.nextafter(histories[1].time[0], np.inf)  # [s] smallest gap
    with pytest.raises(ValueError, match='segments must meet'):
        refinement_report(histories, histories, histories, scales={'vessel_vol': [.001]},
                          tolerance=np.finfo(float).eps)  # [m3] initial volume, [-] machine precision


@pytest.mark.parametrize('overrides, message', [
    (dict(report_times=[False, True]), 'report_times'),
    (dict(report_times=[0., True, 2.]), 'report_times'),
    (dict(conserved_mass_kg=True), 'conserved_mass_kg'),
    (dict(reference_index=False), 'reference_index'),
    (dict(reference_index=True), 'reference_index'),
])
def test_convergence_rejects_boolean_quantities_and_indices(overrides, message):
    case = json.loads((DIRECT_INPUTS / 'mechanism.json').read_text())
    options = dict(report_times=[0., 1.], reference_index=0)  # [s] valid comparison grid
    options.update(overrides)
    with pytest.raises(ValueError, match=message):
        run_convergence(case, DIRECT_INPUTS / 'thermo.json', [{}, {}], **options)


def test_continuation_cannot_supply_a_missing_event_side_or_change_species():
    assembly = native_case(pulse=True)
    assembly.time_grid = np.array([0., 900.])  # [s], pulse at the first window endpoint
    first = assembly.solve()
    assembly.time_grid = np.array([900., 1200.])  # [s], starts after the pulse
    second = assembly.solve()
    field = dict(species='nutrient', quantity='concentration', unit='g/L',
                 event_side='pre', time_key='t', value_key='y')
    declaration = dict(schema_version=1, time_unit='s', fields={'substrate': field})
    observations = read_observations(declaration, {'substrate': {'t': [900.], 'y': [1.]}})
    with pytest.raises(ValueError, match='event side'):
        observation_report(assembly, second, declaration, observations)
    assembly.time_grid = np.array([1200., 1800.])  # [s], advance beyond the saved history
    assembly.solve()
    # The endpoint snapshot and restart both represent the same post-feed state.
    post_only = first[-1:] + second
    for history in (second, post_only):
        with pytest.raises(ValueError, match='event side'):
            observation_report(assembly, history, declaration, observations)
    field['species'] = 'water'
    with pytest.raises(ValueError, match='identity'):
        observation_report(assembly, first, declaration, observations)
    field.update(species='nutrient', event_side='post')
    # Both replicates see 3 g in 1.1 L, regardless of the repeated restart row.
    data = {'substrate': {'t': [900., 900.], 'y': [3./1.1, 3./1.1]}}  # [s], [g/L]
    post = read_observations(declaration, data)
    report = observation_report(assembly, post_only, declaration, post)
    assert report['fields']['substrate']['metrics']['all']['rmse'] < 1.e-8  # [g/L], mixing budget


def test_saved_feed_audit_is_independent_of_the_current_window():
    assembly = native_case(pulse=True)
    assembly.time_grid = np.array([0., 900.])  # [s], endpoint pulse with unspecified composition
    first = assembly.solve()
    expected = [{'time_s': 900., 'composition': 'unspecified'}]  # [s], one physical addition
    assert assembly.diagnostics(first)['incomplete_additions'] == expected
    assert assembly.diagnostics(first[:-1])['incomplete_additions'] == []
    assembly.time_grid = np.array([900., 1200.])  # [s], restart after the pulse
    second = assembly.solve()
    assembly.time_grid = np.array([1200., 1800.])  # [s], no scheduled feeds
    last = assembly.solve()
    assert assembly.input_audit()['feed_composition'] == 'COMPLETE'
    assert assembly.diagnostics(last)['incomplete_additions'] == []
    assert assembly.diagnostics(first + second)['incomplete_additions'] == expected


@pytest.mark.parametrize('time_s, side, expected', [(0., 'pre', 1.), (1800., 'post', 3./1.1)])
def test_endpoint_snapshot_preserves_its_event_side(time_s, side, expected):
    """Check isolated snapshots on both sides of a 2 g pulse in 0.1 L.

    Parameters
    ----------
    time_s : float
        Pulse time [s] at the start or end of the half-hour batch.
    side : str
        Recorded side of the pulse.
    expected : float
        Nutrient concentration [g/L] from the 1 g initial charge in 1 L.
    """
    assembly = native_case(pulse=True)
    assembly.events[0]['time'] = dict(value=time_s, unit='s')
    histories = assembly.solve()
    snapshot = histories[:1] if side == 'pre' else histories[-1:]
    field = dict(species='nutrient', quantity='concentration', unit='g/L',
                 event_side=side, time_key='t', value_key='y')
    declaration = dict(schema_version=1, time_unit='s', fields={'substrate': field})
    data = {'substrate': {'t': [time_s], 'y': [expected]}}  # [s], [g/L]
    report = observation_report(assembly, snapshot, declaration, read_observations(declaration, data))
    assert report['fields']['substrate']['metrics']['all']['rmse'] < 1.e-8  # [g/L], mixing budget
    field['event_side'] = 'post' if side == 'pre' else 'pre'
    with pytest.raises(ValueError, match='event side'):
        observation_report(assembly, snapshot, declaration, read_observations(declaration, data))


def test_history_validation_across_public_reports():
    assembly = native_case(pulse=True, domain=True)
    histories = assembly.solve()
    assembly.diagnostics(histories)
    declaration = {'schema_version': 1, 'time_unit': 's', 'fields': {'substrate': {
        'species': 'nutrient', 'quantity': 'concentration', 'unit': 'g/L', 'event_side': 'pre',
        'time_key': 't', 'value_key': 'y'}}}
    observations = read_observations(declaration, {'substrate': {'t': [0.], 'y': [1.]}})  # [s], [g/L]
    with pytest.raises(ValueError, match='tolerance'):
        assembly.diagnostics(histories, depletion_tolerance_mmol=True)
    with pytest.raises(ValueError, match='history'):
        assembly.diagnostics([])
    with pytest.raises(ValueError, match='invariant'):
        assembly.balance_report(histories, invariant_budget={'mass': 1.})
    wrong = deepcopy(histories)
    wrong[0].di_states['mass_j_liquid0']['index'] = list(reversed(assembly.phase.name_species))
    scales = {'mass_j_liquid0': [.001, 1.]}  # [kg], initial nutrient and water scales
    with pytest.raises(ValueError, match='column order'):
        refinement_report(histories, histories, wrong, scales=scales, tolerance=.1)  # [-]
    with pytest.raises(ValueError, match='species'):
        assembly.diagnostics(wrong)
    with pytest.raises(ValueError, match='species column order'):
        validity_report(assembly, wrong)
    with pytest.raises(ValueError, match='species column order'):
        predict_measurements(assembly, wrong, declaration, observations)
    truncated = deepcopy(histories)
    for history in truncated:
        history.mass_j_liquid0 = history.mass_j_liquid0[:, :1]
    with pytest.raises(ValueError, match='species column order'):
        validity_report(assembly, truncated)
    with pytest.raises(ValueError, match='species column order'):
        predict_measurements(assembly, truncated, declaration, observations)
    wrong = deepcopy(histories)
    wrong[0].time[0] = np.nan
    with pytest.raises(ValueError, match='history'):
        assembly.diagnostics(wrong)
    with pytest.raises(ValueError, match='history'):
        validity_report(assembly, wrong)
    with pytest.raises(ValueError, match='history'):
        predict_measurements(assembly, wrong, declaration, observations)


@pytest.mark.parametrize('field', ['mass_j_liquid0', 'mole_conc_liquid0'])
def test_refinement_rejects_swapped_species_order_across_real_reactors(field, tmp_path):
    """Reject real reactors with reversed species order and exchanged inventories.

    Parameters
    ----------
    field : {'mass_j_liquid0', 'mole_conc_liquid0'}
        State field (``di_states``) or derived field (``di_fstates``).
    tmp_path : pathlib.Path
        Isolated directory for the permuted thermodynamic JSON files.
    """
    folder = Path(__file__).parents[2] / 'tests/Bioreactor/fixtures/direct_conversion'
    thermo = json.loads((folder / 'thermo.json').read_text())
    thermo['tracer'] = dict(thermo['nutrient'])
    document = json.loads((folder / 'mechanism.json').read_text())

    def solve_ordered(names, nutrient_mol, tracer_mol):
        """Solve one reactor with species ordered according to ``names``.

        Parameters
        ----------
        names : sequence of str
            Ordered species names for the generated thermodynamic JSON.
        nutrient_mol, tracer_mol : float
            Initial species amounts [mol].

        Returns
        -------
        tuple
            Native DynamicResult history segments.
        """
        thermo_file = tmp_path / f'{names[0]}.json'
        thermo_file.write_text(json.dumps({name: thermo[name] for name in names}))
        case = deepcopy(document)
        case['state']['species']['amounts'] = {'nutrient': nutrient_mol, 'tracer': tracer_mol}  # [mol]
        return build_bioreactor(case, thermo_path=thermo_file).solve()

    first = solve_ordered(['nutrient', 'tracer', 'water'], 0.01, 0.02)  # [mol]
    second = solve_ordered(['tracer', 'nutrient', 'water'], 0.02, 0.01)  # [mol]
    scales = {field: [1., 1., 1.]}  # [kg] for mass_j_liquid0, [kmol/m3] for mole_conc_liquid0
    # Exchanged inventories produce identical arrays, so any positive budget passes without index checks.
    with pytest.raises(ValueError, match='column order'):
        refinement_report(first, first, second, scales=scales, tolerance=1.e-9)  # [-]
    if field == 'mass_j_liquid0':
        for bad_kind in ('missing', 'none'):
            unindexed = deepcopy(second)
            if bad_kind == 'missing':
                unindexed[0].di_states['mass_j_liquid0'].pop('index')
            else:
                unindexed[0].di_states['mass_j_liquid0']['index'] = None
            with pytest.raises(ValueError, match='species column order'):
                refinement_report(unindexed, first, first, scales=scales, tolerance=1.e-9)  # [-]
            with pytest.raises(ValueError, match='species column order'):
                refinement_report(first, first, unindexed, scales=scales, tolerance=1.e-9)  # [-]
