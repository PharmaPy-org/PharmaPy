"""Physical recipe times, additive volumes and exact reporting coordinates.

Native JSON builds and solves use zero kinetic coefficients to isolate measured
addition/withdrawal operations; no solver or phase collaborator is replaced.
"""

from copy import deepcopy

import numpy as np
import pytest

from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.Bioreactors.construction import _report_grid
from test_phase3_material_contracts import culture_case, VOLUME_ATOL


MATERIAL_ATOL = 1.e-12  # [kg], declared one-nanogram bookkeeping budget at the 1 kg scale
MIXING_RTOL = 1.e-12  # [-], one-part-per-trillion target for purely algebraic mixing


# Construct static, explicit-volume material ledgers using maintained inputs.
def event_case(events):
    """Build a no-reaction batch with explicitly declared physical event times.

    Parameters
    ----------
    events : list of dict
        Recipe operations, with scalar times interpreted in seconds.

    Returns
    -------
    tuple
        Canonical input and thermodynamic path. Initial volume is 1 L,
        nutrient is 0.2 mol, and native mass is 1.0001 kg.
    """
    document, thermo = culture_case(configured=True)
    document['parameters']['rates'].update(growth=0., uptake=0.)  # [1/h], [mol/(kgDW h)]
    document['operation']['runtime'] = {'unit': 's', 'value': 10.}  # [s], synthetic operation window
    document['operation']['recipe']['time_unit'] = 's'
    document['numerical']['step'] = {'unit': 's', 'value': 1.}  # [s], reporting resolution
    document['recipes']['batch'] = events
    return document, thermo


# Time identity is physical; output spacing cannot reinterpret the recipe.
@pytest.mark.unit
def test_bare_event_requires_physical_time_unit():
    """Missing recipe units are an error, even when output-step units exist."""
    document, thermo = event_case([{'time': 5., 'event_type': 'sample', 'volume': {'value': .1, 'unit': 'L'}}])
    document['operation']['recipe'].pop('time_unit')
    with pytest.raises(ValueError, match='recipe.time_unit is required'):
        build_bioreactor(document, thermo_path=thermo)
    document['recipes']['batch'][0]['time'] = {'unit': 's', 'value': 5.}  # [s]
    assembly = build_bioreactor(document, thermo_path=thermo)
    assert assembly._schedule()[0][0] == 5.


@pytest.mark.unit
@pytest.mark.parametrize('event_time', [11., np.nextafter(10., np.inf)])
def test_out_of_horizon_event_is_rejected_instead_of_discarded(event_time):
    """Reject both clearly late and nearest-floating-neighbor late operations.

    Parameters
    ----------
    event_time : float
        Event coordinate [s], strictly beyond the declared 10 s runtime.
    """
    document, thermo = event_case([{'time': event_time, 'event_type': 'sample', 'volume': {'value': .1, 'unit': 'L'}}])
    with pytest.raises(ValueError, match='exceeds the declared runtime'):
        build_bioreactor(document, thermo_path=thermo)


@pytest.mark.unit
@pytest.mark.parametrize('extra', [{'volume_l': .1}, {'unexpected': None}])
def test_recipe_rejects_legacy_or_unknown_fields(extra):
    """Unknown fields cannot disappear during null removal or normalization.

    Parameters
    ----------
    extra : dict
        Unsupported legacy volume [L], or an unknown null-valued field.
    """
    event = {'time': 5., 'event_type': 'sample',
             'volume': {'value': .1, 'unit': 'L'}, **extra}  # [s], [L]
    document, thermo = event_case([event])
    with pytest.raises(ValueError, match='unsupported'):
        build_bioreactor(document, thermo_path=thermo)


@pytest.mark.unit
def test_adjacent_event_and_report_coordinates_remain_distinct():
    """Exact duplicates share a coordinate; neighboring float times do not."""
    neighbor = np.nextafter(5., np.inf)  # [s], closest distinct binary64 time
    events = [{'time': time, 'event_type': 'sample', 'volume': {'value': volume, 'unit': 'L'}}
              for time, volume in [(5., .1), (neighbor, .2), (5., .3)]]  # [s], [L]
    document, thermo = event_case(events)
    scheduled = build_bioreactor(document, thermo_path=thermo)._schedule()
    assert [time for time, _ in scheduled] == [5., 5., neighbor]
    assert [event['volume_l'] for _, event in scheduled] == [.1, .3, .2]
    grid = np.array([0., 5., 10.])  # [s]
    result = _report_grid(grid, [neighbor, 5., neighbor], False)  # [s]
    np.testing.assert_array_equal(result, [0., 5., neighbor, 10.])
    with pytest.raises(ValueError, match='must coincide'):
        _report_grid(grid, [neighbor], True)


@pytest.mark.integration
def test_equivalent_output_step_units_preserve_feed_and_sample_ledger():
    """A 0.2 L feed followed by a 0.1 L sample retains all extensive pools."""
    events = [
        {'time': 0., 'event_type': 'feed', 'volume': {'value': .2, 'unit': 'L'},
         'composition': 'nutrient-free', 'concentrations': {'unit': 'mmol/L', 'values': {}}},
        {'time': 10., 'event_type': 'sample', 'volume': {'value': .1, 'unit': 'L'}},
    ]  # [s], [L], zero/end events test both physical boundaries
    document, thermo = event_case(events)
    observed = []
    for step in ({'unit': 's', 'value': 1.}, {'unit': 'h', 'value': 1./3600.}):
        candidate = deepcopy(document)
        candidate['numerical']['step'] = step
        assembly = build_bioreactor(candidate, thermo_path=thermo)
        initial, before, after = assembly.solve()
        np.testing.assert_allclose(initial.vessel_vol, .001, rtol=0., atol=VOLUME_ATOL)  # [m3] before feed
        np.testing.assert_allclose(before.vessel_vol, .0012, rtol=0., atol=VOLUME_ATOL)  # [m3]
        np.testing.assert_allclose(after.vessel_vol, .0011, rtol=0., atol=VOLUME_ATOL)  # [m3]
        expected_mass = (1.0001 + .2) * 11./12.  # [kg], well-mixed withdrawal of 1/12
        np.testing.assert_allclose(after.mass_j_liquid0.sum(axis=1), expected_mass, rtol=0., atol=MATERIAL_ATOL)
        observed.append(after.mass_j_liquid0)
    np.testing.assert_array_equal(observed[0], observed[1])


@pytest.mark.integration
def test_stock_addition_reaches_target_on_working_volume_basis():
    """Solve the independent stock dilution equation, then verify native outputs."""
    event = {'time': 10., 'event_type': 'stock_to_target', 'target_species': 'nutrient',
             'target_concentration': {'unit': 'mmol/L', 'value': 300.},
             'concentrations': {'unit': 'mmol/L', 'values': {'nutrient': 1000.}},
             'density': {'unit': 'kg/L', 'value': 1.}, 'composition': 'supplied'}  # [s], [mmol/L], [kg/L]
    document, thermo = event_case([event])
    assembly = build_bioreactor(document, thermo_path=thermo)
    _, after = assembly.solve()
    added = (300.-200.)/(1000.-300.)  # [L], (target*initial_volume-initial_amount)/(stock-target)
    assert assembly.phase.vol == pytest.approx((1.+added)/1000., rel=MIXING_RTOL)
    nutrient = list(assembly.phase.name_species).index('nutrient')
    amount = after.mass_j_liquid0[0, nutrient] / .1 * 1000.  # [mmol], MW=0.1 kg/mol
    assert amount/(1.+added) == pytest.approx(300., rel=MIXING_RTOL)
    assert after.mass_j_liquid0[0].sum() == pytest.approx(1.0001+added, rel=MIXING_RTOL)
