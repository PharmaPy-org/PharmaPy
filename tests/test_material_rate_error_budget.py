"""Native numerical source-budget validation and empty-pool feasibility.

Real TransferResult, StateCollection and material buffers exercise this native
contract directly; biological public-path tests qualify the audited producer.
Budgets are numerical acceptance limits, not physical model uncertainty.
"""

import numpy as np
import pytest

from PharmaPy.DataClasses import (MaterialContributionBuffer, PhaseRef,
                                  StateCollection, StateKey, StateVariable,
                                  TransferResult)
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel


# Asymmetric species and phases expose broadcasting and state-order mistakes.
def budget_system():
    """Build the actual native contract with two- and three-species empty pools.

    Returns
    -------
    tuple
        Native vessel, material state mapping [kg], and real rate buffer [kg/s].
    """
    unit = MultiPhaseVessel(isothermal=True)
    unit.solver_state_collection = StateCollection()
    state = {}
    for phase_index, species_count in enumerate((2, 3)):
        reference = PhaseRef('liquid', phase_index)
        unit.solver_state_collection.add(StateVariable(
            'mass_j', species_count, 'kg', state_type='diff', phaseref=reference))
        state[StateKey('mass_j', reference)] = np.zeros(species_count)  # [kg]
    unit._compile_positivity_layout()
    unit._material_slice_by_phase = {
        key.phaseref: value for key, value in unit.solver_state_collection.material_slices.items()}
    return unit, state, MaterialContributionBuffer(unit.solver_state_collection.material_dim)


def source_result(state, budgets=None):
    """Create the native result for a source writing both material vectors.

    Parameters
    ----------
    state : dict
        Native mass-state layout [kg].
    budgets : mapping or None
        Declared componentwise numerical feasibility bounds [kg/s].

    Returns
    -------
    TransferResult
        Zero material rates [kg/s] and optional declared source budget.
    """
    aux = {} if budgets is None else {'material_rate_error_budget': budgets}
    return TransferResult({key: np.zeros_like(value) for key, value in state.items()},
                          aux, 0.)


# Validate exact metadata representation before native material accumulation.
@pytest.mark.parametrize('invalid', [None, [], 1.])
def test_source_budget_requires_mapping(invalid):
    """Reject nonmapping metadata rather than interpreting it as no budget.

    Parameters
    ----------
    invalid : object
        Deliberately malformed metadata value.
    """
    unit, state, _ = budget_system()
    result = source_result(state)
    result.aux['material_rate_error_budget'] = invalid
    with pytest.raises(ValueError, match='must be a mapping'):
        unit._validate_material_rate_error_budget(result)


@pytest.mark.parametrize('invalid', [1., [1.], [[1., 2.]], [1., 2., 3.]])
def test_source_budget_requires_exact_vector_shape(invalid):
    """Reject scalar broadcasting, wrong dimensions and wrong species counts.

    Parameters
    ----------
    invalid : array_like
        Invalid budget shape [kg/s] for a two-species native state.
    """
    unit, state, _ = budget_system()
    first = next(iter(state))
    with pytest.raises(ValueError, match='exact material-state shape'):
        unit._validate_material_rate_error_budget(source_result(state, {first: invalid}))


@pytest.mark.parametrize('invalid', [[-1., 0.], [np.nan, 0.], [0., np.inf]])
def test_source_budget_requires_finite_nonnegative_entries(invalid):
    """Reject invalid numerical feasibility bounds without sanitizing them.

    Parameters
    ----------
    invalid : array_like
        Negative or nonfinite declared budget [kg/s].
    """
    unit, state, _ = budget_system()
    first = next(iter(state))
    with pytest.raises(ValueError, match='finite and nonnegative'):
        unit._validate_material_rate_error_budget(source_result(state, {first: invalid}))


def test_source_budget_rejects_unknown_and_unwritten_states():
    """An error allowance cannot be attached to an unrelated material state."""
    unit, state, _ = budget_system()
    first = next(iter(state))
    unknown = StateKey('mass_j', PhaseRef('liquid', 7))
    for key in (unknown, first):
        result = source_result(state, {key: np.zeros(2)})  # [kg/s]
        if key == first:
            result.state_rates.pop(first)
        with pytest.raises(ValueError, match='written material state'):
            unit._validate_material_rate_error_budget(result)


def test_source_budget_preserves_order_and_independent_storage():
    """Reordered heterogeneous state vectors retain values and native layout."""
    unit, state, _ = budget_system()
    first, second = state
    declared = {second: np.array([3., 5., 7.]), first: np.array([2., 11.])}  # [kg/s], asymmetric metadata contract
    result = source_result(state, declared)
    validated = unit._validate_material_rate_error_budget(result)
    np.testing.assert_array_equal(validated[first], [2., 11.])
    np.testing.assert_array_equal(validated[second], [3., 5., 7.])
    declared[first][:] = 0.  # [kg/s], later producer mutation must not alter accepted payload
    np.testing.assert_array_equal(validated[first], [2., 11.])
    assert unit._validate_material_rate_error_budget(source_result(state)) == {}


# Apply actual native empty-pool diagnostic without modifying physical results.
@pytest.mark.parametrize('scale', [1.e-20, 1., 1.e20])
def test_source_budgets_add_per_species_and_do_not_modify_rates(scale):
    """Accept within-budget cancellation at arbitrarily rescaled physical units.

    Parameters
    ----------
    scale : float
        Common rate multiplier [-], spanning forty orders without a unit floor.
    """
    unit, state, buffer = budget_system()
    first, second = state
    buffer.contributions[buffer.INTRAPHASE] = -scale * np.array([2., 4., 6., 8., 10.])  # [kg/s]
    for fraction in (.25, .75):  # [-], two independently declared sources sum to the same budget
        result = source_result(state, {
            second: scale * fraction * np.array([6., 8., 10.]),
            first: scale * fraction * np.array([2., 4.])})  # [kg/s]
        buffer.aux[buffer.INTRAPHASE].append({
            'material_rate_error_budget': unit._validate_material_rate_error_budget(result)})
    original = buffer.contributions.copy()  # [kg/s]
    unit.apply_rate_scaling(buffer, state)
    np.testing.assert_array_equal(buffer.contributions, original)
    for value in state.values():
        np.testing.assert_array_equal(value, np.zeros_like(value))
    buffer.contributions[buffer.INTRAPHASE, -1] *= 2.  # [-], exceed only the final species budget
    with pytest.raises(RuntimeError, match='Inventory depletion at an empty inventory'):
        unit.apply_rate_scaling(buffer, state)


def test_absent_or_other_species_budget_cannot_excuse_depletion():
    """Default guard and species isolation continue to reject actual deficits."""
    unit, state, buffer = budget_system()
    first, second = state
    buffer.contributions[buffer.INTRAPHASE, -1] = -1.e-20  # [kg/s], real deficit with no matching numerical budget
    for budgets in ({}, {first: np.array([1., 2.]), second: np.array([3., 4., 0.])}):
        buffer.aux[buffer.INTRAPHASE] = [{'material_rate_error_budget': budgets}]
        with pytest.raises(RuntimeError, match='Inventory depletion at an empty inventory'):
            unit.apply_rate_scaling(buffer, state)
