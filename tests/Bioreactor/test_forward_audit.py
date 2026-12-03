"""Independent tests for the capabilities introduced at this stack head."""

import numpy as np
import pytest
from PharmaPy.Metabolic.pathways import ConfiguredPathwayModel, PathwayModelDefinition

# Retain this import path for existing forward-record consumers.
from .direct_helpers import native_case

pytestmark = pytest.mark.integration


def pathway_model(coefficient=1., names=('first',), scale=1., minimum_norm=False):
    """Construct a unit-capacity model with analytically known growth.

    Parameters
    ----------
    coefficient : float
        Positive primary objective multiplier [-].
    names : tuple[str]
        One or two pathway names.
    scale : float
        Flux coordinate conversion [-]; physical flux equals coordinate/scale.
    minimum_norm : bool
        Select the existing optional norm policy.

    Returns
    -------
    ConfiguredPathwayModel
        Uptake capacity 1 [normalized source/time]; optimum growth 1 [1/time].
    """
    count = len(names)
    exchange = np.array([[-1.] * count, [0.] if count == 1 else [0., 1.]]) / scale  # [source/flux]
    definition = PathwayModelDefinition(
        state_ids=('substrate', 'product'), pathway_ids=names,
        exchange_matrix=exchange, growth_coefficients=np.ones(count)/scale,
        objective_coefficients=np.full(count, coefficient/scale),
        parameters={'capacity': 1.}, uptake_constraints=({'identifier': 'uptake',
            'type': 'constant', 'species': 'substrate', 'maximum_parameter': 'capacity'},),
        secondary_optimization=({'policy': 'scaled-minimum-norm',
            'reference_scales': dict.fromkeys(names, scale)} if minimum_norm else None))
    return ConfiguredPathwayModel(definition)


@pytest.mark.parametrize('coefficient', [1e-12, 1e-10, 1., 1e12])
@pytest.mark.parametrize('scale', [1e-3, 1., 1e3])
@pytest.mark.parametrize('minimum_norm', [False, True])
def test_pathway_primary_optimum_survives_secondary_scaling(coefficient, scale, minimum_norm):
    model = pathway_model(coefficient, scale=scale, minimum_norm=minimum_norm)
    solved = model.solve_fluxes({'substrate': 1., 'product': 1.}, biomass=1.)
    # Unique physical optimum: maximize c*v/scale subject to 0 <= v/scale <= 1.
    np.testing.assert_allclose(solved.fluxes/scale, [1.], rtol=1e-8, atol=1e-10)
    assert solved.primary_objective/coefficient == pytest.approx(1., abs=1e-8)


@pytest.mark.parametrize('coefficient', [0., -1.])
def test_zero_and_negative_objectives_keep_their_meaning(coefficient):
    solved = pathway_model(coefficient).solve_fluxes({'substrate': 1., 'product': 1.}, biomass=1.)
    np.testing.assert_allclose(solved.fluxes, 0., atol=1e-10)


def test_source_intervals_are_naming_invariant_and_do_not_change_selection():
    results = []
    for names in [('first', 'second'), ('second', 'first')]:
        model = pathway_model(names=names)
        original = model.solve_fluxes({'substrate': 1., 'product': 1.}, biomass=1.)
        audited = model.solve_fluxes({'substrate': 1., 'product': 1.}, biomass=1., source_ranges=True)
        np.testing.assert_array_equal(original.fluxes, audited.fluxes)
        assert audited.source_intervals['growth'] == pytest.approx((1., 1.))
        assert audited.source_intervals['exchange:substrate'] == pytest.approx((-1., -1.))
        assert audited.source_intervals['exchange:product'] == pytest.approx((0., 1.))
        results.append(audited.extracellular_rates[1])
    assert results == [1., 0.]  # Existing selection is preserved, not silently replaced.


def test_source_ranges_preserve_minimum_norm_policy_and_default_ambiguity_report():
    model = pathway_model(names=('one', 'two'), minimum_norm=True)
    plain = model.solve_fluxes({'substrate': 1., 'product': 1.}, biomass=1.)
    checked = model.solve_fluxes({'substrate': 1., 'product': 1.}, biomass=1., source_ranges=True)
    np.testing.assert_allclose(plain.fluxes, [.5, .5], atol=1e-8)
    np.testing.assert_array_equal(plain.fluxes, checked.fluxes)
    assert plain.diagnostics()['source_intervals'] == checked.diagnostics()['source_intervals']
    assert checked.diagnostics()['source_intervals']['exchange:product'] == pytest.approx((0., 1.))


@pytest.mark.parametrize('multiplier', [1e-12, 1., 1e12])
def test_unequal_flux_coordinates_keep_all_physical_objective_terms(multiplier):
    # Independent capacities uniquely imply fluxes 0.5/1e10 and 1, with growth 1.5.
    conversion = 1e10  # [-]; coordinate change, not a biological coefficient.
    definition = PathwayModelDefinition(
        ('A', 'B'), ('one', 'two'), np.diag([-conversion, -1.]),
        np.array([conversion, 1.]), multiplier*np.array([conversion, 1.]),
        parameters={'capA': .5, 'capB': 1.},
        uptake_constraints=tuple({'identifier': name, 'type': 'constant', 'species': name,
            'maximum_parameter': 'cap'+name} for name in ('A', 'B')))
    result = ConfiguredPathwayModel(definition).solve_fluxes([1., 1.], biomass=1., source_ranges=True)
    np.testing.assert_allclose(result.extracellular_rates, [-.5, -1.], atol=1e-8)
    assert result.primary_objective/multiplier == pytest.approx(1.5, abs=1e-8)
    assert result.source_intervals['growth'] == pytest.approx((1.5, 1.5), abs=1e-8)
