"""Check source ranges and tie-breaking on a nonunique pathway optimum."""

import numpy as np
import pytest
from PharmaPy.Metabolic.pathways import ConfiguredPathwayModel, PathwayModelDefinition

pytestmark = pytest.mark.integration


# Two equally optimal pathways differ only in the second product yield.
def pathway_model(names, minimum_norm=False):
    """Construct a shared unit-capacity problem with ambiguous output.

    Parameters
    ----------
    names : tuple of str
        Pathway identifiers in column order.
    minimum_norm : bool
        Select equal reference scales for the minimum-norm tie-break.

    Returns
    -------
    ConfiguredPathwayModel
        Unit growth optimum [1/h] and product range [0, 1] in flux units.
    """
    definition = PathwayModelDefinition(
        state_ids=('substrate', 'product'), pathway_ids=names,
        exchange_matrix=[[-1., -1.], [0., 1.]],  # [-], only the second produces product
        growth_coefficients=[1., 1.], objective_coefficients=[1., 1.],  # [growth/flux, -]
        parameters={'capacity': 1.},  # [flux], unit simplex
        uptake_constraints=({'identifier': 'uptake', 'type': 'constant',
                             'species': 'substrate', 'maximum_parameter': 'capacity'},),
        secondary_optimization=({'policy': 'scaled-minimum-norm',
                                 'reference_scales': dict.fromkeys(names, 1.)}
                                if minimum_norm else None))
    return ConfiguredPathwayModel(definition)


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
    np.testing.assert_allclose(results, [1., 0.], rtol=0., atol=1e-8)  # [-], flux audit budget


def test_source_ranges_preserve_minimum_norm_policy_and_default_ambiguity_report():
    model = pathway_model(names=('one', 'two'), minimum_norm=True)
    plain = model.solve_fluxes({'substrate': 1., 'product': 1.}, biomass=1.)
    checked = model.solve_fluxes({'substrate': 1., 'product': 1.}, biomass=1., source_ranges=True)
    np.testing.assert_allclose(plain.fluxes, [.5, .5], atol=1e-8)
    np.testing.assert_array_equal(plain.fluxes, checked.fluxes)
    assert plain.diagnostics()['source_intervals'] == checked.diagnostics()['source_intervals']
    assert checked.diagnostics()['source_intervals']['exchange:product'] == pytest.approx((0., 1.))
