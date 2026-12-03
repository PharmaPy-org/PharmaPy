"""Public HiGHS regression with an independent primal/dual certificate."""
import numpy as np
import pytest
from PharmaPy.Metabolic.pathways import ConfiguredPathwayModel, PathwayModelDefinition

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('scale', [1e-12, 1., 1e12])
@pytest.mark.parametrize('reverse', [False, True])
def test_unique_face_needs_no_numerical_tie_break(scale, reverse):
    """Two limiting resources and positive reduced costs determine one vertex.

    Parameters
    ----------
    scale : float
        Common capacity and flux unit conversion [-].
    reverse : bool
        Reverse pathway declaration and preserve physical identities.

    Notes
    -----
    Numeric coefficients reproduce the finite LP snapshot from the maintained
    E. coli example at glucose 2e-8 mmol/L, corrected uptake
    1.3333303233001269e-5 mmol/(gDW h). This is a numerical regression,
    not independent validation of biological coefficients.
    """
    matrix = np.array([[0., 9.46, 9.84, 19.23], [35., 12.92, 12.73, 0.]])  # [source/flux]
    capacity = scale * np.array([1.3333303233001269e-5, 15.])  # [source/time]
    order = np.arange(4)[::-1] if reverse else np.arange(4)
    definition = PathwayModelDefinition(
        ('A', 'B'), tuple(f'v{i+1}' for i in order), -matrix[:, order],
        np.ones(4), np.ones(4),
        parameters={'a': capacity[0], 'b': capacity[1]},  # [source/time]
        uptake_constraints=tuple({'identifier': name, 'type': 'constant',
            'species': name, 'maximum_parameter': name.lower()} for name in ('A', 'B')))
    result = ConfiguredPathwayModel(definition).solve_fluxes([1., 1.], biomass=1.)
    # v3/v4 vanish because their dual reduced costs are strictly positive;
    # both resource rows bind, uniquely determining v1/v2.
    second = capacity[0] / 9.46  # [flux/time]
    first = (capacity[1] - 12.92 * second) / 35.  # [flux/time]
    expected = np.array([first, second, 0., 0.])  # [flux/time]
    dual = np.array([(1. - 12.92/35.)/9.46, 1./35.])  # [objective/source]
    reduced = matrix.T @ dual - np.ones(4)  # [objective/flux]
    np.testing.assert_allclose(reduced[:2], 0., atol=np.finfo(float).eps)
    assert np.all(dual > 0.) and np.all(reduced[2:] > 0.)
    # The existing original-unit LP feasibility audit is relative 1e-8;
    # a tiny component is not promised 1e-12 relative optimizer accuracy.
    np.testing.assert_allclose(result.fluxes, expected[order], rtol=1e-8, atol=0.)
    np.testing.assert_allclose(result.extracellular_rates, -capacity, rtol=1e-8, atol=0.)
    assert result.primary_objective == pytest.approx(dual @ capacity, rel=1e-12, abs=0.)
