"""Frozen population dynamics and bounded reconciliation via real assemblies.

A synthetic four-reaction chain uses formal biomass stoichiometry; matrix
exponentiation independently solves its two coupled population equations.
"""
from pathlib import Path
import json

import numpy as np
import pytest
from scipy.linalg import expm

from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.Metabolic.closures.base import MetabolicInfeasibleError
from tests.Bioreactor.input_helpers import canonical_input, read_input_json

pytestmark = pytest.mark.integration
FIXTURE = Path(__file__).parent / 'Bioreactor/fixtures/synthetic_culture/inputs'


def population_case(growth, death, removal, duration):
    """Create a batch with constant declared population coefficients.

    Parameters
    ----------
    growth, death, removal : float
        Growth, viable death and dead-cell removal [1/day].
    duration : float
        One frozen step and total duration [day].

    Returns
    -------
    tuple
        Case and mechanism declarations plus thermophysical input path.
    """
    case, config = [read_input_json(FIXTURE / name) for name in ('case.json', 'mechanism.json')]
    case['operation']['mode'] = 'batch'
    case['operation']['runtime']['value'] = duration
    config['recipes'] = {name: [] for name in config['recipes']}
    config['parameters']['rates'].update(growth=growth, death=death)
    config['model']['kinetics']['kinetic_outputs'].pop('growth_reaction')
    config['network']['exchange_roles']['growth_sink'] = 'bookkeeping'
    config['model']['kinetics']['rule_graph'].append({'identifier': 'removal', 'expression': removal})
    config['model']['kinetics']['kinetic_outputs']['dead_removal'] = 'removal'
    config['rate_provider']['output_units']['removal'] = '1/day'
    config['state']['dead_cells_million'] = .2  # [10^6 cells], nonzero removal contribution
    case['numerics'] = {name: ('fixed-step' if name == 'backend' else
        {'value': duration, 'unit': 'day'} if name == 'step' else None)
        for name in case['numerics']}
    return case, config, FIXTURE / 'thermo.json'


@pytest.mark.parametrize('growth,death,removal', [(.7,.05,0.), (.7,.05,.2),
    (.1,.3,.2), (.25,.5,.25), (.1,.3,.2+1e-12), (0.,.3,0.), (.7,0.,.2)])
@pytest.mark.parametrize('duration', [1./24., .25, 1.])
def test_frozen_step_matches_coupled_population_matrix(growth, death, removal, duration):
    case, config, thermo = population_case(growth, death, removal, duration)
    history = build_bioreactor(canonical_input(case, config), thermo_path=thermo).solve()[-1]
    generator = np.array([[growth-death, 0.], [death, -removal]])  # [1/day]
    expected = expm(generator * duration) @ np.array([1., .2])  # [10^6 cells]
    actual = [history.viable_cells_million_liquid0[-1], history.dead_cells_million_liquid0[-1]]
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-12)


@pytest.mark.parametrize('maximum,increment,feasible', [(.6,.18,False), (.6,.1,False),
                                                       (2./3.,.18,True), (.7,.18,True)])
def test_public_reconciliation_never_exceeds_declared_half_width(maximum, increment, feasible):
    case, config, thermo = population_case(0., 0., 0., .01)
    kinetics = config['model']['kinetics']
    for rule in kinetics['rule_graph']:
        if rule['identifier'] in {'uptake','product'}:
            rule['expression'] = 1.
    conversion = next(r for r in config['network']['reactions'] if r['identifier']=='conversion')
    conversion['stoichiometry'] = {'S': -5., 'B': 0., 'P': 1.}  # [-], forces uptake=5*secretion
    config['model']['reconciliation'].update(reconciliation_policy='relative-regularized',
        reconciliation_relative_bound=maximum, reconciliation_bound_increment=increment)
    assembly = build_bioreactor(canonical_input(case, config), thermo_path=thermo)
    # Intervals around equal unit targets intersect uptake=5*secretion iff
    # 1+h >= 5*(1-h), hence h >= 2/3, independently of the numerical search.
    if not feasible:
        with pytest.raises(MetabolicInfeasibleError, match='maximum relative reconciliation bound'):
            assembly.solve()
    else:
        assembly.solve()
        assert assembly.mechanism.last_reconciliation_relative_bound <= maximum
