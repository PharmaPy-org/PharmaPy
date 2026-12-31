"""Check the native supply balance for a depleted pathway inventory."""

import json
from pathlib import Path
import numpy as np
import pytest
from PharmaPy.Bioreactors import build_bioreactor


# Compare both solvers with the same continuous material supply.
@pytest.mark.parametrize('backend', ['fixed-step', 'scipy'])
def test_operation_pathway_receives_native_continuous_supply(backend):
    """An empty pool consumes exactly the incoming supply.

    Parameters
    ----------
    backend : str
        Fixed-step or adaptive integration of the same unit-volume fixture.
    """
    folder = Path(__file__).parents[2] / 'examples/bioreactors/generic_fed_batch/inputs'
    config = json.loads((folder / 'mechanism.json').read_text())
    config['operation'].update(runtime={'value': .06, 'unit': 'h'}, volume_policy='working-volume')
    config['model']['pathways']['pathway_bound_rules'] = []
    config['state']['species']['amounts']['nutrient'] = 0.  # [mol], no stored supply
    config['recipes']['fed_batch'] = [dict(
        time={'value': 0., 'unit': 'h'}, event_type='flow',
        volume_flow={'value': .1, 'unit': 'L/h'}, composition='supplied',
        concentrations={'unit': 'mmol/L', 'values': {'nutrient': 1.}})]
    # Resolve 60 intervals. Keep adaptive error below the inventory audit budget.
    config['numerical'] = dict(
        backend=backend, step={'value': .001, 'unit': 'h'}, relative_tolerance=None,
        absolute_tolerance=None, maximum_step=None, jacobian_relative_step=None,
        jacobian_state_scale=None)
    if backend == 'scipy':
        config['numerical'].update(
            relative_tolerance=1e-10, absolute_tolerance=1e-15,  # [-, native state units]
            maximum_step={'value': .002, 'unit': 'day'},
            jacobian_relative_step=1e-5, jacobian_state_scale=1e-6)  # [-, native state units]
    assembly = build_bioreactor(config, thermo_path=folder / 'thermo.json')
    history = assembly.solve()[0]
    hours = history.time / 3600.  # [h], convert solver seconds
    # 0.1 L/h × 1 mmol/L × 0.1 kgDW/mol gives 1e-5 kgDW/h.
    expected = 1e-4 + 1e-5 * hours  # [kgDW], fixture initial mass plus supplied growth
    index = list(assembly.phase.name_species).index('nutrient')
    np.testing.assert_allclose(history.biomass_kg_liquid0, expected, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(history.mass_j_liquid0[:, index], 0., atol=1e-12, rtol=0.)
    volume = np.asarray(history.vessel_vol).reshape(-1) * 1000.  # [L] from m3
    np.testing.assert_allclose(volume, 1. + .1 * hours, atol=1e-9, rtol=0.)
