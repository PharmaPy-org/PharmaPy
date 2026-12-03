"""Independent tests for the capabilities introduced at this stack head."""

from .input_helpers import canonical_input, read_input_json
from pathlib import Path
import numpy as np
import pytest
from PharmaPy.Bioreactors import build_bioreactor
@pytest.mark.parametrize('backend',['fixed-step','scipy'])
def test_operation_pathway_receives_native_continuous_supply(backend):
    folder=Path(__file__).parents[2]/'examples/bioreactors/generic_fed_batch/inputs'
    case=read_input_json(folder/'case.json')
    config=read_input_json(folder/'mechanism.json')
    case['operation']['runtime']={'value':.06,'unit':'h'}
    case['operation']['volume_policy']='working-volume'
    case['numerics'] = dict(backend='fixed-step', step={'value': .001, 'unit': 'day'},
        relative_tolerance=None, absolute_tolerance=None, maximum_step=None,
        jacobian_relative_step=None, jacobian_state_scale=None)
    if backend == 'scipy':
        case['numerics'].update(backend='scipy', relative_tolerance=1e-10,
            absolute_tolerance=1e-15, maximum_step={'value': .002, 'unit': 'day'},
            jacobian_relative_step=1e-5, jacobian_state_scale=1e-6)
    case['numerics']['step']={'value':.001,'unit':'h'}
    config['model']['pathways']['pathway_bound_rules']=[]
    config['state']['species']['amounts']['nutrient']=0.
    config['recipes']['fed_batch']=[dict(time={'value':0.,'unit':'h'},event_type='flow',
        volume_flow={'value':.1,'unit':'L/h'},concentrations={'unit':'mmol/L','values':{'nutrient':1.}},composition='supplied')]
    a=build_bioreactor(canonical_input(case, config), thermo_path=folder/'thermo.json')
    h=a.solve()[0]
    hours=h.time/3600.
    np.testing.assert_allclose(h.biomass_kg_liquid0,1e-4+1e-5*hours,atol=1e-12,rtol=0.)
    index=list(a.phase.name_species).index('nutrient')
    np.testing.assert_allclose(h.mass_j_liquid0[:,index],0.,atol=1e-12,rtol=0.)
    np.testing.assert_allclose(np.asarray(h.vessel_vol).reshape(-1)*1000.,1.+.1*hours,atol=1e-9,rtol=0.)
