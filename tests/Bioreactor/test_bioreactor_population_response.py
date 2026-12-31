"""Population declarations, initial inventories and accepted-flux responses."""

from .input_helpers import build_case

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from .test_bioreactor_qualification import network_load as load
from .test_bioreactor_rate_providers import _definition, _snapshot, _rule_provider
from PharmaPy.Bioreactors.rate_providers import build_rate_provider
from PharmaPy.Bioreactors import build_bioreactor
from PharmaPy.Bioreactors.input_format import normalize_forward_inputs
from PharmaPy.Bioreactors.culture import CultureModelDefinition, CultureSnapshot, evaluate_rule_graph

FIXTURE = Path(__file__).parent / 'fixtures/synthetic_culture/inputs/mechanism.json'


# Real fixture construction and independent qualification helpers.
def configured(backend='scipy', mode='batch', expression=0.):
    """Configure the module's real input-built qualification case.

    Parameters
    ----------
    backend : str
        Native integrator selector; scipy or fixed-step.
    mode : str or None
        Native operation selector; None preserves the fixture selection.
    expression : dict or float
        Explicit rate expression; physical output units follow the selected relationship.

    Returns
    -------
    tuple
        Case and model declarations with explicit units, and native thermophysical input path.
    """
    case, config, thermo = load('growth')
    case['numerics']['backend'] = backend
    case['numerics']['step']['value'] = .01
    if backend=='fixed-step':
        for name in case['numerics']:
            if name not in {'backend','step'}:case['numerics'][name]=None
    case['operation']['runtime']['value'] = .1
    case['operation']['mode'] = mode
    config['recipes']['benchmark'] = (config['recipes']['benchmark'][:1]
                                      if mode=='fed-batch' else [])
    config['model']['kinetics']['kinetic_outputs']['death_increment'] = {
        'unit': '1/day', 'expression': expression}
    return case, config, thermo


def response():
    """Declare the synthetic accepted-uptake-dependent death increment.

    Returns
    -------
    dict
        Explicit operator graph returning a death increment [1/day].
    """
    return {'op':'multiply','args':[.2,{'op':'maximum','args':[0.,
        {'op':'subtract','args':[2.,{'accepted_flux':'ua'}]}]}]}


# The supplied synthetic fixture defines constant growth and death coefficients.
def test_population_model_preserves_declared_graph_and_initial_inventory():
    declaration = json.loads(FIXTURE.read_text())
    _, normalized = normalize_forward_inputs(declaration)
    mapping = dict(normalized['model'], parameters=normalized['parameters'])
    model = CultureModelDefinition.from_mapping(mapping)
    assert model.extracellular_species == tuple(mapping['extracellular_species'])
    assert dict(model.parameters) == normalized['parameters']
    assert normalized['state']['viable_cells_million'] == 1.  # [10^6 cell], fixture initial viable population
    snapshot = CultureSnapshot({'nutrient': 10.}, 1., 1., 0., 0., 0.)  # [mmol/L], [L], [10^6 cell], [10^6 cell], [g], [10^6 cell day/mL]
    result = evaluate_rule_graph(model, snapshot, {})
    assert result[model.kinetic_outputs['growth']] == model.parameters['rates.growth']  # [1/day], declared constant-rate fixture


@pytest.mark.parametrize('field', ['reconciliation_relative_bound', 'reconciliation_bound_increment'])
def test_boolean_cannot_set_reconciliation_limits(field):
    case, config, thermo = configured()
    policy = config['model']['reconciliation']
    # Start with the minimum relative window and a positive widening increment.
    policy.update(reconciliation_policy='relative-regularized',
                  reconciliation_relative_bound=.5, reconciliation_bound_increment=.5)
    policy[field] = True
    with pytest.raises(ValueError, match=field):
        build_case((case, config, thermo))


def test_boolean_initial_population_is_rejected():
    case = json.loads(FIXTURE.read_text())
    case['state']['dead_cells_million'] = False
    with pytest.raises(ValueError, match='dead_cells_million'):
        build_bioreactor(case, thermo_path=FIXTURE.with_name('thermo.json'))


# Public-path regressions, independent balances, and failure qualification.
@pytest.mark.parametrize('backend',['scipy','fixed-step'])
@pytest.mark.parametrize('mode',['batch','fed-batch'])
def test_accepted_flux_survival_has_known_population_balance(backend,mode):
    case, config, thermo = configured(backend,mode,response())
    assembly = build_case((case, config, thermo))
    history = assembly.solve()[-1]
    # Accepted ua=1.5, growth=.3/2=.15, basal death=.05, increment=.1.
    np.testing.assert_allclose(history.viable_cells_million_liquid0,1.,atol=2e-7)
    # [million cells], X remains one because growth equals death; dD/dt=0.15.
    expected = .1 * .15
    assert history.dead_cells_million_liquid0[-1]==pytest.approx(expected,abs=2e-7)
    rates = assembly.mechanism.last_population_rates
    assert rates['growth']==pytest.approx(.15,abs=2e-7)
    assert rates['death']==pytest.approx(.15,abs=2e-7)
    assert rates['growth_source']=='accepted_flux'
    report=assembly.diagnostics([history])
    assert report['population_rates']==rates
    assert report['kinetics_validity']['inside_validity_domain']
    assert report['conservation']['post_reconciliation_death']


@pytest.mark.parametrize('backend',['scipy','fixed-step'])
def test_absent_and_zero_response_preserve_results(backend):
    case, config, thermo = configured(backend)
    old = deepcopy(config)
    del old['model']['kinetics']['kinetic_outputs']['death_increment']
    results = []
    for declaration in [old,config]:
        h = build_case((case, declaration, thermo)).solve()[-1]
        results.append(np.column_stack((h.mass_j_liquid0,h.viable_cells_million_liquid0,
                                       h.dead_cells_million_liquid0,h.product_g_liquid0)))
    np.testing.assert_array_equal(*results)


def test_response_uses_reconciled_uptake_not_target():
    case, config, thermo = configured(expression=response())
    next(r for r in config['network']['reactions'] if r['identifier']=='ua')['upper']=.25
    a=build_case((case, config, thermo))
    a.solve()
    flux=dict(zip(a.mechanism.last_solution.reaction_ids,a.mechanism.last_solution.fluxes))
    assert flux['ua']<=.250001
    assert a.mechanism.last_population_rates['death_increment']==pytest.approx(.2*(2.-flux['ua']))
    assert a.mechanism.last_population_rates['death_increment']>.34


@pytest.mark.parametrize('expression', [float('nan'), float('inf')])
def test_nonfinite_death_response_is_rejected_at_construction(expression):
    with pytest.raises(ValueError, match='death_increment'):
        build_case(configured(expression=expression))


def test_rejected_evaluation_does_not_publish_trial_results():
    case, config, thermo = configured(expression=-1.)  # [1/day], invalid after reconciliation
    assembly = build_case((case, config, thermo))
    with pytest.raises(ValueError, match='death_increment'):
        assembly.solve()
    model = assembly.mechanism
    assert model.last_solution is model.previous_solution is None
    assert model.last_rates is model.last_provider_result is model.last_population_rates is None
    assert model.closure.last_diagnostics is model.last_reconciliation_relative_bound is None


def test_rejected_trial_preserves_prior_result_and_retry():
    # A positive product trial triggers an invalid negative increment [1/day].
    guard = {'op': 'greater-select', 'threshold': 0., 'args': [{'state': 'product_g'}, -1., 0.]}
    assembly = build_case(configured(expression=guard))
    unit, model = assembly.unit, assembly.mechanism
    unit.compile_structure()
    states = unit.create_solver_init_states()  # [native state units]
    first = unit.unit_model(0., states, limiter_dt=0.).copy()  # [native state units/s]
    solution, diagnostics = model.last_solution, model.closure.last_diagnostics
    product = next(key for key in model.solver_state_keys if key.name == 'product_g')
    trial = states.copy()  # [native state units]
    trial[unit.solver_state_collection.slices[product]] = 1.  # [g]
    with pytest.raises(ValueError, match='death_increment'):
        unit.unit_model(0., trial, limiter_dt=0.)
    assert model.previous_solution is model.last_solution is solution
    assert model.closure.last_diagnostics is diagnostics
    retry = unit.unit_model(0., states, limiter_dt=0.)  # [native state units/s]
    np.testing.assert_allclose(retry, first, rtol=model.closure.tolerance, atol=0.)


def test_unknown_accepted_flux_and_preclosure_feedback_are_rejected():
    case, config, thermo = configured(expression={'accepted_flux':'missing'})
    with pytest.raises(ValueError,match='undeclared exchange'):
        build_case((case, config, thermo))
    config['model']['kinetics']['rule_graph'][0]['expression']={'accepted_flux':'ua'}
    with pytest.raises(ValueError,match='after reconciliation'):
        build_case((case, config, thermo))


@pytest.mark.parametrize('variant',['exchange-umol','product-umol','product-mg','growth-umol','hours','cells'])
def test_population_response_is_invariant_to_flux_units(variant):
    from .test_bioreactor_objective_units import convert_coordinates, configured as scaled
    case, config, thermo = scaled('growth')
    case['operation']['runtime']['value']=.05
    config['recipes']['benchmark']=[]
    expression={'op':'add','args':[response(),{'accepted_flux':'g'},{'accepted_flux':'p'}]}
    config['model']['kinetics']['kinetic_outputs']['death_increment']={'unit':'1/day','expression':expression}
    changed,unused=convert_coordinates(config,variant)
    results=[]
    for definition in [config,changed]:
        a=build_case((case, definition, thermo))
        h=a.solve()[-1]
        results.append([h.viable_cells_million_liquid0[-1],h.dead_cells_million_liquid0[-1],
                        a.mechanism.last_population_rates['death_increment']])
    np.testing.assert_allclose(*results,rtol=2e-6,atol=2e-8)


@pytest.mark.parametrize('policy',['error','allow'])
def test_rule_graph_declares_extrapolation_without_clipping(policy):
    declaration=_rule_provider()
    declaration.update(validity_domain={'growth':[0.,.1]},extrapolation=policy)
    p=build_rate_provider(declaration,_definition(),('growth','death','uptake'))
    if policy=='error':
        with pytest.raises(ValueError,match='outside validity'):
            p.evaluate(_snapshot(),{})
    else:
        result=p.evaluate(_snapshot(),{})
        assert not result.inside_validity_domain
        assert result.rates['growth']==pytest.approx(.8*2./3.)
        assert result.diagnostics['outside_rules']==('growth',)


@pytest.mark.parametrize('domain',[{'unknown':[0.,1.]},{'growth':[2.,1.]},
                                    {'growth':[0.,float('nan')]},{'growth':[1.]}])
def test_invalid_rule_validity_domains(domain):
    declaration=dict(_rule_provider(),validity_domain=domain,extrapolation='error')
    with pytest.raises(ValueError):
        build_rate_provider(declaration,_definition(),('growth','death','uptake'))


@pytest.mark.parametrize('change',['unit','basis','ref'])
def test_response_declaration_is_explicit(change):
    case, config, thermo=configured()
    k=config['model']['kinetics']
    if change=='unit':k['kinetic_outputs']['death_increment']['unit']='1/h'
    elif change=='basis':k['flux_basis']=None
    else:k['kinetic_outputs']['death_increment']['expression']={'ref':'not_assigned'}
    with pytest.raises(ValueError,match='death_increment'):
        build_case((case, config, thermo))


def test_post_reconciliation_conditional_remains_lazy():
    guarded={'op':'greater-select','threshold':0.,'args':[
        {'accepted_flux':'ua'},0.,{'op':'divide','args':[1.,0.]}]}
    case, config, thermo=configured(expression=guarded)
    a=build_case((case, config, thermo))
    a.solve()
    assert a.mechanism.last_population_rates['death_increment']==0.
    a.mechanism.reset()
    assert a.mechanism.last_population_rates is None


def test_fixed_step_rechecks_required_production_after_extra_death():
    from PharmaPy.Metabolic.closures.base import MetabolicNumericalError
    case, config, thermo = configured('fixed-step',expression=100.)
    case['numerics']['step']['value']=1.
    case['operation']['runtime']['value']=1.
    config['state']['species']['amounts']['byproduct']=.1
    k=config['model']['kinetics']
    k['rule_graph'].append({'identifier':'degradation','expression':8.})
    k['degradation_mappings']=[{'source':'byproduct','rate_output':'degradation','products':{}}]
    config['rate_provider']['output_units']['degradation']='1/day'
    # Basal exposure produces enough byproduct to offset a .8 mmol loss;
    # the added mortality cuts that source. Never silently accept depletion.
    with pytest.raises(MetabolicNumericalError,match='post-reconciliation death'):
        build_case((case, config, thermo)).solve()
