"""Real direct-kinetics native fixtures with independently derived balances."""

import json
from pathlib import Path
from PharmaPy.Bioreactors import build_bioreactor
from .input_helpers import canonical_input


def native_case(*, rate=0., step=.05, fixed=False, flow=False, pulse=False, domain=False):
    """Build an actual native two-pool conversion, with optional material operations.

    Parameters
    ----------
    rate : float
        First-order conversion constant [1/h], nutrient -> water with unit mass yield.
    step : float
        Reporting/integration step [h].
    fixed : bool
        Use the existing fixed-step backend rather than adaptive SciPy.
    flow, pulse : bool
        Add the analytical flow/sample or pulse schedule, respectively.
    domain : bool
        Declare an illustrative upper substrate domain of 15 mmol/L, not an
        organism assumption. The pulse crosses it and subsequent decay returns.

    Returns
    -------
    NativeBioreactorAssembly
        One litre, 1 g nutrient, 0.5 h duration with real PharmaPy objects.
    """
    folder = Path(__file__).parent/'fixtures/direct_conversion'
    config = json.loads((folder/'mechanism.json').read_text())
    config['mechanism'] = 'configured-kinetics'
    config['rate_provider'] = None
    config['state']['biomass_kg'] = None
    config['parameters']['rates'] = {'conversion': rate}
    config['model'] = {'kinetics': {'rule_graph': [
        {'identifier': 'substrate', 'expression': {'concentration': 'nutrient'}},
        {'identifier': 'gain', 'expression': {'op': 'multiply', 'args': [
            {'parameter': 'rates.conversion'}, .1, {'ref': 'substrate'}]}},
        {'identifier': 'loss', 'expression': {'op': 'negate', 'args': [{'ref': 'gain'}]}}],
        # 100 g/mol * 1e-3 mol/mmol = 0.1 g/mmol; hence gain in g/(L h).
        'species_mass_rates': {'nutrient': 'loss', 'water': 'gain'}, 'rate_unit': 'g/(L h)'},
        'pathways': {}, 'reconciliation': {}}
    config['flux_time_unit'] = None
    config['operation']['runtime']['value'] = .5  # [h]
    config['operation']['volume_policy'] = 'working-volume'
    config['operation']['mode'] = 'fed-batch' if flow or pulse else 'batch'
    config['numerical']['step']['value'] = step  # [h]
    if fixed:
        config['numerical'] = dict.fromkeys(config['numerical'])
        config['numerical'].update(backend='fixed-step', step={'unit': 'h', 'value': step})
    events = []
    # Times [h], flows [L/h], sample and pulse volumes [L]. Both protocols
    # use 1 kg/L solution. A 0.1 L pulse at 20 g/L adds 2 g to the initial 1 g.
    if flow:
        events = [{'event_type': 'flow', 'time': 0., 'volume_l_h': .1,
                   'concentrations_g_l': {'nutrient': 1.}, 'density_kg_l': 1., 'composition': 'supplied'},
                  {'event_type': 'sample', 'time': .25, 'volume_l': .05}]
    if pulse:
        events = [{'event_type': 'feed', 'time': .25, 'volume_l': .1,
                   'concentrations_g_l': {'nutrient': 20.}, 'density_kg_l': 1., 'volume_basis': 'solution'}]
    config['recipes']['batch'] = events
    if domain:
        # [mmol/L], 15 lies between 10 initially and 30/1.1 after the pulse.
        config['rate_provider'] = {'type': 'rule-graph',
            'output_units': {'gain': 'g/(L h)', 'loss': 'g/(L h)'},
            'validity_domain': {'substrate': [0., 15.]}, 'extrapolation': 'allow'}
    return build_bioreactor(canonical_input(config), thermo_path=folder/'thermo.json')
