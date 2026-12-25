"""Structural-mismatch synthetic truth and native tabulated-provider contracts.

Analytic initial derivatives distinguish Haldane inhibition from Monod. New
assets must preserve original inputs and the existing same-family generator.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from examples.bioreactors.Doyle_Exercise_4_15.generate_synthetic import generate
from examples.bioreactors.Doyle_Exercise_4_15.run_benchmarks import reference_rates


HERE = Path(__file__).parents[2]/'examples/bioreactors/Doyle_Exercise_4_15'


# Construct real native collaborators before exercising their public interfaces.
def tabulated_case(tmp_path):
    """Build an asymmetric real phase with table-specific explicit conversions.

    Parameters
    ----------
    tmp_path : Path
        Temporary property-document destination.

    Returns
    -------
    tuple
        Configured native input and thermo path. Masses [g], time [h],
        conversion factors [g/mmol], yield [gDW/g substrate].
    """
    from examples.bioreactors.Doyle_Exercise_4_15 import tabulated_growth
    config = json.loads((HERE/'inputs/hybrid.json').read_text())
    config['operation']['runtime'] = {'unit': 'h', 'value': 2.}  # [h]; transient contract check.
    config['state']['species']['amounts'].update(biomass=2.5, substrate=2.)  # [g]; initial substrate equivalent is 7 g/L.
    config['recipes']['continuous'][0]['concentrations']['values']['substrate'] = 8.  # [g/L]; unequal to initial equivalent.
    config['parameters']['responses'] = {'node1': np.log(.5), 'node2': 0.}  # [-]; .1 and .2/h rates relative to .2/h.
    config['model']['kinetics']['rule_graph'] = []
    config['rate_provider'] = {
        'type': 'example-tabulated-growth', 'nodes_g_l': [0., 2., 4.],  # [g/L]; linear growth table for an exact interpolation test.
        'substrate': 'substrate', 'biomass': 'biomass',
        'substrate_g_per_mmol': .5, 'biomass_g_per_mmol': 2.,  # [g/mmol]; asymmetric formal species weights.
        'yield_parameter': 'yields.biomass', 'reference_rate_parameter': 'rates.mu_max',
        'log_rate_parameters': ['responses.node1', 'responses.node2'],
        'output_units': {'growth': 'g/(L h)', 'consumption': 'g/(L h)'},
        'extrapolation': 'error'}
    thermo = json.loads((HERE/'inputs/thermo.json').read_text())
    thermo['substrate']['mw'] = 500.  # [g/mol]; .5 g/mmol.
    thermo['biomass']['mw'] = 2000.  # [g/mol]; 2 g/mmol.
    path = tmp_path/'thermo.json'
    path.write_text(json.dumps(dict(reversed(list(thermo.items())))))
    return config, path



# Independently derived model limits and evidence-preservation checks.
def test_haldane_reference_does_not_require_product_inhibition():
    """At S=2, Ks=1, Ki=2, mu=.08/h gives X'=-.06 and S'=.32 g/(L h)."""
    parameters = {'rates': {'mu_max': .2}, 'affinities': {'Ks': 1., 'Ki': 2.},
                  'yields': {'biomass': .5}}  # [1/h], [g/L], [gDW/g substrate].
    actual = reference_rates(0., [3., 2., 0.], .1, parameters, 10.)  # [h], [g/L], [1/h], [g/L].
    np.testing.assert_allclose(actual, [-.06, .32, 0.], rtol=0., atol=1e-14)  # [g/(L h)]; arithmetic roundoff.


def test_mismatch_generation_uses_independent_truth_and_preserves_inputs(tmp_path):
    """A short noise-free derivative check uses the original initial inventory."""
    design = json.loads((HERE/'inputs/synthetic_design.json').read_text())
    design['experiments'] = design['experiments'][:1]
    design['sample_times_h'] = [0., 1e-6, .5]  # [h]; short increment isolates the analytic initial derivative.
    design['noise_fractions'] = {'noise_0pct': 0.}  # [-]; exact synthetic truth for derivative qualification.
    design['realizations'] = 1
    original = (HERE/'inputs/mechanism.json').read_bytes()
    report = generate(tmp_path/'mismatch', design=design, inhibition_g_l=2.)  # [g/L]; Ki=2*Ks in this test.
    assert report['parameters']['affinities']['Ki'] == 2.
    assert (HERE/'inputs/mechanism.json').read_bytes() == original
    rows = list(csv.DictReader((tmp_path/'mismatch/truth.csv').open()))
    for field, derivative in (('biomass', .09), ('substrate', -.18)):  # [g/(L h)]; mu=.08/h, X=4.5, D=.06/h.
        values = [float(row['value_g_l']) for row in rows if row['variable'] == field]
        observed = (values[1]-values[0])/1e-6  # [g/(L h)].
        # [g/(L h)]; first-order derivative over 1e-6 h, not a solver-fit tolerance.
        assert observed == pytest.approx(derivative, abs=1e-6)



def test_tabulated_provider_independent_values_ordering_and_domain(tmp_path):
    """At S=1.5 g/L and X=3 g/L, linear interpolation gives .225 g/(L h)."""
    from PharmaPy.Bioreactors import build_bioreactor
    from PharmaPy.Bioreactors.culture import CultureSnapshot
    from examples.bioreactors.Doyle_Exercise_4_15.tabulated_growth import TabulatedGrowthProvider
    config, thermo = tabulated_case(tmp_path)
    assembly = build_bioreactor(config, thermo_path=thermo)
    provider = TabulatedGrowthProvider(config['rate_provider'], assembly.mechanism.definition,
                                       ('consumption', 'growth'))
    snapshot = CultureSnapshot({'substrate': 3., 'biomass': 1.5}, 1., 0., 0., 0., 0.)  # [mmol/L], [L]; factors give S=1.5, X=3 g/L.
    result = provider.evaluate(snapshot, {})
    # Absolute 1e-14 g/(L h) budgets cover arithmetic roundoff, not integration error.
    assert result.rates['growth'] == pytest.approx(.225, rel=0., abs=1e-14)  # [gDW/(L h)]; .075/h * 3 gDW/L.
    assert result.rates['consumption'] == pytest.approx(-.45, rel=0., abs=1e-14)  # [g/(L h)]; yield .5 gDW/g.
    assert dict(result.units) == {'growth': 'g/(L h)', 'consumption': 'g/(L h)'}
    outside = CultureSnapshot({'substrate': 9., 'biomass': 1.5}, 1., 0., 0., 0., 0.)  # [mmol/L]; substrate converts to 4.5 g/L.
    with pytest.raises(ValueError, match='outside the tabulated validity domain'):
        provider.evaluate(outside, {})


@pytest.mark.parametrize('backend', ['scipy', pytest.param('assimulo', marks=pytest.mark.assimulo)])
def test_tabulated_public_builder_preserves_yield_invariant(tmp_path, backend):
    """The native CSTR satisfies E(t)=8-exp(-.1*t) g/L regardless of growth law."""
    if backend == 'assimulo':
        pytest.importorskip('assimulo.solvers.sundials')
    from PharmaPy.Bioreactors import build_bioreactor
    config, thermo = tabulated_case(tmp_path)
    config['numerical']['backend'] = backend
    assembly = build_bioreactor(config, thermo_path=thermo)
    history = assembly.solve()[0]
    concentrations = history.mass_j_liquid0/history.vessel_vol.reshape(-1, 1)  # [g/L].
    biomass = concentrations[:, assembly.phase.name_species.index('biomass')]  # [gDW/L].
    substrate = concentrations[:, assembly.phase.name_species.index('substrate')]  # [g/L].
    expected = 8.-np.exp(-.1*history.time/3600)  # [g/L]; D=.1/h, feed equivalent 8, initial equivalent 7.
    np.testing.assert_allclose(substrate+biomass/.5, expected, atol=1e-7, rtol=0.)  # [g/L]; existing independent-reference budget.
    assert np.min(substrate) >= 0 and np.min(biomass) >= 0


def test_comparison_models_preserve_balances_and_exclude_truth_parameters():
    """Three kinetic choices share inventory/feed and never receive Haldane Ki."""
    from examples.bioreactors.Doyle_Exercise_4_15.compare_kinetics import model_case
    base = json.loads((HERE/'inputs/hybrid.json').read_text())
    design = json.loads((HERE/'benchmark.json').read_text())['mismatch_design']
    for kind, count in (('monod', 1), ('hybrid', 1), ('table', 3)):
        case, names, seed = model_case(base, kind, design)
        for key in ('state', 'operation', 'recipes', 'numerical'):
            assert case[key] == base[key]
        assert case['model']['kinetics']['species_mass_rates'] == base['model']['kinetics']['species_mass_rates']
        assert 'Ki' not in case['parameters']['affinities']
        assert len(names) == len(seed) == count
    assert base == json.loads((HERE/'inputs/hybrid.json').read_text())


@pytest.mark.slow
@pytest.mark.parametrize('kind', ['monod', 'hybrid', 'table'])
def test_comparison_fit_cannot_use_heldout_measurements(tmp_path, kind):
    """Changing held-out observations changes scores but cannot change a real fit."""
    from copy import deepcopy
    from examples.bioreactors.Doyle_Exercise_4_15.calibrate import prepare_experiments
    from examples.bioreactors.Doyle_Exercise_4_15.compare_kinetics import model_case
    design = json.loads((HERE/'inputs/synthetic_design.json').read_text())
    design['sample_times_h'] = [0., 1., 3.]  # [h]; enough transient information for a one-parameter separation check.
    design['noise_fractions'] = {'noise_0pct': 0.}  # [-]; isolate split membership from sampling noise.
    generate(tmp_path/'data', design=design, inhibition_g_l=20.)  # [g/L]; comparison's declared synthetic Ki.
    inputs = tmp_path/'inputs'
    inputs.mkdir()
    base = json.loads((HERE/'inputs/hybrid.json').read_text())
    assumptions = json.loads((HERE/'benchmark.json').read_text())['mismatch_design']
    case, names, seed = model_case(base, kind, assumptions)
    for entry in design['experiments']:
        case['recipes']['continuous'][0]['volume_flow']['value'] = entry['dilution_h_inv']  # [L/h]; one-liter CSTR.
        case['operation']['runtime']['value'] = design['sample_times_h'][-1]  # [h].
        (inputs/f"{entry['name']}.json").write_text(json.dumps(case))
    (inputs/'thermo.json').write_bytes((HERE/'inputs/thermo.json').read_bytes())
    settings = json.loads((HERE/'inputs/calibration.json').read_text())
    settings.update(parameter_names=list(names), parameter_units=['-']*len(names),
                    parameter_seed=seed, noise_label='noise_0pct')
    experiments, splits, _ = prepare_experiments(tmp_path, settings, parameter_names=names)
    changed = deepcopy(experiments)
    for name, experiment in changed.items():
        if splits[name] == 'validation':
            for measurement in experiment.measurements.values():
                measurement.values[:] += 100.  # [g/L]; intentionally incompatible held-out observations.
    from examples.bioreactors.Doyle_Exercise_4_15.compare_kinetics import fit_starts
    original, outcomes = fit_starts(experiments, splits, settings, [1.])
    perturbed, _ = fit_starts(changed, splits, settings, [1.])
    assert original is not None and perturbed is not None
    assert outcomes[0]['accepted']
    assert outcomes[0]['qualification']['local_rank'] == [1, 1]
    if kind == 'hybrid':
        settings['parameter_seed'] = [.4]  # [-], deliberately displaced from optimum
        settings['optim_options']['mu'] = 1.e20  # [-], reproduce native LM stagnation
        stalled, starts = fit_starts(experiments, splits, settings, [1.])
        assert starts[0]['status'] == 'Small step'
        assert stalled is None and not starts[0]['accepted']
    if kind == 'table':
        assert outcomes[0]['zero_information_parameters'] == ['responses.node2', 'responses.node3']
        assert not outcomes[0]['covariance_defined']
    assert set(original.experim_names) == {'fit_low_dilution', 'fit_high_dilution'}
    np.testing.assert_array_equal(original.params_convg, perturbed.params_convg)
    np.testing.assert_array_equal(original.info_opt['fun'], perturbed.info_opt['fun'])


@pytest.mark.parametrize('nodes, policy', [([0., 2., 2.], 'error'), ([0., np.nan, 4.], 'error'), ([1., 2., 4.], 'error'), ([0., 2., 4.], 'clamp')])
def test_tabulated_invalid_domain_is_rejected(tmp_path, nodes, policy):
    """No duplicate/nonfinite/nonzero-origin nodes or silent clamping policy."""
    from PharmaPy.Bioreactors import build_bioreactor
    case, thermo = tabulated_case(tmp_path)
    case['rate_provider'].update(nodes_g_l=nodes, extrapolation=policy)
    with pytest.raises(ValueError, match='Nodes must increase|extrapolation=error'):
        build_bioreactor(case, thermo_path=thermo)


@pytest.mark.parametrize('log_rate', [1000., -1000.])
def test_tabulated_unrepresentable_positive_rate_fails(tmp_path, log_rate):
    """Finite logs outside double-precision exp range cannot become zero or inf."""
    from PharmaPy.Bioreactors import build_bioreactor
    case, thermo = tabulated_case(tmp_path)
    case['parameters']['responses']['node1'] = log_rate  # [-]; stresses representability, not biological calibration.
    with pytest.raises(FloatingPointError, match='overflow|underflow'):
        build_bioreactor(case, thermo_path=thermo)
