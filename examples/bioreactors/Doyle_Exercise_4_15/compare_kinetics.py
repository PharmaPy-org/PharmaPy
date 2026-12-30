"""Compare native kinetic choices against separately generated Haldane truth.

Only training observations enter the shared estimator. Held-out operating
conditions, failed starts and numerical refinement are reported separately.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from PharmaPy.Bioreactors import BioreactorUnitConverter

if __package__:
    from . import tabulated_growth
    from .calibrate import (CONVERGED_REASONS, assess_fit, digest, file_checksums,
                            fit_experiments, prediction_rows, prepare_experiments, source_evidence)
    from .generate_synthetic import generate, new_output, write_rows, load_configuration
else:
    import tabulated_growth
    from calibrate import (CONVERGED_REASONS, assess_fit, digest, file_checksums,
                           fit_experiments, prediction_rows, prepare_experiments, source_evidence)
    from generate_synthetic import generate, new_output, write_rows, load_configuration


HERE = Path(__file__).resolve().parent
MODEL_KINDS = ('monod', 'hybrid', 'table')


# Declare model alternatives without passing synthetic truth to fitted kinetics.
def model_case(base: dict, kind: str, design: dict) -> tuple:
    """Select a kinetic model while retaining native balances and known inputs.

    Parameters
    ----------
    base : dict
        Existing hybrid input; concentration [g/L], growth [1/h], yield [gDW/g].
    kind : str
        'monod', 'hybrid' or 'table'.
    design : dict
        Explicit node fractions [-] from benchmark.json; no truth coefficients.

    Returns
    -------
    tuple
        Independent native input, parameter names and dimensionless seeds [-].
        Monod fits log(mu_max/base_mu_max); hybrid fits theta; table fits nodal
        log(mu/base_mu_max). Table seeds use Monod, never the Haldane truth.

    Raises
    ------
    ValueError
        Model choice is unknown.
    """
    case = deepcopy(base)
    kinetics = case['model']['kinetics']
    if kind == 'hybrid':
        return case, ('corrections.theta',), [0.]
    if kind == 'monod':
        names, seed = ('corrections.log_scale',), [0.]  # [-]; original Monod rate.
        case['parameters']['corrections'] = {'log_scale': 0.}  # [-].
        kinetics['rule_graph'] = [rule for rule in kinetics['rule_graph']
                                  if rule['identifier'] not in {'feature', 'theta'}]
        for rule in kinetics['rule_graph']:
            if rule['identifier'] == 'mu':
                rule['expression'] = {'op': 'multiply', 'args': [
                    {'ref': 'mu_mechanistic'},
                    {'op': 'exp', 'args': [{'parameter': names[0]}]}]}
        case['rate_provider']['validity_domain'].pop('theta')
        case['rate_provider']['identifier'] = 'doyle-fitted-monod'
    elif kind == 'table':
        feed = case['recipes']['continuous'][0]['concentrations']['values']['substrate']  # [g/L].
        nodes = feed*np.asarray(design['table_node_fractions'])  # [g/L]; uniformly spaced physical domain.
        affinity = case['parameters']['affinities']['Ks']  # [g/L].
        seed = np.log(nodes[1:]/(affinity+nodes[1:])).tolist()  # [-]; original Monod initializer.
        names = tuple(f'responses.node{index}' for index in range(1, len(nodes)))
        case['parameters']['responses'] = dict(zip((name.split('.')[1] for name in names), seed))  # [-].
        case['parameters']['corrections'] = {}
        kinetics['rule_graph'] = []
        constants = kinetics['constants']
        case['rate_provider'] = dict(type='example-tabulated-growth', nodes_g_l=nodes.tolist(),
            substrate='substrate', biomass='biomass',
            substrate_g_per_mmol=constants['substrate_g_per_mmol'],
            biomass_g_per_mmol=constants['biomass_g_per_mmol'],
            yield_parameter='yields.biomass', reference_rate_parameter='rates.mu_max',
            log_rate_parameters=list(names), output_units={'growth': 'g/(L h)', 'consumption': 'g/(L h)'},
            extrapolation='error')
    else:
        raise ValueError('kind must be monod, hybrid or table')
    case['$comment'] = 'Structural-mismatch comparison; fitted kinetics receive training observations only.'
    return case, names, seed


def fit_starts(experiments: dict, splits: dict, settings: dict, multipliers: list) -> tuple:
    """Fit predetermined starts and select solely by training residual norm.

    Parameters
    ----------
    experiments, splits : dict
        Native experiments [s, g/L] and fit/validation membership.
    settings : dict
        Dimensionless parameter seeds, finite-difference step and LM options.
    multipliers : list
        Positive factors [-]; their logarithms perturb the parameter seed.
        For the hybrid this changes theta, not a uniform growth multiplier.

    Returns
    -------
    tuple
        Lowest accepted training-loss estimator (or None) and every start's outcome.
        Nonconvergence and rejected physical-domain trials remain explicit.
        Zero Jacobian rows identify parameters with exactly zero local
        information; a finite covariance alone does not establish practical
        identifiability or model adequacy.
    """
    best, outcomes = None, []
    best_loss = float('inf')  # [-]; selection sentinel, never a physical result.
    for multiplier in multipliers:
        trial = deepcopy(settings)
        trial['parameter_seed'] = (np.asarray(settings['parameter_seed'])+np.log(multiplier)).tolist()  # [-].
        outcome = dict(seed=trial['parameter_seed'])
        try:
            estimator = fit_experiments(experiments, splits, trial)
            qualification = assess_fit(estimator, trial)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
            outcome.update(status='failed', accepted=False, error=f'{type(error).__name__}: {error}')
        else:
            loss = float(np.sum(np.asarray(estimator.info_opt['fun'])**2))  # [-]; weighted training SSE.
            jacobian = np.asarray(estimator.info_opt['jac'])  # [-]; dimensionless parameters and standardized residuals.
            outcome.update(status=estimator.info_opt['stop_criterion'], weighted_sse=loss,
                accepted=qualification['accepted'], qualification=qualification,
                parameters=np.asarray(estimator.params_convg).tolist(),
                covariance_defined=bool(np.isfinite(estimator.covar_params).all()),
                zero_information_parameters=[name for name, row in zip(settings['parameter_names'], jacobian)
                                             if not np.any(row)])
            if qualification['accepted'] and np.isfinite(loss) and loss < best_loss:
                best, best_loss = estimator, loss
        outcomes.append(outcome)
    return best, outcomes


def error_metrics(rows: list, entries: list) -> list:
    """Score each experiment/field without combining held-out conditions.

    Parameters
    ----------
    rows : list
        Prediction rows; concentrations [g/L], standardized residuals [-].
    entries : list
        Experiment identifiers, split and dilution [1/h].

    Returns
    -------
    list
        RMSE [g/L] and weighted SSE [-] for each distinct experiment and field.
    """
    metrics = []
    for entry in entries:
        for field in ('substrate', 'biomass'):
            selected = [row for row in rows if row['experiment'] == entry['name'] and row['field'] == field]
            residuals = np.array([row['residual_g_l'] for row in selected])  # [g/L].
            metrics.append(dict(experiment=entry['name'], split=entry['split'],
                dilution_h_inv=entry['dilution_h_inv'], field=field,
                rmse_g_l=float(np.sqrt(np.mean(residuals**2))),
                weighted_sse=float(sum(row['standardized_residual']**2 for row in selected))))
    return metrics


# Generate a distinct dataset, reuse native estimation and preserve all outcomes.
def run_comparison(output: Path) -> dict:
    """Run the declared mismatch experiment without altering existing datasets.

    Parameters
    ----------
    output : Path
        New or empty local destination for native inputs, CSVs and checksums.

    Returns
    -------
    dict
        Truth provenance, per-model fit/holdout metrics, start sensitivity and
        ODE-refinement differences [g/L].

    Raises
    ------
    FileExistsError
        Output contains existing evidence.
    ValueError, RuntimeError
        Generation, native simulation or declared-domain validation fails.
    """
    output = new_output(output)
    benchmark = json.loads((HERE/'benchmark.json').read_text())
    assumptions = benchmark['mismatch_design']
    configuration = load_configuration()
    design = configuration['design']
    largest = max(entry['dilution_h_inv'] for entry in design['experiments'] if entry['split'] == 'fit')  # [1/h].
    design['experiments'].append(dict(name='heldout_extrapolation', split='validation',
        dilution_h_inv=largest*assumptions['extrapolation_dilution_factor']))
    base = configuration['process']
    volume = base['operation']['initial_volume']  # [declared volume unit]
    volume_l = BioreactorUnitConverter.convert(volume['value'], volume['unit'], 'L')  # [L]
    feed = base['recipes']['continuous'][0]['concentrations']['values']['substrate']  # [g/L].
    inhibition = feed*assumptions['inhibition_to_feed_ratio']  # [g/L]; synthetic design, not calibration.
    manifest = generate(output/'data', inhibition_g_l=inhibition, configuration=configuration)
    settings = configuration['estimation']
    report = dict(assumptions=assumptions, truth=manifest, models={}, model=source_evidence(),
        limits='Synthetic model discrimination, one noise realization, exact known inputs; no experimental validation or unique parameter recovery.')
    report['truth_peak_growth_h_inv'] = base['parameters']['rates']['mu_max']/(1.+2.*np.sqrt(
        base['parameters']['affinities']['Ks']/inhibition))  # [1/h]; derivative of Andrews denominator gives S_peak=sqrt(Ks*Ki).
    all_metrics = []
    for kind in MODEL_KINDS:
        print(f'Fitting {kind} on training experiments only', flush=True)
        folder = output/kind
        (folder/'inputs').mkdir(parents=True)
        case, names, seed = model_case(base, kind, assumptions)
        selected = deepcopy(settings)
        selected.update(parameter_names=list(names), parameter_units=['-']*len(names), parameter_seed=seed,
                        truth_theta=manifest['truth_theta'])
        selected['$comment'] = ('Training-only comparison settings. The shared data/manifest.json records '
                                'the Haldane truth and noise design; no truth rate is passed to fitting.')
        for entry in design['experiments']:
            model = deepcopy(case)
            model['recipes']['continuous'][0]['volume_flow'] = {'value': entry['dilution_h_inv']*volume_l, 'unit': 'L/h'}  # [L/h], Q=D*V
            model['operation']['runtime'] = {'value': design['sample_times_h'][-1], 'unit': 'h'}  # [h]
            (folder/'inputs'/f"{entry['name']}.json").write_text(json.dumps(model, indent=2)+'\n')
        (folder/'inputs/thermo.json').write_bytes((HERE/'inputs/thermo.json').read_bytes())
        (folder/'inputs/calibration.json').write_text(json.dumps(selected, indent=2)+'\n')
        experiments, splits, _ = prepare_experiments(
            folder, selected, parameter_names=names, data_folder=output/'data')
        estimator, starts = fit_starts(experiments, splits, selected, assumptions['start_rate_multipliers'])
        result = dict(parameter_names=names, parameter_count=len(names), starts=starts)
        report['models'][kind] = result
        if estimator is None:
            result['status'] = 'all starts failed; no prediction substituted'
            continue
        parameters = estimator.params_convg  # [-].
        rows = prediction_rows(experiments, splits, parameters, seed)
        write_rows(folder/'predictions.csv', list(rows[0]), rows)
        layout = estimator.get_residual_layout()
        layout['weighted_residual'] = estimator.info_opt['fun']  # [-].
        layout.to_csv(folder/'fit-residual-layout.csv', index=False)
        refined = deepcopy(experiments)
        for experiment in refined.values():
            numerics = experiment.kwargs['case']['numerical']
            numerics['relative_tolerance'] /= assumptions['tolerance_refinement_factor']  # [-].
            numerics['absolute_tolerance'] /= assumptions['tolerance_refinement_factor']  # [native state units].
            numerics['maximum_step']['value'] /= assumptions['step_refinement_factor']  # [h].
        tighter = prediction_rows(refined, splits, parameters, seed)
        discrepancy = max(abs(row['predicted_g_l']-other['predicted_g_l'])
                          for row, other in zip(rows, tighter))  # [g/L].
        training = [row for row in rows if row['split'] == 'fit' and row['field'] == 'substrate']
        for field in ('observed', 'predicted'):
            values = [row[field+'_g_l'] for row in training]  # [g/L], sampled training points
            result[field+'_training_substrate_range_g_l'] = [min(values), max(values)]  # [g/L]
        metrics = error_metrics(rows, design['experiments'])
        all_metrics.extend(dict(model=kind, **metric) for metric in metrics)
        result.update(parameters=parameters.tolist(), status=estimator.info_opt['stop_criterion'],
            covariance_defined=bool(np.isfinite(estimator.covar_params).all()),
            solver_converged=estimator.info_opt['stop_criterion'] in CONVERGED_REASONS,
            training_experiments=list(estimator.experim_names), metrics=metrics,
            refinement_max_abs_g_l=discrepancy,
            refinement_passed=discrepancy <= benchmark['acceptance']['refinement_max_abs_g_l'])
    if all_metrics:
        write_rows(output/'comparison.csv', list(all_metrics[0]), all_metrics)
    report['source_sha256'] = {path.name: digest(path) for path in
                              (Path(__file__), HERE/'tabulated_growth.py', HERE/'benchmark.json')}
    report['sha256'] = file_checksums(output)
    (output/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def main() -> None:
    """Run the declared comparison and return nonzero for unsuccessful checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'outputs/mismatch')
    arguments = parser.parse_args()
    report = run_comparison(arguments.output)
    print(json.dumps(report['models'], indent=2, allow_nan=False))
    if any(not model.get('solver_converged') or not model.get('refinement_passed')
           for model in report['models'].values()):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
