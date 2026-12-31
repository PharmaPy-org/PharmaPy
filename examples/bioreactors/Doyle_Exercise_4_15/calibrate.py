"""Fit and replay the existing Doyle synthetic example with native PharmaPy APIs.

Assets are ordinary native input JSON, the generator's CSV/manifest, a native
CalibrationRecord and an example-specific numerical verification report.
"""

import argparse
from copy import deepcopy
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
import platform
import subprocess
from typing import Optional

import numpy as np
import scipy
import PharmaPy
from PharmaPy.Bioreactors import simulate_measurements, BioreactorUnitConverter
from PharmaPy.Bioreactors.input_format import _finite_number
from PharmaPy.ParamEstim import Experiment, Measurement, ParameterEstimation
from PharmaPy.Records import CalibrationRecord, DataSource, ModelRevision, Transformation

if __package__:
    from .generate_synthetic import generate, new_output, workflow_assets, write_rows, load_configuration, read_study
else:
    from generate_synthetic import generate, new_output, workflow_assets, write_rows, load_configuration, read_study


HERE = Path(__file__).resolve().parent
HOUR_S = 3600.  # [s/h], exact conversion
PARAMETER_NAMES = ('corrections.theta',)
CONVERGED_REASONS = ('Small gradient', 'Small step')
BASELINE_REVISION = 'fa47a388745080a7aaf275cdebee2289ffb0b345'


# Read and verify input assets before invoking the existing model interfaces.
def digest(path: Path) -> str:
    """Return the SHA-256 content checksum of a file.

    Parameters
    ----------
    path : Path
        Existing file.

    Returns
    -------
    str
        Hexadecimal checksum; content integrity, not authentication.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_checksums(root: Path, pattern: str = '*') -> dict:
    """Hash files under a directory using portable relative paths.

    Parameters
    ----------
    root : Path
        Directory containing the source or output files.
    pattern : str, optional
        Recursive file pattern, defaulting to all files.

    Returns
    -------
    dict
        Slash-separated relative names and SHA-256 digests.
    """
    return {path.relative_to(root).as_posix(): digest(path)
            for path in sorted(root.rglob(pattern)) if path.is_file()}


def portable_checksums(checksums: dict) -> dict:
    """Read legacy Windows separators without merging distinct inventory entries.

    Parameters
    ----------
    checksums : dict
        Relative file names mapped to content hashes.

    Returns
    -------
    dict
        Checksums keyed by slash-separated paths.

    Raises
    ------
    ValueError
        A path is ambiguous or escapes the inventory.
    """
    result = {}
    for name, digest_value in checksums.items():
        path = name.replace('\\', '/')
        if path in result or ':' in path or any(part in ('', '.', '..') for part in path.split('/')):
            raise ValueError(f'Invalid or duplicate workflow path: {name}')
        result[path] = digest_value
    return result


def selected_data(folder: Path, settings: dict) -> tuple[list, dict]:
    """Read one alternative realization without pooling or transforming it.

    Parameters
    ----------
    folder : Path
        Existing generator output directory.
    settings : dict
        Noise label and realization [-].

    Returns
    -------
    tuple
        Selected CSV rows (time [h], concentration/sigma [g/L]) and manifest.

    Raises
    ------
    ValueError
        Assets changed, selection is absent, or CSV values are invalid.
    """
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text())
    label = settings['noise_label']
    if label not in manifest['design']['noise_fractions']:
        raise ValueError('noise_label is not in the declared synthetic design')
    realization = settings['realization']
    count = (1 if manifest['design']['noise_fractions'][label] == 0.
             else manifest['design']['realizations'])
    if not isinstance(realization, int) or isinstance(realization, bool) or not 0 <= realization < count:
        raise ValueError('realization is outside the selected noise dataset')
    path = folder/f'{label}.csv'
    if digest(path) != manifest['sha256'][path.name]:
        raise ValueError('observation checksum does not match the generator manifest')
    with path.open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream)
                if int(row['realization']) == realization]
    for row in rows:
        for key in ('time_h', 'value_g_l', 'sigma_g_l'):
            row[key] = float(row[key])  # [h], [g/L], [g/L], respectively
        if (not np.isfinite([row['time_h'], row['value_g_l'], row['sigma_g_l']]).all()
                or row['sigma_g_l'] < 0.):
            raise ValueError('observations must be finite with nonnegative uncertainties')
    if not rows:
        raise ValueError('selected realization contains no observations')
    return rows, manifest


def prepare_experiments(folder: Path, settings: dict, *,
                        parameter_names: tuple = PARAMETER_NAMES,
                        data_folder: Optional[Path] = None) -> tuple[dict, dict, list]:
    """Connect saved native inputs and CSVs to shared Experiment/Measurement.

    Parameters
    ----------
    folder : Path
        Workflow assets, including data/ and inputs/.
    settings : dict
        Explicit field/parameter order, noise selection and numerical scales.
    parameter_names : tuple, optional
        Expected dimensionless parameter names in order. The default preserves
        the single-correction workflow; comparison models declare their own.
    data_folder : Path, optional
        Shared generated observations; defaults to folder/data. Allows model
        comparisons to reuse one dataset without copies or filesystem links.

    Returns
    -------
    tuple
        All named Experiment objects, their fit/validation membership, and
        selected source rows [h, g/L, g/L]. Only fit members reach the estimator.

    Raises
    ------
    ValueError
        Parameter selection, source identities, units, splits or scales disagree.
    """
    folder = Path(folder)
    if (tuple(settings['parameter_names']) != parameter_names
            or not parameter_names or len(set(parameter_names)) != len(parameter_names)
            or settings['parameter_units'] != ['-']*len(parameter_names)):
        raise ValueError('parameter names/order and dimensionless units must match the model declaration')
    for key in ('dx_finitediff', 'zero_noise_scale_g_l',
                'replay_parameter_atol', 'replay_prediction_atol_g_l'):
        value = settings[key]  # [-] or [g/L], as declared in the study settings
        if not _finite_number(value) or value <= 0.:
            raise ValueError(f'{key} must be positive and finite')
    declaration = settings['observation_declaration']
    if (declaration['time_unit'] != 'h'
            or set(declaration['fields']) != {'substrate', 'biomass'}
            or any(field['unit'] != 'g/L' or field['species'] != name
                   for name, field in declaration['fields'].items())):
        raise ValueError('Doyle workflow observations require substrate/biomass in g/L and h')
    rows, manifest = selected_data(folder/'data' if data_folder is None else data_folder, settings)
    experiments, splits = {}, {}
    for entry in manifest['design']['experiments']:
        name = entry['name']
        if entry['split'] not in {'fit', 'validation'} or name in experiments:
            raise ValueError('experiment identities and fit/validation splits must be explicit')
        measurements = {}
        for field in declaration['fields']:
            samples = [row for row in rows if row['experiment'] == name and row['variable'] == field]
            if not samples or any(row['split'] != entry['split'] for row in samples):
                raise ValueError('CSV experiment identity/split disagrees with design')
            times = np.array([row['time_h'] for row in samples]) * HOUR_S  # [s]
            values = np.array([row['value_g_l'] for row in samples])  # [g/L]
            std = np.array([row['sigma_g_l'] for row in samples])  # [g/L]
            if manifest['design']['noise_fractions'][settings['noise_label']] == 0.:
                scale = settings['zero_noise_scale_g_l']  # [g/L], numerical scale, not assay error
                if not np.isfinite(scale) or scale <= 0.:
                    raise ValueError('zero_noise_scale_g_l must be positive and finite')
                std = np.full(values.shape, scale)  # [g/L]
            measurements[field] = Measurement(field, times, values,
                uncertainty=std, units='g/L', basis='concentration', x_units='s')
        model = json.loads((folder/'inputs'/f'{name}.json').read_text())
        experiments[name] = Experiment(measurements, kwargs=dict(case=model,
            parameter_names=tuple(settings['parameter_names']), declaration=declaration,
            thermo_path=str((folder/'inputs/thermo.json').resolve())))
        splits[name] = entry['split']
    if not {'fit', 'validation'} <= set(splits.values()):
        raise ValueError('at least one complete fit and validation experiment is required')
    if len(rows) != sum(len(measurement.values) for experiment in experiments.values()
                        for measurement in experiment.measurements.values()):
        raise ValueError('source CSV contains unknown experiments or fields')
    return experiments, splits, rows


def fit_experiments(experiments: dict, splits: dict, settings: dict) -> ParameterEstimation:
    """Fit only predeclared training experiments through the shared estimator.

    Parameters
    ----------
    experiments : dict
        Shared Experiment instances; observations [g/L], times [s].
    splits : dict
        Membership by experiment, 'fit' or 'validation'.
    settings : dict
        Parameter seed/step [-] and native LM options.

    Returns
    -------
    ParameterEstimation
        Fitted estimator, including its native termination status and accepted
        predictions. Budget exhaustion is retained, not relabelled convergence.
    """
    training = {name: experiment for name, experiment in experiments.items()
                if splits[name] == 'fit'}
    estimator = ParameterEstimation(simulate_measurements,
        np.asarray(settings['parameter_seed']), training,
        output_names=tuple(settings['observation_declaration']['fields']),
        name_params=settings['parameter_names'], dx_finitediff=settings['dx_finitediff'])
    estimator.optimize_fn(optim_options=deepcopy(settings['optim_options']), verbose=False)
    return estimator


def fit_decision(criterion: str, evidence: dict, settings: dict) -> dict:
    """Apply the same two-step stationarity test to a fit or its saved evidence.

    Parameters
    ----------
    criterion : str
        Native termination reason.
    evidence : dict
        Full- and half-step displacements, diagonal information and ranks [-].
    settings : dict
        Parameter order and absolute replay resolution [-].

    Returns
    -------
    dict
        Termination, refinement, stationarity and acceptance flags.

    Raises
    ------
    ValueError
        Evidence has invalid shapes, values, rank or resolution.
    """
    count = len(settings['parameter_names'])
    shape = (2,) if count == 1 else (2, count)
    resolution = settings['replay_parameter_atol']  # [-]
    ranks = np.asarray(evidence.get('local_rank'), dtype=object)  # [-]
    if (evidence.get('parameter_resolution') != resolution
            or ranks.shape != (2,) or any(type(rank) is not int or rank < 0 for rank in ranks)):
        raise ValueError('Invalid fit acceptance rank or parameter resolution')
    # Check individual entries before NumPy promotes mixed Boolean and numeric data.
    for key in ('feasible_displacements', 'local_information'):
        values = np.asarray(evidence.get(key), dtype=object)  # [-]
        if values.shape != shape or not all(type(v) in (int, float) and isfinite(v)
                                            for v in values.flat):
            raise ValueError(f'Invalid fit acceptance data for {key}')
    steps = np.asarray(evidence['feasible_displacements'], dtype=float)  # [-]
    information = np.asarray(evidence['local_information'], dtype=float)  # [-], diagonal of J.T @ J
    # Each nonzero diagonal identifies a nonzero sensitivity column. Columns may be dependent.
    columns = np.count_nonzero(information.reshape(2, count), axis=1)
    if np.any(information < 0.) or np.any(ranks > columns) or np.any((ranks == 0) != (columns == 0)):
        raise ValueError('Inconsistent rank and information in fit acceptance')
    terminated = criterion in CONVERGED_REASONS
    refined = ranks[0] == ranks[1] > 0 and np.max(abs(steps[0] - steps[1])) <= resolution
    stationary = np.max(abs(steps)) <= resolution
    return dict(solver_terminated=terminated, derivative_refinement_agrees=bool(refined),
                locally_stationary=bool(stationary), accepted=bool(terminated and refined and stationary))


def assess_fit(estimator: ParameterEstimation, settings: dict) -> dict:
    """Check training residuals at two local finite-difference resolutions.

    Parameters
    ----------
    estimator : ParameterEstimation
        Native training fit with dimensionless parameters and weighted residuals.
    settings : dict
        Ordered parameter names and positive resolution replay_parameter_atol [-].

    Returns
    -------
    dict
        Termination, local rank, information and feasible displacement [-].
        Stationarity in informed directions does not imply parameter uniqueness.

    Raises
    ------
    ValueError
        Parameter identity, resolution or local derivatives are invalid.

    Notes
    -----
    A secant at the resolution and its half checks sensitivity to step size.
    Least squares gives the minimum-norm local correction even for an
    underdetermined table. Only the single bounded correction uses projection.
    """
    point = np.asarray(estimator.params_convg)  # [-]
    names = list(estimator.name_params_total)
    resolution = float(settings['replay_parameter_atol'])  # [-]
    if list(settings['parameter_names']) != names or point.shape != (len(names),):
        expected = names[0]+' alone' if len(names) == 1 else str(names)
        raise ValueError(f'Fit requires {expected} in estimator order')
    if not np.isfinite(resolution) or resolution <= 0.:
        raise ValueError('Parameter resolution must be finite and positive')
    lower, upper = -np.inf, np.inf  # [-], unconstrained log rates
    if len(names) == 1:
        # Intersect declared limits on direct scalar bindings across the training runs.
        for kwargs in estimator.kwargs_fun:
            case = kwargs['case']
            domain = (case.get('rate_provider') or {}).get('validity_domain', {})
            for rule in case['model']['kinetics']['rule_graph']:
                if rule['expression'] == {'parameter': names[0]} and rule['identifier'] in domain:
                    low, high = domain[rule['identifier']]  # [-]
                    lower, upper = max(lower, low), min(upper, high)  # [-]
    trial = deepcopy(estimator)
    residual = np.asarray(trial.get_objective(point, True))  # [-]
    if not np.isfinite(residual).all():
        raise ValueError('Nonfinite training residuals')
    displacements, information, ranks = [], [], []  # [-], rank counts informed directions
    for step in (resolution, resolution / 2.):
        columns = []  # [-], standardized residual derivatives in parameter order
        for index, value in enumerate(point):
            left, right = point.copy(), point.copy()  # [-]
            left[index] = max(lower, value - step)
            right[index] = min(upper, value + step)
            if right[index] <= left[index]:
                raise ValueError('No representable local parameter interval')
            change = trial.get_objective(right, True) - trial.get_objective(left, True)  # [-]
            columns.append(change / (right[index] - left[index]))
        jacobian = np.column_stack(columns)  # [-], residuals by parameters
        if not np.isfinite(jacobian).all():
            raise ValueError('Nonfinite local sensitivity')
        delta, _, rank, _ = np.linalg.lstsq(jacobian, -residual, rcond=None)  # [-]
        ranks.append(int(rank))
        displacement = np.clip(point + delta, lower, upper) - point  # [-], diagnostic only
        displacements.append(displacement)
        information.append(np.sum(jacobian**2, axis=0))  # [-], diagonal of J.T @ J
    evidence = dict(parameter_resolution=resolution, local_rank=ranks,
                    scope='Local stationarity in informed directions, not parameter recovery')
    for key, values in [('feasible_displacements', displacements), ('local_information', information)]:
        array = np.asarray(values)  # [-], resolution by parameter
        evidence[key] = (array[:, 0] if len(names) == 1 else array).tolist()
    evidence.update(fit_decision(estimator.info_opt['stop_criterion'], evidence, settings))
    return evidence


def prediction_rows(experiments: dict, splits: dict, parameters,
                    neutral_parameters=None) -> list:
    """Evaluate observations at accepted parameters without fitting held-out data.

    Parameters
    ----------
    experiments : dict
        Configured experiments, with possibly distinct per-field grids [s].
    splits : dict
        Experiment membership.
    parameters : array_like
        Dimensionless parameter vector [-], shape (n_parameters,).
    neutral_parameters : array_like, optional
        Declared baseline vector [-], same shape; defaults to zeros for the
        original neutral-correction workflow.

    Returns
    -------
    list of dict
        Named experiment/field rows: time [s], observed, fitted, neutral and
        residual [g/L], residual scale [g/L], standardized residual [-].
    """
    baseline = np.zeros_like(parameters) if neutral_parameters is None else neutral_parameters  # [-]
    rows = []
    for name, experiment in experiments.items():
        fields = tuple(experiment.kwargs['declaration']['fields'])
        for field, measurement in experiment.measurements.items():
            column = fields.index(field)
            fitted = simulate_measurements(parameters, measurement.x, **experiment.kwargs)[:, column]  # [g/L]
            neutral = simulate_measurements(baseline, measurement.x, **experiment.kwargs)[:, column]  # [g/L]
            for index, time_s in enumerate(measurement.x):
                residual = fitted[index] - measurement.values[index]  # [g/L]
                rows.append(dict(experiment=name, split=splits[name], field=field,
                    time_s=float(time_s), observed_g_l=float(measurement.values[index]),
                    predicted_g_l=float(fitted[index]), neutral_g_l=float(neutral[index]),
                    residual_g_l=float(residual), residual_scale_g_l=float(measurement.uncertainty[index]),
                    standardized_residual=float(residual/measurement.uncertainty[index])))
    return rows


def prediction_metrics(rows: list) -> dict:
    """Summarize the saved fit and held-out rows separately.

    Parameters
    ----------
    rows : list of dict
        Prediction rows with concentrations and scales [g/L] and standardized residuals [-].

    Returns
    -------
    dict
        Counts, RMSE [g/L] and fitted and neutral weighted sums of squares [-] by split.
    """
    metrics = {}
    for split in ('fit', 'validation'):
        selected = [row for row in rows if row['split'] == split]
        residuals = np.array([row['residual_g_l'] for row in selected])  # [g/L]
        metrics[split] = dict(count=len(selected), rmse_g_l=float(np.sqrt(np.mean(residuals**2))),
            weighted_sse=float(sum(row['standardized_residual']**2 for row in selected)),
            neutral_weighted_sse=float(sum(((row['neutral_g_l']-row['observed_g_l'])/row['residual_scale_g_l'])**2 for row in selected)))
    return metrics


def source_evidence() -> dict:
    """Capture actual code revision, dirty state, versions and source checksums.

    Returns
    -------
    dict
        Model-code identifiers and checksums. Git absence is recorded explicitly;
        the caller never fabricates a clean revision or an upstream acceptance.
    """
    root = Path(PharmaPy.__file__).resolve().parent
    try:
        revision = subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'],
                                  capture_output=True, text=True, check=False)
        status = subprocess.run(['git', '-C', str(HERE), 'status', '--porcelain'],
                                capture_output=True, text=True, check=False)
    except FileNotFoundError:
        revision, status = None, None  # Git is absent; source hashes remain available.

    return dict(structural_baseline=BASELINE_REVISION,
        revision=(revision.stdout.strip() if revision is not None and revision.returncode == 0 else None),
        dirty=(bool(status.stdout) if status is not None and status.returncode == 0 else None),
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        package_source_sha256=file_checksums(root, '*.py'),
        example_source_sha256={path.name: digest(path) for path in
            (Path(__file__), HERE/'generate_synthetic.py', HERE/'run_benchmarks.py')})


# Orchestrate existing inputs, generation, estimation and evidence outputs.
def run_workflow(output: Path, *, settings: Optional[dict] = None,
                 design: Optional[dict] = None, configuration: Optional[dict] = None,
                 thermo_path: Optional[Path] = None) -> dict:
    """Generate, fit, validate and save this one reproducible example.

    Parameters
    ----------
    output : Path
        New or empty destination. All generated artifacts stay outside source.
    settings : dict, optional
        Estimation-section override, with parameters [-] and observations [g/L].
    design : dict, optional
        Generator design override, chiefly for short qualifications.
    configuration : dict, optional
        Unified process/design/estimation/verification declaration. Explicit
        settings and design override their respective sections; inputs are copied.
    thermo_path : Path, optional
        Native property database; defaults to this example's inputs/thermo.json.

    Returns
    -------
    dict
        Example verification report with fit status, parameters [-], absolute
        parameter covariance [-], errors [g/L], input hashes and replay settings.
        A native training-only CalibrationRecord is saved alongside this report.

    Raises
    ------
    FileExistsError
        Destination is nonempty; prior scientific evidence is never overwritten.
    ValueError, RuntimeError
        Input validation, parameter domain, reference or native integration fails.
    """
    output = new_output(output)
    configuration = load_configuration(configuration)
    if settings is not None:
        configuration['estimation'] = deepcopy(settings)
    if design is not None:
        configuration['design'] = deepcopy(design)
    settings = configuration['estimation']
    thermo_path = HERE/'inputs/thermo.json' if thermo_path is None else Path(thermo_path)
    manifest = generate(output/'data', truth_theta=settings['truth_theta'], configuration=configuration)
    (output/'inputs').mkdir()
    hybrid = configuration['process']
    volume = hybrid['operation']['initial_volume']  # [declared volume unit]
    volume_l = BioreactorUnitConverter.convert(volume['value'], volume['unit'], 'L')  # [L]
    for entry in manifest['design']['experiments']:
        model = deepcopy(hybrid)
        model['recipes']['continuous'][0]['volume_flow'] = {'value': entry['dilution_h_inv']*volume_l, 'unit': 'L/h'}  # [L/h], Q=D*V
        model['operation']['runtime'] = {'value': manifest['design']['sample_times_h'][-1], 'unit': 'h'}  # [h], observed window
        (output/'inputs'/f"{entry['name']}.json").write_text(json.dumps(model, indent=2, allow_nan=False)+'\n')
    (output/'inputs/thermo.json').write_bytes(thermo_path.read_bytes())
    (output/'inputs/calibration.json').write_text(json.dumps(settings, indent=2, allow_nan=False)+'\n')
    experiments, splits, _ = prepare_experiments(output, settings)
    estimator = fit_experiments(experiments, splits, settings)
    fitted = estimator.params_convg  # [-]
    rows = prediction_rows(experiments, splits, fitted)
    write_rows(output/'predictions.csv', list(rows[0]), rows)
    layout = estimator.get_residual_layout()
    layout['weighted_residual'] = estimator.info_opt['fun']  # [-]
    layout.to_csv(output/'fit-residual-layout.csv', index=False)
    acceptance = assess_fit(estimator, settings)
    for name, experiment in experiments.items():
        model = deepcopy(experiment.kwargs['case'])
        model['parameters']['corrections']['theta'] = float(fitted[0])  # [-]
        fitted_json = json.dumps(model, indent=2, allow_nan=False)+'\n'
        (output/'inputs'/f'{name}-fitted.json').write_text(fitted_json)
        if acceptance['accepted']:
            folder = output/'fitted'/name
            folder.mkdir(parents=True)
            (folder/'mechanism.json').write_text(fitted_json)
            (folder/'thermo.json').write_bytes((output/'inputs/thermo.json').read_bytes())
    evidence = source_evidence()
    training = {name: experiments[name] for name in estimator.experim_names}
    source = DataSource('Doyle synthetic observations', 'synthetic', 'public',
        uri=f"data/{settings['noise_label']}.csv",
        sha256=digest(output/'data'/f"{settings['noise_label']}.csv"),
        description='Generated concentrations; only the declared realization and training experiments are fitted.')
    record = CalibrationRecord.from_estimation(estimator, training,
        case='Doyle synthetic kinetics correction',
        parameter_units=settings['parameter_units'], covariance_include_mse=False,
        model=ModelRevision('PharmaPy.Bioreactors.simulate_measurements',
            revision=evidence['revision'],
            description=f"Source checksums and dirty={evidence['dirty']} are retained in fit-report.json."),
        sources=[source], transformations=[Transformation(
            'Select one realization and training experiments; convert hours to seconds; retain concentration units.',
            source=source.name, parameters=dict(realization=settings['realization'],
                experiments=list(training), seconds_per_hour=HOUR_S,  # [s/h]
                zero_noise_numerical_scale_g_l=settings['zero_noise_scale_g_l']))],  # [g/L], numerical
        model_solver={name: deepcopy(experiment.kwargs['case']['operation'])
                      for name, experiment in training.items()},
        description='Synthetic single-parameter demonstration; covariance is linearized, not empirical confidence.')
    record.save(output/'calibration-record.json')
    report = dict(description='Doyle numerical verification accompanying the native CalibrationRecord',
        converged=acceptance['accepted'], fit_acceptance=acceptance,
        stop_criterion=estimator.info_opt['stop_criterion'],
        optimizer_counters={key: int(estimator.info_opt[key]) for key in ('num_iter', 'num_fun_eval')},
        fitted_parameters=dict(zip(settings['parameter_names'], fitted.tolist())),
        parameter_units=settings['parameter_units'],
        covariance=estimator.get_covariance(include_mse=False).tolist(),
        covariance_include_mse=False,
        covariance_meaning=('linearized, known synthetic absolute uncertainties; not empirical confidence'
            if manifest['design']['noise_fractions'][settings['noise_label']] else
            'inverse information with numerical scales; not statistical uncertainty'),
        fitted_experiments=list(estimator.experim_names), heldout_experiments=[name for name in splits if splits[name] == 'validation'],
        field_order=list(settings['observation_declaration']['fields']), metrics=prediction_metrics(rows),
        model=evidence,
        sha256=file_checksums(output))
    (output/'fit-report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def replay(output: Path, *, refit: bool = False) -> dict:
    """Reload native assets, reproduce predictions, and optionally rerun the fit.

    Parameters
    ----------
    output : Path
        Saved workflow directory; may be relocated before replay.
    refit : bool, optional
        Refit from the saved seed and options. Check the parameter, local
        displacements and inverse sensitivity norms against the parameter budget [-].

    Returns
    -------
    dict
        Prediction discrepancy [g/L], parameter discrepancy [-] if refitted,
        and the original convergence status. Source assets remain unchanged.

    Raises
    ------
    ValueError
        Assets, identities, optimizer outcome, residuals, metrics, predictions or refit disagree.

    Notes
    -----
    Refitting reuses the native record's estimation and optimizer settings.
    After asset verification, only the thermo file path is rebound to the
    relocated directory; measurements and model configuration are preserved.
    """
    output = Path(output)
    report = json.loads((output/'fit-report.json').read_text())
    checksums = portable_checksums(report.get('sha256', {}))
    if 'data/manifest.json' not in checksums:
        raise ValueError('Workflow checksum inventory is incomplete')
    for name, checksum in checksums.items():
        path = output/name
        if not path.is_file() or digest(path) != checksum:
            raise ValueError(f'workflow asset checksum mismatch: {name}')
    manifest = json.loads((output/'data/manifest.json').read_text())
    if not workflow_assets(manifest['design'], fitted=report['fit_acceptance']['accepted']) <= checksums.keys():
        raise ValueError('Workflow checksum inventory is incomplete')
    current = source_evidence()
    for key in ('package_source_sha256', 'example_source_sha256'):
        if current[key] != portable_checksums(report['model'][key]):
            raise ValueError('model source changed since fitting; replay requires the recorded code')
    settings = json.loads((output/'inputs/calibration.json').read_text())
    record = CalibrationRecord.load(output/'calibration-record.json')
    experiments, splits, _ = prepare_experiments(output, settings)
    outcome = record.solver.outcome
    counters = {key: outcome[key] for key in ('num_iter', 'num_fun_eval')}
    if report.get('stop_criterion') != outcome['stop_criterion'] or report.get('optimizer_counters') != counters:
        raise ValueError('Report and native optimizer outcome disagree')
    acceptance = report['fit_acceptance']
    decision = fit_decision(report['stop_criterion'], acceptance, settings)
    if (any(acceptance.get(key) is not value for key, value in decision.items())
            or report['converged'] is not decision['accepted']):
        raise ValueError('Inconsistent workflow convergence and fit acceptance')
    training = [name for name in splits if splits[name] == 'fit']
    heldout = [name for name in splits if splits[name] == 'validation']
    if (list(report['fitted_parameters']) != settings['parameter_names']
            or [item.name for item in record.parameters] != settings['parameter_names']
            or [item.units for item in record.parameters] != settings['parameter_units']
            or report['parameter_units'] != settings['parameter_units']
            or report['field_order'] != list(settings['observation_declaration']['fields'])
            or list(record.experiments) != training or report['fitted_experiments'] != training
            or report['heldout_experiments'] != heldout):
        raise ValueError('Native record and report identities disagree')
    if (not np.array_equal(record.covariance, report['covariance'])
            or record.covariance_include_mse != report['covariance_include_mse']):
        raise ValueError('Native record and report covariance disagree')
    fitted = np.array([report['fitted_parameters'][name] for name in settings['parameter_names']])  # [-]
    if not np.array_equal(fitted, record.fitted_values):
        raise ValueError('verification report and native record parameter values disagree')
    actual = prediction_rows(experiments, splits, fitted)
    with (output/'predictions.csv').open(newline='') as stream:
        stored = list(csv.DictReader(stream))
    if len(actual) != len(stored):
        raise ValueError('replay prediction row count differs')
    discrepancy = 0.  # [g/L]
    for expected, observed in zip(stored, actual):
        if any(str(expected[key]) != str(observed[key]) for key in ('experiment', 'split', 'field')) or float(expected['time_s']) != observed['time_s']:
            raise ValueError('replay prediction identity/order differs')
        for key in ('observed_g_l', 'residual_scale_g_l', 'predicted_g_l', 'neutral_g_l',
                    'residual_g_l', 'standardized_residual'):
            expected[key] = float(expected[key])  # [g/L] except standardized residual [-]
            if not isfinite(expected[key]):
                raise ValueError('stored predictions must be finite')
        if any(expected[key] != observed[key] for key in ('observed_g_l', 'residual_scale_g_l')):
            raise ValueError('Replay observations or residual scales differ')
        # CSV round-trips the saved floats. Only the fresh solve needs a tolerance.
        residual = expected['predicted_g_l'] - expected['observed_g_l']  # [g/L]
        if (expected['residual_g_l'] != residual
                or expected['standardized_residual'] != residual / expected['residual_scale_g_l']):
            raise ValueError('Saved residuals disagree with predictions')
        for key in ('predicted_g_l', 'neutral_g_l'):
            discrepancy = max(discrepancy, abs(expected[key] - observed[key]))  # [g/L]
    if discrepancy > settings['replay_prediction_atol_g_l']:
        raise ValueError('replayed predictions exceed the declared concentration budget')
    if report.get('metrics') != prediction_metrics(stored):
        raise ValueError('Reported metrics disagree with saved predictions')
    result = dict(converged=report['converged'], prediction_max_abs_g_l=discrepancy)
    if refit:
        inputs = record.estimation_inputs()
        # Rebind the one file-backed collaborator after its saved checksum was verified.
        for name, experiment in inputs['x_data'].items():
            kwargs = dict(experiment.kwargs)
            kwargs['thermo_path'] = str((output/'inputs/thermo.json').resolve())
            inputs['x_data'][name] = Experiment(experiment.measurements,
                args=experiment.args, kwargs=kwargs, name=experiment.name,
                author=experiment.author, date=experiment.date)
        estimator = ParameterEstimation(simulate_measurements, **inputs)
        estimator.optimize_fn(**record.optimizer_inputs(), verbose=False)
        record.check_rerun(estimator, rtol=0., atol=settings['replay_parameter_atol'])
        difference = np.abs(estimator.params_convg-fitted)  # [-]
        repeated = assess_fit(estimator, settings)
        budget = settings['replay_parameter_atol']  # [-]
        if not repeated['accepted'] or not decision['accepted'] or np.any(difference > budget):
            raise ValueError('refit does not reproduce a converged recorded parameter')
        # Scalar standardized residuals give a local parameter scale 1/sqrt(J.T @ J).
        # Compare both diagnostics in parameter units with the declared replay budget.
        for key in ('feasible_displacements', 'local_information'):
            saved = np.asarray(acceptance[key])  # [-]
            refitted = np.asarray(repeated[key])  # [-]
            if key == 'local_information':
                saved, refitted = 1. / np.sqrt(saved), 1. / np.sqrt(refitted)  # [-]
            if np.any(abs(saved - refitted) > budget):
                raise ValueError(f'refit disagrees with recorded {key}')
        result['parameter_max_abs'] = float(np.max(difference))  # [-]
    return result


def main() -> None:
    """Run or replay the native workflow from either supported launch directory.

    Notes
    -----
    ``--input`` selects a benchmark beside inputs/ or an earlier embedded study.
    ``--settings`` and ``--design`` remain optional section overrides.
    Replay always uses saved inputs. Nonconvergence is reported with exit code 2;
    input/solver errors propagate and never become successful fits.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'outputs/calibration')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--settings', type=Path)
    parser.add_argument('--design', type=Path)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--refit', action='store_true')
    arguments = parser.parse_args()
    if arguments.refit and not arguments.replay:
        parser.error('--refit requires --replay')
    if arguments.replay and any(value is not None for value in
                                (arguments.input, arguments.settings, arguments.design)):
        parser.error('replay uses saved settings/design; do not supply replacements')
    configuration, thermo_path = (None, None) if arguments.input is None else read_study(arguments.input)
    settings = None if arguments.settings is None else json.loads(arguments.settings.read_text())
    design = None if arguments.design is None else json.loads(arguments.design.read_text())
    result = (replay(arguments.output, refit=arguments.refit) if arguments.replay
              else run_workflow(arguments.output, settings=settings, design=design,
                                configuration=configuration, thermo_path=thermo_path))
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result['converged']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
