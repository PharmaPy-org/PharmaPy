"""Run explicit feed/initial-biomass scenarios and conditional oxygen diagnostics.

All scenarios retain the nominal event times and calibrated kinetics. Stock
densities are cited, rounded water/glucose reference scenarios at 20 degC.
The 10% biomass perturbation is a local sensitivity design, not an uncertainty
interval. A cited freshwater saturation reference converts demand into required kLa;
vessel capability is not assumed.
"""

import argparse
import csv
import hashlib
import platform
from pathlib import Path
from copy import deepcopy
import json

import matplotlib.pyplot as plt
import numpy as np

from PharmaPy.Bioreactors import build_bioreactor


EXAMPLE = Path(__file__).resolve().parent
SPECIES = ('biomass', 'glucose', 'acetate', 'fraction_a', 'fraction_b')

# Read existing source inputs and preserve output precision.
def read_json(path: Path) -> dict:
    """Read a JSON source document.

    Parameters
    ----------
    path : Path
        Existing document.

    Returns
    -------
    dict
        Source data with its declared physical units.
    """
    return json.loads(path.read_text())


def save_table(path: Path, names, values) -> None:
    """Save aligned numerical evidence as CSV.

    Parameters
    ----------
    path : Path
        Destination.
    names : sequence of str
        Column names including quantity units.
    values : iterable
        Rows in the named units and order.
    """
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows(values)


# Derive alternative flows from recorded solution mass without changing timing.
def feed_scenario(config: dict, solution_mass: float, mass_fraction: float, density: float) -> dict:
    """Rescale the single glucose inlet while retaining its nominal schedule.

    Parameters
    ----------
    config : dict
        Source example configuration, with time [h], flows [L/h], composition [g/L].
    solution_mass : float
        Total recorded glucose-stock solution [g].
    mass_fraction : float
        Stock glucose mass fraction [-].
    density : float
        Assumed stock density [kg/L].

    Returns
    -------
    dict
        Explicit scenario differing only in continuous feed declarations.

    Raises
    ------
    ValueError
        Stock values or expected example units are invalid.
    """
    if not (np.isfinite([solution_mass, mass_fraction, density]).all()
            and solution_mass > 0 and 0 < mass_fraction <= 1 and density > 0):
        raise ValueError('Stock mass/density must be positive and fraction must lie in (0, 1]')
    scenario = deepcopy(config)
    operation = scenario['operation']
    if operation['runtime']['unit'] != 'h' or operation['recipe']['time_unit'] != 'h':
        raise ValueError('This source scenario requires declared hours')
    flows = [event for event in scenario['recipes'][operation['recipe']['name']]
             if event['event_type'] == 'flow']
    total_volume = 0.  # [L]; integrate the exact piecewise-constant nominal schedule.
    for index, event in enumerate(flows):
        if (event['volume_flow']['unit'] != 'L/h' or event['concentrations']['unit'] != 'g/L'
                or set(event['concentrations']['values']) != {'glucose'}):
            raise ValueError('Expected the documented single glucose inlet')
        end = flows[index+1]['time'] if index+1 < len(flows) else operation['runtime']['value']  # [h].
        total_volume += event['volume_flow']['value']*(end-event['time'])
    target_volume = solution_mass/(1000*density)  # [L]; 1000 g/kg.
    for event in flows:
        event['volume_flow']['value'] *= target_volume/total_volume
        event['density'] = {'unit': 'kg/L', 'value': density}
        event['concentrations']['values']['glucose'] = mass_fraction*1000*density  # [g/L].
    return scenario


def solve_rows(config: dict, times: np.ndarray, *, thermo_path: Path, include_accepted: bool = False) -> np.ndarray:
    """Return native accepted states at requested reporting coordinates.

    Parameters
    ----------
    config : dict
        Explicit source/scenario inputs.
    times : ndarray
        Reporting times [h].
    thermo_path : Path
        Property file paired with the run configuration.
    include_accepted : bool, optional
        Append accepted-flux oxygen demand [g/(L h)] for reconciled inputs.

    Returns
    -------
    ndarray
        Time [h], five concentrations [g/L], volume [L], specific oxygen
        demand [g/(gDW h)] and volumetric demand [g/(L h)], retaining event sides.
        Shape (n, 9); with include_accepted, shape (n, 10), with accepted
        demand [g/(L h)] in the last column.
    """
    assembly = build_bioreactor(config, thermo_path=thermo_path)
    histories = assembly.solve(report_times=np.asarray(times)*3600, verbose=False)  # [s]; 3600 s/h.
    indices = [assembly.phase.name_species.index(name) for name in SPECIES]
    rows = []
    for result in histories:
        volume = np.asarray(result.vessel_vol).reshape(-1)  # [m3].
        concentrations = result.mass_j_liquid0[:, indices]/volume[:, None]  # [kg/m3] = [g/L].
        columns = [result.time/3600, concentrations, volume*1000,
                   result.specific_oxygen_uptake_liquid0.reshape(-1),
                   result.oxygen_uptake_liquid0.reshape(-1)]  # [h], [g/L], [L], [g/(gDW h)], [g/(L h)]
        if include_accepted:
            columns.append(result.accepted_oxygen_uptake_liquid0.reshape(-1))  # [g/(L h)]
        rows.extend(np.column_stack(columns))
    return np.asarray(rows)


def at_times(rows: np.ndarray, times) -> np.ndarray:
    """Select exact reporting coordinates with explicit post-event convention.

    Parameters
    ----------
    rows : ndarray
        Accepted states with time [h] in column zero.
    times : array_like
        Requested coordinates [h].

    Returns
    -------
    ndarray
        Selected rows, with the same units and ordering as input.
    """
    lookup = {float(row[0]): row for row in rows}
    # Match the solve/report conversion exactly; its floating-point round trip
    # can differ from the original hours. Do not interpolate or merge times.
    native_times_s = np.asarray(times)*3600  # [s]; exact 3600 s/h.
    reported_times_h = native_times_s/3600  # [h]; same conversion as solve_rows.
    return np.array([lookup[float(time)] for time in reported_times_h])


# Compute a conditional transfer product without assuming oxygen solubility.
def oxygen_transfer(rows: np.ndarray, times, percent_air_saturation
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align reported demand and measured DOT, then calculate kLa times Cstar.

    Parameters
    ----------
    rows : ndarray
        Native report rows with time [h] first and oxygen demand [g O2/(L h)]
        last. Duplicate event coordinates retain their original side order.
    times : array_like
        Nonempty, finite observation times [h], shape (n,). Each must exist in
        rows; repeated or reordered requests preserve their identity.
    percent_air_saturation : array_like
        Measured DOT [% air saturation], shape (n,). Nonfinite, negative and
        at/above-100% readings remain present but have no valid driving force.

    Returns
    -------
    tuple of ndarray
        DOT fraction [-], post-event demand [g O2/(L h)], valid-driving-force
        flags and kLa*Cstar [g O2/(L h)], each shape (n,). Invalid products are
        NaN without clipping observations or substituting a concentration.

    Raises
    ------
    ValueError
        Observation arrays are empty, misaligned, not one-dimensional, or
        contain nonfinite times.
    KeyError
        A requested time has no exact native report; no interpolation is used.

    Notes
    -----
    OUR = kLa*Cstar*(1-DOT/100) assumes quasi-steady oxygen, a matching sensor
    saturation basis, and negligible liquid oxygen feed/withdrawal terms.
    It is not an absolute kLa or a proof that oxygen is nonlimiting.
    """
    times = np.asarray(times, dtype=float)  # [h].
    percent = np.asarray(percent_air_saturation, dtype=float)  # [% air saturation].
    if (times.ndim != 1 or percent.shape != times.shape or times.size == 0
            or not np.isfinite(times).all()):
        raise ValueError('Oxygen observations require nonempty aligned one-dimensional arrays and finite times')
    fraction = percent/100  # [-]; exact 100 percent per fraction.
    demand = at_times(rows, times)[:, -1]  # [g O2/(L h)]; exact coordinates, post-event convention.
    valid = np.isfinite(fraction) & (fraction >= 0) & (fraction < 1)
    product = np.full_like(demand, np.nan)  # [g O2/(L h)]; undefined driving forces remain explicit.
    product[valid] = demand[valid]/(1-fraction[valid])
    return fraction, demand, valid, product


def measured_points(reference: dict, species: str):
    """Separate documented observations from the source's seeded biomass point.

    Parameters
    ----------
    reference : dict
        Unmodified source record with times [h] and concentrations [g/L].
    species : str
        Named observation field.

    Returns
    -------
    tuple of ndarray
        Measured times [h] and values [g/L]. The source's time-zero biomass
        entry is an initial assumption, not an independent measurement. Its
        exclusion is declared in the output manifest; raw records are retained.
    """
    record = reference['measurements'][species]
    times = np.asarray(record['time_h'])  # [h].
    values = np.asarray(record['g_l'])  # [g/L].
    observed = times != 0 if species == 'biomass' else np.ones(len(times), dtype=bool)
    return times[observed], values[observed]


# Keep the nominal case, feed alternatives and biomass sensitivities separate.
def main() -> None:
    """Save scenario inputs, envelopes, measurement scores and oxygen evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXAMPLE/'outputs/applicability')
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    assumptions = read_json(EXAMPLE/'reference/provenance.json')['scenario_assumptions']
    processing = assumptions['logged_feed_processing_density']
    perturbation = assumptions['initial_biomass_factor']
    if processing['unit'] != 'g/L' or perturbation['unit'] != '-':
        raise ValueError('Scenario processing density and sensitivity factor have incompatible units')
    processing_density = processing['value']  # [g/L]; source record processing factor, not physical density.
    stock_60 = assumptions['stock_60_percent']
    stock_600 = assumptions['stock_600_g_l']
    biomass_factor = perturbation['value']  # [-]; declared local sensitivity design.
    if not np.isfinite(biomass_factor) or biomass_factor <= 1:
        raise ValueError('The symmetric biomass perturbation factor must be finite and greater than one')
    records = read_json(EXAMPLE/'reference/operating_records.json')
    oxygen = read_json(EXAMPLE/'reference/oxygen_observations.json')
    if oxygen['unit'] != '% air saturation' or oxygen['time_unit'] != 'h':
        raise ValueError('Oxygen records must declare percent air saturation and hours')
    scores, oxygen_summary = [], {}
    for run in ('F10', 'F11'):
        folder = EXAMPLE/'reference/inputs/reconciliation'/run
        nominal = read_json(folder/'mechanism.json')
        reference = read_json(EXAMPLE/f'reference/{run}.json')
        logged_mass = sum(records['experiments'][run]['Feed']['vals'])*processing_density  # [g].
        scenarios = {'nominal': nominal,
                     'stock_60_percent': feed_scenario(nominal, logged_mass, stock_60['mass_fraction'], stock_60['density_kg_l']),
                     'stock_600_g_l': feed_scenario(nominal, logged_mass, stock_600['concentration_g_l']/(1000*stock_600['density_kg_l']), stock_600['density_kg_l'])}
        for label, factor in (('biomass_lower', 1/biomass_factor), ('biomass_upper', biomass_factor)):
            scenario = deepcopy(nominal)
            scenario['state']['species']['amounts']['biomass'] *= factor  # [mol]; source bookkeeping species.
            scenario['state']['biomass_kg'] *= factor  # [kgDW]; keep auxiliary and liquid biomass consistent.
            scenarios[label] = scenario
        dot = oxygen['experiments'][run]
        dot_times = np.array(dot['time_h'])  # [h].
        in_window = (dot_times >= 0) & (dot_times <= nominal['operation']['runtime']['value'])
        observation_times = [time for values in reference['measurements'].values() for time in values['time_h']]
        assembly = build_bioreactor(nominal, thermo_path=folder/'thermo.json')
        grid = np.unique(np.concatenate((assembly.time_grid / 3600., observation_times, dot_times[in_window])))  # [h].
        solutions = {}
        for label, config in scenarios.items():
            print(f'{run}: {label}', flush=True)
            (output/f'{run}_{label}_scenario.json').write_text(json.dumps(config, indent=2)+'\n')
            rows = solve_rows(config, grid, thermo_path=folder/'thermo.json', include_accepted=True)
            save_table(output/f'{run}_{label}_applicability.csv',
                       ('time_h', *SPECIES, 'volume_l', 'specific_oxygen_g_gdw_h', 'oxygen_g_l_h', 'accepted_oxygen_g_l_h'), rows)
            solutions[label] = at_times(rows, grid)
            for species in ('biomass', 'glucose', 'acetate'):
                measured_times, measured_values = measured_points(reference, species)  # [h], [g/L].
                prediction = at_times(rows, measured_times)[:, SPECIES.index(species)+1]  # [g/L].
                error = prediction-measured_values  # [g/L].
                scores.append((run, label, species, np.sqrt(np.mean(error**2))))
        figure, axes = plt.subplots(1, 3, figsize=(13, 4))
        envelope = np.stack([solutions[name][:, 1:4] for name in ('nominal', 'stock_60_percent', 'stock_600_g_l')])  # [g/L].
        save_table(output/f'{run}_feed_envelope.csv',
                   ('time_h', 'biomass_min_g_l', 'glucose_min_g_l', 'acetate_min_g_l',
                    'biomass_max_g_l', 'glucose_max_g_l', 'acetate_max_g_l'),
                   np.column_stack((grid, envelope.min(axis=0), envelope.max(axis=0))))
        for index, (axis, species) in enumerate(zip(axes, SPECIES[:3])):
            axis.fill_between(grid, envelope[:, :, index].min(axis=0), envelope[:, :, index].max(axis=0), alpha=.3, label='Feed scenario range')
            axis.plot(grid, solutions['nominal'][:, index+1], label='Nominal')
            measured_times, measured_values = measured_points(reference, species)  # [h], [g/L].
            axis.scatter(measured_times, measured_values, s=12, color='black', label='Measurements')
            if species == 'biomass':
                axis.scatter([0.], [reference['measurements']['biomass']['g_l'][0]], marker='x',
                             color='gray', label='Source initial assumption')
            axis.set(title=species, xlabel='Time [h]', ylabel='Concentration [g/L]')
        axes[0].legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output/f'{run}_feed_scenarios.png', dpi=160)
        plt.close(figure)
        fraction, demand, valid, transfer_product = oxygen_transfer(  # [-], [g O2/(L h)], flags, [g O2/(L h)].
            solutions['nominal'][:, [0, 8]], dot_times[in_window], np.asarray(dot['percent_air_saturation'])[in_window])
        _, accepted_demand, _, accepted_product = oxygen_transfer(
            solutions['nominal'][:, [0, 9]], dot_times[in_window],
            np.asarray(dot['percent_air_saturation'])[in_window])  # [g O2/(L h)] demand and transfer product.
        water_cstar = assumptions['oxygen_water_reference']['concentration_g_l']  # [g O2/L].
        required_kla = transfer_product/water_cstar  # [1/h]; prescribed freshwater reference.
        accepted_kla = accepted_product/water_cstar  # [1/h]; same reference and observations.
        save_table(output/f'{run}_oxygen_applicability.csv',
                   ('time_h', 'measured_dot_fraction', 'kinetic_demand_g_l_h', 'positive_driving_force', 'kla_times_cstar_g_l_h', 'accepted_demand_g_l_h', 'accepted_kla_times_cstar_g_l_h',
                    'kinetic_required_kla_per_h', 'accepted_required_kla_per_h'),
                   zip(dot_times[in_window], fraction, demand, valid, transfer_product,
                       accepted_demand, accepted_product, required_kla, accepted_kla))
        minimum = int(np.argmin(fraction))
        oxygen_summary[run] = {'logged_solution_mass_g': logged_mass,
                               'minimum_measured_dot_percent': float(100*fraction[minimum]),
                               'minimum_dot_time_h': float(dot_times[in_window][minimum]),
                               'demand_at_minimum_dot_g_l_h': float(demand[minimum]),
                               'kla_times_cstar_at_minimum_dot_g_l_h': float(transfer_product[minimum]),
                               'water_reference_required_kla_per_h': float(required_kla[minimum]),
                               'accepted_demand_at_minimum_dot_g_l_h': float(accepted_demand[minimum]),
                               'accepted_water_reference_required_kla_per_h': float(accepted_kla[minimum]),
                               'outside_runtime_observations': int((~in_window).sum()),
                               'undefined_driving_force_observations': int((~valid).sum())}
    save_table(output/'scenario_rmse.csv', ('run', 'scenario', 'species', 'rmse_g_l'), scores)
    (output/'oxygen_applicability_summary.json').write_text(json.dumps(oxygen_summary, indent=2)+'\n')
    evidence_paths = [Path(__file__),
                      *sorted((EXAMPLE/'reference').glob('*.json')),
                      *sorted((EXAMPLE/'reference/inputs/reconciliation').rglob('*.json'))]
    manifest = {
        'source_sha256': {str(path.relative_to(EXAMPLE)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in evidence_paths},
        'python': platform.python_version(), 'numpy': np.__version__,
        'scenario_scope': 'Logged total mass with nominal timing; cited rounded glucose-solution densities at 20 degC, not measured stock properties.',
        'scenario_assumptions': assumptions,
        'biomass_factor': biomass_factor,
        'measurement_scope': 'Time-zero biomass is a source initial assumption; retained in raw data but excluded from measurement RMSE and labelled separately in plots.',
        'biomass_scope': 'Symmetric log perturbation for local sensitivity, not an uncertainty interval.',
        'oxygen_scope': 'Kinetic and accepted-flux quasi-steady kLa*Cstar products and required kLa at the cited freshwater reference. No vessel transfer capacity is assumed.',
        'output_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(output.iterdir()) if path.is_file() and path.name != 'scenario_manifest.json'}}
    (output/'scenario_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')



if __name__ == '__main__':
    main()
