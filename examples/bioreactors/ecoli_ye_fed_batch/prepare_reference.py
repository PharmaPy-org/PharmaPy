"""Prepare optional private reference files from an authorized TU Berlin checkout."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from operator import itemgetter
from pathlib import Path
import subprocess


EXAMPLE = Path(__file__).resolve().parent


# Identity checks cover the original inputs and the extracted records.
def checked(data: bytes, expected: str, name: str) -> bytes:
    """Verify file identity before using the contents.

    Parameters
    ----------
    data : bytes
        File contents.
    expected : str
        SHA-256 digest from the manifest.
    name : str
        File name for diagnostics.

    Returns
    -------
    bytes
        Unchanged contents.

    Raises
    ------
    ValueError
        The digest differs from the pinned file.
    """
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch for {name}')
    return data


# Use the same stock, base and sample definitions as the nominal workbook.
def source_recipe(model: dict, channels: dict) -> list:
    """Convert the nominal glucose profile and recorded liquid operations to events.

    Parameters
    ----------
    model : dict
        Example configuration with stock concentration [g/L].
    channels : dict
        Profile [g/h], base and samples [L], indexed by time [h].

    Returns
    -------
    list
        Ordered events [h, L, L/h]. A simultaneous flow change precedes sampling.

    Raises
    ------
    ValueError
        An operating channel has unpaired time and value arrays.
    """
    run = model['operation']['recipe']['name']
    templates = {event['event_type']: event for event in model['recipes'][run]}
    events = []
    # Logged Feed measures the same pump. Induction is outside the pre-induction solve.
    for channel, kind in [('Profile', 'flow'), ('Base', 'feed'), ('Sample', 'sample')]:
        series = channels[channel]
        if len(series['times']) != len(series['vals']):
            raise ValueError(f'Unpaired times and values for {channel}')
        for time, value in zip(series['times'], series['vals']):
            if kind != 'flow' and value == 0:
                continue
            event = deepcopy(templates[kind])
            event['time'] = time  # [h]
            if kind == 'flow':
                stock = event['concentrations']['values']['glucose']  # [g/L]
                event['volume_flow']['value'] = value / stock  # [L/h]
            else:
                event['volume']['value'] = value  # [L]
            events.append(event)
    return sorted(events, key=itemgetter('time'))


# Preserve the processed biomass conversion and the sampling order.
def prepare(checkout: Path, example: Path = EXAMPLE) -> None:
    """Verify the checkout and rebuild the reference records and input pairs.

    Parameters
    ----------
    checkout : Path
        Local Git checkout at the manifest revision.
    example : Path
        Example directory containing the nominal inputs and reference manifest.

    Raises
    ------
    ValueError
        Revision or file contents differ from the pinned inputs or outputs.
    FileExistsError
        A different local file occupies an output path.
    FileNotFoundError
        A required source file is missing.
    subprocess.CalledProcessError
        The checkout has no readable Git revision.
    """
    folder = example / 'reference'
    manifest = json.loads((folder / 'provenance.json').read_bytes())
    source = manifest['processed_source']
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=checkout, text=True).strip()
    if revision != source['revision']:
        raise ValueError(f"Expected TU Berlin revision {source['revision']}")
    workbook = manifest['workbook']
    checked((checkout / workbook['path']).read_bytes(), workbook['sha256'], workbook['path'])
    data = (checkout / source['path']).read_bytes()
    runs = json.loads(checked(data, source['sha256'], source['path']))
    operations = dict(source=source, raw_workbook=manifest['workbook'], experiments={})
    oxygen = dict(source=source, **manifest['oxygen_metadata'], experiments={})
    records = {'operating_records.json': operations, 'oxygen_observations.json': oxygen}
    hashes = manifest['reference_sha256'].copy()
    outputs = {}
    for run, info in manifest['experiments'].items():
        experiment = runs[info['source_experiment']]
        variables = experiment['variables']
        channels = {key: {field: experiment['inputs'][key][field]
                          for field in ('times', 'vals', 'description', 'ilabname')}
                    for key in manifest['operating_channels']}
        operations['experiments'][run] = channels
        oxygen['experiments'][run] = dict(time_h=variables['DOTm']['times'],
                                          percent_air_saturation=variables['DOTm']['vals'])
        measurements = {name: dict(time_h=variables[key]['times'], g_l=variables[key]['vals'])
                        for name, key in manifest['fields'].items()}  # [h], [g/L]
        records[f'{run}.json'] = dict(source=source['repository'], measurements=measurements)
        hashes[f'{run}.json'] = info['reference_sha256']

        inputs = example / 'direct/inputs' / run
        model = json.loads((inputs / 'mechanism.json').read_bytes())
        thermo_name = f'inputs/{run}/thermo.json'
        # Git may check out the same tracked JSON with CRLF on Windows.
        thermo = (inputs / 'thermo.json').read_text(encoding='utf-8').encode('utf-8')
        outputs[thermo_name] = checked(thermo, manifest['thermo_sha256'], thermo_name)
        species = json.loads(thermo)
        volume = model['operation']['initial_volume']['value']  # [L]
        for name, series in measurements.items():
            mass = series['g_l'][0] * volume  # [g], initial observation
            model['state']['species']['amounts'][name] = mass / species[name]['mw']  # [mol]
        model['recipes'][run] = source_recipe(model, channels)
        name = f'inputs/{run}/mechanism.json'
        records[name] = model
        hashes[name] = info['mechanism_sha256']

        # Both models replay the same source inventory and schedule.
        inputs = example / 'reconciliation/inputs' / run
        culture = json.loads((inputs / 'mechanism.json').read_bytes())
        culture['recipes'] = model['recipes']
        culture['state']['species'] = model['state']['species']
        culture['state']['biomass_kg'] = measurements['biomass']['g_l'][0] * volume / 1000.  # [kg]
        prefix = f'inputs/reconciliation/{run}'
        outputs[f'{prefix}/thermo.json'] = outputs[thermo_name]
        outputs[f'{prefix}/mechanism.json'] = (json.dumps(culture, indent=2, allow_nan=False) + '\n').encode()

    # Validate every output before creating files. Repeated runs preserve local edits.
    for name, record in records.items():
        encoded = (json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
        outputs[name] = checked(encoded, hashes[name], name)
    for name, data in outputs.items():
        path = folder / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f'Refusing to overwrite {path}')
    for name, data in outputs.items():
        path = folder / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path, help='Local TU Berlin repository')
    prepare(parser.parse_args().checkout)
