"""Run one synthetic direct-kinetics example through the native reactor."""

import argparse
import json
from pathlib import Path

from PharmaPy.Bioreactors import build_bioreactor


# Keep configuration in the existing process and thermodynamic JSON files.
def run(path: Path):
    """Build and solve a declared synthetic process.

    Parameters
    ----------
    path : Path
        Canonical process JSON; thermo.json is in the same directory.

    Returns
    -------
    tuple
        Native histories with time [s], species mass [kg] and volume [m3].
    """
    document = json.loads(path.read_text())
    assembly = build_bioreactor(document, thermo_path=path.with_name('thermo.json'))
    return assembly.solve()


# Command-line orchestration follows the reusable public-path example.
def main():
    """Run the selected example and print its final native material state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    histories = run(parser.parse_args().input)
    final = histories[-1]
    print('time [s]:', final.time[-1])
    print('species masses [kg]:', final.mass_j_liquid0[-1])
    print('volume [m3]:', final.vessel_vol[-1])


if __name__ == '__main__':
    main()
