"""Run the small synthetic reconciled culture through native PharmaPy."""
from pathlib import Path
import json

from PharmaPy.Bioreactors import build_bioreactor


# Read scientific declarations from the maintained canonical input files.
def main():
    """Solve the declared culture and print its final native inventories.

    Notes
    -----
    This synthetic example has explicitly declared population and molecular
    bases. Printed values are simulated inventories.
    No generated files are written.
    """
    inputs = Path(__file__).resolve().parent / 'inputs'
    document = json.loads((inputs / 'mechanism.json').read_text())
    assembly = build_bioreactor(document, thermo_path=inputs / 'thermo.json')
    history = assembly.solve()[-1]
    print(f"Final time: {float(history.time[-1]):.8g} s")
    for field, unit in [('viable_cells_million_liquid0', 'million cells'),
                        ('dead_cells_million_liquid0', 'million cells'),
                        ('product_g_liquid0', 'g')]:
        print(f"{field}: {float(getattr(history, field)[-1]):.8g} {unit}")


if __name__ == '__main__':
    main()
