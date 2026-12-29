"""Runtime data files ship inside the PharmaPy package.

Scope: the files PharmaPy opens at run time: the modeling-object
requirements read by ``CheckModule``, the nitrogen properties that
``Evaporator(include_nitrogen=True)`` merges into its phases, and the
UNIFAC-Dortmund tables that ``ThermoPhysicalManager`` reads at construction
when a database declares ``unifac_groups``. A wheel carries only the
package and the files its ``[tool.setuptools.package-data]`` patterns
select, so each file must live under ``PharmaPy/`` and match a pattern.

The installed-layout test copies the package's Python modules and the
files those patterns select into a temporary directory, then runs both
readers there in a child process, so the source checkout cannot supply a
file that a distribution would lack. Expected values are published
constants, not the shipped tables: the UNIFAC-Dortmund group parameters of
Gmehling, Li and Schiller (1993) and the CIAAW atomic-weight interval of
nitrogen. Fixtures: the synthetic two-species database of ``conftest``
with water-like and pentane-like group counts, in the partly filled drum of
``tests/test_evaporator_consistency.py``. Core lane; the child process takes
a few seconds.
"""

import json
import os
from fnmatch import fnmatch
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest

from conftest import REPO_ROOT, THERMO_TWO_SPECIES

pytestmark = pytest.mark.unit

PACKAGE_ROOT = REPO_ROOT / 'PharmaPy'
# Files under PharmaPy/ that the package opens at run time.
RUNTIME_DATA = (
    'data/minimum_modeling_objects.json',
    'data/evaporator/props_nitrogen.json',
    'data/thermodynamics/unifac_interaction_params.csv',
    'data/thermodynamics/unifac_rk_qk.csv',
)

# UNIFAC-Dortmund (main, secondary) groups in a deliberately unsorted order
# (H2O, CH3, CH2), so a reader that sorted or merged groups would misplace
# rows, and the counts of each group in the species light (one H2O, like
# water) and heavy (two CH3 and three CH2, like n-pentane).
UNIFAC_GROUPS = [[7, 16], [1, 1], [1, 2]]
UNIFAC_COUNTS = [[1, 0, 0], [0, 2, 3]]  # [-]
# [-], van der Waals group volume R_k and surface Q_k of H2O, CH3 and CH2,
# from Gmehling, J.; Li, J.; Schiller, M. Ind. Eng. Chem. Res. 1993, 32 (1),
# 178-193, Table 1.
EXPECTED_R_K = [1.7334, 0.6325, 0.6325]
EXPECTED_Q_K = [2.4561, 1.0608, 0.7081]
# [g/mol], CIAAW standard atomic-weight interval of nitrogen; a sourced N2
# molar mass is twice a value inside it.
NITROGEN_ATOMIC_WEIGHT = (14.00643, 14.00728)

# The partly filled drum of tests/test_evaporator_consistency.py.
DRUM_VOLUME = 1.0  # [m**3]
LIQUID_VOLUME = 0.2  # [m**3]
PRESSURE = 1000.0  # [Pa], keeps both synthetic species subcritical
TEMPERATURE = 350.0  # [K], initial liquid temperature
FRACTIONS = [0.4, 0.6]  # [-], light then heavy
UTILITY_FLOW = 1.0  # [kg/s], heating utility mass flow
UTILITY_TEMP = 450.0  # [K], above both bubble points

# Child process: load the copied package from its working directory, build a
# UNIFAC database and an evaporator with nitrogen, and report what it read.
_READERS = textwrap.dedent('''
    import json
    import sys

    import PharmaPy
    from PharmaPy.Evaporators import Evaporator
    from PharmaPy.Phases import LiquidPhase
    from PharmaPy.ThermoModule import ThermoPhysicalManager
    from PharmaPy.Utilities import CoolingWater

    database, case = sys.argv[1], json.loads(sys.argv[2])

    manager = ThermoPhysicalManager(database)
    unit = Evaporator(case['drum_volume'], pressure=case['pressure'],
                      include_nitrogen=True)
    unit.Phases = LiquidPhase(database, temp=case['temperature'],
                              pres=case['pressure'],
                              vol=case['liquid_volume'],
                              mole_frac=case['fractions'])
    unit.Utility = CoolingWater(mass_flow=case['utility_flow'],
                                temp_in=case['utility_temp'])
    unit.init_unit()

    print(json.dumps({
        'package': PharmaPy.__file__,
        'r_k': manager.Rk.tolist(),
        'q_k': manager.Qk.tolist(),
        'a_unifac': manager.a_unifac.tolist(),
        'species': list(unit.Liquid_1.name_species),
        'mw': [float(value) for value in unit.Liquid_1.mw],
    }))
    ''')


def _package_data_patterns():
    """Return the package-data patterns declared for PharmaPy.

    Returns
    -------
    list of str
        Glob patterns of ``[tool.setuptools.package-data]`` in
        ``pyproject.toml``, relative to ``PharmaPy/``.
    """
    tomllib = pytest.importorskip('tomllib')  # Python >= 3.11
    with open(REPO_ROOT / 'pyproject.toml', 'rb') as file:
        return tomllib.load(file)['tool']['setuptools']['package-data'][
            'PharmaPy']


def _install_layout(site):
    """Copy the package into ``site`` as a wheel would install it.

    Parameters
    ----------
    site : pathlib.Path
        Empty directory standing in for ``site-packages``.

    Returns
    -------
    pathlib.Path
        The copied package directory, ``site / 'PharmaPy'``.

    Notes
    -----
    A wheel carries the package's Python modules and the files its
    package-data patterns select, and nothing else from the checkout; the
    copy keeps exactly those, without bytecode caches.
    """
    patterns = _package_data_patterns()
    target = site / 'PharmaPy'
    for source in PACKAGE_ROOT.rglob('*'):
        if not source.is_file() or '__pycache__' in source.parts:
            continue
        relative = source.relative_to(PACKAGE_ROOT).as_posix()
        if source.suffix == '.py' or any(fnmatch(relative, pattern)
                                         for pattern in patterns):
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    return target


def _write_unifac_database(directory):
    """Write the two-species database with UNIFAC-Dortmund group counts.

    Parameters
    ----------
    directory : pathlib.Path
        Existing directory for the JSON file.

    Returns
    -------
    str
        Database path; the species are those of ``THERMO_TWO_SPECIES``.
    """
    database = dict(THERMO_TWO_SPECIES)
    database['interaction'] = {'unifac_groups': UNIFAC_GROUPS,
                               'vk': UNIFAC_COUNTS}
    path = directory / 'unifac_binary.json'
    path.write_text(json.dumps(database))
    return str(path)


@pytest.mark.parametrize('relative_path', RUNTIME_DATA)
def test_runtime_data_is_package_data(relative_path):
    """Each runtime file sits in the package and a pattern selects it."""
    assert (PACKAGE_ROOT / relative_path).is_file()
    assert any(fnmatch(relative_path, pattern)
               for pattern in _package_data_patterns())


def test_readers_find_their_data_in_an_installed_layout(tmp_path):
    """UNIFAC and nitrogen data load from a copy holding only the wheel."""
    site = tmp_path / 'site'
    package = _install_layout(site)
    database = _write_unifac_database(tmp_path)
    case = {'drum_volume': DRUM_VOLUME, 'pressure': PRESSURE,
            'temperature': TEMPERATURE, 'liquid_volume': LIQUID_VOLUME,
            'fractions': FRACTIONS, 'utility_flow': UTILITY_FLOW,
            'utility_temp': UTILITY_TEMP}
    environment = os.environ.copy()
    environment['MPLCONFIGDIR'] = str(tmp_path)

    result = subprocess.run(
        [sys.executable, '-c', _READERS, database, json.dumps(case)],
        cwd=site, env=environment, capture_output=True, text=True,
        check=False)

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    # The child imported the copy, not the checkout.
    assert Path(report['package']).resolve().parent == package.resolve()

    assert report['r_k'] == pytest.approx(EXPECTED_R_K)
    assert report['q_k'] == pytest.approx(EXPECTED_Q_K)
    a_unifac = report['a_unifac']  # [K]
    # CH3 and CH2 share main group 1, so they do not interact; H2O and the
    # alkane groups do, in both directions.
    assert a_unifac[1][2] == a_unifac[2][1] == 0
    assert a_unifac[0][1] != 0 and a_unifac[1][0] != 0

    assert report['species'] == ['light', 'heavy', 'nitrogen']
    lowest, highest = NITROGEN_ATOMIC_WEIGHT  # [g/mol]
    assert 2 * lowest <= report['mw'][-1] <= 2 * highest  # [g/mol]
