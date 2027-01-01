"""Refactored liquids from a database with no heat capacity or vapor pressure.

``ParseDatabase`` leaves out a list-valued property that no species supplies
(#414), so a ``LiquidPhase`` or ``LiquidStream`` of ``Phases_Refactored`` and
``Streams_Refactored`` built from such a file has no ``cp_liq`` or ``p_vap``.
An isothermal reactor needs neither; a result that needs one reports it as
missing.
"""

import json

import numpy as np
import pytest

from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Kinetics import RxnKinetics
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.Reactors_Refactored import BatchReactor
from PharmaPy.Streams_Refactored import LiquidStream
from PharmaPy.ThermoModule import MissingPropertyError

pytestmark = pytest.mark.unit

# Molar mass [g/mol] and density [kg/m**3] equal for every species, so that
# A -> B leaves the volume as it is. Neither list property is given.
DATABASE = {name: {"mw": 100.0, "rho_liq": 1000.0, "cp_liq": None,
                   "p_vap": None}
            for name in ("A", "B", "solvent")}
MASS_FRAC = [0.1, 0.0, 0.9]  # [-]
TEMP = 300.0  # [K]
VOLUME = 1e-3  # [m**3]
RATE_CONSTANT = 1e-3  # [1/s], first order in A
RUNTIME = 600.0  # [s]
SOLVER = {"rtol": 1e-10, "atol": 1e-12}
# Error of the solve above against exp(-k t): 3.9e-10 measured [-].
ANALYTIC_RTOL = 1e-8


@pytest.fixture
def path(tmp_path):
    """Write DATABASE and return its path."""
    file = tmp_path / "no_cp_liq.json"
    file.write_text(json.dumps(DATABASE))

    return str(file)


def test_a_liquid_without_the_data_reports_it_where_a_result_needs_it(path):
    liquid = LiquidPhase(path, temp=TEMP, vol=VOLUME, mass_frac=MASS_FRAC,
                         name_solv="solvent")
    LiquidStream(path, temp=TEMP, vol_flow=1e-6, mass_frac=MASS_FRAC,
                 name_solv="solvent")

    with pytest.raises(MissingPropertyError, match="cp_liq"):
        liquid.getCp()


def test_an_isothermal_reactor_needs_no_heat_capacity_or_vapor_pressure(
        path):
    """A first-order A -> B follows exp(-k t)."""
    reactor = BatchReactor(integrator=ScipyBackend(dict(SOLVER)),
                           isothermal=True)
    reactor.Phases = LiquidPhase(path, temp=TEMP, vol=VOLUME,
                                 mass_frac=MASS_FRAC, name_solv="solvent")
    reactor.RxnKinetics = RxnKinetics(path, rxn_list=["A --> B"],
                                      k_params=np.array([RATE_CONSTANT]),
                                      ea_params=np.array([0.0]))

    reactor.solve_unit(runtime=RUNTIME, verbose=False)

    conc = np.asarray(reactor.result.mole_conc_liquid0)  # [kmol/m**3]
    np.testing.assert_allclose(
        conc[-1, 0], conc[0, 0] * np.exp(-RATE_CONSTANT * RUNTIME),
        rtol=ANALYTIC_RTOL)
