"""Declared parameters on numbers: reading, writing and refusing.

``PharmaPy.Parameters`` names numbers that live on objects inside a unit and
reads and writes them there, and its ``free`` mask chooses those that
sensitivities are taken for. These tests need no JAX; that a compiled model
takes the numbers as inputs is tested in ``tests/test_traced_parameters.py``,
and the sensitivities in ``tests/test_sensitivities.py``.

Fixtures are a feed stream, a utility, a level controller, kinetics objects
and small vessels built from them; nothing is integrated.

Units: volume [m**3], flow [m**3/s] or [kg/s], mass concentration [kg/m**3],
molar concentration [kmol/m**3], temperature [K].
"""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink
from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.Kinetics import CrystKinetics, RxnKinetics
from PharmaPy.Parameters import Parameters, find_kinetics
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.ProcessControl_Refactored import (
    ContinuousVesselController, DefaultContinuousVesselVolume)
from PharmaPy.Reactors_Refactored import ContinuousReactor
from PharmaPy.Streams_Refactored import LiquidStream
from PharmaPy.Utilities import CoolingWater

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

# Species A, B, C, D, solvent of the database.
FEED_CONC = np.array([30.0, 20.0, 0.0, 0.0, 0.0])  # [kg/m**3]
RICHER_FEED = np.array([90.0, 10.0, 0.0, 0.0, 0.0])  # [kg/m**3]
FEED_FLOW = 1e-5  # [m**3/s]
MORE_FLOW = 3e-5  # [m**3/s]
TEMP = 313.15  # [K]
VOLUME = 0.06  # [m**3]
SOLVENT = 4  # position of the solvent

K_VALS = np.array([2.654e4, 5.3e2])  # [L/(mol s)]
EA_VALS = np.array([4.0e4, 3.0e4])  # [J/mol]

# Converting a concentration to mass fractions and back, or a volume to mass,
# takes some ten operations in double precision.
CONVERSION_RTOL = 1e-13  # [-]


def _feed():
    """Build a liquid feed.

    Returns
    -------
    LiquidStream
        ``FEED_FLOW`` [m**3/s] of ``FEED_CONC`` [kg/m**3].
    """
    return LiquidStream(DATA_PATH, temp=TEMP, mass_conc=FEED_CONC,
                        vol_flow=FEED_FLOW, name_solv="solvent")


def _rxn_kinetics(**kwargs):
    """Build the kinetics of two second-order reactions.

    Parameters
    ----------
    **kwargs
        Passed to ``RxnKinetics``, such as ``params_f``.

    Returns
    -------
    RxnKinetics
    """
    return RxnKinetics(path=DATA_PATH, rxn_list=["A + B --> C", "C + A --> D"],
                       k_params=K_VALS, ea_params=EA_VALS, **kwargs)


def _reactor(fed=True):
    """Build a continuous reactor held at ``TEMP``.

    Parameters
    ----------
    fed : bool, optional
        Whether it has a feed of its own.

    Returns
    -------
    ContinuousReactor
    """
    unit = ContinuousReactor(
        h_conv=1e4, diam=0.4,  # [W/(m**2 K)], [m]
        controller=ContinuousVesselController(lambda time: TEMP))
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP, mass_conc=FEED_CONC,
                              vol=VOLUME, name_solv="solvent")
    unit.RxnKinetics = _rxn_kinetics()

    if fed:
        unit.Inlet = _feed()

    return unit


def test_kinetics_are_read_and_written_in_place():
    unit = _reactor()
    parameters = Parameters.kinetics(unit)

    assert parameters.names == ["k_1", "k_2", "E_{a, 1}", "E_{a, 2}"]
    np.testing.assert_allclose(parameters.values(),
                               np.concatenate([K_VALS, EA_VALS]),
                               rtol=CONVERSION_RTOL)

    new = np.array([1.0, 2.0, 3.0, 4.0])  # [L/(mol s)] twice, [J/mol] twice
    parameters.assign(new)
    kinetics = find_kinetics(unit)[0]

    np.testing.assert_array_equal(kinetics.phi_1, [1.0, 2.0])
    np.testing.assert_array_equal(kinetics.phi_2, [3.0, 4.0])

    # The owners keep copies: changing the caller's vector changes nothing.
    new[0] = 99.0
    assert kinetics.phi_1[0] == 1.0


def test_values_follow_a_change_made_on_the_owner():
    unit = _reactor()
    parameters = Parameters.kinetics(unit)

    find_kinetics(unit)[0].set_params({"k_params": 2 * K_VALS,
                                       "ea_params": EA_VALS})

    np.testing.assert_allclose(parameters.values()[:2], 2 * K_VALS,
                               rtol=CONVERSION_RTOL)


def test_reaction_orders_are_parameters_when_given():
    kinetics = _rxn_kinetics(params_f=[[1.0, 2.0], [1.5, 1.0]])
    parameters = Parameters().add_kinetics(kinetics)
    assert parameters.size == 8

    parameters.assign(np.arange(1.0, 9.0))

    np.testing.assert_array_equal(parameters.values(), np.arange(1.0, 9.0))


def test_size_dependent_growth_keeps_its_place():
    """Five growth entries; the two after them belong to dissolution."""
    kinetics = CrystKinetics([20.0], nucl_prim=(1.0, 2.0, 3.0),
                             nucl_sec=(4.0, 5.0, 6.0, 7.0),
                             growth=(8.0, 9.0, 10.0, 11.0, 12.0),
                             dissolution=(13.0, 14.0, 15.0))
    parameters = Parameters().add_kinetics(kinetics)

    np.testing.assert_array_equal(parameters.values(), np.arange(1.0, 16.0))

    parameters.assign(10 * np.arange(1.0, 16.0))
    np.testing.assert_array_equal(kinetics.params["growth"],
                                  [80.0, 90.0, 100.0, 110.0, 120.0])
    np.testing.assert_array_equal(kinetics.params["dissolution"],
                                  [130.0, 140.0, 150.0])


def test_a_concurrent_vessel_declares_every_member():
    pair = ConcurrentVessel({"R01": _reactor(), "R02": _reactor(fed=False)},
                            [StreamLink("R01", "R02")])
    parameters = Parameters.kinetics(pair)

    assert [block.name for block in parameters.blocks] == [
        "R01.RxnKinetics", "R02.RxnKinetics"]
    assert parameters.names[4] == "R02.RxnKinetics:k_1"

    parameters.assign(np.arange(8.0) + 1.0)
    assert find_kinetics(pair["R02"])[0].phi_1[0] == 5.0


@pytest.mark.parametrize("flow_first", [True, False])
def test_a_feed_takes_both_its_new_composition_and_flow(flow_first):
    """A stream keeps its mass flow when its composition is set.

    Writing the volumetric flow first would then leave a flow that is off by
    the ratio of the two densities, so ``assign`` writes it last, whatever
    the order of declaration.
    """
    feed = _feed()
    fields = [("conc", "mass_conc"), ("flow", "vol_flow")]
    parameters = Parameters()

    for name, attribute in reversed(fields) if flow_first else fields:
        parameters.add(name, feed, attribute)

    new = LiquidStream(DATA_PATH, temp=TEMP, mass_conc=RICHER_FEED,
                       vol_flow=MORE_FLOW, name_solv="solvent")
    values = {"conc": new.mass_conc, "flow": [new.vol_flow]}
    parameters.assign(np.concatenate(
        [values[block.name] for block in parameters.blocks]))

    # The premise: the densities differ, or the order would not show.
    assert abs(new.density / _feed().density - 1) > 1e-3
    np.testing.assert_allclose(feed.mass_conc, new.mass_conc,
                               rtol=CONVERSION_RTOL)
    assert feed.vol_flow == pytest.approx(MORE_FLOW, rel=CONVERSION_RTOL)
    np.testing.assert_allclose(feed.mass_j_flow, new.mass_j_flow,
                               rtol=CONVERSION_RTOL)


def test_a_number_stays_a_number():
    controller = DefaultContinuousVesselVolume(target_volume=VOLUME)
    parameters = Parameters().add("level", controller, "target_volume")

    assert parameters.names == ["level"]
    parameters.assign([0.05])

    assert controller.target_volume == 0.05
    assert type(controller.target_volume) is float


def test_a_utility_keeps_its_two_flow_bases_together():
    """Water at 1000 kg/m**3: 2 m**3/s is 2000 kg/s."""
    utility = CoolingWater(mass_flow=1.0, temp_in=300.0)  # [kg/s], [K]
    parameters = Parameters().add("flow", utility, "vol_flow")
    parameters.assign([2.0])

    assert utility.vol_flow == 2.0
    assert utility.mass_flow == 2000.0
    assert utility.temp_in == 300.0


def test_read_and_write_functions_declare_any_number():
    settings = DefaultContinuousVesselVolume(target_volume=VOLUME, tau=10.0)

    def write(owner, values):
        """Store the target volume [m**3] and the time constant [s]."""
        owner.target_volume, owner.tau = values[0], values[1]

    parameters = Parameters().add(
        "loop", settings, read=lambda owner: [owner.target_volume, owner.tau],
        write=write, names=["target", "tau"])
    parameters.assign([0.05, 20.0])

    assert parameters.names == ["target", "tau"]
    assert (settings.target_volume, settings.tau) == (0.05, 20.0)


def test_a_taken_name_gets_a_number():
    feed = _feed()
    parameters = (Parameters().add("feed", feed, "temp")
                  .add("feed", feed, "vol_flow"))

    assert parameters.names == ["feed:feed", "feed_2:feed"]


# ---------------------------------------------------------------------
# The free mask: which numbers sensitivities are taken for
# ---------------------------------------------------------------------

def test_every_number_is_free_until_a_mask_is_set():
    parameters = Parameters.kinetics(_reactor())

    np.testing.assert_array_equal(parameters.free, [True] * 4)
    assert parameters.free_names == parameters.names

    parameters.free = [True, False, False, True]

    np.testing.assert_array_equal(parameters.free_index, [0, 3])
    assert parameters.free_names == ["k_1", "E_{a, 2}"]
    np.testing.assert_allclose(parameters.free_values(),
                               [K_VALS[0], EA_VALS[1]],
                               rtol=CONVERSION_RTOL)
    assert repr(parameters).endswith("; 2 free)")

    # Read-only, so that an edit in place cannot be lost.
    with pytest.raises(ValueError, match="read-only"):
        parameters.free[1] = True


def test_kinetics_takes_a_mask():
    parameters = Parameters.kinetics(_reactor(),
                                     free=[False, True, False, False])

    assert parameters.free_names == ["k_2"]


def test_the_free_numbers_are_written_and_the_others_kept():
    unit = _reactor()
    parameters = Parameters.kinetics(unit, free=[False, True, True, False])
    kinetics = find_kinetics(unit)[0]

    full = parameters.full([7.0, 8.0])  # [L/(mol s)], [J/mol]
    np.testing.assert_allclose(full, [K_VALS[0], 7.0, 8.0, EA_VALS[1]],
                               rtol=CONVERSION_RTOL)
    np.testing.assert_array_equal(
        parameters.full([7.0, 8.0], base=[1.0, 2.0, 3.0, 4.0]),
        [1.0, 7.0, 8.0, 4.0])

    parameters.assign_free([7.0, 8.0])

    np.testing.assert_allclose(kinetics.phi_1, [K_VALS[0], 7.0],
                               rtol=CONVERSION_RTOL)
    np.testing.assert_allclose(kinetics.phi_2, [8.0, EA_VALS[1]],
                               rtol=CONVERSION_RTOL)


def test_a_new_block_frees_every_number_again():
    """The mask belongs to the numbers declared when it was set."""
    unit = _reactor()
    parameters = Parameters.kinetics(unit, free=[True, False, False, False])
    parameters.add("feed_temp", unit.inlet_connections[0].stream.Phases[0],
                   "temp")

    np.testing.assert_array_equal(parameters.free, [True] * 5)


def test_the_mask_is_no_part_of_the_signature():
    """A2: changing the mask compiles nothing."""
    parameters = Parameters.kinetics(_reactor())
    before = parameters.signature()
    parameters.free = [False, True, False, True]

    assert parameters.signature() == before


def test_a_mask_or_free_values_of_the_wrong_length_are_refused():
    parameters = Parameters.kinetics(_reactor())

    with pytest.raises(PharmaPyValueError, match="free has 2 entries"):
        parameters.free = [True, False]

    with pytest.raises(PharmaPyValueError, match="2 free values"):
        parameters.assign_free([1.0, 2.0])  # four are free


# ---------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------

def test_a_setting_left_at_none_is_refused():
    controller = DefaultContinuousVesselVolume(target_volume=VOLUME)

    with pytest.raises(PharmaPyValueError, match="'gain'.*None"):
        Parameters().add("gain", controller, "K")


def test_text_is_refused():
    with pytest.raises(PharmaPyValueError, match="not numeric"):
        Parameters().add("solvent", _feed(), "name_solv")


def test_an_incomplete_declaration_is_refused():
    with pytest.raises(PharmaPyValueError, match="both read and write"):
        Parameters().add("level", _feed(), read=lambda owner: owner.temp)


def test_a_wrong_number_of_names_or_values_is_refused():
    with pytest.raises(PharmaPyValueError, match="holds 5 numbers"):
        Parameters().add("conc", _feed(), "mass_conc", names=["A", "B"])

    with pytest.raises(PharmaPyValueError, match="4 values for 5"):
        Parameters().add("conc", _feed(), "mass_conc").assign(np.ones(4))


def test_a_unit_without_kinetics_is_refused():
    unit = ContinuousReactor()
    unit.Phases = LiquidPhase(DATA_PATH, temp=TEMP, mass_conc=FEED_CONC,
                              vol=VOLUME, name_solv="solvent")

    with pytest.raises(PharmaPyValueError, match="no kinetics objects"):
        Parameters.kinetics(unit)


def test_an_owner_outside_the_unit_is_refused():
    """A feed that the vessel no longer uses, for example."""
    unit = _reactor()
    parameters = Parameters().add("old_feed", _feed(), "temp")
    memo = {}
    unit.create_pseudo(memo)

    with pytest.raises(PharmaPyValueError, match="'old_feed'.*not part of"):
        parameters.bind(memo)


def test_bind_reaches_the_copies_only():
    unit = _reactor()
    feed = unit.inlet_connections[0].stream.Phases[0]
    parameters = Parameters.kinetics(unit).add("feed_temp", feed, "temp")
    memo = {}
    copied = unit.create_pseudo(memo)

    bound = parameters.bind(memo)
    bound.assign(2 * parameters.values())

    assert copied.inlet_connections[0].stream.Phases[0].temp == 2 * TEMP
    assert feed.temp == TEMP
    assert find_kinetics(unit)[0].phi_1[0] == pytest.approx(
        K_VALS[0], rel=CONVERSION_RTOL)


def test_a_write_that_does_not_undo_the_read_is_refused():
    unit = _reactor()
    feed = unit.inlet_connections[0].stream.Phases[0]

    def write(owner, values):
        """Store a temperature given in degrees Celsius [K]."""
        owner.temp = values[0] + 273.15

    parameters = Parameters().add("temp", feed, write=write,
                                  read=lambda owner: owner.temp)  # [K]
    memo = {}
    unit.create_pseudo(memo)

    with pytest.raises(PharmaPyValueError, match="reads back"):
        parameters.bind(memo)


def test_compiling_without_jax_says_how_to_install_it(tmp_path):
    """The import is blocked in a child process, so this runs anywhere.

    The module itself imports, and building a backend already fails.
    """
    script = textwrap.dedent("""
        import sys

        sys.modules["jax"] = None

        from PharmaPy.TracedBackends import (JaxAssimuloBackend, JaxBackend,
                                             TracedModel)

        for make in (lambda: TracedModel(None, 0.0, [1.0]), JaxBackend,
                     JaxAssimuloBackend):
            try:
                make()
            except ImportError as error:
                print("jax>=0.7.1" in str(error)
                      and "pip install" in str(error))
        """)
    environment = dict(os.environ, MPLCONFIGDIR=str(tmp_path))
    result = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT,
                            env=environment, capture_output=True, text=True,
                            check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True"] * 3
