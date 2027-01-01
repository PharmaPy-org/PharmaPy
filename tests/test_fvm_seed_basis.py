"""Seeds of OneDFVMMechanism given as counts or as a share of the crystals.

The state of the mechanism is a number density per m**3 of slurry. A seed is
often known in another form: the counts of the whole charge, or the share of
the crystal volume or mass in each size cell together with the crystal mass.
``distrib_basis`` converts those forms on the way in, so that one seed stated
once is the same physical distribution on the legacy ``SolidPhase`` and on
the refactored mechanism.
"""

import os

import numpy as np
import pytest

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.Phases import SolidPhase as LegacySolidPhase
from PharmaPy.Phases_Refactored import SolidPhase

pytestmark = pytest.mark.unit

DATA_PATH = os.path.join(os.path.dirname(__file__), "Flowsheet", "data",
                         "compound_database.json")
MASS_FRAC_SOLID = [0, 0, 1, 0, 0]  # [-], crystals of C
SEED_MASS = 0.066  # [kg]
VOL_SLURRY = 2.75e-3  # [m**3]
GRIDS = {
    "uniform": np.linspace(1.0, 500.0, 200),  # [um]
    "geometric": np.geomspace(1.0, 1500.0, 40),  # [um]
}
# The same conversion written in another order of operations: rounding [-].
ROUNDING_RTOL = 1e-13


def seed_shape(x_grid):
    """Return a lognormal shape around 100 um [-], shape ``(num_grid,)``."""
    return np.exp(-0.5 * (np.log(x_grid / 100.0) / 0.15) ** 2)


def mechanism(x_grid, distrib, **basis):
    """Return a mechanism on a refactored solid of C.

    Parameters
    ----------
    x_grid : numpy.ndarray
        Size grid [um].
    distrib : numpy.ndarray
        ``distrib_init``, in the form ``basis`` names.
    **basis
        ``distrib_basis``, ``vol_slurry`` and ``basis_mass``.

    Returns
    -------
    OneDFVMMechanism
        The mechanism, attached to its solid.
    """
    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=MASS_FRAC_SOLID)
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components="C", solvent_name="solvent", x_grid=x_grid,
        distrib_init=distrib, **basis)

    return solid.mechanisms[0]


def test_an_intensive_seed_is_held_as_given():
    """The default basis is the state's own: nothing is converted."""
    x_grid = GRIDS["uniform"]
    distrib = seed_shape(x_grid) * 1e9  # [#/(um m**3 slurry)]

    held = mechanism(x_grid, distrib).distrib

    assert held is distrib


@pytest.mark.parametrize("vol_slurry", [2.75e-3, 1.0, 1234.5])
def test_the_counts_of_a_charge_are_divided_by_its_slurry_volume(vol_slurry):
    x_grid = GRIDS["uniform"]
    counts = seed_shape(x_grid) * 1e9  # [#/um]

    held = mechanism(x_grid, counts, distrib_basis="extensive",
                     vol_slurry=vol_slurry).distrib

    np.testing.assert_array_equal(held, counts / vol_slurry)


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("basis", ["vol_perc", "mass_perc"])
def test_a_share_of_the_crystals_holds_the_crystal_mass(basis, grid):
    """Summed as the mechanism sums its cells, the seed is basis_mass."""
    x_grid = GRIDS[grid]
    seeded = mechanism(x_grid, seed_shape(x_grid), distrib_basis=basis,
                       basis_mass=SEED_MASS, vol_slurry=VOL_SLURRY)

    mu_3 = np.sum(np.asarray(seeded.distrib) * x_grid ** 3 * seeded.dx)
    mass = seeded.kv * mu_3 * 1e-18 * seeded.density * VOL_SLURRY  # [kg]

    assert mass == pytest.approx(SEED_MASS, rel=ROUNDING_RTOL)


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("basis, legacy_type",
                         [("vol_perc", "vol_perc"), ("mass_perc", "mass_frac")])
def test_one_seed_holds_its_mass_on_both_stacks(basis, legacy_type, grid):
    """The legacy solid takes a shape and a mass and holds the counts of the
    charge; the mechanism holds them per m**3 of slurry.

    Each holds the seed mass by its own rule: the legacy solid by the
    trapezoid weights of ``getMoments``, half a cell at either end (since
    ecc64c0), the mechanism by its cell widths. On a uniform grid the two
    are the same inside it, and the end nodes differ by the half cell.
    """
    x_grid = GRIDS[grid]
    legacy = LegacySolidPhase(DATA_PATH, mass=SEED_MASS, x_distrib=x_grid,
                              distrib=seed_shape(x_grid),
                              distrib_type=legacy_type,
                              mass_frac=MASS_FRAC_SOLID)

    seeded = mechanism(x_grid, seed_shape(x_grid), distrib_basis=basis,
                       basis_mass=SEED_MASS, vol_slurry=VOL_SLURRY,
                       density=legacy.getDensity(), kv=legacy.kv)
    charge = np.asarray(seeded.distrib) * VOL_SLURRY  # [#/um]

    legacy_mass = legacy.kv * legacy.getMoments(mom_num=3) * legacy.getDensity()
    mass = seeded.kv * np.sum(charge * x_grid ** 3 * seeded.dx) * 1e-18 \
        * seeded.density  # [kg]

    assert legacy_mass == pytest.approx(SEED_MASS, rel=ROUNDING_RTOL)
    assert mass == pytest.approx(SEED_MASS, rel=ROUNDING_RTOL)

    if grid == "uniform":
        np.testing.assert_allclose(charge[1:-1], legacy.distrib[1:-1],
                                   rtol=ROUNDING_RTOL, atol=0)
        np.testing.assert_allclose(charge[[0, -1]],
                                   0.5 * legacy.distrib[[0, -1]],
                                   rtol=ROUNDING_RTOL, atol=0)


@pytest.mark.parametrize("basis, given, message", [
    ("counts", {}, "not one of"),
    ("extensive", {}, "needs vol_slurry"),
    ("vol_perc", {"basis_mass": SEED_MASS}, "needs vol_slurry"),
    ("vol_perc", {"vol_slurry": VOL_SLURRY}, "basis_mass"),
    ("mass_perc", {"vol_slurry": VOL_SLURRY, "basis_mass": 0.0},
     "basis_mass"),
    ("extensive", {"vol_slurry": -1.0}, "needs vol_slurry"),
], ids=["unknown", "no_volume", "share_no_volume", "share_no_mass",
        "zero_mass", "negative_volume"])
def test_a_basis_needs_what_it_converts_with(basis, given, message):
    x_grid = GRIDS["uniform"]

    with pytest.raises(PharmaPyValueError, match=message):
        mechanism(x_grid, seed_shape(x_grid), distrib_basis=basis, **given)
