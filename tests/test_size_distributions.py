"""Size distributions between instrument classes and population-balance inputs.

Expected values are worked by hand on two to four cells of unequal volume, or
come from a second route: quadrature of the lognormal definition, and the cell
widths of ``OneDFVMMechanism``.
"""
import numpy as np
import pytest
from scipy.integrate import quad

from PharmaPy import SizeDistributions as distributions
from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.Mechanisms import OneDFVMMechanism

pytestmark = pytest.mark.unit

SHAPE_FACTOR = 0.5  # [-]
GEOMETRIC_GRID = np.array([1.0, 2.0, 4.0, 8.0])  # [um], ratio 2
# Faces at the geometric mean of two nodes: 1/sqrt(2), sqrt(2), ... 8 sqrt(2).
GEOMETRIC_FACES = np.sqrt(2.0) * np.array([0.5, 1.0, 2.0, 4.0, 8.0])  # [um]
# Lognormal volume distribution of the quadrature tests.
MEDIAN = 100.0  # [um]
GEOMETRIC_DEVIATION = np.exp(0.5)  # [-], so ln(size) has a deviation of 0.5
CRYSTAL_VOLUME = 4e-9  # [m**3], 4e9 um**3
# Counting every crystal of a cell at its node moves a moment by about the square
# of ln(cell ratio). Measured on the 2000-cell grid below: 8.0e-6 at most (order
# 0), and 16 times that on 500 cells. About twice the measured value is allowed.
LOGNORMAL_CELL_TOLERANCE = 2e-5  # [-]


def test_faces_of_a_geometric_and_a_uniform_grid():
    np.testing.assert_allclose(distributions.cell_faces(GEOMETRIC_GRID), GEOMETRIC_FACES, rtol=1e-14)
    np.testing.assert_allclose(distributions.cell_faces([10.0, 20.0, 30.0]), [5.0, 15.0, 25.0, 35.0], rtol=1e-14)
    # The first face of a uniform grid that starts near zero lies below zero.
    np.testing.assert_allclose(distributions.cell_faces([1.0, 5.0, 9.0]), [-1.0, 3.0, 7.0, 11.0], rtol=1e-14)


@pytest.mark.parametrize("grid", [
    np.linspace(2.0, 500.0, 7), np.geomspace(1.0, 1500.0, 9), np.array([1.0, 3.0, 4.0, 10.0, 11.0])],
    ids=["uniform", "geometric", "uneven"])
def test_cells_are_those_of_the_size_grid_mechanism(grid):
    widths = np.broadcast_to(OneDFVMMechanism._cell_widths(grid), grid.shape)

    np.testing.assert_allclose(np.diff(distributions.cell_faces(grid)), widths, rtol=1e-12)


def test_volume_classes_give_moments_that_hold_the_crystal_volume():
    # A quarter of 4e9 um3 at 10 um and three quarters at 20 um; a crystal takes
    # 0.5 * size**3, so there are 1e9 / 500 = 2e6 and 3e9 / 4000 = 7.5e5 crystals.
    moments = distributions.moments_from_volume([10.0, 20.0], [1.0, 3.0], CRYSTAL_VOLUME, SHAPE_FACTOR, moment_count=5)

    np.testing.assert_allclose(moments, [2.75e6, 3.5e7, 5e8, 8e9, 1.4e11], rtol=1e-13)
    assert SHAPE_FACTOR * moments[3] == pytest.approx(4e9, rel=1e-13)  # [um**3]
    assert moments[4] / moments[3] == pytest.approx(0.25 * 10.0 + 0.75 * 20.0, rel=1e-13)  # volume mean [um]


def test_the_unit_of_the_volume_shares_does_not_matter():
    as_percent = distributions.moments_from_volume([10.0, 20.0], [25.0, 75.0], CRYSTAL_VOLUME, SHAPE_FACTOR)
    as_fractions = distributions.moments_from_volume([10.0, 20.0], [0.25, 0.75], CRYSTAL_VOLUME, SHAPE_FACTOR)

    np.testing.assert_allclose(as_percent, as_fractions, rtol=1e-13)
    np.testing.assert_allclose(as_fractions, [2.75e6, 3.5e7, 5e8, 8e9], rtol=1e-13)


def test_one_class_is_a_single_size():
    # 6e8 um3 of crystals of 50 um: 6e8 / (0.5 * 125000) = 9600 crystals.
    moments = distributions.moments_from_volume([50.0], [1.0], 6e-10, SHAPE_FACTOR)

    np.testing.assert_allclose(moments, 9600.0 * 50.0 ** np.arange(4), rtol=1e-13)


def test_lognormal_moments_match_quadrature_of_the_definition():
    log_deviation = np.log(GEOMETRIC_DEVIATION)  # [-]

    def volume_per_log_size(log_size):
        """Return the share of the volume per unit of ln(size) [-]."""
        return np.exp(-0.5 * ((log_size - np.log(MEDIAN)) / log_deviation) ** 2) / (log_deviation * np.sqrt(2 * np.pi))

    def moment(order):
        """Integrate the crystals per ln(size), volume over 0.5 * size**3, times size**order."""
        value, _ = quad(lambda log_size: volume_per_log_size(log_size) * np.exp((order - 3) * log_size),
                        np.log(MEDIAN) - 12 * log_deviation, np.log(MEDIAN) + 12 * log_deviation, epsabs=0, epsrel=1e-12)
        return 4e9 / SHAPE_FACTOR * value  # [um**order]

    moments = distributions.lognormal_moments(MEDIAN, GEOMETRIC_DEVIATION, CRYSTAL_VOLUME, SHAPE_FACTOR, moment_count=5)

    np.testing.assert_allclose(moments, [moment(order) for order in range(5)], rtol=1e-9)
    assert SHAPE_FACTOR * moments[3] == pytest.approx(4e9, rel=1e-13)  # [um**3]
    # The volume mean is the mean of the volume lognormal, median * exp(s**2 / 2).
    assert moments[4] / moments[3] == pytest.approx(100.0 * np.exp(0.125), rel=1e-12)
    np.testing.assert_allclose(
        distributions.lognormal_moments(MEDIAN, GEOMETRIC_DEVIATION, CRYSTAL_VOLUME, SHAPE_FACTOR, moment_count=2), moments[:2])


def test_lognormal_shares_between_faces():
    # One deviation of ln(size) on either side of the median holds 68.27 % of the volume.
    faces = [MEDIAN / GEOMETRIC_DEVIATION, MEDIAN, MEDIAN * GEOMETRIC_DEVIATION ** 2]
    shares = distributions.lognormal_volume_fractions(faces, MEDIAN, GEOMETRIC_DEVIATION)

    np.testing.assert_allclose(shares, [0.3413447460685429, 0.4772498680518208], rtol=1e-12)
    # Nothing lies below size zero, so a face there starts the distribution.
    np.testing.assert_allclose(distributions.lognormal_volume_fractions([-5.0, 0.0, MEDIAN], MEDIAN, GEOMETRIC_DEVIATION),
                               [0.0, 0.5], rtol=1e-12)


def test_lognormal_cells_and_closed_form_agree():
    # 2000 cells of ratio 1.0046 from 1 um to 10 mm cover the distribution to round-off.
    grid = np.geomspace(1.0, 1e4, 2000)  # [um]
    shares = distributions.lognormal_volume_fractions(distributions.cell_faces(grid), MEDIAN, GEOMETRIC_DEVIATION)
    from_cells = distributions.moments_from_volume(grid, shares, CRYSTAL_VOLUME, SHAPE_FACTOR, moment_count=5)
    closed_form = distributions.lognormal_moments(MEDIAN, GEOMETRIC_DEVIATION, CRYSTAL_VOLUME, SHAPE_FACTOR, moment_count=5)

    assert shares.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(from_cells, closed_form, rtol=LOGNORMAL_CELL_TOLERANCE)


def test_number_density_holds_the_volume_in_the_mechanism_sum():
    # 2e6 um3 per m3: a quarter in the cell at 2 um and three quarters at 8 um.
    density = distributions.number_density_from_volume(GEOMETRIC_GRID, [0.0, 1.0, 0.0, 3.0], 2e-12, SHAPE_FACTOR)

    # 5e5 / (0.5 * 8) = 125000 crystals over a cell sqrt(2) wide, and
    # 1.5e6 / (0.5 * 512) = 5859.375 crystals over a cell 4 sqrt(2) wide.
    np.testing.assert_allclose(density, [0.0, 125000.0 / np.sqrt(2.0), 0.0, 5859.375 / (4.0 * np.sqrt(2.0))], rtol=1e-13)
    widths = np.broadcast_to(OneDFVMMechanism._cell_widths(GEOMETRIC_GRID), GEOMETRIC_GRID.shape)  # [um]
    assert SHAPE_FACTOR * np.sum(density * GEOMETRIC_GRID ** 3 * widths) == pytest.approx(2e6, rel=1e-13)  # [um**3/m**3]


def test_rebinning_splits_cells_by_overlap():
    # Cells 0 to 10 and 10 to 30 um into 5 to 20 and 20 to 25 um: half of the first
    # cell and half of the second, then a quarter of the second; the rest is outside.
    volume = np.array([[2.0, 6.0], [4.0, 0.0]])

    np.testing.assert_allclose(distributions.rebin_volume(volume, [0.0, 10.0, 30.0], [5.0, 20.0, 25.0]),
                               [[4.0, 1.5], [2.0, 0.0]], rtol=1e-14)
    np.testing.assert_allclose(distributions.rebin_volume(volume[0], [0.0, 10.0, 30.0], [5.0, 20.0, 25.0]), [4.0, 1.5],
                               rtol=1e-14)
    np.testing.assert_allclose(distributions.rebin_volume(volume, [0.0, 10.0, 30.0], [0.0, 10.0, 30.0]), volume, rtol=1e-14)


def test_predicted_class_shares():
    # Uniform grid at 10 and 30 um, cells 0 to 20 and 20 to 40 um. Densities 8 and 1
    # give volumes in the ratio 8 * 1000 to 1 * 27000, that is 16 to 54.
    sizes = [10.0, 30.0]  # [um]
    density = np.array([[8.0, 1.0], [0.0, 0.0], [0.0, 5.0]])  # [#/(um m**3)], three times

    shares = distributions.volume_fractions_in_classes(sizes, density, [0.0, 30.0, 40.0])

    # Classes 0 to 30 and 30 to 40 um: the first cell and half of the second, then the other half.
    np.testing.assert_allclose(shares[0], [43.0 / 70.0, 27.0 / 70.0], rtol=1e-13)
    assert np.all(np.isnan(shares[1]))  # no crystals at that time
    np.testing.assert_allclose(shares[2], [0.5, 0.5], rtol=1e-13)
    # One class from 10 to 30 um sees half of each cell: 35 of 70.
    np.testing.assert_allclose(distributions.volume_fractions_in_classes(sizes, density[0], [10.0, 30.0]), [0.5], rtol=1e-13)


def test_a_seed_on_the_grid_is_read_back_in_its_own_cells():
    density = distributions.number_density_from_volume(GEOMETRIC_GRID, [0.0, 1.0, 0.0, 3.0], 2e-12, SHAPE_FACTOR)

    np.testing.assert_allclose(distributions.volume_fractions_in_classes(GEOMETRIC_GRID, density, GEOMETRIC_FACES),
                               [0.0, 0.25, 0.0, 0.75], rtol=1e-13, atol=1e-15)


def test_inputs_that_do_not_fit_are_refused():
    with pytest.raises(PharmaPyValueError, match="at least two strictly increasing nodes"):
        distributions.cell_faces([5.0])
    with pytest.raises(PharmaPyValueError, match="at least two strictly increasing nodes"):
        distributions.cell_faces([5.0, 4.0])
    with pytest.raises(PharmaPyValueError, match="finite positive values"):
        distributions.cell_faces([0.0, 4.0])
    with pytest.raises(PharmaPyValueError, match=r"shape \(3,\) must be finite, not negative, not all zero, and one per size \(2\)"):
        distributions.moments_from_volume([10.0, 20.0], [1.0, 2.0, 3.0], CRYSTAL_VOLUME, SHAPE_FACTOR)
    with pytest.raises(PharmaPyValueError, match="not negative, not all zero"):
        distributions.moments_from_volume([10.0, 20.0], [1.0, -2.0], CRYSTAL_VOLUME, SHAPE_FACTOR)
    with pytest.raises(PharmaPyValueError, match="not negative, not all zero"):
        distributions.number_density_from_volume(GEOMETRIC_GRID, np.zeros(4), 2e-12, SHAPE_FACTOR)
    with pytest.raises(PharmaPyValueError, match="crystal_volume must be finite and positive; got 0.0"):
        distributions.moments_from_volume([10.0, 20.0], [1.0, 3.0], 0.0, SHAPE_FACTOR)
    with pytest.raises(PharmaPyValueError, match="shape_factor must be finite and positive; got -0.5"):
        distributions.lognormal_moments(MEDIAN, GEOMETRIC_DEVIATION, CRYSTAL_VOLUME, -0.5)
    with pytest.raises(PharmaPyValueError, match="At least one moment is needed; got 0"):
        distributions.moments_from_volume([10.0, 20.0], [1.0, 3.0], CRYSTAL_VOLUME, SHAPE_FACTOR, moment_count=0)
    with pytest.raises(PharmaPyValueError, match="geometric_deviation must be finite and above one; got 1.0"):
        distributions.lognormal_moments(MEDIAN, 1.0, CRYSTAL_VOLUME, SHAPE_FACTOR)
    with pytest.raises(PharmaPyValueError, match="geometric_deviation must be finite and above one; got 0.8"):
        distributions.lognormal_volume_fractions(GEOMETRIC_FACES, MEDIAN, 0.8)
    with pytest.raises(PharmaPyValueError, match="median must be finite and positive; got nan"):
        distributions.lognormal_volume_fractions(GEOMETRIC_FACES, float("nan"), GEOMETRIC_DEVIATION)
    with pytest.raises(PharmaPyValueError, match="Faces must be a one-dimensional, strictly increasing array"):
        distributions.lognormal_volume_fractions([2.0, 1.0], MEDIAN, GEOMETRIC_DEVIATION)
    with pytest.raises(PharmaPyValueError, match=r"shape \(3,\) does not have one value for each of 2 source cells"):
        distributions.rebin_volume([1.0, 2.0, 3.0], [0.0, 10.0, 30.0], [5.0, 20.0])
    with pytest.raises(ValueError, match="target_edges must be a one-dimensional, strictly increasing"):
        distributions.rebin_volume([1.0, 2.0], [0.0, 10.0, 30.0], [20.0, 5.0])
    with pytest.raises(PharmaPyValueError, match=r"shape \(3,\) does not have one value for each of 4 cells"):
        distributions.volume_fractions_in_classes(GEOMETRIC_GRID, [1.0, 2.0, 3.0], GEOMETRIC_FACES)
