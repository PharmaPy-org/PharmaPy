"""Measurement predictions on the legacy and the refactored batch crystallizer.

Synthetic verification, not a calibration: species A of the test database
crystallizes from its solvent on seed, with a prescribed cooling and guessed
kinetics. Both models solve the same case with CVode. The tests check that each
adapter reads its model on the right basis (the solute stays in the vessel) and
that the two models then give the same predictions. A lognormal seed is then put
on the refactored model twice, as moments and as a number density on a size
grid, and both must describe the same crystals. Assimulo lane; four solves of a
second or two each.
"""
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.assimulo, pytest.mark.integration]
pytest.importorskip('assimulo')

from PharmaPy import SizeDistributions
from PharmaPy import SlurryMeasurements as measurements
from PharmaPy.Crystallizers import BatchCryst
from PharmaPy.Crystallizers_Refactored import BatchCrystallizer
from PharmaPy.IntegratorBackends import AssimuloBackend
from PharmaPy.Kinetics import CrystKinetics
from PharmaPy.Mechanisms import MomentsPopulationBalance, OneDFVMMechanism
from PharmaPy import Phases, Phases_Refactored
from PharmaPy.ProcessControl_Refactored import SimpleTemperatureController

DATABASE = str(Path(__file__).parent / 'Flowsheet' / 'data' / 'compound_database.json')
SOLUTE_INDEX, SOLVENT_INDEX = 0, 4  # A and solvent among A, B, C, D, solvent
SOLVENT_MASS = 0.35  # [kg]
SOLUTE_MASS = 0.0165  # [kg], dissolved at the start
SEED_MASS = 0.0005  # [kg]
SEED_SIZE = 50e-6  # [m], one size
SHAPE_FACTOR = np.pi / 6.0  # [-], length taken as the equal-volume sphere diameter
SOLID_DENSITY = 1230.0  # [kg/m**3], rho_solid of A in the test database
# Solubility as solute per solvent, ln(ratio) = intercept + slope / T: 0.040 kg/kg
# at 310 K and 0.019 kg/kg at 293 K, so the charge of 0.047 kg/kg starts supersaturated.
INTERCEPT, SLOPE = 9.976, -4094.0  # [-], [K]
START_TEMPERATURE, END_TEMPERATURE = 310.0, 293.0  # [K]
RAMP_TIME = 6000.0  # [s]
TIMES = np.linspace(0.0, 9000.0, 10)  # [s]
GROWTH = (0.02, 0.0, 1.5)  # k_g [um/s], E [J/mol], order [-]; guessed
SECONDARY_NUCLEATION = (1e9, 0.0, 2.0, 1.0)  # k_s [#/m**3/s], E [J/mol], orders [-]; guessed
# Measured on this case: the legacy model keeps the solute to 2.1e-7 of the charge
# and the refactored one to 7e-10; about five times the larger is allowed.
BALANCE_TOLERANCE = 1e-6  # [-]
# Measured on this case: the predictions of the two models differ by up to 1.0 %
# at the end (count signal), 0.7 % for the dissolved ratio. The legacy unit treats
# the liquid density as constant, a known limitation, so its liquid volume ends
# 0.6 % low; the refactored unit does not. Twice the measured difference is allowed.
PARITY_TOLERANCE = 0.02  # [-]
# Lognormal seed of the size-grid comparison: half of its volume below 50 um.
SEED_MEDIAN = 50.0  # [um]
SEED_GEOMETRIC_DEVIATION = 1.3  # [-]
SIZE_GRID = np.geomspace(1.0, 1500.0, 100)  # [um], cell ratio 1.077
# Measured on this case with 100 cells: against the moment model the dissolved
# ratio differs by up to 0.11 %, the volume mean by 0.73 % and the solid mass by
# 0.95 %. The finite-volume scheme is first order and loses 0.45 % of the solute
# here; with 200 cells all four fall below 0.12 %. About twice the largest is
# allowed.
GRID_TOLERANCE = 0.02  # [-]
# The volume mean of a seed counted at the nodes of its cells differs from the
# lognormal's by about the square of ln(cell ratio): measured 2.3e-4.
SEED_MEAN_TOLERANCE = 5e-4  # [-]
# A class face inside a cell splits the volume of that cell evenly over its
# sizes: measured 1.1e-3 at most on the shares of the seed. About twice is allowed.
CLASS_SHARE_TOLERANCE = 2e-3  # [-]


def temperature(time):
    """Return the prescribed temperature.

    Parameters
    ----------
    time : float or numpy.ndarray
        Time [s].

    Returns
    -------
    float or numpy.ndarray
        Temperature [K]: a linear ramp over `RAMP_TIME`, then constant.
    """
    return START_TEMPERATURE + (END_TEMPERATURE - START_TEMPERATURE) * np.minimum(np.asarray(time) / RAMP_TIME, 1.0)


def saturated_fraction(temp, conc=None):
    """Return the solubility as a mass fraction.

    Parameters
    ----------
    temp : float or numpy.ndarray
        Temperature [K].
    conc : numpy.ndarray, optional
        Liquid composition; unused.

    Returns
    -------
    float or numpy.ndarray
        Solute per solution at saturation [kg/kg].
    """
    ratio = np.exp(INTERCEPT + SLOPE / np.asarray(temp, dtype=float))  # [kg solute/kg solvent]
    return ratio / (1.0 + ratio)


def _charge():
    """Return the liquid mass [kg], its mass fractions [-] and the seed moments [m**k]."""
    total = SOLVENT_MASS + SOLUTE_MASS
    fractions = [SOLUTE_MASS / total, 0.0, 0.0, 0.0, SOLVENT_MASS / total]
    number = SEED_MASS / (SOLID_DENSITY * SHAPE_FACTOR * SEED_SIZE ** 3)  # [-]
    return total, fractions, number * SEED_SIZE ** np.arange(4)


def _kinetics(**options):
    """Return the kinetics both models share, with model-specific options."""
    return CrystKinetics(solub_fn=saturated_fraction, growth=GROWTH, nucl_sec=SECONDARY_NUCLEATION, **options)


@pytest.fixture(scope="module")
def legacy_state():
    total, fractions, moments = _charge()
    unit = BatchCryst('A', method='moments', controls={'temp': temperature}, basis='mass_frac')
    unit.Phases = (
        Phases.LiquidPhase(DATABASE, temp=START_TEMPERATURE, mass=total, mass_frac=fractions),
        Phases.SolidPhase(DATABASE, temp=START_TEMPERATURE, moments=moments, kv=SHAPE_FACTOR,
                          mass_frac=[1.0, 0.0, 0.0, 0.0, 0.0], num_mom=4))
    unit.Kinetics = _kinetics()
    time, states = unit.solve_unit(time_grid=TIMES, verbose=False)[:2]
    return measurements.state_from_total_moments(time, states, SOLUTE_INDEX, SOLVENT_INDEX, SHAPE_FACTOR)


def _solve_refactored(population):
    """Solve the case on the refactored crystallizer.

    Parameters
    ----------
    population : callable
        ``population(solid, slurry_volume)`` returns the population balance of the
        solid phase for the slurry volume at the start [m**3].

    Returns
    -------
    time : numpy.ndarray
        Output times [s].
    result : object
        Result of the unit.
    """
    total, fractions, _ = _charge()
    liquid = Phases_Refactored.LiquidPhase(DATABASE, temp=START_TEMPERATURE, mass=total, mass_frac=fractions,
                                           name_solv='solvent')
    solid = Phases_Refactored.SolidPhase(DATABASE, mass=SEED_MASS, mass_frac=[1.0, 0.0, 0.0, 0.0, 0.0])
    solid.mechanisms = population(solid, liquid.vol + SEED_MASS / SOLID_DENSITY)
    unit = BatchCrystallizer(integrator=AssimuloBackend(),
                             controller=SimpleTemperatureController(temp_func=lambda time: float(temperature(time))))
    unit.Phases = [liquid, solid]
    unit.CrystKinetics = _kinetics(solubility_basis='mass_per_mass_solution')
    time, _ = unit.solve_unit(time_grid=TIMES, verbose=False)
    return time, unit.result


@pytest.fixture(scope="module")
def refactored_state():
    moments = _charge()[2]
    time, result = _solve_refactored(lambda solid, slurry_volume: MomentsPopulationBalance(
        owning_phase=solid, target_components='A', solvent_name='solvent',
        moments_init=moments / measurements.METERS_PER_MICROMETER ** np.arange(4) / slurry_volume,  # [um**k/m**3]
        kv=SHAPE_FACTOR, density=SOLID_DENSITY))
    return measurements.state_from_specific_moments(time, result.mu_n_solid0, result.mass_j_liquid0, result.vessel_vol,
                                                    SOLUTE_INDEX, SOLVENT_INDEX)


@pytest.fixture(scope="module")
def lognormal_moment_state():
    time, result = _solve_refactored(lambda solid, slurry_volume: MomentsPopulationBalance(
        owning_phase=solid, target_components='A', solvent_name='solvent',
        moments_init=SizeDistributions.lognormal_moments(
            SEED_MEDIAN, SEED_GEOMETRIC_DEVIATION, SEED_MASS / SOLID_DENSITY / slurry_volume, SHAPE_FACTOR,
            moment_count=5),  # [um**k/m**3]
        kv=SHAPE_FACTOR, density=SOLID_DENSITY))
    return measurements.state_from_specific_moments(time, result.mu_n_solid0, result.mass_j_liquid0, result.vessel_vol,
                                                    SOLUTE_INDEX, SOLVENT_INDEX)


@pytest.fixture(scope="module")
def lognormal_grid_result():
    shares = SizeDistributions.lognormal_volume_fractions(
        SizeDistributions.cell_faces(SIZE_GRID), SEED_MEDIAN, SEED_GEOMETRIC_DEVIATION)  # [-]
    return _solve_refactored(lambda solid, slurry_volume: OneDFVMMechanism(
        solid, target_components='A', solvent_name='solvent', x_grid=SIZE_GRID,
        distrib_init=SizeDistributions.number_density_from_volume(
            SIZE_GRID, shares, SEED_MASS / SOLID_DENSITY / slurry_volume, SHAPE_FACTOR),  # [#/(um m**3)]
        density=SOLID_DENSITY, kv=SHAPE_FACTOR))


@pytest.fixture(scope="module")
def lognormal_grid_state(lognormal_grid_result):
    time, result = lognormal_grid_result
    return measurements.state_from_number_density(time, result.distrib_solid0, SIZE_GRID, result.mass_j_liquid0,
                                                  result.vessel_vol, SOLUTE_INDEX, SOLVENT_INDEX, moment_count=5)


@pytest.mark.parametrize("fixture_name", ["legacy_state", "refactored_state"])
def test_each_model_is_read_on_the_right_basis(request, fixture_name):
    state = request.getfixturevalue(fixture_name)
    charged = SOLUTE_MASS + SEED_MASS  # [kg]

    np.testing.assert_allclose(state.time, TIMES)
    assert state.solute_mass[0] == pytest.approx(SOLUTE_MASS, rel=1e-9)
    assert measurements.solid_mass(state, SOLID_DENSITY, SHAPE_FACTOR)[0] == pytest.approx(SEED_MASS, rel=1e-9)
    np.testing.assert_allclose(measurements.total_solute(state, SOLID_DENSITY, SHAPE_FACTOR), charged, rtol=BALANCE_TOLERANCE)
    np.testing.assert_allclose(state.solvent_mass, SOLVENT_MASS, rtol=BALANCE_TOLERANCE)
    assert measurements.mean_size(state, upper=1, lower=0)[0] == pytest.approx(SEED_SIZE, rel=1e-9)
    # The case does crystallize: most of the solute above saturation leaves the liquid.
    assert measurements.dissolved_ratio(state)[-1] < 0.6 * SOLUTE_MASS / SOLVENT_MASS


def test_both_models_give_the_same_predictions(legacy_state, refactored_state):
    for name, prediction in (
            ("dissolved ratio", measurements.dissolved_ratio),
            ("solid mass", lambda state: measurements.solid_mass(state, SOLID_DENSITY, SHAPE_FACTOR)),
            ("count signal", lambda state: measurements.count_signal(state, 1, 1.0)),
            ("Sauter mean", measurements.mean_size)):
        legacy, refactored = prediction(legacy_state), prediction(refactored_state)
        assert refactored[0] == pytest.approx(legacy[0], rel=1e-9), name  # the same charge through both adapters
        np.testing.assert_allclose(refactored, legacy, rtol=PARITY_TOLERANCE, err_msg=name)


def test_a_seed_holds_its_mass_on_the_size_grid_and_as_moments(lognormal_grid_state, lognormal_moment_state):
    # The mean of the volume lognormal: median * exp(ln(deviation)**2 / 2) [m].
    seed_mean = SEED_MEDIAN * 1e-6 * np.exp(0.5 * np.log(SEED_GEOMETRIC_DEVIATION) ** 2)

    for name, state, tolerance in (("grid", lognormal_grid_state, SEED_MEAN_TOLERANCE),
                                   ("moments", lognormal_moment_state, 1e-9)):
        assert measurements.solid_mass(state, SOLID_DENSITY, SHAPE_FACTOR)[0] == pytest.approx(SEED_MASS, rel=1e-9), name
        assert state.solute_mass[0] == pytest.approx(SOLUTE_MASS, rel=1e-9), name
        assert measurements.mean_size(state, upper=4, lower=3)[0] == pytest.approx(seed_mean, rel=tolerance), name


def test_size_grid_and_moment_models_give_the_same_predictions(lognormal_grid_state, lognormal_moment_state):
    np.testing.assert_allclose(lognormal_grid_state.time, TIMES)
    # The case does crystallize, so the comparison is not between two idle models.
    assert measurements.solid_mass(lognormal_moment_state, SOLID_DENSITY, SHAPE_FACTOR)[-1] > 10 * SEED_MASS
    for name, prediction in (
            ("dissolved ratio", measurements.dissolved_ratio),
            ("solid mass", lambda state: measurements.solid_mass(state, SOLID_DENSITY, SHAPE_FACTOR)),
            ("volume mean", lambda state: measurements.mean_size(state, upper=4, lower=3))):
        np.testing.assert_allclose(prediction(lognormal_grid_state), prediction(lognormal_moment_state),
                                   rtol=GRID_TOLERANCE, err_msg=name)


def test_predicted_class_shares_follow_the_grown_crystals(lognormal_grid_result, lognormal_grid_state):
    _, result = lognormal_grid_result
    classes = np.array([1.0, 50.0, 100.0, 1500.0])  # [um] faces of three instrument classes

    shares = SizeDistributions.volume_fractions_in_classes(SIZE_GRID, result.distrib_solid0, classes)
    own_cells = SizeDistributions.volume_fractions_in_classes(SIZE_GRID, result.distrib_solid0,
                                                              SizeDistributions.cell_faces(SIZE_GRID))

    assert shares.shape == (TIMES.size, 3)
    # Half of the seed volume lies below its median of 50 um and 0.4 % above 100 um
    # (2.64 deviations of ln(size)); a class face inside a cell splits that cell.
    np.testing.assert_allclose(shares[0], [0.5, 0.4959, 0.0041], atol=CLASS_SHARE_TOLERANCE)
    # The crystals then grow out of the first class and into the last: measured
    # 1.1 % and 91.9 % of the volume at the end, the first being grown nuclei.
    assert shares[-1, 0] < 0.05 and shares[-1, 2] > 0.85
    # In its own cells the prediction carries the volume mean of the state.
    np.testing.assert_allclose(own_cells @ SIZE_GRID * 1e-6,
                               measurements.mean_size(lognormal_grid_state, upper=4, lower=3), rtol=1e-9)
