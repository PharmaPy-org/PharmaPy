"""Power-law prefactors stated through the rate at a reference state.

The conversion is checked against hand-worked values and against the growth
rate ``CrystKinetics`` itself returns at the reference state.
"""
import numpy as np
import pytest

from PharmaPy import Kinetics
from PharmaPy.Kinetics import CrystKinetics

pytestmark = pytest.mark.unit

REFERENCE_FORCE = 0.004  # [kg/m**3] absolute supersaturation; its square root is 0.0632456
REFERENCE_TEMPERATURE = 300.0  # [K]
SATURATION = 0.1  # [kg/m**3]
SHAPE_FACTOR = 0.5  # [-]


def test_prefactor_without_activation_energy_is_the_rate_over_the_force_to_the_order():
    # 0.02 um/s at 0.004 with order 1.5: 0.004**1.5 = 0.004 * 0.0632456 = 2.529822e-4.
    prefactor = Kinetics.prefactor_from_reference_rate(0.02, 1.5, REFERENCE_FORCE)

    assert prefactor == pytest.approx(0.02 / 2.529822128e-4, rel=1e-9)
    assert prefactor == pytest.approx(79.0569415, rel=1e-8)
    # Order 0 leaves the rate, order 1 divides by the force.
    assert Kinetics.prefactor_from_reference_rate(0.02, 0.0, REFERENCE_FORCE) == pytest.approx(0.02, rel=1e-14)
    assert Kinetics.prefactor_from_reference_rate(0.02, 1.0, REFERENCE_FORCE) == pytest.approx(5.0, rel=1e-14)


def test_activation_energy_is_taken_at_the_reference_temperature():
    # E / (R T) = 24942 / (8.314 * 300) = 10 with the gas constant of the module.
    prefactor = Kinetics.prefactor_from_reference_rate(0.02, 1.0, REFERENCE_FORCE, activation_energy=24942.0,
                                                       temperature=REFERENCE_TEMPERATURE)

    assert prefactor == pytest.approx(5.0 * 22026.465794806718, rel=1e-12)  # exp(10)
    assert Kinetics.reference_rate_from_prefactor(prefactor, 1.0, REFERENCE_FORCE, 24942.0, REFERENCE_TEMPERATURE) == \
        pytest.approx(0.02, rel=1e-12)
    # A reference temperature is ignored when there is no activation energy.
    assert Kinetics.prefactor_from_reference_rate(0.02, 1.0, REFERENCE_FORCE, temperature=350.0) == pytest.approx(5.0, rel=1e-14)


@pytest.mark.parametrize("order, energy", [(1.5, 0.0), (1.9, 40000.0), (0.7, 12000.0)])
def test_the_kinetics_return_the_reference_rate_at_the_reference_state(order, energy):
    rate = 0.035  # [um/s] growth at the reference state
    prefactor = Kinetics.prefactor_from_reference_rate(rate, order, REFERENCE_FORCE, energy, REFERENCE_TEMPERATURE)
    kinetics = CrystKinetics(coeff_solub=[SATURATION, 0.0, 0.0], growth=[prefactor, energy, order], sup_sat_type="absolute")
    kinetics.target_idx = 0

    _, growth, _ = kinetics.get_kinetics(SATURATION + REFERENCE_FORCE, REFERENCE_TEMPERATURE, SHAPE_FACTOR)
    _, twice, _ = kinetics.get_kinetics(SATURATION + 2 * REFERENCE_FORCE, REFERENCE_TEMPERATURE, SHAPE_FACTOR)

    assert growth == pytest.approx(rate, rel=1e-9)
    assert twice == pytest.approx(rate * 2.0 ** order, rel=1e-9)  # away from the reference the order takes over


def test_reference_rate_and_prefactor_are_inverse():
    for order, energy, temperature in ((2.6, 0.0, None), (1.2, 55000.0, 285.0)):
        prefactor = Kinetics.prefactor_from_reference_rate(3.0e7, order, 0.012, energy, temperature)
        assert Kinetics.reference_rate_from_prefactor(prefactor, order, 0.012, energy, temperature) == pytest.approx(3.0e7, rel=1e-12)
    # 2.6e-2 m/s per (kg/kg)**1.95 at 0.003 kg/kg: 0.003**1.95 = 1.203e-5.
    assert Kinetics.reference_rate_from_prefactor(2.6e-2, 1.95, 0.003) == pytest.approx(3.1275e-7, rel=1e-3)


def test_reference_states_that_do_not_fit_are_refused():
    with pytest.raises(ValueError, match="reference driving force must be finite and positive; got 0.0"):
        Kinetics.prefactor_from_reference_rate(0.02, 1.5, 0.0)
    with pytest.raises(ValueError, match="reference driving force must be finite and positive; got -0.004"):
        Kinetics.reference_rate_from_prefactor(5.0, 1.0, -0.004)
    with pytest.raises(ValueError, match="needs a positive reference temperature \\[K\\]; got None"):
        Kinetics.prefactor_from_reference_rate(0.02, 1.5, REFERENCE_FORCE, activation_energy=40000.0)
    with pytest.raises(ValueError, match="needs a positive reference temperature \\[K\\]; got 0.0"):
        Kinetics.reference_rate_from_prefactor(5.0, 1.0, REFERENCE_FORCE, 40000.0, 0.0)
    with pytest.raises(ValueError, match="must be finite"):
        Kinetics.prefactor_from_reference_rate(0.02, float("nan"), REFERENCE_FORCE)
    with pytest.raises(ValueError, match="must be finite"):
        Kinetics.prefactor_from_reference_rate(0.02, 1.5, REFERENCE_FORCE, activation_energy=float("inf"), temperature=300.0)
