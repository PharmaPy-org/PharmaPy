"""Duration boundary of ``DeliquoringStep.solve_unit`` (issue #292).

Real phases and a ``Cake`` from ``drying_cake_factory`` enter through the
public ``Phases`` setter. Rejections and the zero-duration run need no solver;
the short-duration case runs CVode on the fixture cake, whose non-dimensional
time advances about 7e6 per second.
"""

import numpy as np
import pytest

from PharmaPy.SolidLiquidSep import DeliquoringStep


NUM_NODES = 4  # [-], axial cells; differs from the three fixture species
DELTA_P = 5.0e4  # [Pa], gas pressure drop across the cake
INLET_SATURATION = np.array([0.9, 0.6])  # [-], at the cake top and bottom
RTOL = 1e-12  # [-], roundoff of interpolation and inventory sums

# Durations the unit must refuse: negative, nonfinite, and not one real number.
REJECTED_RUNTIMES = [
    -5.0, -1e-300, float('nan'), float('inf'), float('-inf'),
    None, '1', True, 1 + 0j, [1.0], np.array([0.5, 1.0]),
]

# [s]. The former guard replaced any duration below about 3e-23 s on this
# cake (machine epsilon over theta_conv) with 1.5e-7 s of drainage.
SHORT_RUNTIME = 1.0e-24


def _deliquoring_unit(drying_cake_factory):
    """Attach a cake whose saturation falls linearly from top to bottom.

    Parameters
    ----------
    drying_cake_factory : callable
        Fixture constructing a production cake with real liquid/solid phases.

    Returns
    -------
    DeliquoringStep
        Unit holding the cake, with its two saturation values placed at the
        cake faces [m].
    """
    unit = DeliquoringStep(num_nodes=NUM_NODES)
    unit.Phases = drying_cake_factory(saturation=INLET_SATURATION)
    unit.CakePhase.z_external = np.array([0.0, unit.cake_height])  # [m]

    return unit


@pytest.mark.unit
@pytest.mark.parametrize('runtime', REJECTED_RUNTIMES, ids=repr)
def test_invalid_runtime_is_rejected_before_any_state_change(
        drying_cake_factory, runtime):
    """A negative, nonfinite or non-numeric duration raises and changes nothing."""
    unit = _deliquoring_unit(drying_cake_factory)

    with pytest.raises(ValueError, match='runtime must be one finite, nonnegative'):
        unit.solve_unit(deltaP=DELTA_P, runtime=runtime, verbose=False)

    assert unit.outputs is None
    assert not hasattr(unit, 'sat_inf')
    np.testing.assert_array_equal(unit.CakePhase.saturation, INLET_SATURATION)


@pytest.mark.unit
@pytest.mark.parametrize('runtime', [0, 0.0, -0.0])
def test_zero_runtime_publishes_the_initialized_cake(
        drying_cake_factory, runtime):
    """Zero elapsed time returns one row at 0 s with nothing drained.

    The expected profile is the linear inlet saturation at the cell centers,
    and the retained liquid is the pore volume it fills times the liquid
    density.
    """
    unit = _deliquoring_unit(drying_cake_factory)
    liquid_density = unit.Liquid_1.getDensity()  # [kg/m**3]
    inlet_fractions = unit.Liquid_1.mass_frac.copy()  # [-]
    pore_volume = unit.CakePhase.porosity * unit.CakePhase.cake_vol  # [m**3]

    theta, states = unit.solve_unit(deltaP=DELTA_P, runtime=runtime,
                                    verbose=False)

    centers = (np.arange(NUM_NODES) + 0.5) / NUM_NODES  # [-], z/height
    expected_saturation = (
        INLET_SATURATION[0]
        + (INLET_SATURATION[1] - INLET_SATURATION[0]) * centers)  # [-]

    np.testing.assert_array_equal(theta, [0.0])
    assert states.shape == (1, NUM_NODES * (1 + len(unit.name_species)))
    np.testing.assert_array_equal(unit.result.time, [0.0])
    np.testing.assert_allclose(unit.satProf, expected_saturation[np.newaxis],
                               rtol=RTOL)
    np.testing.assert_allclose(unit.Outlet.saturation, expected_saturation,
                               rtol=RTOL)
    assert unit.mean_sat[-1] == pytest.approx(expected_saturation.mean(),
                                              rel=RTOL)

    assert unit.liquid_removed == 0
    np.testing.assert_array_equal(unit.liquid_removed_species,
                                  np.zeros(len(unit.name_species)))
    np.testing.assert_array_equal(unit.result.mass_liquid_removed, [0.0])
    assert unit.removal_diagnostics_valid

    retained = pore_volume * expected_saturation.mean() * liquid_density  # [kg]
    assert unit.Outlet.Liquid_1.mass == pytest.approx(retained, rel=RTOL)
    np.testing.assert_allclose(unit.Outlet.Liquid_1.mass_frac, inlet_fractions,
                               rtol=RTOL)


@pytest.mark.unit
@pytest.mark.parametrize('resistance_factor', [-1.0, 0.0])
def test_invalid_time_scale_is_rejected(drying_cake_factory, resistance_factor):
    """A negative or zero cake resistance cannot reverse or void the run.

    They make ``theta_conv`` negative and infinite, respectively.
    """
    unit = _deliquoring_unit(drying_cake_factory)
    unit.CakePhase.alpha = resistance_factor * unit.CakePhase.alpha  # [m/kg]

    with pytest.raises(ValueError, match='finite, positive drainage rate scale'):
        unit.solve_unit(deltaP=DELTA_P, runtime=1.0e-3, verbose=False)

    assert unit.outputs is None


@pytest.mark.assimulo
@pytest.mark.integration
def test_short_runtime_is_not_promoted_to_a_drainage_time(drying_cake_factory):
    """A duration below the former guard leaves the cake undrained."""
    pytest.importorskip('assimulo')
    unit = _deliquoring_unit(drying_cake_factory)

    unit.solve_unit(deltaP=DELTA_P, runtime=SHORT_RUNTIME, verbose=False)

    assert SHORT_RUNTIME * unit.theta_conv < np.finfo(float).eps  # fixture premise
    assert unit.result.time[-1] <= SHORT_RUNTIME
    assert unit.mean_sat[-1] == pytest.approx(INLET_SATURATION.mean(), rel=RTOL)
    assert unit.liquid_removed == pytest.approx(
        0.0, abs=RTOL * unit.Outlet.Liquid_1.mass)


@pytest.mark.assimulo
@pytest.mark.integration
def test_positive_runtime_reports_the_requested_duration(drying_cake_factory):
    """An ordinary run ends at the requested time with liquid drained."""
    pytest.importorskip('assimulo')
    unit = _deliquoring_unit(drying_cake_factory)
    runtime = 1.0e-7  # [s], under one unit of non-dimensional time on this cake

    unit.solve_unit(deltaP=DELTA_P, runtime=runtime, verbose=False)

    assert unit.result.time[-1] == pytest.approx(runtime, rel=RTOL)
    assert len(unit.result.time) > 1
    assert unit.liquid_removed > 0
    assert unit.mean_sat[-1] < INLET_SATURATION.mean()
