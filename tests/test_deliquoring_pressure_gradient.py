"""Mesh consistency of the ``DeliquoringStep`` liquid flux (issue #273).

The reduced Darcy flux is ``-k_rl * d(p_liq/p_thresh)/d(z/height)``, so on any
grid it must equal the analytic pressure gradient of the prescribed state.
Real phases and a ``Cake`` from ``drying_cake_factory`` enter through the
public ``Phases`` setter. The balance tests prescribe gas pressure, threshold
pressure and residual saturation and need no solver; the refinement test runs
``solve_unit`` with CVode on a 2 cm cake at a fixed physical duration.
"""

import numpy as np
import pytest

from PharmaPy.SolidLiquidSep import DeliquoringStep


NUM_SPECIES = 3  # [-], water/ethanol/carrier order in the shared cake fixture
MESHES = (4, 9)  # [-], axial cell counts; unequal to each other and to NUM_SPECIES

P_ATM = 1.01325e5  # [Pa], ambient pressure at the outlet face
DELTA_P = 5.0e4  # [Pa], gas pressure drop across the cake
P_THRESH = 1.0e4  # [Pa], threshold pressure; DELTA_P / P_THRESH = 5 [-]
SAT_INF = 0.2  # [-], irreducible saturation of a moderately fine cake

# Closure constants of ``DeliquoringStep.material_balance``.
PORE_SIZE_INDEX = 5  # [-]
RELATIVE_PERMEABILITY_EXPONENT = 3.4  # [-]

# Roundoff allowance for differencing face fluxes of order DELTA_P / P_THRESH
# over cells of width 1 / max(MESHES); the unnormalized flux is wrong by the
# factor 1 / num_nodes, eleven orders of magnitude above it.
BALANCE_RTOL = 1e-10  # [-]
BALANCE_ATOL = 1e-10  # [-], per unit non-dimensional time

CAKE_HEIGHT = 0.02  # [m], laboratory-scale cake for the refinement study
UNIT_DIAMETER = 0.01  # [m], ``DeliquoringStep`` default cross-section
RUNTIME = 5.0  # [s], leaves the cake partly drained (mean saturation near 0.3)
REFINEMENT_MESHES = (10, 20, 40, 80)  # [-], successive doublings
FORMAL_ORDER = 1.0  # [-], first-order upwind finite volumes
# Accepted observed order [-]. The measured values are 0.82 and 0.89; without
# the cell-width normalization they are -0.38 and 0.14.
ORDER_BAND = (0.5 * FORMAL_ORDER, 1.5 * FORMAL_ORDER)


def _balance_rates(drying_cake_factory, num_nodes, p_gas, sat_star, conc_star):
    """Evaluate the deliquoring balances on a prescribed reduced state.

    Parameters
    ----------
    drying_cake_factory : callable
        Fixture constructing a production cake with real liquid/solid phases.
    num_nodes : int
        Number of axial cells [-].
    p_gas : numpy.ndarray, shape (num_nodes + 1,)
        Gas pressure on the cell faces, inlet to outlet [Pa].
    sat_star : numpy.ndarray, shape (num_nodes,)
        Reduced saturation per cell [-].
    conc_star : numpy.ndarray, shape (num_nodes, NUM_SPECIES)
        Reduced liquid concentration per cell and species [-].

    Returns
    -------
    dsat_star_dtheta : numpy.ndarray, shape (num_nodes,)
        Reduced-saturation rate per unit non-dimensional time [-].
    dconc_dtheta : numpy.ndarray, shape (num_nodes, NUM_SPECIES)
        Reduced-concentration rate per unit non-dimensional time [-].
    cell_width : numpy.ndarray, shape (num_nodes,)
        Cell widths on z/height [-].
    """
    unit = DeliquoringStep(num_nodes=num_nodes)
    unit.Phases = drying_cake_factory()
    unit.p_gas = p_gas  # [Pa]
    unit.p_thresh = P_THRESH  # [Pa]
    unit.sat_inf = SAT_INF  # [-]

    states = np.column_stack((sat_star, conc_star)).ravel()  # [-]
    rates = unit.unit_model(0.0, states).reshape(num_nodes, NUM_SPECIES + 1)

    return rates[:, 0], rates[:, 1:], unit.delta_z


@pytest.mark.unit
@pytest.mark.parametrize("num_nodes", MESHES)
def test_saturated_cake_drains_at_the_gas_pressure_gradient(
        drying_cake_factory, num_nodes):
    """A saturated cake drains at the reduced gas pressure drop on any mesh.

    Uniform saturation removes the capillary gradient and a reduced
    saturation of one makes the relative permeability one, so every interior
    and outlet face carries the flux ``DELTA_P / P_THRESH``. Only the first
    cell, behind the closed inlet face, loses liquid; the others exchange
    solute by upwind advection at that flux.
    """
    p_gas = np.linspace(P_ATM + DELTA_P, P_ATM, num_nodes + 1)  # [Pa]
    sat_star = np.ones(num_nodes)  # [-]
    height = (np.arange(num_nodes) + 0.5) / num_nodes  # [-], cell centers
    conc_star = np.column_stack((
        0.8 - 0.6 * height,
        0.1 + 0.5 * height**2,
        0.3 + 0.2 * np.sin(4.0 * height),
    ))  # [-], opposite trends and a nonmonotone profile

    dsat_star, dconc, cell_width = _balance_rates(
        drying_cake_factory, num_nodes, p_gas, sat_star, conc_star)

    liquid_flux = DELTA_P / P_THRESH  # [-], reduced Darcy flux
    expected_dsat_star = np.zeros(num_nodes)  # [-] per non-dimensional time
    expected_dsat_star[0] = -liquid_flux / cell_width[0]
    # Saturation is one, so the pore-liquid holdup per cell is its width.
    expected_dconc = np.zeros((num_nodes, NUM_SPECIES))  # [-] per non-dim. time
    expected_dconc[1:] = (
        -(1 - SAT_INF) * liquid_flux * np.diff(conc_star, axis=0)
        / cell_width[1:, np.newaxis]
    )

    np.testing.assert_allclose(dsat_star, expected_dsat_star,
                               rtol=BALANCE_RTOL, atol=BALANCE_ATOL)
    np.testing.assert_allclose(dconc, expected_dconc,
                               rtol=BALANCE_RTOL, atol=BALANCE_ATOL)
    assert dsat_star @ cell_width == pytest.approx(-liquid_flux,
                                                   rel=BALANCE_RTOL)


@pytest.mark.unit
@pytest.mark.parametrize("num_nodes", MESHES)
def test_capillary_flux_follows_the_capillary_pressure_gradient(
        drying_cake_factory, num_nodes):
    """Capillary redistribution uses the gradient of the capillary pressure.

    With no applied gas pressure drop, the reduced capillary pressure
    ``sat_star**(-1 / PORE_SIZE_INDEX)`` is prescribed linear in z/height, so
    its gradient is the slope on every mesh. Each interior face then carries
    the slope times the relative permeability of its upwind cell, and both
    boundary faces are closed.
    """
    p_gas = np.full(num_nodes + 1, P_ATM)  # [Pa]
    height = (np.arange(num_nodes) + 0.5) / num_nodes  # [-], cell centers
    capillary_intercept = 1.1  # [-], reduced capillary pressure at the inlet
    capillary_slope = 0.6  # [-], per unit z/height
    sat_star = (capillary_intercept
                + capillary_slope * height)**(-PORE_SIZE_INDEX)  # [-], 0.07 to 0.62
    conc_star = np.tile([0.7, 0.2, 0.4], (num_nodes, 1))  # [-], uniform liquid

    dsat_star, dconc, cell_width = _balance_rates(
        drying_cake_factory, num_nodes, p_gas, sat_star, conc_star)

    face_flux = np.zeros(num_nodes + 1)  # [-], inlet face to outlet face
    face_flux[1:-1] = (
        sat_star[:-1]**RELATIVE_PERMEABILITY_EXPONENT * capillary_slope)
    expected_dsat_star = -np.diff(face_flux) / cell_width  # [-] per non-dim. time

    np.testing.assert_allclose(dsat_star, expected_dsat_star,
                               rtol=BALANCE_RTOL, atol=BALANCE_ATOL)
    # Liquid of uniform composition keeps it while it moves between cells.
    np.testing.assert_allclose(dconc, 0.0, atol=BALANCE_ATOL)


def _drained_cake(drying_cake_factory, num_nodes):
    """Deliquor a saturated cake of fixed height for a fixed physical time.

    Parameters
    ----------
    drying_cake_factory : callable
        Fixture constructing a production cake with real liquid/solid phases.
    num_nodes : int
        Number of axial cells [-].

    Returns
    -------
    mean_saturation : float
        Height-averaged saturation after ``RUNTIME`` [-].
    liquid_removed : float
        Pore liquid drained after ``RUNTIME`` [kg].
    sat_inf : float
        Irreducible saturation of the cake [-].

    Notes
    -----
    Cake volume is linear in the total number distribution, so scaling the
    fixture distribution sets the height without changing size weights,
    porosity or threshold pressure.
    """
    reference = drying_cake_factory()
    cross_section = np.pi * UNIT_DIAMETER**2 / 4.0  # [m**2]
    height_scale = CAKE_HEIGHT * cross_section / reference.cake_vol  # [-]
    cake = drying_cake_factory(
        size_grid_um=reference.Solid_1.x_distrib,  # [um]
        csd_number=reference.Solid_1.distrib * height_scale,  # [#/um]
        saturation=1.0,  # [-]
    )

    unit = DeliquoringStep(num_nodes=num_nodes, diam_unit=UNIT_DIAMETER)
    unit.Phases = cake
    unit.CakePhase.z_external = np.array([0.0, unit.cake_height])  # [m]
    assert unit.cake_height == pytest.approx(CAKE_HEIGHT)

    unit.solve_unit(deltaP=DELTA_P, runtime=RUNTIME, verbose=False)

    return unit.mean_sat[-1], unit.liquid_removed, unit.sat_inf


@pytest.mark.assimulo
@pytest.mark.integration
def test_drainage_converges_at_first_order_under_mesh_refinement(
        drying_cake_factory):
    """Saturation and drained liquid converge when only the mesh is refined.

    Material, geometry, pressure drop and physical duration are fixed. The
    change between successive mesh doublings must shrink at the formal order
    of the upwind scheme, for the mean saturation and for the drained mass.
    """
    pytest.importorskip("assimulo")

    results = np.array([
        _drained_cake(drying_cake_factory, num_nodes)
        for num_nodes in REFINEMENT_MESHES
    ])  # columns: mean saturation [-], liquid removed [kg], sat_inf [-]
    mean_saturation, liquid_removed, sat_inf = results.T

    assert np.all(liquid_removed > 0), "fixture must drain liquid"
    assert np.all((mean_saturation > sat_inf) & (mean_saturation < 1)), (
        "fixture must leave a partly drained cake")

    for values in (mean_saturation, liquid_removed):
        change = np.abs(np.diff(values))  # between successive doublings
        observed_order = np.log2(change[:-1] / change[1:])  # [-]
        assert np.all(observed_order > ORDER_BAND[0])
        assert np.all(observed_order < ORDER_BAND[1])
