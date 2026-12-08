"""Fidelity of the refactored solid-liquid separation units.

`Filter` and `DeliquoringStep` were moved onto `MultiPhaseVessel`, and the
standard they are held to is the current unit in `SolidLiquidSep`: the
physics is meant to be unchanged, so the numbers must be reproduced before
anything about them is revisited. These tests drive the legacy unit and the
refactored one on the same charge and compare filtration times, the filter's
input checks, pressure-dependent resistances and cake masses, the
deliquoring constants, initial reduced state, right-hand side and profiles,
the deliquoring's published results, liquid accounting and outlet cake, and
the deliquoring saturation floor and input validation. Two removal
diagnostics branches no deliquoring run takes - a liquid inventory that
grows, by roundoff or by more - are driven through `retrieve_results`, the
method the integrators call, on trajectories built from a real run. The
deliquoring flux is held to the analytic pressure gradient on two meshes and
its drainage to convergence under mesh refinement (issue #273), and its
runtime boundary - refused durations, a zero duration and one below the
guard the original used to apply - to the original's (issue #292).

Two differences are expected and are asserted as such rather than tuned away:

* **Quadrature.** The refactored stack integrates a distribution with the
  rectangle rule, because the FVM stores cell averages, where the legacy
  `getMoments` uses the trapezoid. Anything that reaches the crystal size
  distribution therefore differs by O(dx): the filtration time gap must
  shrink with the grid, the charge mass - and so the crystals a cake hands
  on - differs by exactly the end-node weights, and the deliquoring
  constants inherit the porosity's mean-size gap
  (`DELIQUORING_CONSTANTS_RTOL`).
* **Step cap.** `AssimuloBackend` merges its options over a default
  `maxh` of 1 s, so passing `options={}` no longer lifts it. Deliquoring runs
  here for 1e5 to 1e7 s, so the refactored `DeliquoringStep` asks for the
  original's uncapped CVode step itself and the backends need no options.

Integration tests in the Assimulo lane: the legacy reference unit needs
Assimulo. About a minute, most of it the three filtration grids up to 8000
nodes, whose packed-bed porosity is an O(N**2) Python loop.
"""

import copy
import json
import os

import numpy as np
import pytest

pytestmark = [pytest.mark.assimulo, pytest.mark.integration]
pytest.importorskip("assimulo", reason="the reference unit needs assimulo")

from PharmaPy.IntegratorBackends import AssimuloBackend, ScipyBackend
from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.MixedPhases import Cake, Slurry
from PharmaPy.Phases import LiquidPhase as LegacyLiquid
from PharmaPy.Phases import SolidPhase as LegacySolid
from PharmaPy.Phases_Refactored import LiquidPhase as Liquid
from PharmaPy.Phases_Refactored import SolidPhase as Solid
from PharmaPy.SolidLiquidSep import DELIQUORING_SATURATION_FLOOR
from PharmaPy.SolidLiquidSep import DeliquoringStep as LegacyDeliquoring
from PharmaPy.SolidLiquidSep import Filter as LegacyFilter
from PharmaPy.SolidLiquidSep_Refactored import DeliquoringStep, Filter

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

MASSFRAC_SOLID = [0, 0, 1, 0, 0]
MASSFRAC_LIQUID = [0, 0, 0, 0, 1]
# Species D in the solvent: its contrast rho_j - C_mean is well away from
# zero, unlike a pure liquid's, so a wrong reference concentration shows.
MASSFRAC_MIXTURE = [0, 0, 0, 0.3, 0.7]  # [-]

FILT_DIAM = 0.3       # [m]
ALPHA = 1e10          # [m/kg]
RESIST_MEDIUM = 1e9   # [1/m]
DELTA_P = 5e4         # [Pa]

VOL_LIQUID = 2750e-6  # [m**3]
MASS_SOLID = VOL_LIQUID * 2.4e-2 * 1e3  # [kg]

# Where both sides evaluate the same expression on the same inputs, they may
# differ by float64 roundoff only; the measured differences are at most
# 1.3e-15 (relative) and 0.0 (absolute, reduced concentrations).
ROUNDOFF_TOL = 1e-12  # [-]


def size_grid(num_nodes=500):
    """Uniform crystal size grid, for a charge on either stack.

    Parameters
    ----------
    num_nodes : int, optional
        Number of grid nodes [-].

    Returns
    -------
    numpy.ndarray
        Crystal sizes [um], evenly spaced from 1 to 500, shape
        ``(num_nodes,)``.
    """

    return np.linspace(1, 500, num_nodes)


def legacy_phases(x_grid, mass=MASS_SOLID, vol_liquid=VOL_LIQUID,
                  massfrac_liquid=MASSFRAC_LIQUID, data_path=DATA_PATH):
    """An old solid and liquid. `distrib` is read as a volume-fraction shape.

    Parameters
    ----------
    x_grid : numpy.ndarray
        Size grid [um], shape ``(num_nodes,)``.
    mass : float, optional
        Solid mass [kg].
    vol_liquid : float, optional
        Liquid volume [m**3].
    massfrac_liquid : list of float, optional
        Liquid mass fractions [-], in database species order.
    data_path : str, optional
        Compound database.

    Returns
    -------
    tuple
        Legacy liquid and solid phases.
    """

    liquid = LegacyLiquid(path_thermo=data_path, vol=vol_liquid,
                          mass_frac=massfrac_liquid)
    solid = LegacySolid(data_path, mass=mass, x_distrib=x_grid,
                        distrib=np.ones_like(x_grid),
                        mass_frac=MASSFRAC_SOLID)

    return liquid, solid


def refactored_phases(x_grid, vol_slurry, density, mass=MASS_SOLID,
                      vol_liquid=VOL_LIQUID, massfrac_liquid=MASSFRAC_LIQUID,
                      data_path=DATA_PATH):
    """The same physical phases on the refactored stack.

    Parameters
    ----------
    x_grid : numpy.ndarray
        Size grid [um], shape ``(num_nodes,)``.
    vol_slurry : float
        Slurry volume of the legacy charge [m**3].
    density : float
        Crystal density [kg/m**3].
    mass : float, optional
        Solid mass [kg].
    vol_liquid : float, optional
        Liquid volume [m**3].
    massfrac_liquid : list of float, optional
        Liquid mass fractions [-], in database species order.
    data_path : str, optional
        Compound database.

    Returns
    -------
    tuple
        Refactored liquid and solid phases.

    Notes
    -----
    Handing the refactored solid the same raw array would NOT give the same
    distribution: the legacy phase reads it as a volume-fraction shape, this
    stack reads it as a number density per m**3 of slurry. The legacy solid
    is converted with ``OneDFVMMechanism.from_legacy_phase``, the bridge the
    flowsheet uses, so both units see one physical distribution.
    """

    liquid = Liquid(data_path, vol=vol_liquid, mass_frac=massfrac_liquid,
                    name_solv="solvent")
    solid = Solid(data_path, mass=mass, mass_frac=MASSFRAC_SOLID)

    _, legacy_solid = legacy_phases(x_grid, mass=mass, vol_liquid=vol_liquid,
                                    massfrac_liquid=massfrac_liquid,
                                    data_path=data_path)

    solid.mechanisms = OneDFVMMechanism.from_legacy_phase(
        legacy_solid, solid, vol_slurry=vol_slurry,
        target_components="C", solvent_name="solvent", density=density,
    )

    return liquid, solid


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------


def filtration_times(num_nodes, backend=AssimuloBackend):
    """Legacy and refactored filtration time on one charge.

    Parameters
    ----------
    num_nodes : int
        Nodes of the uniform size grid [-] (``size_grid``).
    backend : type, optional
        Integrator backend class of the refactored filter, built with no
        options; the legacy filter runs on CVode.

    Returns
    -------
    tuple of float
        Legacy and refactored filtration times [s]: the last output time of
        each run, which its terminal event ends.
    """

    x_grid = size_grid(num_nodes)

    liquid, solid = legacy_phases(x_grid)
    slurry = Slurry()
    slurry.Phases = (solid, liquid)

    reference = LegacyFilter(FILT_DIAM, ALPHA, RESIST_MEDIUM)
    reference.Phases = slurry
    reference.solve_unit(deltaP=DELTA_P, verbose=False)

    vol_slurry = VOL_LIQUID + solid.vol

    new_liquid, new_solid = refactored_phases(x_grid, vol_slurry,
                                             solid.getDensity())

    candidate = Filter(FILT_DIAM, deltaP=DELTA_P, alpha=ALPHA,
                       resist_medium=RESIST_MEDIUM, integrator=backend())
    candidate.Phases = [new_liquid, new_solid]

    time, _ = candidate.solve_unit(runtime=1e4, verbose=False)

    return float(reference.timeProf[-1]), float(np.asarray(time)[-1])


def test_filter_converges_to_the_legacy_filtration_time():
    """
    The gap is the distribution quadrature, so it must shrink with the grid.
    """

    gaps = []

    for num_nodes in (500, 2000, 8000):
        reference, candidate = filtration_times(num_nodes)
        gaps.append(abs(candidate - reference) / reference)

    gaps = np.array(gaps)

    assert np.all(np.diff(gaps) < 0), gaps
    assert gaps[0] < 5e-3, gaps
    assert gaps[-1] < 5e-4, gaps


def test_filter_agrees_across_backends():
    """The controller formulation keeps it an ODE, so scipy must handle it."""

    _, assimulo = filtration_times(500, AssimuloBackend)
    _, scipy = filtration_times(500, ScipyBackend)

    assert abs(scipy - assimulo) / assimulo < 1e-3


def test_filter_offers_both_outlets():
    """The original dropped the filtrate; the cake stays the default output."""

    x_grid = size_grid(200)
    liquid, solid = legacy_phases(x_grid)
    vol_slurry = VOL_LIQUID + solid.vol

    new_liquid, new_solid = refactored_phases(x_grid, vol_slurry,
                                             solid.getDensity())

    unit = Filter(FILT_DIAM, deltaP=DELTA_P, alpha=ALPHA,
                  resist_medium=RESIST_MEDIUM, integrator=AssimuloBackend())
    unit.Phases = [new_liquid, new_solid]

    outlet = unit.Outlet

    assert set(outlet) == {"cake", "filtrate"}
    assert unit.default_output == "cake"
    assert outlet["filtrate"] is not None


def solved_filter(vol_liquid=VOL_LIQUID, mass=MASS_SOLID, slurry_div=1,
                  num_nodes=200, slurry_outlet=False):
    """A refactored filter on one charge, solved on the scipy backend.

    Parameters
    ----------
    vol_liquid : float, optional
        Liquid volume of the charge [m**3].
    mass : float, optional
        Solid mass of the charge [kg].
    slurry_div : float, optional
        Number of filtration cycles the charge is split into [-].
    num_nodes : int, optional
        Nodes of the uniform size grid [-] (``size_grid``).
    slurry_outlet : bool, optional
        If True, set the filter's outlet to a template of its own slurry,
        liquid and solid, before solving; otherwise keep the default
        filtrate connection.

    Returns
    -------
    unit : Filter
        The solved filter.
    filtration_time : float
        Its filtration time [s], the last output time.
    held_start : float
        Liquid the filter held at the start [kg].
    held_end : float
        Liquid the filter held at the end [kg].
    """

    x_grid = size_grid(num_nodes)
    _, solid = legacy_phases(x_grid, mass=mass, vol_liquid=vol_liquid)
    vol_slurry = vol_liquid + solid.vol

    new_liquid, new_solid = refactored_phases(
        x_grid, vol_slurry, solid.getDensity(), mass=mass,
        vol_liquid=vol_liquid)

    unit = Filter(FILT_DIAM, deltaP=DELTA_P, alpha=ALPHA,
                  resist_medium=RESIST_MEDIUM, slurry_div=slurry_div,
                  integrator=ScipyBackend())
    unit.Phases = [new_liquid, new_solid]

    if slurry_outlet:
        unit.Outlet = unit.Phases.to_stream()

    time, _ = unit.solve_unit(runtime=1e4, verbose=False)
    held = unit.result.mass_j_liquid0.sum(axis=1)  # [kg]

    return unit, float(np.asarray(time)[-1]), held[0], held[-1]


def test_filter_slurry_div_reports_one_cycle():
    """A charge split into N cycles takes as long as one N-th of it alone.

    The whole charge is still filtered, so it yields N times the filtrate.
    The vessel used to count the filtrate against one cycle's liquid while
    holding all of it, so for N > 1 no filtrate ever left.
    """

    _, time_div, start_div, end_div = solved_filter(
        vol_liquid=2 * VOL_LIQUID, mass=2 * MASS_SOLID, slurry_div=2)
    _, time_one, start_one, end_one = solved_filter()

    np.testing.assert_allclose(time_div, time_one, rtol=1e-3)
    np.testing.assert_allclose(start_div - end_div, 2 * (start_one - end_one),
                               rtol=1e-3)


def test_filter_drains_only_liquid_through_a_set_outlet():
    """A slurry template set as the outlet still drains only the filtrate.

    Crystals do not pass the filter medium, so the filtrate connection maps
    the liquid alone, whatever template it is given, as the default
    connection does. Mapping the solid as well would split the Darcy draw
    between the phases by volume and draw crystals out of the cake.
    """

    unit_set, time_set, start_set, end_set = solved_filter(slurry_outlet=True)
    unit_default, time_default, start_default, end_default = solved_filter()

    mappings = unit_set.outlet_connections[0].phase_mappings
    assert [mapping.source_phaseref.phase_type
            for mapping in mappings] == ["liquid"]

    np.testing.assert_allclose(time_set, time_default, rtol=ROUNDOFF_TOL)
    np.testing.assert_allclose(start_set - end_set,
                               start_default - end_default, rtol=ROUNDOFF_TOL)
    np.testing.assert_allclose(
        unit_set.Outlet["cake"].Solids[0].mass,
        unit_default.Outlet["cake"].Solids[0].mass, rtol=ROUNDOFF_TOL)
    assert end_set < 0.2 * start_set  # anti-vacuity: the filter drained


def test_filter_reports_the_cake_it_hands_on():
    """The published cake is the cake in the outlet, for a split charge too.

    The original filters one portion per call and reports that portion's
    cake. This filter drains all ``slurry_div`` cycles of its charge side by
    side and hands the whole cake on, so the dry cake it reports is the
    crystals of its outlet: for a charge split in two, twice the cake of a
    single cycle.
    """

    unit_div, *_ = solved_filter(vol_liquid=2 * VOL_LIQUID,
                                 mass=2 * MASS_SOLID, slurry_div=2)
    unit_one, *_ = solved_filter()

    dry_div = unit_div.result.mass_cake_dry[-1]  # [kg]
    wet_div = unit_div.result.mass_cake_wet[-1]  # [kg]
    cake_solid = unit_div.Outlet["cake"].Solids[0]

    np.testing.assert_allclose(dry_div, cake_solid.mass, rtol=ROUNDOFF_TOL)
    np.testing.assert_allclose(
        dry_div, 2 * unit_one.result.mass_cake_dry[-1], rtol=ROUNDOFF_TOL)
    np.testing.assert_allclose(
        wet_div, 2 * unit_one.result.mass_cake_wet[-1], rtol=ROUNDOFF_TOL)
    assert dry_div > 0  # anti-vacuity: the cake holds crystals


def cell_average_charge_mass(num_nodes, vol_solid, mass=MASS_SOLID,
                             vol_liquid=VOL_LIQUID):
    """The legacy charge as the refactored stack counts it [kg].

    Parameters
    ----------
    num_nodes : int
        Nodes of the uniform size grid [-].
    vol_solid : float
        Crystal volume of the legacy charge [m**3].
    mass : float, optional
        Solid mass of the legacy charge [kg].
    vol_liquid : float, optional
        Liquid volume of the charge [m**3].

    Returns
    -------
    float
        Solid mass of the refactored charge [kg].

    Notes
    -----
    The legacy solid gives every node of its uniform volume-fraction shape
    one num_nodes-th of the crystal volume under trapezoid weights, which are
    half a cell at the two end nodes. The refactored distribution holds cell
    averages integrated with the rectangle rule, full cells everywhere, so
    the end nodes count twice and the crystal volume fraction phi grows by
    ``1 + 2/num_nodes``. The slurry volume its mechanism derives from the
    liquid, ``V_l / (1 - phi)``, grows with it, and the mass is
    ``rho_s * phi * V_l / (1 - phi)``: the charge times
    ``(1 + 2/N) / (1 - (2/N) V_s/V_l)``. The excess falls as 1/N, the O(dx)
    quadrature gap: 1.02 % on 200 nodes, 0.10 % on 2000, 0.026 % on 8000.
    """

    end_node_excess = 2 / num_nodes  # [-], two end nodes at twice their weight

    return (mass * (1 + end_node_excess)
            / (1 - end_node_excess * vol_solid / vol_liquid))


def test_filter_cake_keeps_its_crystals():
    """Draining the liquid leaves the crystal mass of the cake unchanged.

    The crystals are counted per m**3 of slurry, so the cake's population
    balance must follow the filter's liquid and keep the crystal count as
    that liquid leaves; before, the cake reported no crystals at all.
    """

    num_nodes = 200
    x_grid = size_grid(num_nodes)
    _, solid = legacy_phases(x_grid)
    new_liquid, new_solid = refactored_phases(
        x_grid, VOL_LIQUID + solid.vol, solid.getDensity())

    unit = Filter(FILT_DIAM, deltaP=DELTA_P, alpha=ALPHA,
                  resist_medium=RESIST_MEDIUM, integrator=ScipyBackend())
    unit.Phases = [new_liquid, new_solid]
    unit.compile_structure()
    mass_before = unit.Phases.Solids[0].mass  # [kg]

    unit.solve_unit(runtime=1e4, verbose=False)
    held = unit.result.mass_j_liquid0.sum(axis=1)  # [kg]
    cake_solid = unit.Outlet["cake"].Solids[0]

    # anti-vacuity: most of the liquid has left
    assert held[-1] < 0.2 * held[0]
    np.testing.assert_allclose(
        mass_before, cell_average_charge_mass(num_nodes, solid.vol),
        rtol=ROUNDOFF_TOL)
    np.testing.assert_allclose(cake_solid.mass, mass_before, rtol=1e-9)


# Size nodes of the filter charges that check inputs and resistances, the
# grid `solved_filter` uses, and of those whose times are compared, the
# grid on which `test_filter_converges_to_the_legacy_filtration_time`
# bounds the quadrature gap of the filtration time by FILTRATION_TIME_RTOL.
FILTER_CHECK_NODES = 200
FILTER_TIME_NODES = 500
FILTRATION_TIME_RTOL = 5e-3  # [-]

# The porosity with the filter's own diameter carries the quadrature gap of
# the mean size, as the deliquoring constants do (see
# DELIQUORING_CONSTANTS_RTOL): measured 2.2e-7 on 200 nodes and 5.7e-7 on
# 500 for FILT_DIAM, and 7.3e-8 and 2.0e-7 on the wet-to-dry cake ratio.
FILTER_POROSITY_RTOL = 1e-6  # [-]

# The dry cake over time normalised by the run length, legacy against
# refactored: the filtration law's quadrature gap plus linear
# interpolation between output rows; measured 1.8e-4 and 2.0e-4 (scipy and
# Assimulo) on FILTER_TIME_NODES nodes.
CAKE_RECOVERY_ATOL = 1e-3  # [-]

# The refactored run ends on the terminal event, which the integrator
# locates to its tolerance (rtol 1e-6); measured 5.9e-6 off the analytical
# completion time on FILTER_TIME_NODES nodes with Assimulo.
COMPLETION_TIME_RTOL = 1e-4  # [-]

# A slurry with less liquid than its cake's pores: 10 mL against the 24 mL
# the packed crystals of MASS_SOLID hold.
VOL_LIQUID_DRY = 1e-5  # [m**3]

# A cake resistance [m/kg] whose product with the solids concentration
# (24 kg/m**3) overflows float64, so the completion time is infinite.
ALPHA_OVERFLOW = 1e308  # [m/kg]

# A compressible cake on a compacting medium: alpha = ALPHA * (dP /
# DELTA_P)**CAKE_COMPRESSIBILITY and Rm = RESIST_MEDIUM * (dP /
# DELTA_P)**MEDIUM_COMPRESSIBILITY. Assumed exponents, within the 0 to 1
# of the usual power-law compressibility index; any nonzero value makes
# the resistances depend on the pressure drop.
CAKE_COMPRESSIBILITY = 0.5  # [-]
MEDIUM_COMPRESSIBILITY = 0.2  # [-]

# A filtrate past its end point [-], relative, as an integrator stepping
# over the terminal event within its tolerance (rtol 1e-6) may report.
FILTRATE_OVERSTEP = 1e-8  # [-]


def cake_resistance_at(delta_p):
    """Specific resistance of a compressible cake [m/kg] at a pressure drop.

    Parameters
    ----------
    delta_p : float
        Pressure drop [Pa].

    Returns
    -------
    float
        ``ALPHA * (delta_p / DELTA_P)**CAKE_COMPRESSIBILITY`` [m/kg].
    """

    return ALPHA * (delta_p / DELTA_P)**CAKE_COMPRESSIBILITY


def medium_resistance_at(delta_p):
    """Resistance of a compacting filter medium [1/m] at a pressure drop.

    Parameters
    ----------
    delta_p : float
        Pressure drop [Pa].

    Returns
    -------
    float
        ``RESIST_MEDIUM * (delta_p / DELTA_P)**MEDIUM_COMPRESSIBILITY`` [1/m].
    """

    return RESIST_MEDIUM * (delta_p / DELTA_P)**MEDIUM_COMPRESSIBILITY


def legacy_filter(x_grid, vol_liquid=VOL_LIQUID, alpha=ALPHA,
                  resist_medium=RESIST_MEDIUM):
    """A legacy filter charged with the standard slurry.

    Parameters
    ----------
    x_grid : numpy.ndarray
        Size grid [um], shape ``(num_nodes,)``.
    vol_liquid : float, optional
        Liquid volume [m**3].
    alpha : float or callable, optional
        Specific cake resistance [m/kg], or a function of the pressure drop
        [Pa] returning it.
    resist_medium : float or callable, optional
        Medium resistance [1/m], or a function of the pressure drop [Pa]
        returning it.

    Returns
    -------
    tuple
        The legacy filter and its solid.
    """

    liquid, solid = legacy_phases(x_grid, vol_liquid=vol_liquid)
    slurry = Slurry()
    slurry.Phases = (solid, liquid)

    unit = LegacyFilter(FILT_DIAM, alpha, resist_medium)
    unit.Phases = slurry

    return unit, solid


def refactored_filter(x_grid, vol_liquid=VOL_LIQUID, alpha=ALPHA,
                      resist_medium=RESIST_MEDIUM, delta_p=DELTA_P,
                      backend=ScipyBackend):
    """The refactored twin of `legacy_filter`, with its phases set.

    Parameters
    ----------
    x_grid : numpy.ndarray
        Size grid [um], shape ``(num_nodes,)``.
    vol_liquid : float, optional
        Liquid volume [m**3].
    alpha : float or callable, optional
        Specific cake resistance [m/kg], or a function of the pressure drop
        [Pa] returning it.
    resist_medium : float or callable, optional
        Medium resistance [1/m], or a function of the pressure drop [Pa]
        returning it.
    delta_p : float, optional
        Pressure drop [Pa].
    backend : type, optional
        Integrator backend class, built with no options.

    Returns
    -------
    Filter
        The refactored filter.
    """

    _, solid = legacy_phases(x_grid, vol_liquid=vol_liquid)

    new_liquid, new_solid = refactored_phases(
        x_grid, vol_liquid + solid.vol, solid.getDensity(),
        vol_liquid=vol_liquid)

    unit = Filter(FILT_DIAM, deltaP=delta_p, alpha=alpha,
                  resist_medium=resist_medium, integrator=backend())
    unit.Phases = [new_liquid, new_solid]

    return unit


@pytest.mark.parametrize(("alpha", "resist_medium"), [
    (0.0, RESIST_MEDIUM), (-ALPHA, RESIST_MEDIUM), (np.nan, RESIST_MEDIUM),
    (np.inf, RESIST_MEDIUM), (ALPHA, -RESIST_MEDIUM), (ALPHA, np.nan),
    (ALPHA, np.inf),
])
def test_filter_rejects_the_resistances_the_original_rejects(alpha,
                                                             resist_medium):
    """Numeric alpha must be finite and positive, Rm finite and nonnegative."""

    with pytest.raises(ValueError, match="resistance") as legacy_error:
        LegacyFilter(FILT_DIAM, alpha, resist_medium)

    with pytest.raises(ValueError) as error:
        Filter(FILT_DIAM, alpha=alpha, resist_medium=resist_medium)

    assert str(error.value) == str(legacy_error.value)


def test_filter_accepts_a_medium_without_resistance():
    """
    Zero medium resistance passes the constructor in both, as in the original.
    """

    LegacyFilter(FILT_DIAM, ALPHA, 0.0)
    unit = Filter(FILT_DIAM, alpha=ALPHA, resist_medium=0.0)

    assert unit.r_medium == 0.0


FILTER_SOLVE_REJECTIONS = {
    # case: (liquid [m**3], alpha, medium resistance, pressure drop [Pa])
    "zero_pressure_drop": (VOL_LIQUID, ALPHA, RESIST_MEDIUM, 0.0),
    "nan_pressure_drop": (VOL_LIQUID, ALPHA, RESIST_MEDIUM, np.nan),
    "liquid_short_of_the_pores": (VOL_LIQUID_DRY, ALPHA, RESIST_MEDIUM,
                                  DELTA_P),
    "negative_alpha_at_pressure": (VOL_LIQUID, lambda delta_p: -ALPHA,
                                   RESIST_MEDIUM, DELTA_P),
    "nan_medium_at_pressure": (VOL_LIQUID, ALPHA, lambda delta_p: np.nan,
                               DELTA_P),
    "overflowing_completion_time": (VOL_LIQUID, ALPHA_OVERFLOW,
                                    RESIST_MEDIUM, DELTA_P),
}


@pytest.mark.parametrize("case", sorted(FILTER_SOLVE_REJECTIONS))
def test_filter_rejects_at_a_solve_what_the_original_rejects(case):
    """The pressure, the filtrate volume, the resolved resistances, the time.

    The messages are compared up to their first semicolon or full stop:
    the filtrate check reports the two volumes, which differ by the
    quadrature of the solid fraction.
    """

    vol_liquid, alpha, resist_medium, delta_p = FILTER_SOLVE_REJECTIONS[case]
    x_grid = size_grid(FILTER_CHECK_NODES)

    reference, _ = legacy_filter(x_grid, vol_liquid, alpha, resist_medium)

    with pytest.raises(ValueError) as legacy_error:
        reference.solve_unit(deltaP=delta_p, verbose=False)

    unit = refactored_filter(x_grid, vol_liquid, alpha, resist_medium,
                             delta_p)

    with pytest.raises(ValueError) as error:
        unit.solve_unit(runtime=1e4, verbose=False)

    def summary(message):
        """A message up to its first semicolon or full stop.

        Parameters
        ----------
        message : str
            Error message.

        Returns
        -------
        str
            The text before the first ``;`` or ``.``.
        """

        return message.replace(";", ".").split(".")[0]

    assert summary(str(error.value)) == summary(str(legacy_error.value))


def test_filter_rejects_a_charge_without_crystals():
    """A zero-solid feed is refused when it is attached, as in the original."""

    x_grid = size_grid(FILTER_CHECK_NODES)
    no_crystals = np.zeros_like(x_grid)  # [-], volume-fraction shape

    liquid = LegacyLiquid(path_thermo=DATA_PATH, vol=VOL_LIQUID,
                          mass_frac=MASSFRAC_LIQUID)
    solid = LegacySolid(DATA_PATH, mass=0, x_distrib=x_grid,
                        distrib=no_crystals, mass_frac=MASSFRAC_SOLID)
    slurry = Slurry()
    slurry.Phases = (solid, liquid)

    reference = LegacyFilter(FILT_DIAM, ALPHA, RESIST_MEDIUM)

    with pytest.raises(ValueError) as legacy_error:
        reference.Phases = slurry

    new_liquid = Liquid(DATA_PATH, vol=VOL_LIQUID, mass_frac=MASSFRAC_LIQUID,
                        name_solv="solvent")
    new_solid = Solid(DATA_PATH, mass=0, mass_frac=MASSFRAC_SOLID)
    new_solid.mechanisms = OneDFVMMechanism.from_legacy_phase(
        solid, new_solid, vol_slurry=VOL_LIQUID, target_components="C",
        solvent_name="solvent", density=solid.getDensity())

    unit = Filter(FILT_DIAM, deltaP=DELTA_P, alpha=ALPHA,
                  resist_medium=RESIST_MEDIUM, integrator=ScipyBackend())

    with pytest.raises(ValueError) as error:
        unit.Phases = [new_liquid, new_solid]

    assert "positive solid mass" in str(legacy_error.value)
    assert str(error.value) == str(legacy_error.value)


def test_filter_rejects_a_solid_without_a_size_distribution():
    """The cake correlations read the distribution, so there must be one.

    The original refuses a distribution that disagrees with the moments and
    mass its solid stores beside it, as a moment-mode crystallizer's stale
    seed does; its Slurry cannot hold a solid with no distribution at all.
    This stack computes moments and mass from the distribution, so what it
    can meet is a solid with none, and it refuses it in the same words.
    """

    x_grid = size_grid(FILTER_CHECK_NODES)
    liquid, solid = legacy_phases(x_grid)
    solid.distrib = 2 * solid.distrib  # [#/um], no longer the stored moments'
    slurry = Slurry()
    slurry.Phases = (solid, liquid)

    reference = LegacyFilter(FILT_DIAM, ALPHA, RESIST_MEDIUM)

    with pytest.raises(ValueError) as legacy_error:
        reference.Phases = slurry

    new_liquid = Liquid(DATA_PATH, vol=VOL_LIQUID, mass_frac=MASSFRAC_LIQUID,
                        name_solv="solvent")
    new_solid = Solid(DATA_PATH, mass=MASS_SOLID, mass_frac=MASSFRAC_SOLID)

    unit = Filter(FILT_DIAM, deltaP=DELTA_P, alpha=ALPHA,
                  resist_medium=RESIST_MEDIUM, integrator=ScipyBackend())

    with pytest.raises(ValueError) as error:
        unit.Phases = [new_liquid, new_solid]

    assert "size distribution" in str(legacy_error.value)
    assert str(error.value) == str(legacy_error.value)


def test_filter_resolves_callable_resistances_at_every_solve():
    """A pressure-dependent alpha and Rm are kept, and evaluated per solve.

    The original evaluates them at each solve's pressure drop and keeps the
    callables; one refactored unit is recompiled at the second pressure,
    since a refactored re-solve would filter its drained cake rather than
    a fresh portion. The filtration time at that pressure is compared on a
    fresh refactored unit.
    """

    x_grid = size_grid(FILTER_TIME_NODES)

    reference, _ = legacy_filter(x_grid, alpha=cake_resistance_at,
                                 resist_medium=medium_resistance_at)
    unit = refactored_filter(x_grid, alpha=cake_resistance_at,
                             resist_medium=medium_resistance_at)

    for delta_p in (DELTA_P, 2 * DELTA_P):
        time, _ = reference.solve_unit(deltaP=delta_p, verbose=False)

        unit.deltaP = delta_p
        unit.compile_structure()

        np.testing.assert_allclose(unit.params, reference.params,
                                   rtol=ROUNDOFF_TOL)

    assert callable(unit.alpha) and callable(unit.r_medium)
    # anti-vacuity: the second pressure resolved both resistances anew
    assert reference.params[0] > ALPHA and reference.params[1] > RESIST_MEDIUM

    fresh = refactored_filter(x_grid, alpha=cake_resistance_at,
                              resist_medium=medium_resistance_at,
                              delta_p=2 * DELTA_P, backend=AssimuloBackend)
    new_time, _ = fresh.solve_unit(runtime=1e4, verbose=False)

    legacy_duration = time[-1] - time[0]  # [s], the second batch's own clock
    assert np.asarray(new_time)[-1] == pytest.approx(
        legacy_duration, rel=FILTRATION_TIME_RTOL)


def test_filter_reports_the_original_cake_masses():
    """Dry and wet cake of one cycle, as the original's result has them.

    Both runs end on the filtrate end point, where the dry cake holds all
    the crystals of the cycle: the refactored charge's, which is the legacy
    one's times the quadrature factor of `cell_average_charge_mass`. The wet
    cake adds the liquid of the saturated pores, so its ratio to the dry one
    carries only the porosity's gap. Over time normalised by each run's
    length the dry cake follows the original's.
    """

    x_grid = size_grid(FILTER_TIME_NODES)

    reference, solid = legacy_filter(x_grid)
    reference.solve_unit(deltaP=DELTA_P, verbose=False)

    unit = refactored_filter(x_grid, backend=AssimuloBackend)
    unit.solve_unit(runtime=1e4, verbose=False)

    dry, wet = unit.result.mass_cake_dry, unit.result.mass_cake_wet  # [kg]
    dry_ref = reference.result.mass_cake_dry  # [kg]
    wet_ref = reference.result.mass_cake_wet  # [kg]

    np.testing.assert_allclose(
        dry[-1], cell_average_charge_mass(FILTER_TIME_NODES, solid.vol),
        rtol=ROUNDOFF_TOL)
    np.testing.assert_allclose(dry_ref[-1], MASS_SOLID, rtol=ROUNDOFF_TOL)
    np.testing.assert_allclose(wet[-1] / dry[-1], wet_ref[-1] / dry_ref[-1],
                               rtol=FILTER_POROSITY_RTOL)
    assert wet[-1] > dry[-1]  # anti-vacuity: the pores hold liquid

    recovery = np.interp(reference.timeProf / reference.timeProf[-1],
                         unit.timeProf / unit.timeProf[-1],
                         dry / dry[-1])  # [-]
    np.testing.assert_allclose(recovery, dry_ref / dry_ref[-1], rtol=0,
                               atol=CAKE_RECOVERY_ATOL)
    # anti-vacuity: the cake builds up from nothing
    assert abs(dry[0]) <= ROUNDOFF_TOL * dry[-1]

    # The completion time of the filtration law, which the original also
    # publishes, is where the integrated run stops.
    assert unit.timeProf[-1] == pytest.approx(unit.time_filt,
                                              rel=COMPLETION_TIME_RTOL)
    assert unit.time_filt == pytest.approx(reference.time_filt,
                                           rel=FILTRATION_TIME_RTOL)

    for name in ("mass_cake_dry", "mass_cake_wet"):
        assert (unit.result.di_fstates[name]
                == reference.result.di_fstates[name])


def test_filter_caps_the_dry_cake_at_the_crystals_of_a_cycle():
    """A filtrate past its end point recovers no more crystals than there are.

    The original caps the recovered fraction at one, so an integrator that
    oversteps the terminal event does not report crystals the cycle never
    held. The cake masses are evaluated on a filtrate history that oversteps.
    """

    unit = refactored_filter(size_grid(FILTER_CHECK_NODES))
    unit.compile_structure()

    filtrate = unit.mass_crit * np.array(
        [0.5, 1.0, 1.0 + FILTRATE_OVERSTEP])  # [kg]
    dry, wet = unit.cake_mass_history(filtrate)  # [kg]

    np.testing.assert_allclose(dry[0], 0.5 * unit.mass_solids,
                               rtol=ROUNDOFF_TOL)
    assert dry[1] == unit.mass_solids
    assert dry[2] == unit.mass_solids
    assert wet[2] == wet[1]


# ---------------------------------------------------------------------------
# Deliquoring
# ---------------------------------------------------------------------------


NUM_NODES_CAKE = 20

# The liquid the deliquoring cake is given [m**3]: about four times the
# 0.024 L its pores hold, as a filter cake handed on with liquid above it,
# so the original's initial adjustment carries the rest.
VOL_LIQUID_CAKE = 1e-4  # [m**3]

# The refactored solid's moments are a rectangle rule over cell averages, the
# legacy one's a trapezoid. getPorosity reads the mean size mu_1/mu_0 from
# them, so the porosity differs by that quadrature, and sat_inf, p_thresh and
# theta_conv, which all take the porosity, inherit it; given rectangle-rule
# moments, the legacy getPorosity reproduces the refactored porosity to
# 1.6e-10. On the 500-node 1-500 um grid the gaps are 1.72e-7 (porosity),
# 1.07e-7 (sat_inf), 2.47e-7 (p_thresh) and 3.84e-7 (theta_conv). The
# distribution rises as 1/x**3 towards 1 um, so the gap only shrinks once
# the grid resolves that end: the porosity gap is 8.7e-8, 1.7e-7, 2.3e-7,
# 2.2e-7, 1.6e-7 and 1.0e-7 on 250, 500, 1000, 2000, 4000 and 8000 nodes.
# The largest constant gap measured on 250 to 4000 nodes is 5.2e-7
# (theta_conv, 1000 nodes); the bound sits above it. It also bounds what is
# computed from these constants: the right-hand side, relative to its largest
# rate, and the initial saturation of a cake raised to s_inf.
DELIQUORING_CONSTANTS_RTOL = 1e-6  # [-]

# Dimensionless times theta [-] at which the legacy profile has moved through
# the whole cake: the reduced saturation spans 0.34-0.47, 0.14-0.19 and
# 0.058-0.073. Since the particle-size unit fix (#74) the threshold pressure
# is 1e6 times what it was, so the reduced gas pressure that drives the
# drainage is 1e6 times smaller: at the 1e-4, 1e-3 and 1e-2 used before, the
# profile moves by at most 4.0e-4, 3.8e-3 and 2.9e-2, and below the top four
# cells by less than 1% of that. Measured with the pressure-gradient flux of
# issue #273.
DELIQUORING_THETAS = (10.0, 100.0, 1000.0)  # [-]

# The legacy reduced-saturation profile [-] must vary over the cake and must
# have drained even its wettest cell, or the comparison proves nothing.
PROFILE_MIN_SPREAD = 1e-3  # [-]
PROFILE_MAX_REDUCED_SATURATION = 0.99  # [-]

# Assimulo runs the original's solver (CVode BDF, SPGMR, rtol = atol = 1e-6)
# on the same equations, in seconds rather than theta; measured 9.6e-7,
# 6.1e-6 and 1.2e-5 at the three times. scipy's BDF at the same tolerances
# is a different integrator; measured 5.3e-5 at theta = 100.
ASSIMULO_PROFILE_RTOL = 1e-4  # [-]
SCIPY_PROFILE_RTOL = 1e-3  # [-]
PROFILE_ATOL = 1e-8  # [-]

# With the original's uncapped step, CVode takes the original's steps: 110,
# 161 and 224 against 110, 167 and 227 at the three times (one output row per
# step). The backends' default 1 s cap would take runtime / 1 s steps instead,
# 1.2e5 to 1.2e7 here, for the same answer: 115416 steps and 30.6 s rather
# than 2.2 s for the pytest run at theta = 10, and an extrapolated 50 min at
# theta = 1000.
STEP_COUNT_FACTOR = 2  # [-]

# Fine crystals, on which Wakeman's correlation saturates at one for every
# size class: s_inf = 1, so the reduced saturation is undefined.
FINE_SIZE_GRID = np.linspace(1, 10, 200)  # [um]


def deliquoring_pair(num_nodes=NUM_NODES_CAKE, x_grid=None, saturation=None,
                     massfrac_liquid=MASSFRAC_LIQUID, data_path=DATA_PATH):
    """A legacy deliquoring unit on a uniform cake, and that cake.

    Parameters
    ----------
    num_nodes : int, optional
        Axial cells of the cake [-].
    x_grid : numpy.ndarray, optional
        Size grid [um]; 500 nodes over 1-500 um by default.
    saturation : float, optional
        Uniform cake saturation [-]; a full cake by default.
    massfrac_liquid : list of float, optional
        Liquid mass fractions [-], in database species order.
    data_path : str, optional
        Compound database.

    Returns
    -------
    tuple
        The legacy unit, its cake, the cake's solid and the size grid [um].
    """

    if x_grid is None:
        x_grid = size_grid(500)

    liquid, solid = legacy_phases(x_grid, vol_liquid=VOL_LIQUID_CAKE,
                                  massfrac_liquid=massfrac_liquid,
                                  data_path=data_path)

    profile = None if saturation is None else np.full(num_nodes, saturation)
    cake = Cake(num_discr=num_nodes, saturation=profile)
    cake.Phases = (solid, liquid)

    reference = LegacyDeliquoring(num_nodes=num_nodes, diam_unit=0.01,
                                  resist_medium=RESIST_MEDIUM)
    reference.Phases = cake

    return reference, cake, solid, x_grid


def refactored_deliquoring(cake, solid, x_grid, backend=AssimuloBackend,
                           saturation_init=1.0,
                           massfrac_liquid=MASSFRAC_LIQUID,
                           data_path=DATA_PATH, num_nodes=NUM_NODES_CAKE):
    """The refactored twin of a legacy deliquoring unit's cake.

    Parameters
    ----------
    cake : Cake
        Legacy cake; its volume [m**3] and resistance [m/kg] are reused.
    solid : SolidPhase
        Legacy solid of the cake.
    x_grid : numpy.ndarray
        Size grid [um].
    backend : type, optional
        Integrator backend class, built with no options.
    saturation_init : float, optional
        Uniform initial saturation [-].
    massfrac_liquid : list of float, optional
        Liquid mass fractions [-], in database species order.
    data_path : str, optional
        Compound database.
    num_nodes : int, optional
        Axial cells of the cake [-].

    Returns
    -------
    DeliquoringStep
        The refactored unit, with its phases set.

    Notes
    -----
    The crystals are converted per m**3 of the cake's liquid plus crystals,
    the slurry volume ``MixedPhase.from_legacy`` uses for a legacy holdup,
    so wired to the refactored liquid they hold the legacy crystal mass up
    to the quadrature (``cell_average_charge_mass``). The deliquoring
    constants read only the shape of the distribution.
    """

    vol_slurry = VOL_LIQUID_CAKE + solid.vol  # [m**3]

    new_liquid, new_solid = refactored_phases(
        x_grid, vol_slurry, solid.getDensity(), vol_liquid=VOL_LIQUID_CAKE,
        massfrac_liquid=massfrac_liquid, data_path=data_path)

    unit = DeliquoringStep(
        num_nodes=num_nodes, cake_vol=cake.cake_vol, alpha=cake.alpha,
        deltaP=DELTA_P, diam_unit=0.01, resist_medium=RESIST_MEDIUM,
        saturation_init=saturation_init, integrator=backend(),
    )
    unit.Phases = [new_liquid, new_solid]

    return unit


def reduced_state(unit, row):
    """Reduced saturation and concentration of one refactored solver row.

    Parameters
    ----------
    unit : DeliquoringStep
        Solved or compiled refactored unit; its solver layout is read.
    row : numpy.ndarray
        One row of the solver states [-], the mechanism's two states.

    Returns
    -------
    tuple of numpy.ndarray
        Reduced saturation [-], shape ``(num_nodes,)``, and reduced
        concentration [-], shape ``(num_nodes, num_species)``.
    """

    collection = unit.solver_state_collection
    by_name = {key.name: np.asarray(row)[collection.slices[key]]
               for key in collection.keys}

    return (by_name["sat_red"],
            by_name["conc_star"].reshape(unit.num_nodes, -1))


def legacy_reduced_state(row, num_nodes=NUM_NODES_CAKE):
    """Reduced saturation and concentration of one legacy solver row.

    Parameters
    ----------
    row : numpy.ndarray
        One row of the legacy states [-], which interleaves them per cell:
        saturation, then each species.
    num_nodes : int, optional
        Axial cells of the cake [-].

    Returns
    -------
    tuple of numpy.ndarray
        Reduced saturation [-], shape ``(num_nodes,)``, and reduced
        concentration [-], shape ``(num_nodes, num_species)``.
    """

    nodes = np.asarray(row).reshape(num_nodes, -1)

    return nodes[:, 0], nodes[:, 1:]


def legacy_profile(theta):
    """The legacy reduced saturation after a dimensionless time.

    Parameters
    ----------
    theta : float
        Dimensionless deliquoring time [-].

    Returns
    -------
    tuple
        Reduced saturation per cell [-], shape ``(NUM_NODES_CAKE,)``; the
        same time in seconds [s]; the number of solver output rows, one per
        CVode step [-]; and the cake, solid and size grid [um] for the
        refactored twin.
    """

    # theta_conv only exists once a solve has run, and a solve drains the
    # cake it is given, so the profile is taken on a fresh one.
    reference, *_ = deliquoring_pair()
    reference.solve_unit(deltaP=DELTA_P, runtime=1.0, verbose=False)

    runtime = theta / reference.theta_conv  # [s]

    fresh, cake, solid, x_grid = deliquoring_pair()
    _, states = fresh.solve_unit(deltaP=DELTA_P, runtime=runtime,
                                 verbose=False)
    expected, _ = legacy_reduced_state(np.asarray(states)[-1])

    # The profile has to have gone somewhere, or this proves nothing.
    assert expected.max() - expected.min() > PROFILE_MIN_SPREAD
    assert expected.max() < PROFILE_MAX_REDUCED_SATURATION

    return expected, runtime, len(states), cake, solid, x_grid


def deliquoring_rates(sat_star, conc_star):
    """Legacy and refactored right-hand sides on one reduced state.

    Parameters
    ----------
    sat_star : numpy.ndarray
        Reduced saturation [-], shape ``(NUM_NODES_CAKE,)``.
    conc_star : numpy.ndarray
        Reduced concentration [-], shape ``(NUM_NODES_CAKE, num_species)``.

    Returns
    -------
    tuple of numpy.ndarray
        Legacy and refactored d(state)/d(theta) [-], each of shape
        ``(NUM_NODES_CAKE * (1 + num_species),)`` in the legacy layout: per
        cell, saturation then species.
    """

    reference, cake, solid, x_grid = deliquoring_pair()
    reference.solve_unit(deltaP=DELTA_P, runtime=1.0, verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid)
    unit.compile_structure()
    mechanism = unit.intraphase_processes[0].mechanism

    expected = reference.material_balance(0.0, sat_star, conc_star)
    actual = mechanism.material_balance(sat_star, conc_star).ravel()

    return expected, actual


def test_deliquoring_constants_match_the_original():
    """Everything solve_unit computed before integrating."""

    reference, cake, solid, x_grid = deliquoring_pair()
    reference.solve_unit(deltaP=DELTA_P, runtime=1.0, verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid)
    unit.compile_structure()

    # The porosity is where the quadrature gap enters; the rest inherit it.
    constants = {
        "porosity": (unit.porosity, cake.porosity),
        "sat_inf": (unit.sat_inf, reference.sat_inf),
        "p_thresh": (unit.p_thresh, reference.p_thresh),
        "theta_conv": (unit.theta_conv, reference.theta_conv),
    }

    for name, (actual, expected) in constants.items():
        assert actual == pytest.approx(
            expected, rel=DELIQUORING_CONSTANTS_RTOL), name


@pytest.mark.parametrize("massfrac_liquid",
                         [MASSFRAC_LIQUID, MASSFRAC_MIXTURE],
                         ids=["pure", "mixture"])
def test_deliquoring_initial_state_matches_the_original(massfrac_liquid):
    """The reduced state the solve starts from, concentration included.

    A uniform field reduces against its cell-width average, which is the
    field itself, so its reduced concentration is zero to roundoff.
    """

    reference, cake, solid, x_grid = deliquoring_pair(
        massfrac_liquid=massfrac_liquid)
    _, states = reference.solve_unit(deltaP=DELTA_P, runtime=1.0,
                                     verbose=False)
    expected_sat, expected_conc = legacy_reduced_state(np.asarray(states)[0])

    unit = refactored_deliquoring(cake, solid, x_grid,
                                  massfrac_liquid=massfrac_liquid)
    _, new_states = unit.solve_unit(runtime=1.0, verbose=False)
    sat_red, conc_star = reduced_state(unit, np.asarray(new_states)[0])

    np.testing.assert_allclose(sat_red, expected_sat, rtol=ROUNDOFF_TOL)
    np.testing.assert_allclose(conc_star, expected_conc, rtol=0,
                               atol=ROUNDOFF_TOL)
    np.testing.assert_allclose(unit.conc_mean_init, reference.conc_mean_init,
                               rtol=ROUNDOFF_TOL)


def test_deliquoring_absent_species_need_no_liquid_density(tmp_path):
    """A species the liquid does not hold needs no rho_liq (issue #425)."""

    with open(DATA_PATH) as handle:
        compounds = json.load(handle)

    # A is absent from MASSFRAC_LIQUID.
    del compounds["A"]["rho_liq"]
    data_path = str(tmp_path / "compounds_without_rho_liq_of_A.json")

    with open(data_path, "w") as handle:
        json.dump(compounds, handle)

    reference, cake, solid, x_grid = deliquoring_pair(data_path=data_path)
    reference.solve_unit(deltaP=DELTA_P, runtime=1.0, verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid, data_path=data_path)
    unit.compile_structure()

    # Database values and 0.0 placeholders, so they agree exactly.
    np.testing.assert_array_equal(unit.rho_j, reference.rho_j)
    assert unit.rho_j[0] == 0.0  # anti-vacuity: A is the placeholder


def test_deliquoring_species_balance_matches_the_original():
    """The right-hand side on an uneven profile, where the species move."""

    depth = (np.arange(NUM_NODES_CAKE) + 0.5) / NUM_NODES_CAKE  # [-], centres

    # A drained top over a wet bottom, and a different uneven profile for
    # each species, so liquid carries solute between unlike cells.
    sat_star = 0.3 + 0.6 * depth**2  # [-]
    conc_star = np.column_stack([
        0.05 * (species + 1) * np.cos((species + 1) * np.pi * depth)
        for species in range(len(MASSFRAC_LIQUID))
    ])  # [-]

    expected, actual = deliquoring_rates(sat_star, conc_star)

    species_rates = expected.reshape(NUM_NODES_CAKE, -1)[:, 1:]  # [-]
    assert np.abs(species_rates).max() > 0  # anti-vacuity: solute moves

    np.testing.assert_allclose(
        actual, expected, rtol=DELIQUORING_CONSTANTS_RTOL,
        atol=DELIQUORING_CONSTANTS_RTOL * np.abs(expected).max())


def test_deliquoring_balance_floors_a_drained_cell():
    """A cell at or just above s_inf takes the original's numerical floor.

    The concentration is uniform, so only the saturation balance acts.
    """

    sat_star = np.linspace(0.4, 0.9, NUM_NODES_CAKE)  # [-]
    sat_star[3] = 0.0  # [-], exactly at the irreducible saturation
    sat_star[7] = DELIQUORING_SATURATION_FLOOR / 16  # [-], under the floor
    conc_star = np.zeros((NUM_NODES_CAKE, len(MASSFRAC_LIQUID)))  # [-]

    expected, actual = deliquoring_rates(sat_star, conc_star)

    assert np.all(np.isfinite(expected))  # the original floors both cells

    np.testing.assert_allclose(
        actual, expected, rtol=DELIQUORING_CONSTANTS_RTOL,
        atol=DELIQUORING_CONSTANTS_RTOL * np.abs(expected).max())


def test_deliquoring_raises_a_drained_cake_to_the_residual_floor():
    """A cake drier than s_inf starts at it, with the original's warning."""

    saturation = 0.1  # [-], below this cake's s_inf of 0.27

    reference, cake, solid, x_grid = deliquoring_pair(saturation=saturation)

    with pytest.warns(UserWarning, match="residual floor"):
        _, states = reference.solve_unit(deltaP=DELTA_P, runtime=1.0,
                                         verbose=False)

    assert saturation < reference.sat_inf  # anti-vacuity: below the floor

    expected_red, _ = legacy_reduced_state(np.asarray(states)[0])
    expected = (expected_red * (1 - reference.sat_inf)
                + reference.sat_inf)  # [-]

    unit = refactored_deliquoring(cake, solid, x_grid,
                                  saturation_init=saturation)

    with pytest.warns(UserWarning, match="residual floor"):
        _, new_states = unit.solve_unit(runtime=1.0, verbose=False)

    sat_red, _ = reduced_state(unit, np.asarray(new_states)[0])

    assert np.all(sat_red > 0)  # the capillary term stays finite
    np.testing.assert_allclose(unit.saturation_profile(sat_red), expected,
                               rtol=DELIQUORING_CONSTANTS_RTOL)


def test_deliquoring_rejects_a_nonfinite_initial_saturation():
    """The original refuses a non-finite cake saturation; so does the twin."""

    reference, cake, solid, x_grid = deliquoring_pair(saturation=np.nan)

    with pytest.raises(ValueError, match="saturation must be finite"):
        reference.solve_unit(deltaP=DELTA_P, runtime=1.0, verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid,
                                  saturation_init=np.nan)

    with pytest.raises(ValueError, match="saturation_init must be a finite"):
        unit.compile_structure()


def test_deliquoring_rejects_an_irreducible_saturation_of_one():
    """With s_inf = 1 there is no reduced saturation to integrate."""

    reference, cake, solid, x_grid = deliquoring_pair(x_grid=FINE_SIZE_GRID)

    with pytest.raises(ValueError, match="irreducible saturation s_inf=1.0"):
        reference.solve_unit(deltaP=DELTA_P, runtime=1.0, verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid)

    with pytest.raises(ValueError, match="irreducible saturation s_inf=1.0"):
        unit.compile_structure()


@pytest.mark.parametrize("theta", DELIQUORING_THETAS)
def test_deliquoring_profile_matches_the_original(theta):
    """The saturation profile, after a run that actually moves it.

    The same integrator with the original's uncapped step also takes the
    original's steps.
    """

    expected, runtime, legacy_rows, cake, solid, x_grid = legacy_profile(theta)

    unit = refactored_deliquoring(cake, solid, x_grid)
    _, new_states = unit.solve_unit(runtime=runtime, verbose=False)
    sat_red, _ = reduced_state(unit, np.asarray(new_states)[-1])

    np.testing.assert_allclose(sat_red, expected, rtol=ASSIMULO_PROFILE_RTOL,
                               atol=PROFILE_ATOL)
    assert len(new_states) <= STEP_COUNT_FACTOR * legacy_rows


def test_deliquoring_runs_on_the_scipy_backend():
    """The original's profile on scipy's BDF too, to its own tolerance."""

    expected, runtime, _, cake, solid, x_grid = legacy_profile(
        DELIQUORING_THETAS[1])

    unit = refactored_deliquoring(cake, solid, x_grid, ScipyBackend)
    _, new_states = unit.solve_unit(runtime=runtime, verbose=False)
    sat_red, _ = reduced_state(unit, np.asarray(new_states)[-1])

    np.testing.assert_allclose(sat_red, expected, rtol=SCIPY_PROFILE_RTOL,
                               atol=PROFILE_ATOL)


def test_deliquoring_declares_only_the_cake_profile():
    """
    No phase inventory, matching the original, and no output that needs one.
    """

    reference, cake, solid, x_grid = deliquoring_pair()
    unit = refactored_deliquoring(cake, solid, x_grid)
    unit.compile_structure()

    names = {key.name for key in unit.solver_state_collection.keys}
    assert names == {"sat_red", "conc_star"}

    # mole_conc is computed from mass_j, which is deliberately not a state.
    output_names = {key.name for key in unit.output_state_collection.keys}
    assert "mole_conc" not in output_names


# ---------------------------------------------------------------------------
# Deliquoring: published results and the outlet cake
# ---------------------------------------------------------------------------


# CVode may drop a requested output time that falls inside its last step
# (SolidLiquidSep.Filter.solve_unit documents the same); asked for the
# legacy times, the refactored run returned 57 of 58 before issue #273 and
# returns 111 of 111 and 218 of 218 at theta = 10 and 1000 now. The
# profiles are compared at the times both have, at least this share.
MIN_SHARED_ROWS = 0.9  # [-]

# One cell's reduced saturation raised this far [-] above a full cake grows
# its pore liquid by about 8e-17 kg: twenty times the float64 resolution at
# the 0.021 kg the pores hold (3.5e-18 kg), and ten times less than the
# original's roundoff allowance, 8 * 20 cells * eps * 0.021 kg = 8.3e-16 kg.
ROUNDOFF_SATURATION_RISE = 1e-13  # [-]

# Liquids whose mass fractions [-] sum to one with a negative entry for D:
# by 1e-18, a roundoff residue whose concentration (-8.9e-16 kg/m**3) lies
# inside the original's clipping allowance, num_species * eps *
# max(abs(concentration)) = 9.9e-13 kg/m**3; and by 0.05, which does not.
MASSFRAC_ROUNDOFF_NEGATIVE = [0, 0, 0, -1e-18, 1]  # [-]
MASSFRAC_NEGATIVE = [0, 0, 0, -0.05, 1.05]  # [-]


def deliquoring_runtime(theta, massfrac_liquid=MASSFRAC_LIQUID):
    """Duration of a deliquoring run to a dimensionless time.

    Parameters
    ----------
    theta : float
        Dimensionless deliquoring time [-].
    massfrac_liquid : list of float, optional
        Liquid mass fractions [-], in database species order.

    Returns
    -------
    float
        The same time in seconds [s], from the legacy ``theta_conv``, which
        only exists once a solve has run; a throwaway unit is solved for it.
    """

    reference, *_ = deliquoring_pair(massfrac_liquid=massfrac_liquid)
    reference.solve_unit(deltaP=DELTA_P, runtime=1.0, verbose=False)

    return theta / reference.theta_conv  # [s]


def solved_deliquoring_pair(theta, massfrac_liquid=MASSFRAC_LIQUID,
                            on_legacy_times=False):
    """Legacy and refactored deliquoring after the same run.

    Parameters
    ----------
    theta : float
        Dimensionless deliquoring time of the run [-].
    massfrac_liquid : list of float, optional
        Liquid mass fractions [-], in database species order.
    on_legacy_times : bool, optional
        Ask the refactored run for the legacy output times [s] rather than
        for the run's duration.

    Returns
    -------
    tuple
        The solved legacy unit; the solved refactored unit; the liquid each
        was given [kg], legacy first, read before the solves update it; the
        refactored crystals before the run [kg]; and the legacy solid.
    """

    runtime = deliquoring_runtime(theta, massfrac_liquid)  # [s]

    reference, cake, solid, x_grid = deliquoring_pair(
        massfrac_liquid=massfrac_liquid)
    given_legacy = cake.Liquid_1.mass  # [kg]
    reference.solve_unit(deltaP=DELTA_P, runtime=runtime, verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid,
                                  massfrac_liquid=massfrac_liquid)
    given = unit.Phases.Liquids[0].mass  # [kg]
    unit.compile_structure()
    crystals = unit.Phases.Solids[0].mass  # [kg]

    if on_legacy_times:
        unit.solve_unit(time_grid=reference.timeProf, verbose=False)
    else:
        unit.solve_unit(runtime=runtime, verbose=False)

    return reference, unit, (given_legacy, given), crystals, solid


def refactored_layout(unit, legacy_rows):
    """Legacy solver rows in a refactored unit's solver layout.

    Parameters
    ----------
    unit : DeliquoringStep
        Compiled refactored unit; its solver layout is read.
    legacy_rows : numpy.ndarray
        Legacy reduced states [-], shape ``(num_times, num_nodes * (1 +
        num_species))``, per cell saturation then each species.

    Returns
    -------
    numpy.ndarray
        The same states [-], shape ``(num_times, num_states)``.
    """

    collection = unit.solver_state_collection
    legacy_rows = np.atleast_2d(np.asarray(legacy_rows, dtype=float))
    states = np.empty((len(legacy_rows), collection.dim))

    for index, row in enumerate(legacy_rows):
        sat_red, conc_star = legacy_reduced_state(row)
        by_name = {"sat_red": sat_red, "conc_star": conc_star.reshape(-1)}

        for key in collection.keys:
            states[index, collection.slices[key]] = by_name[key.name]

    return states


@pytest.mark.parametrize("massfrac_liquid",
                         [MASSFRAC_LIQUID, MASSFRAC_MIXTURE],
                         ids=["pure", "mixture"])
@pytest.mark.parametrize("theta", DELIQUORING_THETAS)
def test_deliquoring_liquid_accounting_matches_the_original(theta,
                                                            massfrac_liquid):
    """Removed and initially adjusted liquid, species by species.

    The removal comes from the integrated profile, so it carries the
    profile's integration tolerance. The initial adjustment comes from the
    initial state alone, the liquid given less what the pores hold, so it
    carries only the porosity's quadrature gap.
    """

    reference, unit, *_ = solved_deliquoring_pair(theta, massfrac_liquid)

    # anti-vacuity: liquid was blown out, and the pores could not take all
    # that the cake was given
    assert reference.liquid_removed > 0
    assert reference.liquid_initial_adjustment > 0

    np.testing.assert_allclose(unit.liquid_removed_species,
                               reference.liquid_removed_species,
                               rtol=ASSIMULO_PROFILE_RTOL)
    assert unit.liquid_removed == pytest.approx(reference.liquid_removed,
                                                rel=ASSIMULO_PROFILE_RTOL)
    np.testing.assert_allclose(unit.liquid_removed_mass_frac,
                               reference.liquid_removed_mass_frac,
                               rtol=0, atol=ROUNDOFF_TOL)

    np.testing.assert_allclose(unit.liquid_initial_adjustment_species,
                               reference.liquid_initial_adjustment_species,
                               rtol=DELIQUORING_CONSTANTS_RTOL)
    assert unit.liquid_initial_adjustment == pytest.approx(
        reference.liquid_initial_adjustment, rel=DELIQUORING_CONSTANTS_RTOL)

    assert unit.removal_diagnostics_valid is True
    assert reference.removal_diagnostics_valid is True

    # The same numbers on the result, under the original's field names.
    result, legacy_result = unit.result, reference.result
    np.testing.assert_allclose(result.liquid_removed_species,
                               legacy_result.liquid_removed_species,
                               rtol=ASSIMULO_PROFILE_RTOL)
    np.testing.assert_allclose(result.liquid_initial_adjustment_species,
                               legacy_result.liquid_initial_adjustment_species,
                               rtol=DELIQUORING_CONSTANTS_RTOL)
    assert result.liquid_initial_adjustment == pytest.approx(
        legacy_result.liquid_initial_adjustment,
        rel=DELIQUORING_CONSTANTS_RTOL)
    assert result.removal_diagnostics_valid is True
    assert (result.mass_liquid_removed[0]
            == legacy_result.mass_liquid_removed[0] == 0)
    assert result.mass_liquid_removed[-1] == pytest.approx(
        legacy_result.mass_liquid_removed[-1], rel=ASSIMULO_PROFILE_RTOL)


@pytest.mark.parametrize("theta", DELIQUORING_THETAS)
def test_deliquoring_hands_on_the_retained_cake(theta):
    """The outlet holds the crystals and the pore liquid the cake retains.

    Mass balance on the original's own accounting: the liquid the cake was
    given is the liquid it retains, plus what the gas blew out, plus the
    initial adjustment - the liquid its pores could not hold. The pores
    hold porosity * cake volume of the liquid at its own density, for a
    full cake; the two units' porosities, which differ by the quadrature
    of the mean size, are the whole of the gap between their adjustments.
    """

    reference, unit, given, crystals, solid = solved_deliquoring_pair(
        theta, MASSFRAC_MIXTURE)
    given_legacy, given_new = given  # [kg]

    outlet_liquid = unit.Outlet.Liquids[0]
    outlet_solid = unit.Outlet.Solids[0]
    legacy_liquid = reference.Outlet.Liquid_1

    # The pore liquid retained, and its composition, as the original's.
    assert outlet_liquid.mass == pytest.approx(legacy_liquid.mass,
                                               rel=ASSIMULO_PROFILE_RTOL)
    np.testing.assert_allclose(outlet_liquid.mass_frac,
                               legacy_liquid.mass_frac, rtol=0,
                               atol=ROUNDOFF_TOL)
    # anti-vacuity: not handed on unchanged
    assert outlet_liquid.mass < 0.5 * given_new

    # The crystals are kept: the refactored charge's, which is the legacy
    # one's times the quadrature factor.
    num_nodes = len(solid.x_distrib)
    np.testing.assert_allclose(outlet_solid.mass, crystals, rtol=ROUNDOFF_TOL)
    np.testing.assert_allclose(
        outlet_solid.mass,
        cell_average_charge_mass(num_nodes, solid.vol,
                                 vol_liquid=VOL_LIQUID_CAKE),
        rtol=ROUNDOFF_TOL)
    np.testing.assert_allclose(reference.Outlet.Solid_1.mass, MASS_SOLID,
                               rtol=ROUNDOFF_TOL)

    # given = retained + removed + adjustment, species by species.
    for given_mass, retained, accounting in (
            (given_legacy, legacy_liquid, reference),
            (given_new, outlet_liquid, unit)):
        given_species = given_mass * np.asarray(MASSFRAC_MIXTURE)  # [kg]
        np.testing.assert_allclose(
            retained.mass * np.asarray(retained.mass_frac)
            + accounting.liquid_removed_species
            + accounting.liquid_initial_adjustment_species,
            given_species, rtol=0, atol=ROUNDOFF_TOL * given_mass)

    # What the pores held at the start: porosity * cake volume * the
    # liquid's density, given mass over given volume, for a full cake.
    cake = reference.CakePhase
    pores_legacy = (cake.porosity * cake.cake_vol
                    * given_legacy / VOL_LIQUID_CAKE)  # [kg]
    pores_new = (unit.porosity * unit.cake_vol
                 * given_new / VOL_LIQUID_CAKE)  # [kg]

    assert legacy_liquid.mass + reference.liquid_removed == pytest.approx(
        pores_legacy, rel=ROUNDOFF_TOL)
    assert outlet_liquid.mass + unit.liquid_removed == pytest.approx(
        pores_new, rel=ROUNDOFF_TOL)
    assert given_legacy - reference.liquid_initial_adjustment == pytest.approx(
        pores_legacy, rel=ROUNDOFF_TOL)
    assert given_new - unit.liquid_initial_adjustment == pytest.approx(
        pores_new, rel=ROUNDOFF_TOL)
    assert pores_new / pores_legacy == pytest.approx(
        unit.porosity / cake.porosity, rel=ROUNDOFF_TOL)


def test_deliquoring_published_profiles_match_the_original():
    """Every published profile and history, at the original's output times.

    The refactored run is asked for the legacy output times, and the rows
    both return are compared: saturation, concentration, the mass of each
    species per cake volume and per cake mass, the mean saturation and the
    liquid removed so far.
    """

    reference, unit, *_ = solved_deliquoring_pair(
        DELIQUORING_THETAS[-1], MASSFRAC_MIXTURE, on_legacy_times=True)

    shared = np.isin(reference.timeProf, unit.timeProf)
    rows = np.isin(unit.timeProf, reference.timeProf)

    assert shared.mean() >= MIN_SHARED_ROWS and shared[-1]
    # anti-vacuity: the profile has moved through the cake
    assert np.ptp(reference.satProf[-1]) > PROFILE_MIN_SPREAD

    names = list(reference.name_species)
    pairs = {
        "satProf": (unit.satProf, reference.satProf),
        "mean_sat": (unit.mean_sat, reference.mean_sat),
        "result.saturation": (unit.result.saturation,
                              reference.result.saturation),
        "result.mean_saturation_value": (
            unit.result.mean_saturation_value,
            reference.result.mean_saturation_value),
        "result.mass_liquid_removed": (unit.result.mass_liquid_removed,
                                       reference.result.mass_liquid_removed),
    }

    for name in names:
        for field in ("concPerSpecies", "concPerVolElement",
                      "massCompPerCakeUnitVolume", "massjPerMassCake"):
            pairs[f"{field}[{name}]"] = (getattr(unit, field)[name],
                                         getattr(reference, field)[name])

        pairs[f"result.mass_conc[{name}]"] = (
            unit.result.mass_conc[name], reference.result.mass_conc[name])

    for label, (actual, expected) in pairs.items():
        actual = np.asarray(actual)[rows]
        expected = np.asarray(expected)[shared]

        np.testing.assert_allclose(
            actual, expected, rtol=ASSIMULO_PROFILE_RTOL,
            atol=ASSIMULO_PROFILE_RTOL * np.abs(expected).max(),
            err_msg=label)

    np.testing.assert_allclose(unit.timeProf[rows],
                               reference.timeProf[shared], rtol=0, atol=0)
    np.testing.assert_allclose(unit.mass_conc, reference.mass_conc,
                               rtol=ROUNDOFF_TOL)
    np.testing.assert_array_equal(unit.result.z, reference.result.z)

    for name in ("mean_saturation_value", "mass_liquid_removed",
                 "liquid_initial_adjustment"):
        assert (unit.result.di_fstates[name]
                == reference.result.di_fstates[name])


def test_deliquoring_rejects_a_negative_concentration():
    """A liquid concentration below zero beyond roundoff is refused."""

    reference, cake, solid, x_grid = deliquoring_pair(
        massfrac_liquid=MASSFRAC_NEGATIVE)

    with pytest.raises(ValueError) as legacy_error:
        reference.solve_unit(deltaP=DELTA_P, runtime=1.0, verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid,
                                  massfrac_liquid=MASSFRAC_NEGATIVE)

    with pytest.raises(ValueError) as error:
        unit.compile_structure()

    assert "must be nonnegative" in str(legacy_error.value)
    assert str(error.value) == str(legacy_error.value)


def test_deliquoring_clears_a_roundoff_negative_concentration():
    """A negative concentration within roundoff is a species that is absent.

    Both units set it to zero, so the species is absent (issue #425), and
    deliquor the cake as if the liquid were pure.
    """

    reference, cake, solid, x_grid = deliquoring_pair(
        massfrac_liquid=MASSFRAC_ROUNDOFF_NEGATIVE)
    reference.solve_unit(deltaP=DELTA_P, runtime=1.0, verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid,
                                  massfrac_liquid=MASSFRAC_ROUNDOFF_NEGATIVE)
    # anti-vacuity: the liquid does carry the negative residue
    assert unit.Phases.Liquids[0].mass_conc[3] < 0

    unit.solve_unit(runtime=1.0, verbose=False)

    np.testing.assert_array_equal(unit.rho_j, reference.rho_j)
    assert unit.rho_j[3] == 0.0  # D is absent in both
    np.testing.assert_allclose(unit.liquid_removed_species,
                               reference.liquid_removed_species,
                               rtol=ASSIMULO_PROFILE_RTOL)
    np.testing.assert_allclose(unit.liquid_initial_adjustment_species,
                               reference.liquid_initial_adjustment_species,
                               rtol=DELIQUORING_CONSTANTS_RTOL)


def test_deliquoring_flags_an_inventory_increase_as_the_original_does():
    """Liquid that grows along a run invalidates the removal diagnostics.

    The model only drains the cake, so no run of it takes this branch; the
    trajectory of a real run read backwards does, a cake refilling. Both
    units are handed it through retrieve_results, the method their
    integrators call. Both warn, report the signed removal, and give no
    removal composition.
    """

    runtime = deliquoring_runtime(DELIQUORING_THETAS[1], MASSFRAC_MIXTURE)
    reference, cake, solid, x_grid = deliquoring_pair(
        massfrac_liquid=MASSFRAC_MIXTURE)
    theta, states = reference.solve_unit(deltaP=DELTA_P, runtime=runtime,
                                         verbose=False)
    refilling = np.asarray(states)[::-1]  # [-]

    unit = refactored_deliquoring(cake, solid, x_grid,
                                  massfrac_liquid=MASSFRAC_MIXTURE)
    unit.compile_structure()

    with pytest.warns(RuntimeWarning, match="diagnostics are invalid"):
        reference.retrieve_results(theta, refilling)

    with pytest.warns(RuntimeWarning, match="diagnostics are invalid"):
        unit.retrieve_results(np.asarray(theta) / unit.theta_conv,
                              refactored_layout(unit, refilling))

    assert reference.liquid_removed < 0  # anti-vacuity: the liquid grew
    assert unit.removal_diagnostics_valid is False
    assert unit.result.removal_diagnostics_valid is False
    assert np.all(np.isnan(unit.liquid_removed_mass_frac))
    assert np.all(np.isnan(reference.liquid_removed_mass_frac))

    # The same reduced states, so only the constants differ.
    np.testing.assert_allclose(unit.liquid_removed_species,
                               reference.liquid_removed_species,
                               rtol=DELIQUORING_CONSTANTS_RTOL)
    expected = reference.result.mass_liquid_removed  # [kg]
    np.testing.assert_allclose(
        unit.result.mass_liquid_removed, expected,
        rtol=DELIQUORING_CONSTANTS_RTOL,
        atol=DELIQUORING_CONSTANTS_RTOL * np.abs(expected).max())


def test_deliquoring_reads_a_roundoff_increase_as_no_removal():
    """An inventory increase within float64 roundoff is no removal at all.

    A two-row trajectory: a full cake, then the same cake with one cell's
    reduced saturation ROUNDOFF_SATURATION_RISE higher. Both units floor
    the removal to zero and keep their diagnostics valid.
    """

    reference, cake, solid, x_grid = deliquoring_pair()
    theta, states = reference.solve_unit(deltaP=DELTA_P, runtime=1.0,
                                         verbose=False)
    initial = np.asarray(states)[0]
    risen = initial.copy()
    risen[0] += ROUNDOFF_SATURATION_RISE  # [-], cell 0's reduced saturation
    trajectory = np.vstack((initial, risen))  # [-]
    times = np.asarray(theta)[:2]  # [-]

    unit = refactored_deliquoring(cake, solid, x_grid)
    unit.compile_structure()

    reference.retrieve_results(times, trajectory)
    unit.retrieve_results(times / unit.theta_conv,
                          refactored_layout(unit, trajectory))

    # anti-vacuity: the cake did hold more liquid at the second row
    assert unit.mean_sat[1] > unit.mean_sat[0]

    for accounting in (reference, unit):
        assert accounting.removal_diagnostics_valid is True
        np.testing.assert_array_equal(accounting.result.mass_liquid_removed,
                                      [0.0, 0.0])
        np.testing.assert_array_equal(accounting.liquid_removed_species,
                                      np.zeros(len(MASSFRAC_LIQUID)))


def test_deliquoring_rejects_a_nonfinite_inventory():
    """A trajectory that loses its numbers is refused, not reported."""

    reference, cake, solid, x_grid = deliquoring_pair()
    theta, states = reference.solve_unit(deltaP=DELTA_P, runtime=1.0,
                                         verbose=False)
    trajectory = np.array(np.asarray(states)[:2])  # [-]
    trajectory[1, 0] = np.nan  # [-], cell 0's reduced saturation
    times = np.asarray(theta)[:2]  # [-]

    unit = refactored_deliquoring(cake, solid, x_grid)
    unit.compile_structure()

    with pytest.raises(ValueError) as legacy_error:
        reference.retrieve_results(times, trajectory)

    with pytest.raises(ValueError) as error:
        unit.retrieve_results(times / unit.theta_conv,
                              refactored_layout(unit, trajectory))

    assert "finite, positive retained liquid" in str(legacy_error.value)
    assert str(error.value) == str(legacy_error.value)


def test_filter_cake_feeds_the_deliquoring_step():
    """A refactored Filter's cake is a refactored DeliquoringStep's charge.

    The original's chain hands its Filter's outlet Cake to its
    DeliquoringStep; here a copy of the refactored Filter's cake, as
    Connections passes one, is the refactored step's phases. The cake's
    volume and resistance come from the original filter's Cake, as the
    other deliquoring tests take theirs: the refactored phases carry no
    Cake to derive them from. The deliquoring runs in the filter's own
    cross section.

    The two chains differ in what the filters leave in the cake, by the
    quadrature of the solid fraction; the pores hold the same liquid, so
    the retained and removed liquid agree to the integration tolerance and
    the difference lands in the initial adjustment, whole.
    """

    x_grid = size_grid(FILTER_CHECK_NODES)

    legacy_filter_unit, _ = legacy_filter(x_grid)
    legacy_filter_unit.solve_unit(deltaP=DELTA_P, verbose=False)
    legacy_cake = legacy_filter_unit.Outlet
    given_legacy = legacy_cake.Liquid_1.mass  # [kg]

    reference = LegacyDeliquoring(num_nodes=NUM_NODES_CAKE,
                                  diam_unit=FILT_DIAM,
                                  resist_medium=RESIST_MEDIUM)
    reference.Phases = legacy_cake

    new_filter = refactored_filter(x_grid)
    new_filter.compile_structure()
    charge_crystals = new_filter.Phases.Solids[0].mass  # [kg]
    new_filter.solve_unit(runtime=1e4, verbose=False)

    cake = copy.deepcopy(new_filter.Outlet["cake"])
    given = cake.Liquids[0].mass  # [kg]

    unit = DeliquoringStep(
        num_nodes=NUM_NODES_CAKE, cake_vol=legacy_cake.cake_vol,
        alpha=legacy_cake.alpha, deltaP=DELTA_P, diam_unit=FILT_DIAM,
        resist_medium=RESIST_MEDIUM, integrator=AssimuloBackend())
    unit.Phases = cake
    unit.compile_structure()

    runtime = DELIQUORING_THETAS[1] / unit.theta_conv  # [s]
    reference.solve_unit(deltaP=DELTA_P, runtime=runtime, verbose=False)
    unit.solve_unit(runtime=runtime, verbose=False)

    retained = unit.Outlet.Liquids[0].mass  # [kg]
    legacy_retained = reference.Outlet.Liquid_1.mass  # [kg]

    assert reference.liquid_removed > 0.1 * given_legacy  # anti-vacuity

    assert retained == pytest.approx(legacy_retained,
                                     rel=ASSIMULO_PROFILE_RTOL)
    assert unit.liquid_removed == pytest.approx(reference.liquid_removed,
                                                rel=ASSIMULO_PROFILE_RTOL)
    assert (unit.liquid_initial_adjustment
            - reference.liquid_initial_adjustment) == pytest.approx(
        given - given_legacy, rel=0,
        abs=DELIQUORING_CONSTANTS_RTOL * given_legacy)
    assert given == pytest.approx(retained + unit.liquid_removed
                                  + unit.liquid_initial_adjustment,
                                  rel=ROUNDOFF_TOL)

    # The crystals of the filter's charge, through both units.
    np.testing.assert_allclose(unit.Outlet.Solids[0].mass, charge_crystals,
                               rtol=ROUNDOFF_TOL)
    # The filter's own phases are untouched by the copy's deliquoring.
    assert new_filter.Phases.Liquids[0].mass == given


# ---------------------------------------------------------------------------
# Deliquoring: the flux on any mesh (issue #273)
# ---------------------------------------------------------------------------


# Unequal axial cell counts [-], neither of them the five liquid species, for
# the balance on a prescribed state. The pressures prescribed there are
# linear in z/height, so their discrete gradients are exact and the balance
# differs from its analytic value by float64 roundoff (ROUNDOFF_TOL):
# measured at most 2.9e-15 of the largest rate. A flux left as a pressure
# difference is 1/num_nodes of the gradient, wrong by 0.75 and 0.89.
BALANCE_MESHES = (4, 9)  # [-]

# Wakeman's closure constants in the original's balance (Destro et al. 2021):
# the pore-size distribution index and the relative-permeability exponent.
PORE_SIZE_INDEX = 5  # [-]
RELATIVE_PERMEABILITY_EXPONENT = 3.4  # [-]

# Reduced capillary pressure sat_star**(-1/PORE_SIZE_INDEX) [-], prescribed
# linear in z/height: its value at the inlet face and its slope. They put the
# reduced saturation between about 0.08 and 0.53, so the relative
# permeability differs from cell to cell.
CAPILLARY_INTERCEPT = 1.1  # [-]
CAPILLARY_SLOPE = 0.6  # [-], per unit z/height

# Mesh doublings [-] of the refinement study, run for the duration of
# DELIQUORING_THETAS[0]. The upwind finite volumes are first order
# (FORMAL_ORDER), so the change in drained liquid between doublings, relative
# to the liquid drained, should halve at each doubling. ORDER_BAND, half to
# one and a half times the formal order, is the accepted band of
# tests/test_deliquoring_pressure_gradient.py; the measured orders are 1.13
# and 1.13. A flux left as a pressure difference halves the drained liquid at
# every doubling instead, so that relative change stays near one: its orders
# are -0.22 and -0.04.
REFINEMENT_MESHES = (10, 20, 40, 80)  # [-]
FORMAL_ORDER = 1.0  # [-], first-order upwind finite volumes
ORDER_BAND = (0.5 * FORMAL_ORDER, 1.5 * FORMAL_ORDER)  # [-]


def compiled_deliquoring(num_nodes):
    """A compiled refactored unit on the fidelity cake, and its mechanism.

    Parameters
    ----------
    num_nodes : int
        Axial cells of the cake [-].

    Returns
    -------
    tuple
        The refactored ``DeliquoringStep``, compiled so that its constants
        are set, and its ``DeliquoringMechanism``.
    """

    _, cake, solid, x_grid = deliquoring_pair(num_nodes=num_nodes)
    unit = refactored_deliquoring(cake, solid, x_grid, num_nodes=num_nodes)
    unit.compile_structure()

    return unit, unit.intraphase_processes[0].mechanism


@pytest.mark.parametrize("num_nodes", BALANCE_MESHES)
def test_deliquoring_saturated_cake_drains_at_the_gas_pressure_gradient(
        num_nodes):
    """A full cake drains at the reduced gas pressure drop on any mesh.

    The gas pressure is prescribed linear over the unit z/height, from
    ``p_atm + DELTA_P`` to ``p_atm``. Uniform saturation removes the
    capillary gradient and a reduced saturation of one makes the relative
    permeability one, so every interior and outlet face carries the flux
    ``DELTA_P / p_thresh`` [-]. Only the first cell, behind the closed inlet
    face, loses liquid; the others exchange solute by upwind advection at
    that flux.
    """

    unit, mechanism = compiled_deliquoring(num_nodes)
    cell_width = unit.delta_z  # [-], z/height
    height = unit.z_centers  # [-], cell centres in z/height

    mechanism.p_gas = np.linspace(unit.p_atm + DELTA_P, unit.p_atm,
                                  num_nodes + 1)  # [Pa], cell faces
    sat_star = np.ones(num_nodes)  # [-]
    conc_star = np.column_stack([
        0.5 + 0.3 * np.cos((species + 1) * np.pi * height)
        for species in range(len(MASSFRAC_LIQUID))
    ])  # [-], falling, then nonmonotone profiles, one per species

    rates = mechanism.material_balance(sat_star, conc_star)  # [-]

    liquid_flux = DELTA_P / mechanism.p_thresh  # [-], reduced Darcy flux
    expected_dsat_star = np.zeros(num_nodes)  # [-] per unit theta
    expected_dsat_star[0] = -liquid_flux / cell_width[0]
    # Saturation is one, so the pore-liquid holdup per cell is its width.
    expected_dconc = np.zeros_like(conc_star)  # [-] per unit theta
    expected_dconc[1:] = (-(1 - mechanism.sat_inf) * liquid_flux
                          * np.diff(conc_star, axis=0)
                          / cell_width[1:, np.newaxis])
    expected = np.column_stack((expected_dsat_star, expected_dconc))  # [-]

    np.testing.assert_allclose(rates, expected, rtol=ROUNDOFF_TOL,
                               atol=ROUNDOFF_TOL * np.abs(expected).max())
    # What leaves through the outlet face, the same on every mesh.
    assert rates[:, 0] @ cell_width == pytest.approx(-liquid_flux,
                                                     rel=ROUNDOFF_TOL)


@pytest.mark.parametrize("num_nodes", BALANCE_MESHES)
def test_deliquoring_capillary_flux_follows_the_capillary_gradient(
        num_nodes):
    """Capillary redistribution uses the gradient of the capillary pressure.

    With no gas pressure drop, the reduced capillary pressure
    ``sat_star**(-1/PORE_SIZE_INDEX)`` is prescribed linear in z/height, so
    its gradient is ``CAPILLARY_SLOPE`` on every mesh. Each interior face
    then carries that slope times the relative permeability of its upwind
    cell, and both boundary faces are closed.
    """

    unit, mechanism = compiled_deliquoring(num_nodes)
    cell_width = unit.delta_z  # [-], z/height
    height = unit.z_centers  # [-], cell centres in z/height

    mechanism.p_gas = np.full(num_nodes + 1, unit.p_atm)  # [Pa], no drop
    sat_star = (CAPILLARY_INTERCEPT
                + CAPILLARY_SLOPE * height)**(-PORE_SIZE_INDEX)  # [-]
    conc_star = np.tile(np.linspace(0.1, 0.7, len(MASSFRAC_LIQUID)),
                        (num_nodes, 1))  # [-], a uniform liquid

    rates = mechanism.material_balance(sat_star, conc_star)  # [-]

    face_flux = np.zeros(num_nodes + 1)  # [-], inlet face to outlet face
    face_flux[1:-1] = (sat_star[:-1]**RELATIVE_PERMEABILITY_EXPONENT
                       * CAPILLARY_SLOPE)
    expected_dsat_star = -np.diff(face_flux) / cell_width  # [-] per theta
    scale = np.abs(expected_dsat_star).max()  # [-] per unit theta

    np.testing.assert_allclose(rates[:, 0], expected_dsat_star,
                               rtol=ROUNDOFF_TOL, atol=ROUNDOFF_TOL * scale)
    # Liquid of uniform composition keeps it while it moves between cells.
    np.testing.assert_allclose(rates[:, 1:], 0.0, atol=ROUNDOFF_TOL * scale)


def refined_drainage(num_nodes, runtime):
    """Both units' drainage of the fidelity cake on one mesh.

    Parameters
    ----------
    num_nodes : int
        Axial cells of the cake [-].
    runtime : float
        Duration of the run [s].

    Returns
    -------
    numpy.ndarray, shape (2, 2)
        Rows: the refactored unit, then the legacy one. Columns: the mean
        saturation after the run [-] and the liquid drained [kg].
    """

    reference, cake, solid, x_grid = deliquoring_pair(num_nodes=num_nodes)
    reference.solve_unit(deltaP=DELTA_P, runtime=runtime, verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid, num_nodes=num_nodes)
    unit.solve_unit(runtime=runtime, verbose=False)

    return np.array([[unit.mean_sat[-1], unit.liquid_removed],
                     [reference.mean_sat[-1], reference.liquid_removed]])


def test_deliquoring_drainage_converges_under_mesh_refinement():
    """The drained liquid converges when only the mesh is refined.

    Material, geometry, pressure drop and duration are fixed. The change in
    drained liquid between successive mesh doublings, relative to the liquid
    drained, must shrink at the formal order of the upwind scheme, and on
    every mesh the original must drain the same.
    """

    runtime = deliquoring_runtime(DELIQUORING_THETAS[0])  # [s]
    results = np.array([refined_drainage(num_nodes, runtime)
                        for num_nodes in REFINEMENT_MESHES])  # [-], [kg]
    drained = results[:, 0, 1]  # [kg], the refactored unit's

    assert np.all(drained > 0)  # anti-vacuity: the cake drains

    relative_change = np.abs(np.diff(drained)) / drained[1:]  # [-]
    observed_order = np.log2(relative_change[:-1]
                             / relative_change[1:])  # [-]
    assert np.all(observed_order > ORDER_BAND[0]), observed_order
    assert np.all(observed_order < ORDER_BAND[1]), observed_order

    # Mean saturation [-] and drained liquid [kg]: refactored, then original.
    np.testing.assert_allclose(results[:, 0], results[:, 1],
                               rtol=ASSIMULO_PROFILE_RTOL)


# ---------------------------------------------------------------------------
# Deliquoring: the requested duration (issue #292)
# ---------------------------------------------------------------------------


# Durations both units refuse, those of
# tests/test_deliquoring_runtime_boundary.py: negative, nonfinite, and not
# one real number. With no time_grid to run to, None is no duration either.
REJECTED_RUNTIMES = [
    -5.0, -1e-300, float("nan"), float("inf"), float("-inf"),
    None, "1", True, 1 + 0j, [1.0], np.array([0.5, 1.0]),
]  # [s] where numeric

# A uniform saturation [-] between this cake's s_inf of 0.27 and one, so the
# cake a zero-duration run hands on is neither full nor at its residual
# floor.
ZERO_RUN_SATURATION = 0.8  # [-]

# [s]. The original used to run any duration below eps / theta_conv for
# 1 / theta_conv instead: below 2.8e-12 s on this cake, with its eps of 1.1
# float64 epsilons, it drained the cake for 1.2e4 s.
SHORT_RUNTIME = 1e-12  # [s]

# Dimensionless time [-] of an ordinary run, shorter than the unit of theta
# the former guard substituted.
PARTIAL_THETA = 0.5  # [-]


@pytest.mark.parametrize("runtime", REJECTED_RUNTIMES, ids=repr)
def test_deliquoring_rejects_an_invalid_runtime_before_any_state_change(
        runtime):
    """A negative, nonfinite or non-numeric duration is refused at once.

    Both units raise the original's ValueError, message for message, before
    any constant is computed; the refactored liquid keeps what it was given
    and nothing is published.
    """

    reference, cake, solid, x_grid = deliquoring_pair()
    unit = refactored_deliquoring(cake, solid, x_grid)
    liquid = unit.Phases.Liquids[0]
    given_mass = liquid.mass  # [kg]
    given_fractions = np.array(liquid.mass_frac)  # [-]

    with pytest.raises(ValueError) as legacy_error:
        reference.solve_unit(deltaP=DELTA_P, runtime=runtime, verbose=False)

    with pytest.raises(ValueError) as error:
        unit.solve_unit(runtime=runtime, verbose=False)

    assert "runtime must be one finite, nonnegative" in str(
        legacy_error.value)
    assert str(error.value) == str(legacy_error.value)

    assert unit.result is None
    assert not hasattr(unit, "sat_inf")
    assert unit.intraphase_processes[0].mechanism.theta_conv is None
    assert liquid.mass == given_mass
    np.testing.assert_array_equal(liquid.mass_frac, given_fractions)


@pytest.mark.parametrize(("resistance_factor", "reported"),
                         [(-1.0, "theta_conv=-"), (0.0, "theta_conv=inf")],
                         ids=["negative", "zero"])
def test_deliquoring_rejects_a_nonpositive_drainage_rate_scale(
        resistance_factor, reported):
    """A negative or zero cake resistance cannot reverse or void the run.

    They make ``theta_conv`` [1/s] negative and infinite. Both units refuse
    either with the original's ValueError before integrating, the refactored
    one before its mechanism takes any constant.
    """

    reference, cake, solid, x_grid = deliquoring_pair()
    cake.alpha = resistance_factor * cake.alpha  # [m/kg], read by both units
    unit = refactored_deliquoring(cake, solid, x_grid)
    message = "finite, positive drainage rate scale"

    # A zero resistance divides by zero on purpose: infinite permeability.
    with np.errstate(divide="ignore"):
        with pytest.raises(ValueError, match=message) as legacy_error:
            reference.solve_unit(deltaP=DELTA_P, runtime=1.0, verbose=False)

        with pytest.raises(ValueError, match=message) as error:
            unit.solve_unit(runtime=1.0, verbose=False)

    assert reported in str(legacy_error.value)
    assert reported in str(error.value)
    assert unit.result is None
    assert unit.intraphase_processes[0].mechanism.theta_conv is None


@pytest.mark.parametrize("runtime", [0, 0.0, -0.0], ids=repr)
def test_deliquoring_zero_runtime_returns_the_initialized_cake(runtime):
    """Zero elapsed time publishes the initialized cake without a solve.

    Both units return one row at 0 s holding the initial reduced state and
    drain nothing; the refactored one never reaches its integrator. The cake
    handed on holds what its pores hold at the initial saturation - porosity
    * cake volume * saturation of the liquid at its density, the given mass
    over the given volume - at the given composition, and the rest of the
    liquid is the initial adjustment.
    """

    reference, cake, solid, x_grid = deliquoring_pair(
        saturation=ZERO_RUN_SATURATION, massfrac_liquid=MASSFRAC_MIXTURE)
    theta, legacy_states = reference.solve_unit(
        deltaP=DELTA_P, runtime=runtime, verbose=False)  # [-], [-]

    unit = refactored_deliquoring(cake, solid, x_grid,
                                  saturation_init=ZERO_RUN_SATURATION,
                                  massfrac_liquid=MASSFRAC_MIXTURE)
    given = unit.Phases.Liquids[0].mass  # [kg]
    unit.compile_structure()
    crystals = unit.Phases.Solids[0].mass  # [kg]

    time, states = unit.solve_unit(runtime=runtime,
                                   verbose=False)  # [s], [-]

    # The integrator was never compiled, let alone run: a CVode backend
    # builds its solver only when a solve reaches it.
    assert unit.integrator._solver is None
    assert unit.integrator._compiled is False

    np.testing.assert_array_equal(theta, [0.0])
    np.testing.assert_array_equal(time, [0.0])
    np.testing.assert_array_equal(unit.result.time, [0.0])
    assert len(states) == 1
    assert np.shape(states) == np.shape(legacy_states)

    sat_red, conc_star = reduced_state(unit, np.asarray(states)[0])  # [-]
    expected_sat, expected_conc = legacy_reduced_state(
        np.asarray(legacy_states)[0])  # [-]
    np.testing.assert_allclose(sat_red, expected_sat,
                               rtol=DELIQUORING_CONSTANTS_RTOL)
    np.testing.assert_allclose(conc_star, expected_conc, rtol=0,
                               atol=ROUNDOFF_TOL)
    np.testing.assert_allclose(unit.satProf, ZERO_RUN_SATURATION,
                               rtol=ROUNDOFF_TOL)
    assert unit.mean_sat[-1] == pytest.approx(ZERO_RUN_SATURATION,
                                              rel=ROUNDOFF_TOL)

    # Nothing drained, in either unit.
    for accounting in (reference, unit):
        assert accounting.liquid_removed == 0
        np.testing.assert_array_equal(accounting.liquid_removed_species,
                                      np.zeros(len(MASSFRAC_MIXTURE)))
        np.testing.assert_array_equal(
            accounting.result.mass_liquid_removed, [0.0])
        assert accounting.removal_diagnostics_valid is True

    outlet_liquid = unit.Outlet.Liquids[0]
    pores = (unit.porosity * unit.cake_vol * ZERO_RUN_SATURATION
             * given / VOL_LIQUID_CAKE)  # [kg]
    assert outlet_liquid.mass == pytest.approx(pores, rel=ROUNDOFF_TOL)
    assert outlet_liquid.mass == pytest.approx(
        reference.Outlet.Liquid_1.mass, rel=DELIQUORING_CONSTANTS_RTOL)
    np.testing.assert_allclose(outlet_liquid.mass_frac, MASSFRAC_MIXTURE,
                               rtol=0, atol=ROUNDOFF_TOL)
    assert unit.liquid_initial_adjustment == pytest.approx(
        given - pores, rel=ROUNDOFF_TOL)
    np.testing.assert_allclose(unit.Outlet.Solids[0].mass, crystals,
                               rtol=ROUNDOFF_TOL)


def test_deliquoring_does_not_stretch_a_short_runtime():
    """A duration below the former guard leaves the full cake undrained.

    The original integrates ``SHORT_RUNTIME * theta_conv`` in theta, a span
    CVode does not step, and the refactored unit ``SHORT_RUNTIME`` in
    seconds; neither run ends after the time asked for or drains the cake.
    """

    reference, cake, solid, x_grid = deliquoring_pair()
    given = cake.Liquid_1.mass  # [kg]
    reference.solve_unit(deltaP=DELTA_P, runtime=SHORT_RUNTIME,
                         verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid)
    unit.solve_unit(runtime=SHORT_RUNTIME, verbose=False)

    # premise: under float64 epsilon in theta, so inside the former guard
    assert SHORT_RUNTIME * unit.theta_conv < np.finfo(float).eps

    for accounting in (reference, unit):
        assert accounting.result.time[-1] <= SHORT_RUNTIME
        assert accounting.mean_sat[-1] == pytest.approx(1.0,
                                                        rel=ROUNDOFF_TOL)
        assert accounting.liquid_removed == pytest.approx(
            0.0, abs=ROUNDOFF_TOL * given)


def test_deliquoring_ends_a_run_at_the_requested_runtime():
    """An ordinary run ends at the time asked for, with liquid drained.

    ``PARTIAL_THETA`` lies under the one unit of theta the former guard
    substituted, and far above its eps, so the guard never touched such a
    run: both units integrate it as given and drain the same liquid.
    """

    runtime = deliquoring_runtime(PARTIAL_THETA)  # [s]
    reference, cake, solid, x_grid = deliquoring_pair()
    reference.solve_unit(deltaP=DELTA_P, runtime=runtime, verbose=False)

    unit = refactored_deliquoring(cake, solid, x_grid)
    time, _ = unit.solve_unit(runtime=runtime, verbose=False)  # [s]

    assert len(time) > 1
    assert np.asarray(time)[-1] == pytest.approx(runtime, rel=ROUNDOFF_TOL)
    assert reference.timeProf[-1] == pytest.approx(runtime, rel=ROUNDOFF_TOL)
    assert unit.mean_sat[-1] < unit.mean_sat[0]  # anti-vacuity: drained
    assert unit.liquid_removed == pytest.approx(reference.liquid_removed,
                                                rel=ASSIMULO_PROFILE_RTOL)
