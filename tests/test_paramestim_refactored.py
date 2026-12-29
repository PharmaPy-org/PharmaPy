"""Parameter estimation on the refactored units (``ParamEstim_Refactored``).

What is pinned here, and where each expected value comes from:

- ``UnitExperiment`` hands legacy ``ParameterEstimation`` the measured
  columns and their sensitivities in the layout legacy CVODES runs did,
  stacked column by column: checked against ``result.sensitivities`` and,
  without any solver of sensitivities, against sensitivities written into
  the result by hand.
- Parameters used to make synthetic data are recovered from a perturbed
  start: the CSTR's k_1 and k_2, on ``AssimuloBackend``,
  ``JaxAssimuloBackend`` and ``CasadiBackend``, two experiments at two
  temperatures sharing their constants, and the FVM batch crystallizer's
  growth constant k_g and order g. The data are the unit's own output at
  the true values, so the true values are the expected ones.
- Each experiment's model is compiled once over a whole estimation, and
  ``AssimuloBackend`` warns once per backend that it is slow.
- The Ziegler case of ``doc/online_docs/examples/param_estimation_solved
  .ipynb`` (A -> B, A -> C, B -> C, B -> D at five temperatures, B and C
  measured, second stage) gives legacy PharmaPy's estimates, standard
  deviations and objective on the refactored ``BatchReactor``, and legacy
  ``StatsModule`` runs on the result. The legacy numbers are those of legacy
  ``Reactors.BatchReactor`` and ``SimulationExec.EstimateParams``.
- What cannot be estimated is refused by name, before anything is
  integrated.

Lanes: the layout and the refusals need neither Assimulo nor JAX and run on
``ScipyBackend`` (``unit``); the ``AssimuloBackend`` cases are ``assimulo``;
the ``JaxAssimuloBackend`` cases are ``jax`` and ``assimulo``, the
``CasadiBackend`` case ``jax`` (it skips without CasADi). Builders are
those of the fork's tests, as ``tests/test_sensitivities.py`` has them,
without importing ``tests/test_traced_right_hand_side.py``, which needs
JAX. The refusals take under a second; the estimations a few seconds to
some 20 s: the crystallizer, reshaped from the fork's 61 to 68 s, the
reactor on ``AssimuloBackend`` and the Ziegler case are the longest.

Units: volume [m**3], flow [m**3/s], mass [kg], molar concentration
[kmol/m**3 = mol/L], temperature [K], time [s].
"""

import json
import os
import warnings

import numpy as np
import pytest

from PharmaPy.Crystallizers_Refactored import BatchCrystallizer
from PharmaPy.Errors import PharmaPyTypeError, PharmaPyValueError
from PharmaPy.IntegratorBackends import AssimuloBackend, ScipyBackend
from PharmaPy.Kinetics import CrystKinetics, RxnKinetics
from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.ParamEstim import Experiment, Measurement
from PharmaPy.ParamEstim_Refactored import (ParameterEstimation,
                                            UnitExperiment)
from PharmaPy.Parameters import Parameters
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ProcessControl_Refactored import (ContinuousVesselController,
                                                SimpleTemperatureController)
from PharmaPy.Reactors_Refactored import BatchReactor, ContinuousReactor
from PharmaPy.Streams_Refactored import LiquidStream

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

# The CSTR of tests/test_traced_right_hand_side.py. Species: A, B, C, D,
# solvent.
H_CONV = 10000.0  # [W/(m**2 K)]
DIAMETER = 0.4  # [m]
VOLUME = 0.06  # [m**3]
FEED_FLOW = 1e-5  # [m**3/s]
RXNS = ["A + B --> C", "C + A --> D"]
K_VALS = np.array([2.654e4, 5.3e2])  # [L/(mol s)], both second order
EA_VALS = np.array([4.0e4, 3.0e4])  # [J/mol]
TEMP_RXN = 313.15  # [K]
CHARGE = np.array([0.33, 0.33, 0.0, 0.0, 0.0])  # [kmol/m**3]
FEED = np.array([0.5, 0.5, 0.0, 0.0, 0.0])  # [kmol/m**3]
REACTOR_GRID = np.linspace(0.0, 3600.0, 13)  # [s]
# CVode options of the reactors. maxh 60 s: the reactors change over
# minutes, and the backends' default 1 s cap would make every solve take
# thousands of steps (the fork's AssimuloBackend had no default cap).
REACTOR_SOLVER = {"maxh": 60.0}  # [s]

# The fork's batch FVM crystallizer: supersaturated at TEMP_START and cooled
# by 20 K in COOLING_TIME; it nucleates and grows throughout. Nucleation
# constants as in tests/test_sensitivities.py.
SOLUBILITY = np.array([2.269e2, -1.88e0, 3.89e-3])  # [kg/m**3], in T [K]
NUCL_PRIM = (3e8 * VOLUME, 0.0, 3.0)  # k [#/(m**3 s)], E [J/mol], order [-]
NUCL_SEC = (4.46e10 * VOLUME, 0.0, 2.0, 1e-5)  # k, E, s_1 [-], s_2 [-]
GROWTH = (5.0, 0.0, 1.32)  # k [um/s], E [J/mol], order [-]
DISSOLUTION = (1.0, 0.0, 1.0)  # k [um/s], E [J/mol], order [-]
CRYST_CHARGE = np.array([0.0, 0.0, 40.0, 0.0, 0.0])  # [kg/m**3]
TEMP_START = 298.15  # [K], where CRYST_CHARGE is supersaturated
COOLING_TIME = 1800.0  # [s]
COOLING_RATE = 20.0 / COOLING_TIME  # [K/s]
SIZES = np.geomspace(1.0, 1500.0, num=20)  # [um]
# Half the fork's horizon, 1200 s, at the same sampling interval: the
# estimate took 61 to 68 s there.
CRYST_GRID = np.linspace(0.0, 600.0, 5)  # [s]
# k_g and g of CrystKinetics.concat_params: primary nucleation (3), secondary
# nucleation (4), growth (3), dissolution (3).
CRYST_FREE = [7, 9]
# The start: k_g 20 % high, g 5 % low [-].
CRYST_START = [1.2, 0.95]
# One tolerance for every state, the number densities [#/(um m**3)]
# included (the fork's 1e-9): the recovered values come within 2e-5 of the
# true ones at 1e-8, and the nucleation burst at the start, which takes most
# of the steps, takes fewer.
CRYST_SOLVER = {"atol": 1e-8, "rtol": 1e-8}
# LM with Jacobian scaling (fletcher_modif): k_g and g move the data on very
# different scales, and with unit scaling LM rejected its first six trial
# steps, each a whole sensitivity solve. The fork's eps_1 and eps_2 [-].
CRYST_LM = {"eps_1": 1e-10, "eps_2": 1e-8, "fletcher_modif": True}

# The Ziegler case.
ZIEGLER = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                       "workshop_data", "Case_study_1")
ZIEGLER_PATH = os.path.join(ZIEGLER, "pure_components_ziegler.json")
ZIEGLER_RXNS = ["A --> B", "A --> C", "B --> C", "B --> D"]
ZIEGLER_TEMPS = [673, 698, 723, 748, 773]  # [K]
ZIEGLER_VOLUME = 1e-3  # [m**3]
GAS_CONSTANT = 8.314  # [J/(mol K)], as the notebook has it

# The notebook's second-stage seeds (first-stage fits and their regression,
# as it printed them): ln A [ln(1/s)] and E/R [K].
ZIEGLER_LN_A = np.array([24.177763, 12.672033, 25.661558, 20.532433])
ZIEGLER_EA_R = np.array([18917.969625, 11703.706227, 20180.373959,
                         16499.900820])  # [K]

# Legacy PharmaPy (branch zachary-dev, Reactors.BatchReactor and
# SimulationExec.EstimateParams) on the same seeds, run 2026-10-27; the
# notebook prints the same values. phi_1 = ln k(T_ref) and phi_2 = ln(E/R),
# with T_ref = 723 K the mean temperature, and the standard deviations from
# its covariance.
LEGACY_ESTIMATES = np.array([-2.021795, -3.331568, -2.152221, -2.301296,
                             9.807026, 9.687626, 9.76952, 9.682907])
LEGACY_STD = np.array([0.07817, 0.21332, 0.1256, 0.07252, 0.05904, 0.15766,
                       0.08987, 0.06618])
LEGACY_OBJECTIVE = 0.2154697923464222  # [(mol/L)**2]
# Agreement with legacy, as the fork pinned it: estimates within a hundredth
# of a standard deviation, standard deviations and objective to the digits
# legacy prints [-].
LEGACY_ESTIMATE_STDS = 0.01
LEGACY_STD_RTOL = 1e-3
LEGACY_OBJECTIVE_RTOL = 1e-4

# Recovery from synthetic data: the fit stops when LM's steps are below
# eps_2 relative [-], and the recovered values have to agree with the true
# ones to RECOVERY_RTOL, a decade above the sensitivities' own error at the
# solvers' tolerances.
REACTOR_OPTIONS = {"eps_1": 1e-14, "eps_2": 1e-12}
RECOVERY_RTOL = 1e-4
# The start: k_1 30 % high, k_2 30 % low; the activation energies are fixed.
REACTOR_START = np.array([1.3, 0.7, 1.0, 1.0])  # [-]
REACTOR_FREE = [True, True, False, False]
# A second temperature for two experiments sharing the constants.
TEMP_WARM = 333.15  # [K]


# ---------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------

def reactor(integrator, temp=TEMP_RXN):
    """Build the CSTR, held at one temperature.

    Parameters
    ----------
    integrator : IntegratorBackend
        Backend to solve it.
    temp : float, optional
        Temperature of the vessel and the feed [K].

    Returns
    -------
    ContinuousReactor
    """
    unit = ContinuousReactor(
        integrator=integrator, h_conv=H_CONV, diam=DIAMETER,
        controller=ContinuousVesselController(temp_func=lambda time: temp))
    unit.Phases = LiquidPhase(DATA_PATH, temp=temp, mole_conc=CHARGE,
                              vol=VOLUME, name_solv="solvent")
    unit.RxnKinetics = RxnKinetics(path=DATA_PATH, rxn_list=RXNS,
                                   k_params=K_VALS, ea_params=EA_VALS)
    unit.Inlet = LiquidStream(DATA_PATH, temp=temp, mole_conc=FEED,
                              vol_flow=FEED_FLOW, name_solv="solvent")

    return unit


def cooling(time):
    """Return the crystallizer's temperature, as plain Python.

    Parameters
    ----------
    time : float
        Time [s].

    Returns
    -------
    float
        Falling at ``COOLING_RATE`` from ``TEMP_START`` until
        ``COOLING_TIME``, then held [K].
    """
    if time < COOLING_TIME:
        return TEMP_START - COOLING_RATE * time

    return TEMP_START - COOLING_RATE * COOLING_TIME


def crystallizer(integrator):
    """Build the fork's batch FVM crystallizer, without crystals.

    Parameters
    ----------
    integrator : IntegratorBackend
        Backend to solve it.

    Returns
    -------
    BatchCrystallizer
        On ``cooling``.
    """
    solid = SolidPhase(DATA_PATH, mass=0.0, mass_frac=[0, 0, 1, 0, 0])
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components="C", solvent_name="solvent",
        x_grid=SIZES, distrib_init=np.zeros_like(SIZES))

    unit = BatchCrystallizer(
        integrator=integrator, h_conv=H_CONV, diam=DIAMETER,
        controller=SimpleTemperatureController(cooling))
    unit.Phases = [LiquidPhase(DATA_PATH, temp=TEMP_START,
                               mass_conc=CRYST_CHARGE, vol=VOLUME,
                               name_solv="solvent"), solid]
    unit.CrystKinetics = CrystKinetics(
        SOLUBILITY, nucl_prim=NUCL_PRIM, nucl_sec=NUCL_SEC, growth=GROWTH,
        dissolution=DISSOLUTION)

    return unit


def ziegler_experiments(integrator):
    """Build the five Ziegler experiments.

    Parameters
    ----------
    integrator : callable
        ``integrator()`` returns a new backend for each experiment.

    Returns
    -------
    list of UnitExperiment
        One isothermal ``BatchReactor`` per temperature, B and C measured
        [mol/L], named ``'673K'`` and so on.
    """
    with open(os.path.join(ZIEGLER, "ziegler_conc_init.json")) as file:
        initial = json.load(file)  # [mol/L]

    experiments = []

    for temp in ZIEGLER_TEMPS:
        name = f"{temp}K"
        # Columns: time [s], B and C [mol/L].
        data = np.genfromtxt(os.path.join(ZIEGLER,
                                          f"ziegler_data_{name}.csv"),
                             delimiter=",")

        # Isothermal at the experiment's temperature. Every species has the
        # same molar mass and density here, so the volume leaves the
        # concentrations alone; legacy left it unset.
        unit = BatchReactor(integrator=integrator(), isothermal=True)
        unit.Phases = LiquidPhase(ZIEGLER_PATH, temp=temp,
                                  mole_conc=initial[name],
                                  vol=ZIEGLER_VOLUME, name_solv="solvent")
        unit.RxnKinetics = RxnKinetics(
            ZIEGLER_PATH, rxn_list=ZIEGLER_RXNS,
            k_params=np.exp(ZIEGLER_LN_A),
            ea_params=GAS_CONSTANT * ZIEGLER_EA_R,
            reformulate_kin=True, temp_ref=float(np.mean(ZIEGLER_TEMPS)))

        experiments.append(UnitExperiment(
            unit, data[:, 0], data[:, 1:],
            measured=("mole_conc_liquid0", ["B", "C"]), name=name))

    return experiments


def synthetic(unit, grid, measured, start):
    """Make an experiment whose data are the unit's own output.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Unit at the true values, with its backend.
    grid : numpy.ndarray
        Sample times [s].
    measured : tuple or list of tuple
        As ``UnitExperiment`` takes it.
    start : numpy.ndarray
        The start of the fit, relative to the true values [-], one factor
        per kinetic parameter.

    Returns
    -------
    experiment : UnitExperiment
        The unit, reset, at the true values times ``start``.
    truth : numpy.ndarray
        The true values, in the kinetics' units.

    Notes
    -----
    The data come from a plain solve with the kinetics declared, so that a
    backend that compiles compiles here, once, and the estimation reuses
    the model.
    """
    parameters = Parameters.kinetics(unit)
    truth = parameters.values()
    unit.solve_unit(time_grid=grid, verbose=False, parameters=parameters)
    data = UnitExperiment(unit, grid, None, measured).measurements(
        sensitivities=False)

    parameters.assign(truth * start)
    unit.reset()

    return UnitExperiment(unit, grid, data, measured), truth


def jax_assimulo(options=None):
    """Return a JaxAssimuloBackend, skipping without JAX or Assimulo.

    Parameters
    ----------
    options : dict, optional
        CVode options.

    Returns
    -------
    JaxAssimuloBackend
    """
    pytest.importorskip("jax")
    pytest.importorskip("assimulo")
    from PharmaPy.TracedBackends import JaxAssimuloBackend

    return JaxAssimuloBackend(options=dict(options or {}))


def slowness_warnings(caught):
    """Count AssimuloBackend's warnings that its sensitivities are slow.

    Parameters
    ----------
    caught : list of warnings.WarningMessage
        Warnings recorded.

    Returns
    -------
    int
    """
    return sum(issubclass(warning.category, RuntimeWarning)
               and "difference quotients" in str(warning.message)
               for warning in caught)


needs_jax = [pytest.mark.jax, pytest.mark.assimulo]


# ---------------------------------------------------------------------
# No Assimulo, no JAX
# ---------------------------------------------------------------------

@pytest.mark.unit
def test_measurements_are_stacked_column_by_column_by_hand():
    """Sensitivities written into a ScipyBackend result by hand, every entry
    different, come back stacked column by column in the order measured:
    all samples of C, then of A, then of the volume; samples after the
    start only, with two of four parameters free."""
    unit = reactor(ScipyBackend())
    time, states = unit.solve_unit(time_grid=REACTOR_GRID, verbose=False)
    parameters = Parameters.kinetics(unit, free=[True, False, True, False])

    # d(state)/d(k_1, E_1), every entry its own number.
    hand = np.arange(np.size(states) * 2, dtype=float).reshape(
        *np.shape(states), 2) + 1.0
    unit.retrieve_sensitivities(time, states, hand, parameters)

    experiment = UnitExperiment(
        unit, REACTOR_GRID[1:], np.zeros((12, 3)),
        measured=[("mass_j_liquid0", ["C", "A"]), ("vessel_vol", None)])
    experiment.parameters = parameters
    y, sens = experiment.measurements()

    masses = unit.solver_state_collection.slices[
        unit.solver_state_collection.keys[0]].start
    np.testing.assert_array_equal(
        y, np.column_stack([unit.result.mass_j_liquid0[1:, [2, 0]],
                            unit.result.vessel_vol[1:]]))
    assert sens.shape == (36, 2)
    np.testing.assert_array_equal(sens[:12], hand[1:, masses + 2, :])
    np.testing.assert_array_equal(sens[12:24], hand[1:, masses, :])
    np.testing.assert_array_equal(
        sens[24:], unit.result.sensitivities["vessel_vol"][1:])
    assert experiment.state_names == ["C", "A", "vessel_vol"]


@pytest.mark.unit
def test_sensitivities_for_other_parameters_are_refused():
    unit = reactor(ScipyBackend())
    time, states = unit.solve_unit(time_grid=REACTOR_GRID, verbose=False)
    unit.retrieve_sensitivities(
        time, states, np.zeros((*np.shape(states), 4)),
        Parameters.kinetics(unit))

    experiment = UnitExperiment(unit, REACTOR_GRID, np.zeros((13, 1)),
                                ("vessel_vol", None))
    experiment.parameters = Parameters.kinetics(
        unit, free=[True, True, False, False])

    with pytest.raises(PharmaPyValueError, match="with respect to"):
        experiment.measurements()


@pytest.mark.unit
def test_a_missing_field_or_species_or_sample_is_named():
    unit = reactor(ScipyBackend())
    unit.solve_unit(time_grid=REACTOR_GRID, verbose=False)

    with pytest.raises(PharmaPyValueError, match="'E' is not a species"):
        UnitExperiment(unit, REACTOR_GRID, None, ("mass_j_liquid0", ["E"]))

    with pytest.raises(PharmaPyValueError, match="no field 'mu_n'"):
        UnitExperiment(unit, REACTOR_GRID, None, ("mu_n", None)).measurements(
            sensitivities=False)

    with pytest.raises(PharmaPyValueError, match="no point at t = 150 s"):
        UnitExperiment(unit, [150.0], None, ("vessel_vol", None)
                       ).measurements(sensitivities=False)

    with pytest.raises(PharmaPyValueError, match="3 rows for 13"):
        UnitExperiment(unit, REACTOR_GRID, np.zeros((3, 1)),
                       ("vessel_vol", None))

    with pytest.raises(PharmaPyValueError, match="cannot set"):
        UnitExperiment(unit, REACTOR_GRID, None, ("vessel_vol", None),
                       solve_kwargs={"runtime": 60.0})

    with pytest.raises(PharmaPyValueError, match="no declared parameters"):
        UnitExperiment(unit, REACTOR_GRID, None, ("vessel_vol", None)
                       ).solve(Parameters.kinetics(unit).values())


@pytest.mark.unit
def test_every_experiment_has_to_declare_the_same_parameters():
    # Refused before anything is solved, so the backend does not matter.
    experiments = [UnitExperiment(reactor(ScipyBackend()), REACTOR_GRID,
                                  np.zeros((13, 1)), ("vessel_vol", None)),
                   UnitExperiment(crystallizer(ScipyBackend()), CRYST_GRID,
                                  np.zeros((5, 1)), ("vessel_vol", None))]

    with pytest.raises(PharmaPyValueError, match="same parameters"):
        ParameterEstimation(experiments)


@pytest.mark.unit
def test_every_experiment_has_to_free_the_same_parameters():
    """Without optimize_flags the declarations' free masks are the fitted
    parameters, and the sensitivities have to have the same columns."""
    units = [reactor(ScipyBackend()), reactor(ScipyBackend(), TEMP_WARM)]
    masks = {id(units[0]): [True, True, False, False],
             id(units[1]): [True, False, False, False]}
    experiments = [UnitExperiment(unit, REACTOR_GRID, np.zeros((13, 1)),
                                  ("vessel_vol", None)) for unit in units]

    with pytest.raises(PharmaPyValueError, match="frees.*optimize_flags"):
        ParameterEstimation(experiments, parameters=lambda unit: (
            Parameters.kinetics(unit, free=masks[id(unit)])))

    estimation = ParameterEstimation(experiments, optimize_flags=[
        False, True, False, True])

    assert [experiment.parameters.free_names
            for experiment in experiments] == [["k_2", "E_{a, 2}"]] * 2
    assert estimation.name_params == ["k_2", "E_{a, 2}"]


@pytest.mark.unit
def test_a_legacy_experiment_or_none_is_refused():
    legacy = Experiment([Measurement("B", x=REACTOR_GRID,
                                     values=np.zeros(13))])

    with pytest.raises(PharmaPyTypeError, match="UnitExperiment.*legacy"):
        ParameterEstimation([legacy])

    with pytest.raises(PharmaPyValueError, match="at least one"):
        ParameterEstimation([])


@pytest.mark.unit
def test_a_backend_without_sensitivities_is_refused():
    """Every solve of an estimation takes sensitivities; ScipyBackend
    refuses them at the first, naming the backends that give them."""
    experiment = UnitExperiment(reactor(ScipyBackend()), REACTOR_GRID,
                                np.zeros((13, 1)), ("vessel_vol", None))
    estimation = ParameterEstimation(experiment)

    with pytest.raises(NotImplementedError, match="JaxAssimuloBackend"):
        estimation.estimate(verbose=False)

    assert experiment.unit.result is None


# ---------------------------------------------------------------------
# AssimuloBackend: difference quotients
# ---------------------------------------------------------------------

@pytest.mark.assimulo
def test_measurements_are_stacked_column_by_column():
    pytest.importorskip("assimulo")

    unit = reactor(AssimuloBackend(options=REACTOR_SOLVER))
    experiment = UnitExperiment(unit, REACTOR_GRID[1:], np.zeros((12, 2)),
                                measured=("mole_conc_liquid0", ["B", "C"]))
    experiment.parameters = Parameters.kinetics(unit)

    with pytest.warns(RuntimeWarning, match="difference quotients"):
        y, sens = experiment.solve(experiment.parameters.values())

    full = unit.result.sensitivities["mole_conc_liquid0"][1:]

    assert y.shape == (12, 2)
    assert sens.shape == (24, 4)
    assert np.array_equal(sens[:12], full[:, 1, :])
    assert np.array_equal(sens[12:], full[:, 2, :])
    assert experiment.state_names == ["B", "C"]


@pytest.mark.parametrize("backend", [
    pytest.param("assimulo", marks=pytest.mark.assimulo),
    pytest.param("jax_assimulo", marks=needs_jax)])
def test_reactor_constants_are_recovered(backend):
    """k_1 and k_2 from 30 % off; the activation energies stay fixed.
    Sensitivities are taken for the two fitted constants only. The fork ran
    this on AssimuloBackend, which warns once for the whole estimation."""
    pytest.importorskip("assimulo")
    integrator = (AssimuloBackend(options=REACTOR_SOLVER)
                  if backend == "assimulo" else jax_assimulo(REACTOR_SOLVER))

    experiment, truth = synthetic(
        reactor(integrator), REACTOR_GRID,
        ("mole_conc_liquid0", ["A", "C", "D"]), REACTOR_START)
    estimation = ParameterEstimation(experiment, optimize_flags=REACTOR_FREE)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        params, _, _ = estimation.estimate(optim_options=REACTOR_OPTIONS,
                                           verbose=False)

    assert params == pytest.approx(truth[:2], rel=RECOVERY_RTOL)
    assert estimation.name_params == ["k_1", "k_2"]
    assert experiment.unit.result.param_names == ["k_1", "k_2"]
    assert slowness_warnings(caught) == (backend == "assimulo")


@pytest.mark.assimulo
def test_assimulo_backend_warns_once_per_backend():
    """Two experiments, two backends: one warning each over the whole
    estimation, which solves each of them many times."""
    pytest.importorskip("assimulo")
    grid = REACTOR_GRID[:5]  # [s]
    experiments = [
        synthetic(reactor(AssimuloBackend(options=REACTOR_SOLVER), temp),
                  grid, ("mole_conc_liquid0", ["A", "C"]), REACTOR_START)[0]
        for temp in (TEMP_RXN, TEMP_WARM)]
    estimation = ParameterEstimation(experiments,
                                     optimize_flags=REACTOR_FREE)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimation.estimate(verbose=False)

    assert slowness_warnings(caught) == 2
    assert len(estimation.objfun_iter) > 2


# ---------------------------------------------------------------------
# JaxAssimuloBackend: exact sensitivities, one compilation
# ---------------------------------------------------------------------

@pytest.mark.jax
@pytest.mark.assimulo
def test_each_experiment_compiles_once():
    """Two experiments at two temperatures share k_1 and k_2: each unit's
    model is compiled at its first solve, the synthetic one, and every
    iterate after it only assigns the new values, as declared parameters.
    The constants are recovered, so each experiment was solved at its own
    temperature with the values given to it. Each model is compared with
    its unit once in the estimation, at its first solve."""
    experiments, truths = zip(*(
        synthetic(reactor(jax_assimulo(REACTOR_SOLVER), temp), REACTOR_GRID,
                  ("mole_conc_liquid0", ["A", "C", "D"]), REACTOR_START)
        for temp in (TEMP_RXN, TEMP_WARM)))
    estimation = ParameterEstimation(list(experiments),
                                     optimize_flags=REACTOR_FREE)
    params, _, _ = estimation.estimate(optim_options=REACTOR_OPTIONS,
                                       verbose=False)

    assert params == pytest.approx(truths[0][:2], rel=RECOVERY_RTOL)
    assert len(estimation.objfun_iter) > 2
    assert [experiment.unit.integrator.compilations
            for experiment in experiments] == [1, 1]

    # Compared with its unit at the first solve of the estimation only.
    assert [experiment.unit.integrator.statistics["undeclared_checks"]
            for experiment in experiments] == [1, 1]


@pytest.mark.jax
@pytest.mark.assimulo
def test_crystal_growth_is_recovered():
    """Growth rate constant and order of the FVM batch crystallizer, from
    the dissolved solute (a solver state) and the third moment (an output
    state).

    The fork's test took 61 to 68 s. Reshaped: half its horizon, 600 s
    instead of 1200 s, at the same sampling interval; tolerances 1e-8
    instead of 1e-9; LM with Jacobian scaling, which takes 5 solves instead
    of 11; and the synthetic data solved on the estimation's own unit, one
    compilation instead of two. Each sensitivity solve still takes some 3 s,
    most of it in the nucleation burst at the start."""
    start = np.ones(13)
    start[CRYST_FREE] = CRYST_START
    flags = np.zeros(13, dtype=bool)
    flags[CRYST_FREE] = True

    experiment, truth = synthetic(
        crystallizer(jax_assimulo(CRYST_SOLVER)), CRYST_GRID,
        [("mass_j_liquid0", ["C"]), ("mu_n", [3])], start)

    # The solute is some 2 kg and the third moment many orders of magnitude
    # more, so each column is weighted by its own scale, as measurement
    # variances would.
    weights = np.diag(np.max(np.abs(experiment.y_data), axis=0) ** 2)

    estimation = ParameterEstimation(experiment, optimize_flags=flags,
                                     weight_matrix=weights)
    params, _, _ = estimation.estimate(optim_options=CRYST_LM, verbose=False)

    assert params == pytest.approx(truth[CRYST_FREE], rel=RECOVERY_RTOL)
    assert experiment.unit.integrator.compilations == 1


@pytest.mark.jax
@pytest.mark.assimulo
def test_ziegler_matches_legacy_parameter_estimation():
    experiments = ziegler_experiments(jax_assimulo)
    estimation = ParameterEstimation(experiments)
    params, covariance, _ = estimation.estimate(
        optim_options={"eps_1": 1e-11, "eps_2": 1e-11}, verbose=False)

    assert np.all(np.abs(params - LEGACY_ESTIMATES)
                  < LEGACY_ESTIMATE_STDS * LEGACY_STD)
    assert np.sqrt(np.diag(covariance)) == pytest.approx(
        LEGACY_STD, rel=LEGACY_STD_RTOL)
    assert estimation.objfun_iter[-1] == pytest.approx(
        LEGACY_OBJECTIVE, rel=LEGACY_OBJECTIVE_RTOL)
    assert [experiment.unit.integrator.compilations
            for experiment in experiments] == [1] * len(ZIEGLER_TEMPS)

    intervals = estimation.statistics(alpha=0.95).get_intervals(
        verbose=False)
    assert list(intervals) == estimation.name_params
    assert all(low < value < high for (low, high), value
               in zip(intervals.values(), params))


# ---------------------------------------------------------------------
# CasadiBackend: CasADi's forward sensitivities, one compilation
# ---------------------------------------------------------------------

@pytest.mark.jax
def test_reactor_constants_are_recovered_on_casadi():
    """k_1 and k_2 from 30 % off, as on the other backends, with CasADi's
    forward sensitivities on the exact derivatives. The model is compiled
    at the synthetic solve and the sensitivity integrator built at the
    first iterate; every later iterate reaches CasADi as its input p."""
    pytest.importorskip("jax")
    pytest.importorskip("casadi")
    from PharmaPy.TracedBackends import CasadiBackend

    experiment, truth = synthetic(
        reactor(CasadiBackend(options=REACTOR_SOLVER)), REACTOR_GRID,
        ("mole_conc_liquid0", ["A", "C", "D"]), REACTOR_START)
    estimation = ParameterEstimation(experiment, optimize_flags=REACTOR_FREE)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        params, _, _ = estimation.estimate(optim_options=REACTOR_OPTIONS,
                                           verbose=False)

    integrator = experiment.unit.integrator
    assert params == pytest.approx(truth[:2], rel=RECOVERY_RTOL)
    assert estimation.name_params == ["k_1", "k_2"]
    assert len(estimation.objfun_iter) > 2
    assert integrator.compilations == 1
    assert integrator._built_sensitivities["layout"] == (4, (0, 1))
