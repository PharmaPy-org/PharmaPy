"""PI(D) control on the compiled backends: tunings and set points that change.

The controllers of ``tests/test_pid_control.py`` on ``JaxBackend``,
``JaxAssimuloBackend`` and ``CasadiBackend``. What is pinned here:

- a PI loop across ConcurrentVessel members follows the numeric trajectory
  when compiled;
- declared gains, integral times and the level set point change the answer
  without compiling: the result equals that of a freshly built unit on the
  numeric parent backend, with one compilation;
- an integral time that was not declared is compiled again once it has
  changed: invisible at the start of a solve, where the integral is zero,
  it is seen at the points kept from the last solve;
- a changed jacket set point is never left out:

  - a profile that a trace follows, a constant or arithmetic on the time,
    is compiled in, so a change of it between solves is found by the check
    for undeclared changes and compiled again;
  - a profile in plain Python, with an ``if``, is evaluated on the time
    before every call of the compiled model, so a change of what it reads
    outside the unit is followed without compiling;
  - a profile that reads a declared attribute follows it without compiling.

Expected values come from the parent backend, ScipyBackend (LSODA) or
AssimuloBackend, on a freshly built vessel with the same solver options. A
case costs one or two compilations of one to three seconds; the solves are
10 minutes long, except the ConcurrentVessel pair's 12 h. The
JaxAssimuloBackend and CasadiBackend cases need Assimulo, and CasADi.

Units: volume [m**3], temperature [K], time [s].
"""

import warnings

import numpy as np
import pytest

pytest.importorskip("jax")

import test_pid_control as pid  # noqa: E402
import test_traced_right_hand_side as forms  # noqa: E402
from PharmaPy.IntegratorBackends import ScipyBackend  # noqa: E402
from PharmaPy.Parameters import Parameters  # noqa: E402
from PharmaPy.ProcessControl_Refactored import (  # noqa: E402
    JacketPIDContinuousVesselController, PIDContinuousVesselController,
    PIDTemperatureController)
from PharmaPy.Reactors_Refactored import BatchReactor  # noqa: E402
from PharmaPy.TracedBackends import (  # noqa: E402
    JaxAssimuloBackend, JaxBackend, TracedModel)

pytestmark = [pytest.mark.jax, pytest.mark.integration]

# The options and allowance of tests/test_jax_backends.py: tight, so that the
# compiled and the numeric model give one answer, and their gap relative to
# the largest value of each state.
OPTIONS = {"rtol": 1e-8, "maxh": 10.0}  # [-], [s]
GAP = 2e-6  # [-]

SOLVE = 600.0  # [s]
GRID = np.linspace(0.0, SOLVE, 4)  # [s]
SWITCH = 300.0  # [s], where the stepped set points step


def scipy_parent(options):
    """Return LSODA, which JaxBackend runs on the compiled model."""
    return ScipyBackend(options, method="LSODA")


def assimulo_parent(options):
    """Return CVode, or skip without Assimulo."""
    pytest.importorskip("assimulo")
    from PharmaPy.IntegratorBackends import AssimuloBackend

    return AssimuloBackend(options)


def jax_assimulo(options):
    """Return JaxAssimuloBackend, or skip without Assimulo."""
    pytest.importorskip("assimulo")
    return JaxAssimuloBackend(options)


def casadi(options):
    """Return CasadiBackend, or skip without CasADi."""
    pytest.importorskip("casadi")
    from PharmaPy.TracedBackends import CasadiBackend

    return CasadiBackend(options)


BACKENDS = [
    pytest.param((scipy_parent, JaxBackend), id="JaxBackend"),
    pytest.param((assimulo_parent, jax_assimulo), id="JaxAssimuloBackend",
                 marks=pytest.mark.assimulo),
    pytest.param((assimulo_parent, casadi), id="CasadiBackend",
                 marks=pytest.mark.assimulo),
]


def solve(unit, **kwargs):
    """Solve a unit without the solver's report.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit to solve.
    **kwargs
        Passed to ``solve_unit``.

    Returns
    -------
    time, states : numpy.ndarray
        Output times [s] and solver states, each in its own units.
    """
    time, states = unit.solve_unit(verbose=False, **kwargs)

    return np.asarray(time), np.asarray(states)


def assert_same_states(unit, states, expected):
    """Assert that two final states agree to ``GAP`` of each block's largest.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Unit the states belong to.
    states, expected : numpy.ndarray
        Solver states, each in its own units.
    """
    for key, block in unit.solver_state_collection.slices.items():
        wanted = expected[block]
        np.testing.assert_allclose(
            states[block], wanted, rtol=0,
            atol=GAP * np.max(np.abs(wanted)), err_msg=str(key))


def assert_moved(unit, before, after):
    """Assert that a change moved some state far beyond ``GAP``.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Unit the states belong to.
    before, after : numpy.ndarray
        Final solver states without and with the change.
    """
    moved = [np.max(np.abs(after[block] - before[block]))
             / np.max(np.abs(after[block]))
             for block in unit.solver_state_collection.slices.values()]

    assert max(moved) > 100 * GAP


def jacketed_batch(controller):
    """Return the batch reactor of ``test_pid_control`` with a jacket.

    Parameters
    ----------
    controller : Controller
        The reactor's controller.

    Returns
    -------
    BatchReactor
        With the reaction heat ``test_pid_control.HEAT_OF_REACTION`` and
        cooling water at its charge's temperature.
    """
    return pid._reactor(controller, cls=BatchReactor, utility=True,
                        delta_hrxn=pid.HEAT_OF_REACTION)


# ---------------------------------------------------------------------
# A PI loop across members
# ---------------------------------------------------------------------

# The final [A] of R02 on the compiled and the numeric pair, 12 h on
# different methods (LSODA or CVODES, against BDF) with the default
# tolerances: the threshold it was first tested with.
TRACES_RTOL = 1e-5  # [-]


PAIR_OPTIONS = {'maxh': pid.MAX_STEP}  # [s]


@pytest.fixture(scope="module")
def numeric_pair_a():
    """R02's final [A] [kmol/m**3] of the pair solved on SciPy (BDF)."""
    pair = pid.cross_unit_pair(ScipyBackend(options=PAIR_OPTIONS))
    pair.solve_unit(time_grid=pid.LONG_GRID, verbose=False)

    return pid.final_a(pair)


@pytest.mark.parametrize("backend", ["JaxBackend", "CasadiBackend"])
def test_a_pi_loop_across_members_traces(backend, numeric_pair_a):
    integrator = (casadi(PAIR_OPTIONS) if backend == "CasadiBackend"
                  else JaxBackend(PAIR_OPTIONS))

    traced = pid.cross_unit_pair(integrator)
    traced.solve_unit(time_grid=pid.LONG_GRID, verbose=False)

    assert pid.final_a(traced) == pytest.approx(numeric_pair_a,
                                                rel=TRACES_RTOL)


# ---------------------------------------------------------------------
# Declared and undeclared tunings
# ---------------------------------------------------------------------

def tuned_reactor():
    """Return the jacketed continuous reactor with every tuning a number.

    Returns
    -------
    ContinuousReactor
        Level and jacket PI loops, with the level gain and integral time of
        the defaults, the jacket's gain of 4 and an integral time near
        ``m cp / (U A)``, and the jacket held at the charge's temperature.
    """
    controller = JacketPIDContinuousVesselController(
        lambda time: pid.TEMP, target_volume=pid.VOLUME, K=pid.LEVEL_GAIN,
        integral_time=pid.LEVEL_INTEGRAL_TIME,
        temperature={"gain": 4.0, "integral_time": 170.0},  # [-], [s]
        abs_tol=forms.PI_LEVEL_ABS_TOL)

    return pid._reactor(controller, utility=True,
                        delta_hrxn=pid.HEAT_OF_REACTION)


def declare_tuning(unit):
    """Declare both loops' gains and integral times, and the target volume.

    Parameters
    ----------
    unit : ContinuousReactor
        Built by ``tuned_reactor``.

    Returns
    -------
    Parameters
    """
    controller = unit.controller

    return (Parameters()
            .add("level_gain", controller, "K")
            .add("level_integral_time", controller, "integral_time")
            .add("level_set_point", controller, "target_volume")
            .add("jacket_gain", controller, "temperature_gain")
            .add("jacket_integral_time", controller,
                 "temperature_integral_time"))


def retune(unit):
    """Halve the integral times, double the gains, lower the target 5 %.

    Parameters
    ----------
    unit : ContinuousReactor
        Built by ``tuned_reactor``.
    """
    controller = unit.controller
    controller.K = 2 * pid.LEVEL_GAIN  # [1/s]
    controller.integral_time = pid.LEVEL_INTEGRAL_TIME / 2  # [s]
    controller.target_volume = 0.95 * pid.VOLUME  # [m**3]
    controller.temperature_gain = 8.0  # [-]
    controller.temperature_integral_time = 85.0  # [s]


@pytest.mark.parametrize("backends", BACKENDS)
def test_declared_tunings_change_the_answer_without_compiling(backends):
    """Solve, retune, reset, solve: as a fit or an optimization does."""
    parent, child = backends
    unit = tuned_reactor()
    unit.integrator = child(OPTIONS)
    _, first = solve(unit, time_grid=GRID, parameters=declare_tuning(unit))

    retune(unit)
    unit.reset()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # The declaration stays in force without being passed again.
        _, states = solve(unit, time_grid=GRID)

    fresh = tuned_reactor()
    retune(fresh)
    fresh.integrator = parent(OPTIONS)
    _, expected = solve(fresh, time_grid=GRID)

    assert_same_states(unit, states[-1], expected[-1])
    assert_moved(unit, first[-1], expected[-1])
    assert unit.integrator.compilations == 1


def pi_volume_reactor(integral_time=pid.LEVEL_INTEGRAL_TIME):
    """Return the continuous reactor with a PI volume loop.

    Parameters
    ----------
    integral_time : float, optional
        ``Ti`` [s].

    Returns
    -------
    ContinuousReactor
        Its target the volume of its charge, so the error and the integral
        are zero at the start.
    """
    return pid._reactor(PIDContinuousVesselController(
        lambda time: pid.TEMP, integral_time=integral_time,
        abs_tol=forms.PI_LEVEL_ABS_TOL))


def test_an_undeclared_integral_time_is_seen_after_a_solve():
    """Also at the start, where the error and the integral are zero.

    There the integral time acts on nothing, but the comparison's nudged
    state moves the volume and fills the empty integral with its rate
    (``TracedModel.mismatch``), so a model compiled at the start sees the
    change as well as one that kept points of a solve.
    """
    unit = pi_volume_reactor()
    unit.integrator = JaxBackend(OPTIONS)
    solve(unit, runtime=SOLVE)

    unit.controller.integral_time = 2 * pid.LEVEL_INTEGRAL_TIME  # [s]
    unit.reset()
    unit.compile_structure()
    states = np.asarray(unit.create_solver_init_states(), dtype=float)

    # At the start state itself the two agree, to rounding.
    started = pi_volume_reactor()
    forms.start(started)
    model = TracedModel(started, 0.0, states)
    forms.assert_reproduces(model, unit, [(0.0, states)])
    assert model.mismatch(unit, 0.0, states, SOLVE) is not None

    with pytest.warns(RuntimeWarning, match="declare it"):
        _, got = solve(unit, runtime=SOLVE)

    fresh = pi_volume_reactor(2 * pid.LEVEL_INTEGRAL_TIME)
    fresh.integrator = scipy_parent(OPTIONS)
    _, expected = solve(fresh, runtime=SOLVE)

    assert_same_states(unit, got[-1], expected[-1])
    assert unit.integrator.compilations == 2


# ---------------------------------------------------------------------
# A jacket set point is never left out
# ---------------------------------------------------------------------

SET_POINT_DROP = 5.0  # [K], the first set point below the charge's
NEW_DROP = 10.0  # [K], the set point after the change


def traced_ramp(settings):
    """Return a set point that falls linearly, which a trace follows.

    Parameters
    ----------
    settings : dict
        ``'drop'`` [K] over ``SOLVE``.

    Returns
    -------
    callable
        Temperature [K] at a time [s]. The trace reads ``settings`` once, so
        its numbers are compiled in.
    """
    return lambda time: pid.TEMP - settings["drop"] * time / SOLVE


def python_step(settings):
    """Return a set point that steps at ``SWITCH``, in plain Python.

    Parameters
    ----------
    settings : dict
        ``'drop'`` [K], the step.

    Returns
    -------
    callable
        Temperature [K] at a time [s]. A trace cannot follow the ``if``, so
        the compiled model calls it on the time before every call, and it
        reads ``settings`` then.
    """
    def step(time):
        """Return the set point [K] at a time [s]."""
        return pid.TEMP if time < SWITCH else pid.TEMP - settings["drop"]

    return step


class DeclaredStep(PIDTemperatureController):
    """A jacket loop whose set point steps to an attribute at ``SWITCH``."""

    def __init__(self, drop):
        """Keep the step.

        Parameters
        ----------
        drop : float
            The step [K], an attribute that may be declared.
        """
        self.drop = drop  # [K]
        super().__init__(self.set_point)

    def set_point(self, time):
        """Return the set point [K] at a time [s].

        Plain Python, with a ``float`` that needs numbers: neither the time
        nor the declared step may be traced when it is called.
        """
        return float(pid.TEMP if time < SWITCH else pid.TEMP - self.drop)


def set_point_case(kind, drop):
    """Return a jacketed batch reactor, and how to change its set point.

    Parameters
    ----------
    kind : {'traced', 'python', 'declared'}
        The set point's form.
    drop : float
        Its drop [K].

    Returns
    -------
    unit : BatchReactor
    change : callable
        Sets the drop to ``NEW_DROP`` on ``unit``.
    parameters : Parameters or None
        What is declared.
    """
    if kind == "declared":
        unit = jacketed_batch(DeclaredStep(drop))

        def change():
            """Set the declared attribute."""
            unit.controller.drop = NEW_DROP  # [K]

        return unit, change, Parameters().add("drop", unit.controller, "drop")

    settings = {"drop": drop}  # [K]
    profile = traced_ramp if kind == "traced" else python_step
    unit = jacketed_batch(PIDTemperatureController(profile(settings)))

    def change():
        """Set what the profile reads, outside the unit."""
        settings["drop"] = NEW_DROP  # [K]

    return unit, change, None


# Compilations after the change: only the set point the trace compiled in
# is compiled again.
COMPILATIONS = {"traced": 2, "python": 1, "declared": 1}


@pytest.mark.parametrize("kind", list(COMPILATIONS))
@pytest.mark.parametrize("backends", BACKENDS)
def test_a_changed_set_point_is_never_left_out(backends, kind):
    parent, child = backends
    unit, change, parameters = set_point_case(kind, SET_POINT_DROP)
    unit.integrator = child(OPTIONS)
    _, first = solve(unit, time_grid=GRID, parameters=parameters)

    change()
    unit.reset()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, states = solve(unit, time_grid=GRID)

    fresh, _, _ = set_point_case(kind, NEW_DROP)
    fresh.integrator = parent(OPTIONS)
    _, expected = solve(fresh, time_grid=GRID)

    assert_same_states(unit, states[-1], expected[-1])
    assert_moved(unit, first[-1], expected[-1])
    assert unit.integrator.compilations == COMPILATIONS[kind]

    recompiled = [str(warning.message) for warning in caught
                  if "compiled again" in str(warning.message)]
    assert len(recompiled) == COMPILATIONS[kind] - 1, recompiled
