"""Solving a unit on its compiled right-hand side: JaxBackend, JaxAssimuloBackend.

Expected values come from the parent backend, ScipyBackend (LSODA) or
AssimuloBackend, on a freshly built vessel with the same solver options.

- Every vessel form gives the parent's trajectory.
- In a loop of solves, from a reset unit or from where the last solve ended,
  a declared number changes without compiling; one that was not declared is
  found, or ignored with ``check_undeclared=False``.
- Step cap, tolerances, linear solver and events are the parent's.
- What the backends cannot do is refused by name.

Vessels come from ``tests/test_traced_right_hand_side.py`` and
``tests/test_traced_parameters.py``. A case costs one compilation, one to
three seconds, so solves are short. The CVode cases need Assimulo.

Units: volume [m**3], flow [m**3/s], mass concentration [kg/m**3],
temperature [K], time [s].
"""

import warnings

import numpy as np
import pytest

pytest.importorskip("jax")

import test_traced_parameters as declared  # noqa: E402
import test_traced_right_hand_side as forms  # noqa: E402
from PharmaPy.Crystallizers_Refactored import BatchCrystallizer  # noqa: E402
from PharmaPy.DataClasses import StateEvent  # noqa: E402
from PharmaPy.IntegratorBackends import (  # noqa: E402
    AssimuloBackend, AssimuloDAEBackend, ScipyBackend)
from PharmaPy.Parameters import Parameters  # noqa: E402
from PharmaPy.Reactors_Refactored import (  # noqa: E402
    BatchReactor, ContinuousReactor)
from PharmaPy.TracedBackends import (  # noqa: E402
    JaxAssimuloBackend, JaxBackend)

pytestmark = [pytest.mark.jax, pytest.mark.integration]

RTOL = 1e-8  # [-], tight, so that two step sequences give one answer
MAX_STEP = 10.0  # [s], the crystallizers' own cap, here for every unit
OPTIONS = {"rtol": RTOL, "maxh": MAX_STEP}

STEP = 60.0  # [s], one solve of a reactor
# [s], one solve of a crystallizer: nucleation starts at once, and the many
# steps it takes are most of the cost.
CRYSTAL_STEP = 10.0

# Allowed gap between two solves with OPTIONS, relative to the largest value
# in the state's block [-]. Over 120 s the 17 forms came within 5e-7 on CVode
# and 7e-8 on LSODA, whose error estimates allow 1e-6 kg (the default
# absolute tolerance) in holdups of 1 to 60 kg.
GAP = 2e-6
# Number densities have an absolute tolerance of their own and steep fronts;
# they came within 6e-5 on CVode and 1e-6 on LSODA.
DENSITY_GAP = 2e-4


def scipy_parent(options):
    """Return the numeric backend that JaxBackend extends.

    Parameters
    ----------
    options : dict
        Solver options.

    Returns
    -------
    ScipyBackend
        On LSODA, JaxBackend's default method.
    """
    return ScipyBackend(options, method="LSODA")


needs_assimulo = pytest.mark.assimulo
BACKENDS = [
    pytest.param((scipy_parent, JaxBackend), id="scipy"),
    pytest.param((AssimuloBackend, JaxAssimuloBackend), id="cvode",
                 marks=needs_assimulo),
]
# CVode runs one form of each kind; what is compiled is the same for both.
ON_CVODE = ["reactor_continuous", "reactor_jacket", "crystallizer_batch_fvm",
            "crystallizer_continuous_fvm", "crystallizer_continuous_moments",
            "reactor_pair"]
FORM_CASES = (
    [pytest.param(BACKENDS[0].values[0], name, id=f"scipy-{name}")
     for name in forms.FORMS if name != "reactor_pair_recycle"]
    + [pytest.param(BACKENDS[1].values[0], name, id=f"cvode-{name}",
                    marks=needs_assimulo) for name in ON_CVODE])


def require_assimulo(backends):
    """Skip a CVode case when Assimulo is not installed.

    Parameters
    ----------
    backends : tuple of callable
        A pair of ``BACKENDS``.
    """
    if backends[1] is JaxAssimuloBackend:
        pytest.importorskip("assimulo")


# Factors on k_1, k_2, Ea_1 and Ea_2 [-] that make the reactions stiff: their
# time scale falls from some 600 s to below a second.
STIFF = np.array([1e3, 1e3, 1.0, 1.0])


def enough_c(target):
    """Return an event that ends a run when C reaches a concentration.

    Parameters
    ----------
    target : float
        Molar concentration of C [kmol/m**3].

    Returns
    -------
    StateEvent
        Terminal. Its function reads the live unit, not the solver states.
    """
    def reached(time, state, unit):
        """Return the distance of C to the target [kmol/m**3]."""
        return unit.Phases.Liquids[0].mole_conc[2] - target

    return StateEvent("enough C", reached, terminal=True)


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


def grid_for(unit):
    """Return the output times of a short solve.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit to solve.

    Returns
    -------
    numpy.ndarray
        Four times [s] from 0 to ``CRYSTAL_STEP`` for a unit with crystals,
        to ``STEP`` for another one.
    """
    crystals = any(type(vessel).__name__.endswith("Crystallizer")
                   for vessel in getattr(unit, "members",
                                         {"": unit}).values())

    return np.linspace(0.0, CRYSTAL_STEP if crystals else STEP, 4)


def assert_same_states(unit, states, expected):
    """Assert that two sets of solver states agree to integration error.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit the states belong to.
    states, expected : numpy.ndarray
        Solver states, the last axis over the states.
    """
    for key, block in unit.solver_state_collection.slices.items():
        gap = DENSITY_GAP if key.name.endswith("distrib") else GAP
        wanted = expected[..., block]
        np.testing.assert_allclose(
            states[..., block], wanted, rtol=0,
            atol=gap * np.max(np.abs(wanted)), err_msg=str(key))


# ---------------------------------------------------------------------
# One solve
# ---------------------------------------------------------------------

@pytest.mark.parametrize("backends, name", FORM_CASES)
def test_every_form_gives_the_parents_trajectory(backends, name):
    require_assimulo(backends)
    parent, child = backends
    numeric, compiled = forms.FORMS[name](), forms.FORMS[name]()
    numeric.integrator = parent(OPTIONS)
    compiled.integrator = child(OPTIONS)

    grid = grid_for(compiled)
    time_numeric, expected = solve(numeric, time_grid=grid)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*difference quotients")
        time, states = solve(compiled, time_grid=grid)

    # Located events are reported beside the grid.
    states = states[np.searchsorted(time, grid)]
    expected = expected[np.searchsorted(time_numeric, grid)]
    assert_same_states(compiled, states, expected)

    # The solver did run on the compiled model, and the results are stored.
    model = compiled.integrator.model
    assert model.counts["rhs"] > grid.size
    assert compiled.integrator.statistics["jacobian_evaluations"] == (
        model.counts["jac"])
    assert compiled.integrator.statistics["patched_columns"] == 0
    assert model.traces == 1
    assert compiled.elapsed_time == grid[-1]


@pytest.mark.parametrize("method", ["LSODA", "BDF", "Radau"])
def test_implicit_methods_get_the_exact_jacobian(method):
    """On stiff reactions, because LSODA starts with a method without one."""
    unit = forms.reactor()
    declared.scaled_kinetics(unit, STIFF)
    unit.integrator = JaxBackend(method=method)
    solve(unit, runtime=10 * STEP)

    assert unit.integrator.model.counts["jac"] > 0


def test_explicit_methods_get_no_jacobian():
    """scipy would warn about an argument that they do not use."""
    unit = forms.reactor()
    unit.integrator = JaxBackend(OPTIONS, method="RK45")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solve(unit, runtime=STEP)

    assert unit.integrator.model.counts["jac"] == 0


def test_a_banded_lsoda_forms_its_own_jacobian():
    """With ``lband`` and ``uband`` LSODA expects a packed Jacobian.

    Bands as wide as the matrix leave nothing out, so the answer stays. The
    stiff reactions of the test above make LSODA use a Jacobian.
    """
    unit, numeric = forms.reactor(BatchReactor), forms.reactor(
        BatchReactor)
    full = forms.CHARGE.size - 1  # [-]
    banded = {"lband": full, "uband": full}
    unit.integrator = JaxBackend(banded)
    numeric.integrator = scipy_parent(banded)

    for vessel in (unit, numeric):
        declared.scaled_kinetics(vessel, STIFF)

    _, states = solve(unit, runtime=10 * STEP)
    _, expected = solve(numeric, runtime=10 * STEP)

    assert_same_states(unit, states[-1], expected[-1])
    assert unit.integrator.model.counts["jac"] == 0


# ---------------------------------------------------------------------
# Many solves
# ---------------------------------------------------------------------

def declare_kinetics_and_feed(unit):
    """Declare every kinetic constant and the feed's flow and composition.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Vessel with one feed.

    Returns
    -------
    Parameters
    """
    feed = declared.feed_of(unit)

    return Parameters.kinetics(unit).add(
        "feed_flow", feed, "vol_flow").add("feed_conc", feed, "mass_conc")


def change_kinetics_and_feed(unit, factor):
    """Scale the kinetic constants and enrich the feed.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Vessel with one feed.
    factor : float
        Factor on every kinetic parameter [-]. The feed gets ``factor - 1``
        of its A and C more at the same volumetric flow.
    """
    declared.scaled_kinetics(unit, factor)
    feed = declared.feed_of(unit)
    richer = feed.mass_conc * np.array([factor, 1, factor, 1, 1])  # [kg/m**3]
    feed.updatePhase(mass_conc=richer, vol_flow=forms.FEED_FLOW)


@pytest.mark.parametrize("backends", BACKENDS)
@pytest.mark.parametrize("build", [forms.reactor, forms.crystallizer])
def test_a_declared_change_equals_a_new_unit_without_compiling(backends,
                                                               build):
    """Solve, change, reset, solve: the loop of a fit or an optimization."""
    require_assimulo(backends)
    parent, child = backends
    unit = build()
    unit.integrator = child(OPTIONS)
    parameters = declare_kinetics_and_feed(unit)
    grid = grid_for(unit)
    _, first = solve(unit, time_grid=grid, parameters=parameters)
    model = unit.integrator.model

    change_kinetics_and_feed(unit, 1.02)
    unit.reset()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # The declaration stays in force without being passed again.
        _, states = solve(unit, time_grid=grid)

    fresh = build()
    change_kinetics_and_feed(fresh, 1.02)
    fresh.integrator = parent(OPTIONS)
    _, expected = solve(fresh, time_grid=grid)

    assert_same_states(unit, states[-1], expected[-1])
    assert np.max(np.abs(first[-1] - expected[-1])) > 100 * GAP * np.max(
        np.abs(expected[-1, :forms.CHARGE.size]))  # [kg]
    assert unit.integrator.model is model
    assert model.traces == 1
    assert unit.integrator.compilations == 1


@pytest.mark.parametrize("backends", BACKENDS)
def test_control_moves_continue_from_the_current_state(backends):
    """Model predictive control: new inputs every step, no reset."""
    require_assimulo(backends)
    parent, child = backends
    units = []

    for backend in (parent, child):
        unit = declared.level_reactor()
        unit.integrator = backend(OPTIONS)
        units.append(unit)

    moves = [(315.0, 1.0), (320.0, 2.0), (310.0, 0.5)]  # [K], [-] of the feed

    for number, (temp, share) in enumerate(moves, start=1):
        ends = []

        for unit in units:
            feed = declared.feed_of(unit)
            parameters = Parameters().add(
                "temp", unit.controller, "first").add(
                    "flow", feed, "vol_flow")
            unit.controller.first = temp
            feed.updatePhase(vol_flow=share * forms.FEED_FLOW)

            # The numeric parents take the declaration too.
            time, states = solve(unit, runtime=STEP, parameters=parameters)
            assert time[0] == pytest.approx((number - 1) * STEP)
            assert time[-1] == pytest.approx(number * STEP)
            ends.append(states[-1])

        assert_same_states(unit, ends[1], ends[0])

    assert unit.integrator.compilations == 1


@pytest.mark.parametrize("backends", BACKENDS)
def test_an_undeclared_change_is_found_or_ignored(backends):
    """With the check the new answer and a warning, without it the old one."""
    require_assimulo(backends)
    parent, child = backends
    unit = forms.reactor()
    unit.integrator = child(OPTIONS)
    _, first = solve(unit, runtime=STEP)

    fresh = forms.reactor()
    declared.scaled_kinetics(fresh, 1.02)
    fresh.integrator = parent(OPTIONS)
    _, expected = solve(fresh, runtime=STEP)

    # Off: the number stays as compiled, without a word.
    unit.integrator.check_undeclared = False
    declared.scaled_kinetics(unit, 1.02)
    unit.reset()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, states = solve(unit, runtime=STEP)

    assert_same_states(unit, states[-1], first[-1])
    assert unit.integrator.compilations == 1

    with pytest.raises(AssertionError):
        assert_same_states(unit, states[-1], expected[-1])

    # On, the default.
    unit.integrator.check_undeclared = True
    unit.reset()

    with pytest.warns(RuntimeWarning, match="changed since.*Parameters"):
        _, states = solve(unit, runtime=STEP)

    assert_same_states(unit, states[-1], expected[-1])
    assert unit.integrator.compilations == 2


@pytest.mark.parametrize("backends", BACKENDS)
def test_compared_once_compares_the_first_solve_of_the_block(backends):
    """A change before the block is found, one inside it is not, and leaving
    the block restores the comparison before every solve."""
    require_assimulo(backends)
    _, child = backends
    unit = forms.reactor()
    unit.integrator = child(OPTIONS)
    solve(unit, runtime=STEP)
    backend = unit.integrator

    declared.scaled_kinetics(unit, 1.02)
    unit.reset()

    with backend.compared_once():
        with pytest.warns(RuntimeWarning, match="changed since"):
            solve(unit, runtime=STEP)

        assert backend.compilations == 2
        unit.reset()
        _, inside = solve(unit, runtime=STEP)

        declared.scaled_kinetics(unit, 1.02)
        unit.reset()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, ignored = solve(unit, runtime=STEP)

    assert backend.compilations == 2
    assert backend.statistics["undeclared_checks"] == 1
    assert_same_states(unit, ignored[-1], inside[-1])

    unit.reset()

    with pytest.warns(RuntimeWarning, match="changed since"):
        solve(unit, runtime=STEP)

    assert backend.compilations == 3
    assert backend.statistics["undeclared_checks"] == 2


def test_the_defaults():
    """LSODA, as default_integrator chooses without Assimulo; check on."""
    assert JaxBackend().method == "LSODA"
    assert JaxBackend().check_undeclared
    assert JaxAssimuloBackend().check_undeclared
    assert not JaxBackend().allow_hidden_state
    assert not JaxAssimuloBackend().allow_hidden_state
    assert not JaxBackend(check_undeclared=False).check_undeclared
    assert not JaxAssimuloBackend(check_undeclared=False).check_undeclared


def test_the_check_after_compiling_cannot_be_switched_off():
    """A controller whose numeric branch a trace never takes."""
    unit = forms.reactor(controller=forms.BranchesOnTheTimeType(
        lambda time: forms.TEMP_RXN))
    unit.integrator = JaxBackend(OPTIONS, check_undeclared=False)

    with pytest.raises(RuntimeError, match="does not reproduce the unit"):
        solve(unit, runtime=STEP)


def test_a_number_declared_later_becomes_an_input():
    """Added to the same Parameters object, after the first solve."""
    unit = forms.reactor()
    unit.integrator = JaxBackend(OPTIONS, check_undeclared=False)
    parameters = Parameters.kinetics(unit)
    solve(unit, runtime=STEP, parameters=parameters)

    feed = declared.feed_of(unit)
    parameters.add("feed_flow", feed, "vol_flow")
    feed.updatePhase(vol_flow=2 * forms.FEED_FLOW)
    unit.reset()
    _, states = solve(unit, runtime=STEP)

    fresh = forms.reactor(feed=forms.reaction_feed(flow=2 * forms.FEED_FLOW))
    fresh.integrator = scipy_parent(OPTIONS)
    _, expected = solve(fresh, runtime=STEP)

    assert_same_states(unit, states[-1], expected[-1])
    assert unit.integrator.compilations == 2


def test_a_backend_moved_to_another_unit_starts_over():
    """The second unit's event ends its run, as on a backend of its own."""
    backend = JaxBackend(OPTIONS)
    first = forms.reactor()
    first.integrator = backend
    solve(first, runtime=STEP)

    runs = []

    for integrator in (backend, scipy_parent(OPTIONS)):
        second = forms.reactor()
        second.state_event_list = [enough_c(0.03)]  # [kmol/m**3]
        second.integrator = integrator
        runs.append(solve(second, runtime=1000.0))

    (time, states), (time_expected, expected) = runs
    assert time[-1] == pytest.approx(time_expected[-1], rel=100 * GAP)
    assert_same_states(second, states[-1], expected[-1])


# ---------------------------------------------------------------------
# Solver settings and events
# ---------------------------------------------------------------------

@pytest.mark.assimulo
@pytest.mark.parametrize("options, cap", [
    (None, BatchCrystallizer.NUCLEATION_STEP_CAP),
    ({}, BatchCrystallizer.NUCLEATION_STEP_CAP),
    ({"rtol": RTOL}, BatchCrystallizer.NUCLEATION_STEP_CAP),
    ({"maxh": 2.0}, 2.0),  # [s], the caller's own cap wins
])
def test_cvode_keeps_the_units_settings(options, cap):
    """Step cap [s], dense solver and per-state absolute tolerances."""
    pytest.importorskip("assimulo")
    solvers = []

    for backend in (AssimuloBackend(options), JaxAssimuloBackend(options)):
        unit = forms.crystallizer(BatchCrystallizer)
        unit.integrator = backend
        unit.compile_structure()
        backend.compile_integrator(unit, verbose=False)
        solvers.append(backend._solver)

    numeric, compiled = solvers
    assert compiled.maxh == numeric.maxh == cap
    assert compiled.linear_solver == numeric.linear_solver == "DENSE"
    np.testing.assert_array_equal(compiled.atol, numeric.atol)
    assert np.unique(compiled.atol).size > 1
    assert compiled.usejac


@pytest.mark.parametrize("backends", BACKENDS)
def test_a_run_stops_at_the_parents_event(backends):
    """The event reads the live unit, which the solver no longer runs on."""
    require_assimulo(backends)
    target = 0.03  # [kmol/m**3] of C, reached within the run
    ends = []

    for backend in backends:
        unit = forms.reactor()
        unit.state_event_list = [enough_c(target)]
        unit.integrator = backend(OPTIONS)
        time, _ = solve(unit, runtime=1000.0)
        ends.append(time[-1])
        assert unit.Phases.Liquids[0].mole_conc[2] == pytest.approx(
            target, rel=100 * GAP)

    assert 0.0 < ends[0] < 1000.0
    assert ends[1] == pytest.approx(ends[0], rel=100 * GAP)


# ---------------------------------------------------------------------
# Jacobian columns that are difference quotients
# ---------------------------------------------------------------------

@pytest.mark.parametrize("backend", [
    pytest.param(lambda: JaxBackend(method="BDF"), id="scipy"),
    pytest.param(JaxAssimuloBackend, id="cvode", marks=needs_assimulo)])
def test_patched_columns_are_reported_and_warned(backend):
    """B stays at zero, where its square root has an infinite slope.

    LSODA starts without a Jacobian, so the SciPy case runs on BDF.
    """
    if backend is JaxAssimuloBackend:
        pytest.importorskip("assimulo")

    unit = forms.reactor_without_b()
    unit.integrator = backend()

    with pytest.warns(RuntimeWarning, match="difference quotients"):
        solve(unit, runtime=STEP)

    statistics = unit.integrator.statistics
    assert statistics["jacobian_evaluations"] >= 1
    assert statistics["jacobian_columns"] == (
        statistics["jacobian_evaluations"] * forms.CHARGE.size)
    assert statistics["patched_columns"] == statistics["jacobian_columns"]


# ---------------------------------------------------------------------
# Units whose rates depend on their history
# ---------------------------------------------------------------------

HALFWAY = 30.0  # [s], within one STEP


def halfway():
    """Return an event at ``HALFWAY`` that changes nothing.

    Returns
    -------
    StateEvent
        Not terminal; its function is the time to go [s].
    """
    return StateEvent("half way", lambda time, state, unit: time - HALFWAY)


def with_memory():
    """Return a reactor whose controller keeps an integral as an attribute."""
    return forms.reactor(controller=forms.FeedOnTheErrorInC(integral=True))


@pytest.mark.parametrize("backends", BACKENDS)
def test_a_unit_with_memory_is_refused_unless_allowed(backends):
    require_assimulo(backends)
    unit = with_memory()
    unit.integrator = backends[1](OPTIONS)

    with pytest.raises(NotImplementedError,
                       match="keeps memory.*allow_hidden_state=True"):
        solve(unit, runtime=STEP)


@pytest.mark.parametrize("backends", BACKENDS)
def test_an_allowed_unit_with_memory_is_guarded(backends):
    """It warns at the first located event and compiles for the next solve.

    The comparison before a solve is off, so only the guard can make it
    compile again.
    """
    require_assimulo(backends)
    unit = with_memory()
    unit.state_event_list = [halfway()]
    unit.integrator = backend = backends[1](
        OPTIONS, check_undeclared=False, allow_hidden_state=True)

    with pytest.warns(RuntimeWarning) as caught:
        solve(unit, runtime=STEP)

    messages = [str(warning.message) for warning in caught
                if issubclass(warning.category, RuntimeWarning)]
    assert "compiled as it is now" in messages[0]
    assert "no longer matches the unit: at t=30 s" in messages[1]
    assert backend.statistics["hidden_state_differences"] == len(messages) - 1
    assert backend.statistics["hidden_state_differences"] >= 1
    assert backend.statistics["hidden_state_guards"] == 2  # the event, the end
    assert backend.compilations == 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solve(unit, runtime=STEP)

    assert backend.compilations == 2


RAISED_TEMP = forms.TEMP_RXN + 15.0  # [K], the set point after HALFWAY


class RaisesTheSetPoint(ContinuousReactor):
    """A reactor whose own event handler raises its temperature set point."""

    def handle_event(self, time, event_indices):
        """Raise the controller's first temperature, then handle as usual.

        Parameters
        ----------
        time : float
            Time of the event [s].
        event_indices : sequence of int
            The events located.

        Returns
        -------
        bool
            Whether the run ends.
        """
        self.controller.first = RAISED_TEMP  # [K]

        return super().handle_event(time, event_indices)


def set_point_reactor():
    """Return a ``RaisesTheSetPoint`` with level control and ``halfway``."""
    unit = forms.reactor(RaisesTheSetPoint, controller=declared.Stages(
        target_volume=0.99 * forms.VOLUME, K=declared.GAIN))  # [m**3], [1/s]
    unit.state_event_list = [halfway()]

    return unit


@pytest.mark.parametrize("backends", BACKENDS)
def test_a_declared_number_an_event_changes_takes_effect_at_once(backends):
    """The handler raises the declared set point at 30 s, within the solve.

    The compiled model reads the declared numbers again after the event, so
    it follows the parent, which reads the unit, and the guard finds no
    difference.
    """
    require_assimulo(backends)
    parent, child = backends
    runs = []

    for backend in (parent(OPTIONS), child(OPTIONS, allow_hidden_state=True)):
        unit = set_point_reactor()
        unit.integrator = backend
        parameters = Parameters().add("temp", unit.controller, "first")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            runs.append(solve(unit, runtime=STEP, parameters=parameters))

        assert unit.controller.first == RAISED_TEMP
        assert not [warning for warning in caught
                    if "no longer matches" in str(warning.message)]

    (_, expected), (_, states) = runs
    assert_same_states(unit, states[-1], expected[-1])
    assert backend.statistics["hidden_state_guards"] == 2


@pytest.mark.parametrize("backends", BACKENDS)
def test_an_own_event_handler_is_refused_unless_allowed(backends):
    require_assimulo(backends)
    unit = set_point_reactor()
    unit.integrator = backends[1](OPTIONS)

    with pytest.raises(NotImplementedError, match=(
            r"RaisesTheSetPoint.handle_event.*allow_hidden_state=True")):
        solve(unit, runtime=STEP)


def test_an_event_callback_is_refused_unless_allowed():
    """``StateEvent`` spells the field ``callbakc``; nothing calls it yet."""
    unit = forms.reactor()
    unit.state_event_list = [StateEvent(
        "half way", lambda time, state, unit: time - HALFWAY,
        callbakc=lambda *args: None)]
    unit.integrator = JaxBackend(OPTIONS)

    with pytest.raises(NotImplementedError,
                       match="the callback of event 'half way'"):
        solve(unit, runtime=STEP)


@pytest.mark.parametrize("backends", BACKENDS)
def test_guards_change_nothing_without_memory(backends):
    """The on/off reactor locates its event at 122 s.

    With the option the event and the end of the solve are compared, and the
    result is bitwise the same; without it nothing is compared. On the
    default options SciPy's root lies on the outlet's switching surface,
    where a comparison at the event state itself finds a gap.
    """
    require_assimulo(backends)
    runs, counts = [], []

    for allow in (False, True):
        unit = forms.on_off_reactor()
        unit.integrator = backend = backends[1](
            allow_hidden_state=allow)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            runs.append(solve(unit, runtime=10 * STEP))

        counts.append((backend.statistics["hidden_state_guards"],
                       backend.statistics["hidden_state_differences"]))

    (time_off, states_off), (time_on, states_on) = runs
    np.testing.assert_array_equal(time_on, time_off)
    np.testing.assert_array_equal(states_on, states_off)
    assert counts == [(0, 0), (2, 0)]


# ---------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------

@pytest.mark.parametrize("backend, request_, message", [
    # JaxAssimuloBackend computes sensitivities: tests/test_sensitivities.py.
    (JaxBackend, {"eval_sens": True},
     "does not compute sensitivities.*588.*JaxAssimuloBackend"),
    (JaxBackend, {"jac_v_prod": True}, "no Jacobian-vector products"),
    (JaxAssimuloBackend, {"jac_v_prod": True},
     "no Jacobian-vector products"),
])
def test_unsupported_requests_are_refused(backend, request_, message):
    unit = forms.reactor()
    unit.integrator = backend()

    with pytest.raises(NotImplementedError, match=message):
        solve(unit, runtime=STEP, **request_)

    with pytest.raises(NotImplementedError, match=message):
        unit.compile_integrator(**request_)


@pytest.mark.parametrize("tear_mode, message", [
    ("algebraic", "solves ODEs only.*AssimuloDAEBackend"),
    ("iterate", "recycle.*AssimuloDAEBackend with tear_mode='algebraic'"),
])
@pytest.mark.parametrize("backend", [JaxBackend, JaxAssimuloBackend])
def test_a_recycle_is_refused(backend, tear_mode, message):
    unit = forms.reactor_pair(recycle=True, tear_mode=tear_mode)
    unit.integrator = backend()

    with pytest.raises(NotImplementedError, match=message):
        solve(unit, runtime=STEP)


@pytest.mark.assimulo
def test_an_algebraic_recycle_goes_to_the_dae_backend():
    """``dae_integrator`` takes over, and takes the declaration."""
    pytest.importorskip("assimulo")
    unit = forms.reactor_pair(recycle=True)
    unit.integrator = JaxBackend(OPTIONS)
    unit.dae_integrator = AssimuloDAEBackend(OPTIONS)
    solve(unit, runtime=STEP, parameters=Parameters.kinetics(unit))

    assert isinstance(unit.integrator, AssimuloDAEBackend)
    assert unit.elapsed_time == STEP


def test_a_refused_unit_is_refused_again():
    """A failed compilation does not leave a backend that looks ready."""
    unit = forms.REFUSED["fvm_agglomeration"][0]()
    unit.integrator = JaxBackend()

    for _ in range(2):
        with pytest.raises(NotImplementedError, match="issues/603"):
            solve(unit, runtime=STEP)


def test_wrong_arguments_are_refused_before_compiling():
    unit = forms.reactor()
    unit.integrator = JaxBackend()

    with pytest.raises(TypeError, match="Parameters, not a dict"):
        solve(unit, runtime=STEP, parameters={"k": 1.0})

    with pytest.raises(ValueError, match="runtime or time_grid"):
        solve(unit)

    # Nothing was set up.
    assert unit.integrator._rhs is None
    assert unit.integrator.compilations == 0
