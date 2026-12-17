"""Solving a unit on its compiled right-hand side with CasADi: CasadiBackend.

Expected values come from AssimuloBackend (CVode) or AssimuloDAEBackend
(IDA) on a freshly built vessel with the same solver options, which need
Assimulo; the other tests do not.

- Every vessel form gives CVode's trajectory, and a ConcurrentVessel with an
  algebraic recycle IDA's, on IDAS.
- In a loop of solves a declared number changes without compiling or
  building the CasADi integrator again; one that was not declared is found,
  or ignored with ``check_undeclared=False``.
- The step cap and per-state absolute tolerances reach CasADi.
- What the backend cannot do is refused by name.

Vessels, tolerances and loops come from ``tests/test_jax_backends.py``. A
case costs one compilation, one to three seconds.

Units: volume [m**3], flow [m**3/s], time [s].
"""

import warnings

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("casadi")

import test_jax_backends as loops  # noqa: E402
import test_traced_parameters as declared  # noqa: E402
import test_traced_right_hand_side as forms  # noqa: E402
from PharmaPy.Crystallizers_Refactored import BatchCrystallizer  # noqa: E402
from PharmaPy.IntegratorBackends import (  # noqa: E402
    AssimuloBackend, AssimuloDAEBackend, IntegratorBackend)
from PharmaPy.Parameters import Parameters  # noqa: E402
from PharmaPy.Reactors_Refactored import BatchReactor  # noqa: E402
from PharmaPy.TracedBackends import CasadiBackend, TracedModel  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.integration]

OPTIONS = loops.OPTIONS  # rtol 1e-8 [-], maxh 10 [s]
STEP = loops.STEP  # [s], one solve of a reactor
solve = loops.solve
grid_for = loops.grid_for
assert_same_states = loops.assert_same_states


def built_integrator(unit):
    """Return the CasADi integrator the unit's backend last ran.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        A unit solved on a CasadiBackend.

    Returns
    -------
    casadi.Function
    """
    return unit.integrator._built["integrator"]


# ---------------------------------------------------------------------
# One solve
# ---------------------------------------------------------------------

@pytest.mark.assimulo
@pytest.mark.parametrize("name", [name for name in forms.FORMS
                                  if name != "reactor_pair_recycle"])
def test_every_form_gives_cvodes_trajectory(name):
    pytest.importorskip("assimulo")
    numeric, compiled = forms.FORMS[name](), forms.FORMS[name]()
    numeric.integrator = AssimuloBackend(OPTIONS)
    compiled.integrator = CasadiBackend(OPTIONS)

    grid = grid_for(compiled)
    time_numeric, expected = solve(numeric, time_grid=grid)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*difference quotients")
        time, states = solve(compiled, time_grid=grid)

    # CVode reports located events beside the grid; CasADi the grid only.
    np.testing.assert_array_equal(time, grid)
    expected = expected[np.searchsorted(time_numeric, grid)]
    assert_same_states(compiled, states, expected)

    model = compiled.integrator.model
    statistics = compiled.integrator.statistics
    assert model.counts["rhs"] > grid.size
    assert model.counts["jac"] > 0
    assert statistics["jacobian_evaluations"] == model.counts["jac"]
    assert statistics["jacobian_columns"] == model.counts["jac"] * (
        states.shape[1])
    assert statistics["patched_columns"] == 0
    # CVODES needs no derivative by time, which would compile another one.
    assert model._jac_time is None
    assert built_integrator(compiled).class_name() == "CvodesInterface"
    assert compiled.elapsed_time == grid[-1]


@pytest.mark.assimulo
def test_an_algebraic_recycle_gives_idas_trajectory():
    """The only compiled route for a recycle: tear states on IDAS."""
    pytest.importorskip("assimulo")
    numeric, compiled = (forms.reactor_pair(recycle=True),
                         forms.reactor_pair(recycle=True))
    numeric.integrator = AssimuloDAEBackend(OPTIONS)
    compiled.integrator = backend = CasadiBackend(OPTIONS)

    grid = grid_for(compiled)
    _, expected = solve(numeric, time_grid=grid)
    _, states = solve(compiled, time_grid=grid)

    assert compiled.has_algebraic_balance
    assert compiled.integrator is backend
    assert built_integrator(compiled).class_name() == "IdasInterface"
    assert_same_states(compiled, states, expected)


def test_casadi_function_is_the_compiled_model():
    """Rates, and both blocks of the Jacobian CasADi derives from it.

    On a temperature ramp, so that the rates depend on the time.
    """
    import casadi

    unit = declared.ramped_reactor()
    start, states = forms.start(unit)
    states = forms.with_every_species(states)  # [kg]
    time = 30.0  # [s]
    model = TracedModel(unit, start, states)
    function = model.casadi_function()

    np.testing.assert_array_equal(
        np.ravel(function(time, states).full()), model.rhs(time, states))

    t = casadi.MX.sym("t")
    x = casadi.MX.sym("x", states.size)
    jacobian = casadi.Function("jacobian", [t, x], [
        casadi.jacobian(function(t, x), t),
        casadi.jacobian(function(t, x), x)])
    by_time, by_states = (np.asarray(block.full())
                          for block in jacobian(time, states))

    np.testing.assert_array_equal(by_states, model.jac(time, states))
    np.testing.assert_array_equal(by_time.ravel(),
                                  model.jac_time(time, states))
    assert np.any(by_time != 0)


def test_one_point_costs_one_jacobian():
    """CasADi forms forward products from the Jacobian, chunk by chunk.

    An integrator of more than 64 states asks for several chunks at one
    point; here each product is a chunk of its own.
    """
    import casadi

    unit = forms.reactor()
    start, states = forms.start(unit)
    states = forms.with_every_species(states)  # [kg]
    time = 30.0  # [s]
    model = TracedModel(unit, start, states)
    function = model.casadi_function()

    t = casadi.MX.sym("t")
    x = casadi.MX.sym("x", states.size)
    directions = np.eye(states.size)
    products = casadi.Function("products", [t, x], [
        casadi.jtimes(function(t, x), x, casadi.DM(direction))
        for direction in directions])

    values = products(time, states)
    assert model.counts["jac"] == 1

    jacobian = model.jac(time, states)

    for value, direction in zip(values, directions):
        np.testing.assert_array_equal(np.ravel(value.full()),
                                      jacobian @ direction)


# ---------------------------------------------------------------------
# Many solves
# ---------------------------------------------------------------------

@pytest.mark.assimulo
@pytest.mark.parametrize("build", [forms.reactor, forms.crystallizer])
def test_a_declared_change_equals_a_new_unit_without_compiling(build):
    """Solve, change, reset, solve: neither JAX nor CasADi builds again."""
    pytest.importorskip("assimulo")
    unit = build()
    unit.integrator = CasadiBackend(OPTIONS)
    parameters = loops.declare_kinetics_and_feed(unit)
    grid = grid_for(unit)
    _, first = solve(unit, time_grid=grid, parameters=parameters)
    model, integrator = unit.integrator.model, built_integrator(unit)

    loops.change_kinetics_and_feed(unit, 1.02)
    unit.reset()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, states = solve(unit, time_grid=grid)

    fresh = build()
    loops.change_kinetics_and_feed(fresh, 1.02)
    fresh.integrator = AssimuloBackend(OPTIONS)
    _, expected = solve(fresh, time_grid=grid)

    assert_same_states(unit, states[-1], expected[-1])
    assert np.max(np.abs(first[-1] - expected[-1])) > 100 * loops.GAP * (
        np.max(np.abs(expected[-1, :forms.CHARGE.size])))  # [kg]
    assert unit.integrator.model is model
    assert built_integrator(unit) is integrator
    assert unit.integrator.compilations == 1


@pytest.mark.assimulo
@pytest.mark.parametrize("output", ["runtime", "time_grid"])
def test_control_moves_continue_from_the_current_state(output):
    """Model predictive control: a new set point every step, no reset.

    The temperature follows a ramp from the set point, so each step has to
    start at the unit's time. Steps of one length reuse the CasADi
    integrator, also when the output
    times are given absolutely: 60/7 s apart, they differ from step to step
    by rounding once the start is subtracted.
    """
    pytest.importorskip("assimulo")
    units = []

    for backend in (AssimuloBackend, CasadiBackend):
        unit = forms.reactor(controller=declared.LinearRamp(
            target_volume=0.99 * forms.VOLUME, K=declared.GAIN))  # [m**3]
        unit.integrator = backend(OPTIONS)
        units.append(unit)

    moves = [(315.0, 1.0), (320.0, 2.0), (310.0, 0.5)]  # [K], [-] of the feed
    built = []

    for number, (temp, share) in enumerate(moves, start=1):
        ends = []
        span = ({"runtime": STEP} if output == "runtime" else
                {"time_grid": np.linspace(number - 1, number, 8) * STEP})

        for unit in units:
            feed = declared.feed_of(unit)
            parameters = Parameters().add(
                "temp", unit.controller, "first").add(
                    "flow", feed, "vol_flow")
            unit.controller.first = temp
            feed.updatePhase(vol_flow=share * forms.FEED_FLOW)

            time, states = solve(unit, parameters=parameters, **span)
            assert time[0] == pytest.approx((number - 1) * STEP)
            assert time[-1] == pytest.approx(number * STEP)
            ends.append(states[-1])

        assert_same_states(unit, ends[1], ends[0])
        built.append(built_integrator(unit))

    assert unit.integrator.compilations == 1
    assert built[0] is built[1] is built[2]

    if output == "time_grid":
        np.testing.assert_array_equal(time, span["time_grid"])


@pytest.mark.assimulo
def test_an_undeclared_change_is_found_or_ignored():
    """With the check the new answer and a warning, without it the old one."""
    pytest.importorskip("assimulo")
    unit = forms.reactor()
    unit.integrator = CasadiBackend(OPTIONS)
    _, first = solve(unit, runtime=STEP)

    fresh = forms.reactor()
    declared.scaled_kinetics(fresh, 1.02)
    fresh.integrator = AssimuloBackend(OPTIONS)
    _, expected = solve(fresh, runtime=STEP)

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

    unit.integrator.check_undeclared = True
    unit.reset()

    with pytest.warns(RuntimeWarning, match="changed since.*Parameters"):
        _, states = solve(unit, runtime=STEP)

    # The integrator of the new model, not of the old one.
    assert_same_states(unit, states[-1], expected[-1])
    assert unit.integrator.compilations == 2
    assert built_integrator(unit) is not None


def test_a_backend_moved_to_another_unit_starts_over():
    """A crystallizer after a reactor: its own model, cap and tolerances."""
    backend = CasadiBackend(OPTIONS)
    first = forms.reactor()
    first.integrator = backend
    solve(first, runtime=STEP)

    runs, units = [], []

    for integrator in (backend, CasadiBackend(OPTIONS)):
        second = forms.crystallizer(BatchCrystallizer)
        second.integrator = integrator
        runs.append(solve(second, time_grid=grid_for(second)))
        units.append(second)

    (time, states), (time_expected, expected) = runs
    np.testing.assert_array_equal(time, time_expected)
    np.testing.assert_array_equal(states, expected)
    assert backend.model.unit is units[0]
    assert backend._scales.size == states.shape[1]


def test_the_defaults():
    """The check on, history dependence refused, and 201 output times."""
    assert CasadiBackend().check_undeclared
    assert not CasadiBackend(check_undeclared=False).check_undeclared
    assert not CasadiBackend().allow_hidden_state
    assert CasadiBackend().n_points == 201


# ---------------------------------------------------------------------
# Solver settings
# ---------------------------------------------------------------------

@pytest.mark.parametrize("options, cap", [
    (None, BatchCrystallizer.NUCLEATION_STEP_CAP),
    ({}, BatchCrystallizer.NUCLEATION_STEP_CAP),
    ({"rtol": 1e-8}, BatchCrystallizer.NUCLEATION_STEP_CAP),
    ({"maxh": 2.0}, 2.0),  # [s], the caller's own cap wins
])
def test_options_keep_the_units_settings(options, cap):
    """Step cap [s], CSparse, and each state's absolute tolerance."""
    unit = forms.crystallizer(BatchCrystallizer)
    unit.integrator = backend = CasadiBackend(options)
    unit.compile_structure()
    backend.compile_integrator(unit, verbose=False)
    settings = backend._settings

    assert settings["max_step_size"] == cap
    assert settings["linear_solver"] == "csparse"
    assert settings["reltol"] == (options or {}).get("rtol", 1e-6)

    # CasADi weighs state i by 1 / (reltol |x_i| + abstol * scale_i).
    wanted = IntegratorBackend.declared_absolute_tolerances(unit, 1e-6)
    np.testing.assert_allclose(settings["abstol"] * backend._scales, wanted,
                               rtol=1e-15)
    assert np.unique(wanted).size > 1


@pytest.mark.parametrize("options", [None, {}, {"rtol": 1e-6}])
def test_the_default_step_cap_reaches_cvodes(options):
    """A reactor asks for no cap, so it gets the backends' 1 s.

    Without a cap CVODES crosses the 60 s in some 20 steps.
    """
    unit = forms.reactor(BatchReactor)
    unit.integrator = CasadiBackend(options)
    solve(unit, runtime=STEP)

    cap = CasadiBackend.DEFAULT_OPTIONS["maxh"]  # [s]
    assert unit.integrator.statistics["nsteps"] >= STEP / cap


def test_per_state_tolerances_reach_cvodes():
    """The crystallizer's own tolerances, against one atol for every state.

    Its number densities declare a tolerance 1e10 times the default. With
    the default on every state CVODES took three times the steps (935
    against 312 over 60 s); CVode with the per-state ones took 363.
    """
    steps = []

    for options in ({}, {"atol": 1e-6}):  # [state units]
        unit = forms.crystallizer(BatchCrystallizer)
        unit.integrator = CasadiBackend(options)
        solve(unit, runtime=STEP)
        steps.append(unit.integrator.statistics["nsteps"])

    assert 2 * steps[0] < steps[1]


@pytest.mark.parametrize("time_grid, runtime, expected", [
    (None, 10.0, np.linspace(5.0, 15.0, 5)),
    ([0.0, 4.0, 7.0, 9.0, 12.0], None, [5.0, 7.0, 9.0, 12.0]),
    ([7.0, 9.0], 6.0, [5.0, 7.0, 9.0, 11.0]),
])
def test_the_output_times(time_grid, runtime, expected):
    """From the current time [s]: the start, the grid after it, the end."""
    backend = CasadiBackend(n_points=5)
    times, relative = backend._output_times(5.0, runtime, time_grid)

    np.testing.assert_allclose(times, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(relative, times[1:] - 5.0, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------

@pytest.mark.assimulo
def test_an_event_is_stepped_through():
    """The outlet opens when the level reaches its target, at 122 s.

    CVode stops there and restarts; CVODES under CasADi does not stop.
    """
    pytest.importorskip("assimulo")
    grid = np.linspace(0.0, 10 * STEP, 4)  # [s]
    runs = []

    for backend in (AssimuloBackend(OPTIONS), CasadiBackend(OPTIONS)):
        unit = forms.on_off_reactor()
        unit.integrator = backend
        time, states = solve(unit, time_grid=grid)
        runs.append((time, states[np.searchsorted(time, grid)]))

    (time_numeric, expected), (time, states) = runs
    assert np.setdiff1d(time_numeric, grid).size > 0  # CVode located it
    np.testing.assert_array_equal(time, grid)
    assert_same_states(unit, states, expected)


def test_patched_columns_are_reported_and_warned():
    """B stays at zero, where its square root has an infinite slope."""
    unit = forms.reactor_without_b()
    unit.integrator = CasadiBackend()

    with pytest.warns(RuntimeWarning, match="difference quotients"):
        solve(unit, runtime=STEP)

    statistics = unit.integrator.statistics
    assert statistics["jacobian_evaluations"] >= 1
    assert statistics["patched_columns"] == statistics["jacobian_columns"]


# ---------------------------------------------------------------------
# Units whose rates depend on their history
# ---------------------------------------------------------------------

def test_a_unit_with_memory_is_refused_unless_allowed():
    unit = loops.with_memory()
    unit.integrator = CasadiBackend(OPTIONS)

    with pytest.raises(NotImplementedError,
                       match="keeps memory.*allow_hidden_state=True"):
        solve(unit, runtime=STEP)


def test_an_allowed_unit_with_memory_is_guarded_at_the_end():
    """CasADi locates no events, so the end of the solve is compared."""
    unit = loops.with_memory()
    unit.integrator = backend = CasadiBackend(
        OPTIONS, check_undeclared=False, allow_hidden_state=True)

    with pytest.warns(RuntimeWarning) as caught:
        solve(unit, runtime=STEP)

    messages = [str(warning.message) for warning in caught
                if issubclass(warning.category, RuntimeWarning)]
    assert "compiled as it is now" in messages[0]
    assert "no longer matches the unit: at t=60 s" in messages[1]
    assert backend.statistics["hidden_state_differences"] == 1
    assert backend.compilations == 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solve(unit, runtime=STEP)

    assert backend.compilations == 2


def test_an_own_event_handler_is_refused_even_if_allowed():
    """CasADi locates no events, so the handler would never run."""
    unit = loops.set_point_reactor()
    unit.integrator = CasadiBackend(OPTIONS, allow_hidden_state=True)

    with pytest.raises(NotImplementedError, match=(
            "locates no events, so RaisesTheSetPoint.handle_event would "
            "never run")):
        solve(unit, runtime=STEP)


def test_guards_change_nothing_without_memory():
    runs, counts = [], []

    for allow in (False, True):
        unit = forms.on_off_reactor()
        unit.integrator = backend = CasadiBackend(
            OPTIONS, allow_hidden_state=allow)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            runs.append(solve(unit, runtime=10 * STEP))

        counts.append((backend.statistics["hidden_state_guards"],
                       backend.statistics["hidden_state_differences"]))

    (time_off, states_off), (time_on, states_on) = runs
    np.testing.assert_array_equal(time_on, time_off)
    np.testing.assert_array_equal(states_on, states_off)
    assert counts == [(0, 0), (1, 0)]


# ---------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------

@pytest.mark.parametrize("request_, message", [
    ({"eval_sens": True}, "does not compute sensitivities.*588"),
    ({"jac_v_prod": True}, "no Jacobian-vector products"),
])
def test_unsupported_requests_are_refused(request_, message):
    unit = forms.reactor()
    unit.integrator = CasadiBackend()

    with pytest.raises(NotImplementedError, match=message):
        solve(unit, runtime=STEP, **request_)


def test_an_event_that_ends_the_run_is_refused():
    unit = forms.reactor()
    unit.state_event_list = [loops.enough_c(0.03)]  # [kmol/m**3] of C
    unit.integrator = CasadiBackend()

    with pytest.raises(NotImplementedError,
                       match=r"cannot end a run.*\['enough C'\]"):
        solve(unit, runtime=STEP)

    assert unit.integrator.model is None


def test_an_iterated_recycle_is_refused():
    unit = forms.reactor_pair(recycle=True, tear_mode="iterate")
    unit.integrator = CasadiBackend()

    with pytest.raises(NotImplementedError, match=(
            "CasadiBackend cannot.*converged by iteration.*"
            "tear_mode='algebraic'")):
        solve(unit, runtime=STEP)

    assert unit.integrator.model is None


def test_wrong_arguments_are_refused():
    with pytest.raises(ValueError, match="n_points must be 2 or more"):
        CasadiBackend(n_points=1)

    unit = forms.reactor()
    unit.integrator = CasadiBackend({"atol": 0.0})

    with pytest.raises(ValueError, match="positive absolute tolerances"):
        solve(unit, runtime=STEP)

    unit = forms.reactor()
    unit.integrator = CasadiBackend()

    with pytest.raises(ValueError, match="not after its start"):
        solve(unit, time_grid=[0.0])
