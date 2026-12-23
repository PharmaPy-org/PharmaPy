"""A compiled model over many solves: declared numbers and stale ones.

``TracedModel`` is compiled once and kept. Between solves

- a number declared in ``PharmaPy.Parameters`` is an input: its new value is
  used without another trace, and gives the rates of a unit built with it;
- a number that was not declared is frozen: ``reusable_for`` sees the change,
  warns and compiles again;
- an unchanged unit is recognized as such, also after 600 s of solving, so
  that nothing is compiled for no reason.

Vessels come from ``tests/test_traced_right_hand_side.py``. Expected rates are
always the numeric ones of a freshly built vessel. Compiling takes one to
three seconds a case; the two 600 s solves run on the compiled model and take
less than that.

Units: volume [m**3], flow [m**3/s], mass concentration [kg/m**3],
temperature [K], time [s].
"""

import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp

pytest.importorskip("jax")

import test_traced_right_hand_side as forms  # noqa: E402
from PharmaPy.Crystallizers_Refactored import BatchCrystallizer  # noqa: E402
from PharmaPy.Errors import (  # noqa: E402
    PharmaPyNonImplementedError, PharmaPyValueError)
from PharmaPy.Parameters import Parameters, find_kinetics  # noqa: E402
from PharmaPy.ProcessControl_Refactored import (  # noqa: E402
    ContinuousVesselController, SimpleTemperatureController)
from PharmaPy.Reactors_Refactored import BatchReactor  # noqa: E402
from PharmaPy.TracedBackends import KEPT_POINTS, TracedModel  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.unit]

WINDOW = 3600.0  # [s], length of the coming solve; the profiles switch halfway
FIRST_SOLVE = 600.0  # [s]
GAIN = 0.02  # [1/s], level control, about its default here


class Stages(ContinuousVesselController):
    """Hold one temperature, then another, both attributes."""

    def __init__(self, first=forms.TEMP_RXN, second=forms.TEMP_RXN - 10.0,
                 **level):
        """Store the two set points.

        Parameters
        ----------
        first, second : float, optional
            Temperature before and after the profiles' switch [K].
        **level
            Level control settings of ``ContinuousVesselController``.
        """
        self.first = first  # [K]
        self.second = second  # [K]
        super().__init__(self.profile, **level)

    def profile(self, time):
        """Return the temperature [K] at a time [s].

        Plain Python, with a ``float`` that needs numbers: neither the time
        nor the declared set points may be traced when it is called.
        """
        return float(self.first if time < forms.SWITCH_TIME
                     else self.second)


class LinearRamp(Stages):
    """Move from one temperature to the other, which a trace can follow."""

    def profile(self, time):
        """Return the temperature [K] at a time [s]."""
        return self.first + (self.second - self.first) * time / WINDOW


def feed_of(unit):
    """Return a vessel's feed stream.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Vessel with one single-phase feed.

    Returns
    -------
    LiquidStream
    """
    return unit.inlet_connections[0].stream.Phases[0]


def scaled_kinetics(unit, factors):
    """Multiply a vessel's kinetic parameters.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Vessel with one kinetics object.
    factors : array-like
        One factor per parameter [-], or one for all.
    """
    kinetics = find_kinetics(unit)[0]
    kinetics.set_params(np.asarray(kinetics.concat_params(), dtype=float)
                        * factors)


def set_attribute(owner_of, attribute, value):
    """Return a function that sets an attribute of an object in a unit.

    Parameters
    ----------
    owner_of : callable
        Returns the object, given the unit.
    attribute : str
        Attribute to set.
    value : float or numpy.ndarray
        New value, in the owner's units.

    Returns
    -------
    callable
    """
    def change(unit):
        """Set the attribute on this unit."""
        setattr(owner_of(unit), attribute, value)

    return change


def level_reactor():
    """Return a reactor with explicit level control [m**3], [1/s]."""
    return forms.reactor(controller=Stages(
        target_volume=0.99 * forms.VOLUME, K=GAIN))


def ramped_reactor():
    """Return a reactor on a temperature ramp that a trace can follow."""
    return forms.reactor(controller=LinearRamp())


def stepped_jacket():
    """Return a jacketed reactor whose utility temperature steps."""
    return forms.jacketed_reactor(forms.SteppedUtility())


def controller_of(unit):
    """Return the unit's controller."""
    return unit.controller


def utility_of(unit):
    """Return the unit's utility."""
    return unit.Utility


def utility_inlet_of(unit):
    """Return what controls the utility's inlet."""
    return unit.Utility.DynamicInlet


def itself(unit):
    """Return the unit."""
    return unit


def change_feed_composition(unit):
    """Add 1 kg/m**3 of A to the feed at the same volumetric flow."""
    feed = feed_of(unit)
    richer = feed.mass_conc + np.array([1.0, 0, 0, 0, 0])  # [kg/m**3]
    feed.updatePhase(mass_conc=richer, vol_flow=forms.FEED_FLOW)


def feed_fields(*fields):
    """Return a declaration of some fields of the feed.

    Parameters
    ----------
    *fields : str
        Attributes of the feed stream.

    Returns
    -------
    callable
        Takes a unit, returns its ``Parameters``.
    """
    def declare(unit):
        """Declare the fields of this unit's feed."""
        parameters = Parameters()

        for field in fields:
            parameters.add(field, feed_of(unit), field)

        return parameters

    return declare


def attribute_of(owner_of, attribute):
    """Return a declaration of one attribute; see ``set_attribute``."""
    return lambda unit: Parameters().add(attribute, owner_of(unit), attribute)


# name: how to build the unit, what to declare, and the change made later.
DECLARED = {
    "reaction_kinetics": (
        forms.reactor, Parameters.kinetics,
        lambda unit: scaled_kinetics(unit, [1.5, 0.5, 1.01, 0.99])),
    "reaction_orders": (
        lambda: forms.reactor(params_f=[[1.0, 1.0], [1.0, 1.0]]),
        Parameters.kinetics, lambda unit: scaled_kinetics(
            unit, [1.0] * 4 + [1.1, 0.9, 1.2, 0.8])),
    "crystallization_kinetics": (
        forms.crystallizer, Parameters.kinetics,
        lambda unit: scaled_kinetics(unit, 1.1)),
    "crystallization_kinetics_moments": (
        lambda: forms.crystallizer(form="moments"), Parameters.kinetics,
        lambda unit: scaled_kinetics(unit, 1.1)),
    "no_secondary_nucleation": (
        lambda: forms.crystallizer(BatchCrystallizer, nucl_sec=None),
        Parameters.kinetics, lambda unit: scaled_kinetics(unit, 1.1)),
    "size_dependent_growth": (
        lambda: forms.crystallizer(BatchCrystallizer,
                                   growth=forms.GROWTH + forms.SIZE_FACTOR),
        Parameters.kinetics, lambda unit: scaled_kinetics(unit, 1.1)),
    "solubility": (
        forms.crystallizer,
        lambda unit: Parameters().add(
            "solubility", find_kinetics(unit)[0], "coeff_solub"),
        lambda unit: set_attribute(
            lambda unit: find_kinetics(unit)[0], "coeff_solub",
            1.02 * forms.SOLUBILITY)(unit)),
    "level_set_point": (
        level_reactor, attribute_of(controller_of, "target_volume"),
        set_attribute(controller_of, "target_volume", 0.95 * forms.VOLUME)),
    "level_gain": (
        level_reactor, attribute_of(controller_of, "K"),
        set_attribute(controller_of, "K", 2 * GAIN)),
    "temperature_set_points": (
        level_reactor,
        lambda unit: Parameters().add(
            "first", unit.controller, "first").add(
                "second", unit.controller, "second"),
        set_attribute(controller_of, "second", forms.TEMP_RXN + 5.0)),
    "temperature_ramp": (
        ramped_reactor, attribute_of(controller_of, "second"),
        set_attribute(controller_of, "second", forms.TEMP_RXN + 5.0)),
    "feed_composition_and_flow": (
        forms.crystallizer, feed_fields("vol_flow", "mass_conc"),
        change_feed_composition),
    "feed_flow": (
        forms.crystallizer, feed_fields("vol_flow"),
        lambda unit: feed_of(unit).updatePhase(
            vol_flow=2 * forms.FEED_FLOW)),
    "feed_temperature": (
        forms.jacketed_reactor, feed_fields("temp"),
        lambda unit: feed_of(unit).updatePhase(temp=forms.TEMP_RXN + 5.0)),
    "utility_temperature": (
        forms.jacketed_reactor, attribute_of(utility_of, "temp_in"),
        lambda unit: unit.Utility.updateObject(temp_in=295.0)),
    "utility_profile": (
        stepped_jacket, attribute_of(utility_inlet_of, "cold"),
        set_attribute(utility_inlet_of, "cold", 280.0)),
    "heat_transfer_coefficient": (
        forms.jacketed_reactor, attribute_of(itself, "u_ht"),
        set_attribute(itself, "u_ht", 500.0)),
}


def largest_change(model, old, new, points):
    """Return how much the rates changed, relative to their terms.

    Parameters
    ----------
    model : TracedModel
        Compiled model, whose Jacobian sizes the terms.
    old, new : list of numpy.ndarray
        Rates at each point, in the states' units per second.
    points : list of (float, numpy.ndarray)
        Times [s] and states.

    Returns
    -------
    float
        Largest change of any rate over its terms [-].
    """
    changes = []

    for (time, states), before, after in zip(points, old, new):
        terms = np.abs(model.jac(time, states)) @ np.abs(states)
        terms = terms + np.abs(after)
        moved = np.abs(after - before)
        changes.append(np.max(moved[terms > 0] / terms[terms > 0]))

    return max(changes)


@pytest.mark.parametrize("name", list(DECLARED))
def test_a_declared_number_is_an_input(name):
    """New values change the rates as in a new unit, without a new trace."""
    build, declare, change = DECLARED[name]
    unit = build()
    time, states = forms.start(unit)
    points = forms.points_of(unit, time, states)
    parameters = declare(unit)

    model = TracedModel(unit, time, states, parameters, end_time=WINDOW)
    before = [model.rhs(when, at) for when, at in points]

    change(unit)
    unit.compile_structure()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same = model.reusable_for(unit, time, states, parameters, WINDOW)

    assert same is model
    assert model.traces == 1

    fresh = build()
    change(fresh)
    forms.start(fresh)
    forms.assert_reproduces(model, fresh, points)

    # And the change did something, far beyond rounding.
    after = [model.rhs(when, at) for when, at in points]
    assert largest_change(model, before, after, points) > 1e-6


def test_assign_reaches_the_compiled_model_and_the_unit():
    unit = forms.reactor()
    time, states = forms.start(unit)
    points = forms.points_of(unit, time, states)
    parameters = Parameters.kinetics(unit)
    model = TracedModel(unit, time, states, parameters)

    for factor in (0.5, 2.0, 1.0):
        parameters.assign(factor * np.concatenate(
            [forms.K_VALS, forms.EA_VALS]))
        model.refresh_parameters()
        forms.assert_reproduces(model, unit, points)

    assert model.traces == 1


def test_size_dependent_growth_has_an_exact_derivative():
    """alpha and beta of the growth factor (1 + beta*L)**alpha are inputs of
    the compiled model: an assigned beta gives the unit's rates without a
    new trace, and the derivative by beta is exact, not the zero of a number
    held in the trace."""
    unit = forms.crystallizer(BatchCrystallizer,
                              growth=forms.GROWTH + forms.SIZE_FACTOR)
    time, states = forms.start(unit)
    states = forms.with_crystals(unit, states)
    parameters = Parameters.kinetics(unit)
    beta = parameters.names.index("beta")
    model = TracedModel(unit, time, states, parameters)

    values = parameters.values()
    values[beta] *= 2.5  # [1/um]
    parameters.assign(values)
    model.refresh_parameters()
    forms.assert_reproduces(model, unit, [(time, states)])

    exact = model.jac_params(time, states)[:, beta]
    step = forms.DIFFERENCE_STEP * values[beta]  # [1/um]
    up, down = values.copy(), values.copy()
    up[beta] += step
    down[beta] -= step
    differences = (model.rhs(time, states, up)
                   - model.rhs(time, states, down)) / (2 * step)

    assert np.max(np.abs(exact)) > 0
    assert (np.max(np.abs(exact - differences))
            < forms.DIFFERENCE_RTOL * np.max(np.abs(differences)))
    assert model.traces == 1


def test_a_concurrent_vessel_takes_each_members_parameters():
    unit = forms.reactor_pair()
    time, states = forms.start(unit)
    parameters = Parameters.kinetics(unit)
    model = TracedModel(unit, time, states, parameters)

    # Only the second member, so that a mix-up of the members shows.
    scaled_kinetics(unit["R02"], [3.0, 1.0, 1.0, 1.0])
    unit.compile_structure()
    model.refresh_parameters()

    fresh = forms.reactor_pair()
    scaled_kinetics(fresh["R02"], [3.0, 1.0, 1.0, 1.0])
    forms.start(fresh)
    forms.assert_reproduces(model, fresh,
                            forms.points_of(unit, time, states))
    assert model.traces == 1


def test_a_recycle_is_reused_although_its_scales_move():
    """Every solve scales the recycle's states by their starting values.

    They change with the kinetics here, so a model that froze the scales
    would be compiled again for every change of a declared number.
    """
    unit = forms.reactor_pair(recycle=True)
    time, states = forms.start(unit)
    parameters = Parameters.kinetics(unit)
    model = TracedModel(unit, time, states, parameters)
    scales = unit.tear_scales

    charge = unit["R02"].Phases.Liquids[0]
    charge.updatePhase(mole_conc=2 * forms.CHARGE)  # [kmol/m**3]
    scaled_kinetics(unit["R01"], 1.1)
    unit.compile_structure()
    states = unit.create_solver_init_states()
    assert not np.allclose(unit.tear_scales, scales, rtol=0.1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same = model.reusable_for(unit, time, states, parameters)

    assert same is model
    assert model.traces == 1
    forms.assert_reproduces(model, unit, [(time, states),
                                          (time, 1.01 * states)])


def test_declared_size_dependence_is_refused_in_a_moment_form():
    """alpha = 0 is accepted, but as an input its value is not known."""
    unit = forms.crystallizer(BatchCrystallizer, form="moments",
                              growth=forms.GROWTH + (0.0, 0.0))
    time, states = forms.start(unit)

    with pytest.raises(PharmaPyNonImplementedError, match="alpha and beta"):
        TracedModel(unit, time, states, Parameters.kinetics(unit))


# ---------------------------------------------------------------------
# Numbers that were not declared
# ---------------------------------------------------------------------

def solved(unit, parameters=None):
    """Integrate a compiled model for ``FIRST_SOLVE``.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Vessel, not yet laid out.
    parameters : Parameters, optional
        Declared parameters.

    Returns
    -------
    model : TracedModel
        The model, which has kept points of the solve.
    time : float
        End time [s].
    states : numpy.ndarray
        Solver states at the end, each in its own units.
    """
    time, states = forms.start(unit)
    model = TracedModel(unit, time, states, parameters)
    declared = unit.solver_absolute_tolerances(1e-6)  # [state units] or None
    result = solve_ivp(model.rhs, (time, time + FIRST_SOLVE), states,
                       method="LSODA", jac=model.jac, rtol=1e-6,
                       atol=1e-6 if declared is None else declared,
                       max_step=10.0)  # [s], the crystallizers' step cap
    assert result.success, result.message
    unit.compile_structure()

    return model, time + FIRST_SOLVE, result.y[:, -1]


@pytest.fixture(scope="module", params=["fvm", "moments"])
def crystallizer_after_a_solve(request):
    """A continuous crystallizer that holds crystals after 600 s.

    Yields
    ------
    tuple
        Vessel, model, time [s] and states.
    """
    unit = forms.crystallizer(form=request.param)
    return (unit, *solved(unit))


def test_an_unchanged_unit_is_reused_after_a_solve(
        crystallizer_after_a_solve):
    unit, model, time, states = crystallizer_after_a_solve

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.reusable_for(unit, time, states,
                                  end_time=time + WINDOW) is model


@pytest.mark.parametrize("when", ["start", "after_a_solve"])
def test_an_undeclared_feed_change_is_seen(crystallizer_after_a_solve, when):
    """1 kg/m**3 more of A in the feed moves dm_A/dt by 1e-5 kg/s.

    Next to number-density rates of 1e11 that is nothing, so a tolerance
    shared by the whole vector misses it.
    """
    unit, model, time, states = crystallizer_after_a_solve

    if when == "start":
        time, states = 0.0, np.asarray(unit.create_solver_init_states(),
                                       dtype=float)

    feed = feed_of(unit)
    original = feed.mass_conc
    change_feed_composition(unit)
    unit.compile_structure()

    try:
        with pytest.warns(RuntimeWarning, match="declare it"):
            renewed = model.reusable_for(unit, time, states)

        assert renewed is not model
        forms.assert_reproduces(renewed, unit, [(time, states)])
    finally:
        feed.updatePhase(mass_conc=original, vol_flow=forms.FEED_FLOW)
        unit.compile_structure()


def test_a_set_point_that_differs_only_later_is_seen():
    """The second stage starts halfway through the coming solve."""
    unit = level_reactor()
    time, states = forms.start(unit)
    model = TracedModel(unit, time, states, end_time=WINDOW)
    unit.controller.second += 1.0  # [K]

    # The premise: the two agree at the start, and the window tells.
    assert model.mismatch(unit, time, states) is None
    assert "mass_j_liquid0" in model.mismatch(unit, time, states, WINDOW)

    with pytest.warns(RuntimeWarning, match="declare it"):
        renewed = model.reusable_for(unit, time, states, end_time=WINDOW)

    forms.assert_reproduces(renewed, unit, [(time + WINDOW, states)])


def test_a_gain_that_acts_on_a_zero_error_is_seen():
    """At its set point a level loop does the same whatever its gain."""
    unit = forms.reactor(controller=ContinuousVesselController(
        lambda time: forms.TEMP_RXN, K=GAIN))
    time, states = forms.start(unit)
    states = forms.with_every_species(states)
    model = TracedModel(unit, time, states)
    unit.controller.K *= 1.1

    np.testing.assert_allclose(
        model.rhs(time, states), forms.numeric_rates(unit, time, states),
        rtol=1e-9)
    assert model.mismatch(unit, time, states) is not None


def test_a_growth_constant_is_seen_before_the_first_crystal():
    """Without crystals growth has no effect, so the check makes some."""
    unit = forms.crystallizer(BatchCrystallizer)
    time, states = forms.start(unit)
    model = TracedModel(unit, time, states)

    factors = np.ones(13)  # [-]
    factors[7] = 1.1  # k_g, after three primary and four secondary entries
    scaled_kinetics(unit, factors)

    np.testing.assert_allclose(
        model.rhs(time, states), forms.numeric_rates(unit, time, states),
        rtol=1e-9)
    assert model.mismatch(unit, time, states) is not None


def test_a_constant_that_acts_later_is_seen_from_the_last_solve():
    """Crystals dissolve only once the profile has warmed the liquid up.

    At the start the liquid is supersaturated, so the dissolution rate plays
    no part there. Points kept from the last solve show that it changed.
    """
    def build():
        """Return a batch crystallizer warmed from 25 to 55 degrees C."""
        return forms.crystallizer(
            BatchCrystallizer, controller=SimpleTemperatureController(
                lambda time: forms.TEMP_START + 30.0 * time / FIRST_SOLVE))

    unit = build()
    model, _, _ = solved(unit)
    states = np.asarray(unit.create_solver_init_states(), dtype=float)
    assert model.mismatch(unit, 0.0, states) is None

    factors = np.ones(13)  # [-]
    factors[-3] = 1.1  # the dissolution constant
    scaled_kinetics(unit, factors)
    unit.compile_structure()

    assert TracedModel(build_started(build), 0.0, states).mismatch(
        unit, 0.0, states) is None
    assert model.mismatch(unit, 0.0, states) is not None


def build_started(build):
    """Build a unit and lay it out for a solve.

    Parameters
    ----------
    build : callable
        Returns the unit.

    Returns
    -------
    MultiPhaseVessel
    """
    unit = build()
    forms.start(unit)

    return unit


def test_a_trace_species_is_not_hidden_by_the_solvent():
    """A feed with 1 mg/m**3 of D, beside 800 kg/m**3 of solvent."""
    unit = forms.reactor()
    time, states = forms.start(unit)
    model = TracedModel(unit, time, states)

    feed = feed_of(unit)
    trace = feed.mass_conc + np.array([0, 0, 0, 1e-6, 0])  # [kg/m**3]
    feed.updatePhase(mass_conc=trace, vol_flow=forms.FEED_FLOW)
    unit.compile_structure()

    assert model.mismatch(unit, time, states) is not None


def test_the_points_kept_are_those_of_the_last_solve():
    """A loop of many solves does not fill them with the early ones."""
    unit = forms.reactor()
    time, states = forms.start(unit)
    model = TracedModel(unit, time, states)

    for solve in range(3):
        begin = solve * FIRST_SOLVE  # [s]
        assert model.reusable_for(unit, begin, states) is model

        for when in np.linspace(begin, begin + FIRST_SOLVE, 200):
            model.rhs(when, states)

        kept = [when for when, _ in model._kept]
        assert len(kept) >= KEPT_POINTS
        assert min(kept) == begin
        assert max(kept) > begin + 0.8 * FIRST_SOLVE


def test_a_comparison_can_be_left_out():
    """The declared numbers are read all the same."""
    unit = forms.reactor()
    time, states = forms.start(unit)
    feed = feed_of(unit)
    parameters = Parameters().add("feed_flow", feed, "vol_flow")
    model = TracedModel(unit, time, states, parameters)
    undeclared_rates = model.rhs(time, states)

    feed.updatePhase(vol_flow=2 * forms.FEED_FLOW)
    assert model.reusable_for(unit, time, states, parameters,
                              check=False) is model
    doubled = model.rhs(time, states)
    assert not np.allclose(doubled, undeclared_rates, rtol=1e-3)

    scaled_kinetics(unit, 1.1)
    assert model.reusable_for(unit, time, states, parameters,
                              check=False) is model
    np.testing.assert_array_equal(model.rhs(time, states), doubled)


def test_another_declaration_compiles_without_a_warning():
    unit = forms.reactor()
    time, states = forms.start(unit)
    model = TracedModel(unit, time, states)
    parameters = Parameters.kinetics(unit)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        renewed = model.reusable_for(unit, time, states, parameters)

    assert renewed is not model
    assert renewed.parameters is parameters


def test_a_declared_object_that_was_replaced_is_reported():
    """The new feed is not the declared one, so its numbers do not arrive."""
    unit = forms.reactor()
    time, states = forms.start(unit)
    parameters = Parameters().add("feed_temp", feed_of(unit), "temp")
    parameters.add("feed_flow", feed_of(unit), "vol_flow")
    model = TracedModel(unit, time, states, parameters)

    unit.Inlet = forms.reaction_feed(flow=2 * forms.FEED_FLOW)
    unit.compile_structure()

    with pytest.warns(RuntimeWarning, match="changed since"):
        with pytest.raises(PharmaPyValueError, match="declare the new one"):
            model.reusable_for(unit, time, states, parameters)


def test_the_check_leaves_the_unit_at_the_start():
    unit = forms.reactor()
    time, states = forms.start(unit)
    model = TracedModel(unit, time, states, end_time=WINDOW)
    target = unit.controller.target_volume
    model.mismatch(unit, time, states, WINDOW)

    np.testing.assert_allclose(unit.Phases.Liquids[0].mass_j, states,
                               rtol=1e-14)
    assert unit.controller.target_volume == target
    assert target == pytest.approx(forms.VOLUME, rel=1e-12)
    assert isinstance(unit.controller, ContinuousVesselController)


def test_undeclared_reaction_constants_are_seen():
    """In a batch reactor, where nothing else could show it."""
    unit = forms.reactor(BatchReactor)
    time, states = forms.start(unit)
    model = TracedModel(unit, time, states)
    scaled_kinetics(unit, [1.0 + 1e-6, 1.0, 1.0, 1.0])

    assert model.mismatch(unit, time, states) is not None
