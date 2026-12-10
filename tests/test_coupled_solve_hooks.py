"""MultiPhaseVessel and backend hooks that a coupled solve relies on.

A coupled solve integrates several vessels as one system: it serves each
vessel the live outlet of the vessels feeding it, re-reads inlets whose value
depends on another vessel's state, replays all of them together and may
recompile its integrator mid-run. Scope: the hooks it uses on a single
vessel, exercised here without one: ``make_stream_connection``, ``outputs``
and its live counterpart ``outlet_values``, the ``_last_evaluation`` record
behind it, ``invalidate_inlet_cache``, ``create_pseudo`` with a shared
deepcopy memo, and ``IntegratorBackend.invalidate``. The replay step
``output_states_at`` and ``outlet_values`` on a throttled outlet are tested
in ``test_outlet_flow_reporting.py``, the crystallizer's ``review_results``
in ``test_fvm_kernels.py``.

Fixtures use the five-species ``tests/Flowsheet/data`` database, whose molar
masses make both reactions exactly mass conserving (A 100 + B 50 = C 150;
C 150 + A 100 = D 250), as in ``test_scipy_backend.py``. The solves run on
SciPy BDF over 10 s of a batch reactor; the CVode case of
``test_invalidate_makes_the_next_solve_compile_afresh`` needs Assimulo.

Units: mass [kg], vol_flow [m**3/s], time [s], temp [K], mole_conc
[kmol/m**3], vol [m**3].
"""

import os

import numpy as np
import pytest

from PharmaPy.DataClasses import PhaseMapping, PhaseRef, StateKey
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Kinetics import RxnKinetics
from PharmaPy.MixedPhases_Refactored import MixedStream
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.ProcessControl import DynamicInput
from PharmaPy.Reactors_Refactored import (BatchReactor, ContinuousReactor,
                                          SemiBatchReactor)
from PharmaPy.Streams_Refactored import LiquidStream
from PharmaPy.Utilities import CoolingWater

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "Flowsheet", "data", "compound_database.json"
)

CHARGE_MASS = 1.0  # [kg]
CHARGE_MASS_FRAC = [0.4, 0.6, 0.0, 0.0, 0.0]  # [-] A, B, C, D, solvent
TEMP = 298.15  # [K]

REACTIONS = ["A + B --> C", "C + A --> D"]
RATE_CONSTANT = 1e-2  # [L/mol/s], slow enough to avoid the extent clamp
ACTIVATION_ENERGY = 1e2  # [J/mol]

# A jacketed batch reactor, so the temperature is a solver state.
UTILITY_MASS_FLOW = 100.0  # [kg/s]
UTILITY_TEMP_IN = 273.55  # [K]
HEAT_TRANSFER_COEFF = 1e4  # [W/m**2/K]
VESSEL_DIAMETER = 0.01  # [m]

RUNTIME = 10.0  # [s]

# Feeds of the semibatch reactor: a solvent-rich stream, so doubling its
# flow changes every species rate.
FEED_MASS_FRAC = [0.1, 0.1, 0.0, 0.0, 0.8]  # [-]
FEED_FLOW = 1e-6  # [m**3/s]
CHANGED_FEED_FLOW = 2 * FEED_FLOW  # [m**3/s]
EVALUATION_TIME = 5.0  # [s], any time inside a run
# A second evaluated point, told apart from the first by its temperature.
WARMING = 1.0  # [K]

# Feed flow per m**3 the source vessel holds, for a feed that follows
# another vessel; only the reference matters, the value is never solved.
FEED_TURNOVER = 1e-4  # [1/s]

# Two evaluations of one right-hand side at one point agree to rounding.
RHS_RTOL = 1e-12  # [-]
# The same problem integrated again from the same start, by a freshly
# compiled solver.
REPEAT_RTOL = 1e-12  # [-]


def _rxn_kinetics():
    """Return the two mass-conserving reactions of the fixtures.

    Returns
    -------
    RxnKinetics
        A + B --> C and C + A --> D, both at ``RATE_CONSTANT``.
    """
    return RxnKinetics(
        path=DATA_PATH,
        rxn_list=REACTIONS,
        k_params=np.array([RATE_CONSTANT, RATE_CONSTANT]),
        ea_params=np.array([ACTIVATION_ENERGY, ACTIVATION_ENERGY]),
    )


def _batch_reactor(integrator=None):
    """Return the jacketed batch reactor, with an energy balance.

    Parameters
    ----------
    integrator : IntegratorBackend, optional
        Backend; a fresh ``ScipyBackend()`` (BDF) by default.

    Returns
    -------
    BatchReactor
        One liquid charge of ``CHARGE_MASS``, cooled by water.
    """
    vessel = BatchReactor(
        integrator=integrator if integrator is not None else ScipyBackend(),
        h_conv=HEAT_TRANSFER_COEFF,
        diam=VESSEL_DIAMETER,
    )
    vessel.Phases = LiquidPhase(DATA_PATH, mass=CHARGE_MASS,
                                mass_frac=CHARGE_MASS_FRAC, temp=TEMP)
    vessel.Utility = CoolingWater(mass_flow=UTILITY_MASS_FLOW,
                                  temp_in=UTILITY_TEMP_IN)
    vessel.RxnKinetics = _rxn_kinetics()

    return vessel


def _feed(vol_flow=FEED_FLOW):
    """Return a liquid feed at ``TEMP``.

    Parameters
    ----------
    vol_flow : float, optional
        Volumetric flow [m**3/s]. Defaults to ``FEED_FLOW``.

    Returns
    -------
    LiquidStream
        Feed of composition ``FEED_MASS_FRAC``.
    """
    return LiquidStream(DATA_PATH, temp=TEMP, mass_frac=FEED_MASS_FRAC,
                        vol_flow=vol_flow, name_solv="solvent")


def _semibatch_reactor(*inlets):
    """Return an isothermal semibatch reactor fed by ``inlets``.

    Parameters
    ----------
    *inlets : LiquidStream or MixedStream
        Feeds, one inlet connection each.

    Returns
    -------
    SemiBatchReactor
        The charge of ``_batch_reactor``, without a jacket.
    """
    vessel = SemiBatchReactor(integrator=ScipyBackend(), isothermal=True)
    vessel.Phases = LiquidPhase(DATA_PATH, mass=CHARGE_MASS,
                                mass_frac=CHARGE_MASS_FRAC, temp=TEMP)
    vessel.RxnKinetics = _rxn_kinetics()
    vessel.Inlet = list(inlets)

    return vessel


def _flow_argument(time, vol_flow):
    """Return the feed flow it is given, at any time.

    Parameters
    ----------
    time : float
        Time [s], unused.
    vol_flow : float
        Volumetric flow [m**3/s].

    Returns
    -------
    float
        ``vol_flow`` [m**3/s].
    """
    return vol_flow


def _flow_following(time, source):
    """Return a feed flow in proportion to another vessel's holdup.

    Parameters
    ----------
    time : float
        Time [s], unused.
    source : MultiPhaseVessel
        Vessel whose phase volume [m**3] sets the flow.

    Returns
    -------
    float
        ``FEED_TURNOVER`` times the source's volume [m**3/s].
    """
    return FEED_TURNOVER * source.Phases.vol


def _rates(vessel, time, states):
    """Evaluate the right-hand side once and keep a copy of it.

    Parameters
    ----------
    vessel : MultiPhaseVessel
        Compiled vessel.
    time : float
        Time [s].
    states : numpy.ndarray
        Solver vector.

    Returns
    -------
    numpy.ndarray
        Time derivatives (and residuals) in solver order, copied out of the
        vessel's reusable buffer.
    """
    return np.array(vessel.unit_model(time, states), dtype=float)


# ---------------------------------------------------------------------------
# Connections
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_make_stream_connection_maps_each_phase_onto_its_family_slot():
    first, second = _feed(), _feed(CHANGED_FEED_FLOW)
    stream = MixedStream([first, second])

    connection = MultiPhaseVessel.make_stream_connection(stream)

    # The stream is carried as given, not copied.
    assert connection.stream is stream
    # Two liquids: the second maps onto the vessel's second liquid.
    assert connection.phase_mappings == [
        PhaseMapping(source_phaseref=PhaseRef("liquid", index),
                     sink_phaseref=PhaseRef("liquid", index))
        for index in (0, 1)
    ]

    single = MultiPhaseVessel.make_stream_connection(first)

    # A single stream is wrapped, still without a copy.
    assert isinstance(single.stream, MixedStream)
    assert len(single.stream.Phases) == 1
    assert single.stream.Phases[0] is first
    assert single.phase_mappings == [
        PhaseMapping(source_phaseref=PhaseRef("liquid", 0),
                     sink_phaseref=PhaseRef("liquid", 0))]


@pytest.mark.unit
def test_inlet_ports_are_built_one_stream_connection_each():
    first, second = _feed(), _feed(CHANGED_FEED_FLOW)

    vessel = _semibatch_reactor(first, second)

    connections = vessel.inlet_connections
    assert len(connections) == 2
    for connection, stream in zip(connections, (first, second)):
        assert len(connection.stream.Phases) == 1
        assert connection.stream.Phases[0] is stream
        assert connection.phase_mappings == [
            PhaseMapping(source_phaseref=PhaseRef("liquid", 0),
                         sink_phaseref=PhaseRef("liquid", 0))]


# ---------------------------------------------------------------------------
# What the outlet carries: recorded and live
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_outputs_hand_on_the_result_fields_in_order():
    """outputs carries the result's own arrays, named and ordered as before.

    A batch reactor hands on its composition, its temperature, a solver
    state here, and its holdup volume; the continuous crystallizer's
    population and outlet flow are covered in test_outlet_flow_reporting.py.
    """
    vessel = _batch_reactor()
    vessel.solve_unit(runtime=RUNTIME, verbose=False)
    result = vessel.result

    expected = {
        "mole_conc": np.asarray(result.mole_conc_liquid0),
        "temp": np.asarray(result.global_temp),
        "vol": np.ravel(np.asarray(result.vessel_vol)),
    }

    outputs = vessel.outputs

    assert list(outputs) == ["mole_conc", "temp", "vol"]
    assert list(outputs) == vessel.names_states_out
    for name, values in expected.items():
        assert outputs[name].dtype == values.dtype
        np.testing.assert_array_equal(outputs[name], values)


@pytest.mark.unit
def test_outlet_values_need_an_evaluated_point():
    vessel = _batch_reactor()
    vessel.compile_structure()

    assert vessel._last_evaluation is None
    with pytest.raises(RuntimeError, match="needs the vessel to have been"):
        vessel.outlet_values()


@pytest.mark.integration
def test_outlet_values_are_refused_after_a_solve():
    """A finished solve leaves no evaluated point to read.

    The last evaluation's record holds views of the vector the integrator
    handed the right-hand side, memory the integrator may reuse, and the
    final conditions move the phases past that point; a read after the
    solve would be silently wrong, so it is refused until the vessel is
    evaluated again.
    """
    vessel = _batch_reactor()
    time, states = vessel.solve_unit(runtime=RUNTIME, verbose=False)

    with pytest.raises(RuntimeError, match="needs the vessel to have been"):
        vessel.outlet_values()

    vessel.unit_model(time[-1], np.asarray(states[-1], dtype=float))
    assert list(vessel.outlet_values()) == list(vessel.outputs)


@pytest.mark.integration
def test_outlet_values_match_the_replayed_outputs():
    """At each accepted point, the live outlet is the replayed one.

    The replay evaluates each output state on a copy of the vessel; the
    live outlet evaluates it on the vessel itself after the right-hand side.
    The temperature is a solver state here, read back as evaluated.
    """
    vessel = _batch_reactor()
    time, states = vessel.solve_unit(runtime=RUNTIME, verbose=False)
    outputs = vessel.outputs

    for index, (point_time, point_states) in enumerate(zip(time, states)):
        vessel.unit_model(point_time, np.asarray(point_states, dtype=float))
        live = vessel.outlet_values()

        assert list(live) == list(outputs)
        assert isinstance(live["temp"], float)
        assert isinstance(live["vol"], float)
        for name, value in live.items():
            np.testing.assert_allclose(value, outputs[name][index],
                                       rtol=RHS_RTOL, atol=0)


@pytest.mark.unit
def test_the_last_evaluation_is_the_last_right_hand_side_point():
    vessel = _batch_reactor()
    vessel.compile_structure()
    temp_slice = vessel.solver_state_collection.slices[
        StateKey("global_temp")]
    initial = np.asarray(vessel.create_solver_init_states(), dtype=float)
    later = initial.copy()
    later[temp_slice] += WARMING  # [K]

    vessel.unit_model(0.0, initial)
    vessel.unit_model(EVALUATION_TIME, later)

    point = vessel._last_evaluation
    assert point["time"] == EVALUATION_TIME
    for key, value in vessel.solver_state_collection.unpack(later).items():
        np.testing.assert_array_equal(point["completed_state"][key], value)
    # The live outlet reads its temperature back from that state.
    assert vessel.outlet_values()["temp"] == later[temp_slice][0]
    assert point["resolved_outlets"] is vessel._last_resolved_outlets


@pytest.mark.unit
def test_reset_forgets_the_last_evaluation():
    vessel = _batch_reactor()
    vessel.compile_structure()
    vessel.unit_model(0.0, vessel.create_solver_init_states())
    assert vessel._last_evaluation is not None

    vessel.reset()

    assert vessel._last_evaluation is None
    with pytest.raises(RuntimeError, match="needs the vessel to have been"):
        vessel.outlet_values()


# ---------------------------------------------------------------------------
# Inlets that depend on more than the time
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_invalidate_inlet_cache_reads_the_inlets_afresh():
    """A feed changed at a fixed time reaches the balances once invalidated.

    The feed flow is a control function's argument, which stands for a feed
    coupled to another vessel: changing it changes the inlet without the
    time changing. The expected rates are those of a vessel built with the
    changed feed from the start.
    """
    feed = _feed()
    dynamic = DynamicInput()
    dynamic.add_variable("vol_flow", _flow_argument,
                         args_control=(FEED_FLOW,))
    feed.DynamicInlet = dynamic
    vessel = _semibatch_reactor(feed)
    vessel.compile_structure()
    states = np.asarray(vessel.create_solver_init_states(), dtype=float)

    reference = _semibatch_reactor(_feed(CHANGED_FEED_FLOW))
    reference.compile_structure()
    expected = _rates(reference, EVALUATION_TIME, states)

    before = _rates(vessel, EVALUATION_TIME, states)
    dynamic.add_variable("vol_flow", _flow_argument,
                         args_control=(CHANGED_FEED_FLOW,))

    # Keyed on the time alone, the cache still serves the old feed.
    np.testing.assert_array_equal(
        _rates(vessel, EVALUATION_TIME, states), before)

    vessel.invalidate_inlet_cache()
    after = _rates(vessel, EVALUATION_TIME, states)

    assert not np.allclose(after, before, rtol=RHS_RTOL, atol=0)
    np.testing.assert_allclose(after, expected, rtol=RHS_RTOL, atol=0)


# ---------------------------------------------------------------------------
# Replaying several vessels together
# ---------------------------------------------------------------------------


def _source_and_sink():
    """Return two vessels, the second holding references into the first.

    Returns
    -------
    tuple
        ``(source, sink)``, both compiled. The source is a continuous
        reactor; the sink a semibatch reactor with two inlets: a feed whose
        flow ``_flow_following`` reads off the source vessel, and the very
        stream object the source discharges into. The source has evaluated
        its right-hand side once, so it holds a last evaluated point.
    """
    source = ContinuousReactor(integrator=ScipyBackend(), isothermal=True)
    source.Phases = LiquidPhase(DATA_PATH, mass=CHARGE_MASS,
                                mass_frac=CHARGE_MASS_FRAC, temp=TEMP)
    source.RxnKinetics = _rxn_kinetics()
    source.Inlet = _feed()
    source.compile_structure()
    source.unit_model(0.0, source.create_solver_init_states())

    following = _feed()
    dynamic = DynamicInput()
    dynamic.add_variable("vol_flow", _flow_following, args_control=(source,))
    following.DynamicInlet = dynamic

    sink = _semibatch_reactor(following,
                              source.outlet_connections[0].stream)
    sink.compile_structure()

    return source, sink


def _followed_vessel(sink):
    """Return the vessel the sink's first feed reads its flow from.

    Parameters
    ----------
    sink : SemiBatchReactor
        A sink of ``_source_and_sink``, or a pseudo of one.

    Returns
    -------
    MultiPhaseVessel
        The control function's argument.
    """
    feed = sink.inlet_connections[0].stream.Phases[0]

    return feed.DynamicInlet.args_control["vol_flow"][0]


@pytest.mark.unit
def test_a_shared_memo_points_each_pseudo_at_the_others():
    source, sink = _source_and_sink()
    memo = {id(vessel): object.__new__(type(vessel))
            for vessel in (source, sink)}

    # The sink first: its reference to the source meets the source's
    # registered shell, which is filled in afterwards.
    sink_pseudo = sink.create_pseudo(memo)
    source_pseudo = source.create_pseudo(memo)

    assert sink_pseudo is memo[id(sink)]
    assert source_pseudo is memo[id(source)]
    assert _followed_vessel(sink_pseudo) is source_pseudo
    shared = source_pseudo.outlet_connections[0].stream
    assert sink_pseudo.inlet_connections[1].stream is shared
    assert shared is not source.outlet_connections[0].stream

    # Each pseudo is a working replay vessel of its own.
    for pseudo in (source_pseudo, sink_pseudo):
        assert pseudo.integrator is None
        assert pseudo._last_evaluation is None
        assert (pseudo.phase_states.get_phase(PhaseRef("liquid", 0))
                is pseudo.Phases.Phases[0])
    # The source's last evaluated point was not copied into the replay.
    assert id(source._last_evaluation) not in memo


@pytest.mark.unit
def test_separate_pseudos_keep_a_frozen_copy_of_each_other():
    """Without a shared memo, a cross-reference lands on a third copy."""
    source, sink = _source_and_sink()

    sink_pseudo = sink.create_pseudo()
    source_pseudo = source.create_pseudo()

    followed = _followed_vessel(sink_pseudo)
    assert followed is not source and followed is not source_pseudo
    assert (sink_pseudo.inlet_connections[1].stream
            is not source_pseudo.outlet_connections[0].stream)


# ---------------------------------------------------------------------------
# Recompiling the integrator
# ---------------------------------------------------------------------------


def _scipy_backend():
    """Return a fresh SciPy BDF backend."""
    return ScipyBackend()


def _cvode_backend():
    """Return a fresh CVode backend; skips when Assimulo is missing."""
    pytest.importorskip("assimulo", reason="AssimuloBackend needs assimulo")
    from PharmaPy.IntegratorBackends import AssimuloBackend

    return AssimuloBackend()


@pytest.mark.integration
@pytest.mark.parametrize("make_backend", [
    _scipy_backend,
    pytest.param(_cvode_backend, marks=pytest.mark.assimulo),
], ids=["scipy", "cvode"])
def test_invalidate_makes_the_next_solve_compile_afresh(make_backend):
    """After invalidate, a solve compiles, which resets the vessel.

    A backend that is still compiled continues from where the last solve
    ended; compiling resets the vessel to its initial state at time 0, so
    the solve after invalidate repeats the first one.
    """
    vessel = _batch_reactor(make_backend())
    first_time, first_states = vessel.solve_unit(runtime=RUNTIME,
                                                 verbose=False)

    continued_time, _ = vessel.solve_unit(runtime=RUNTIME, verbose=False)
    assert continued_time[0] == pytest.approx(RUNTIME)

    vessel.integrator.invalidate()
    fresh_time, fresh_states = vessel.solve_unit(runtime=RUNTIME,
                                                 verbose=False)

    assert fresh_time[0] == 0.0
    np.testing.assert_allclose(np.asarray(fresh_time),
                               np.asarray(first_time), rtol=REPEAT_RTOL)
    np.testing.assert_allclose(np.asarray(fresh_states),
                               np.asarray(first_states), rtol=REPEAT_RTOL)
