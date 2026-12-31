"""Conservation and stream consistency when native inventory limiting activates."""

import math
from pathlib import Path

import numpy as np
import pytest
from functools import partial

from PharmaPy.DataClasses import (IntraPhaseProcess, MaterialContributionBuffer,
                                  PhaseConnection, PhaseMapping, PhaseRef, ResolvedPhaseTransfer,
                                  StateEvent, StateCollection, StateKey, StateVariable, TransferResult)
from PharmaPy.IntegratorBackends import (AssimuloBackend, AssimuloDAEBackend,
                                         FixedStepBackend, ScipyBackend)
from PharmaPy.Reactors_Refactored import BatchReactor
from PharmaPy.Kinetics import RxnKinetics
from PharmaPy.Errors import InventoryTrialError
from PharmaPy.Mechanisms import CrossPhaseTransferMechanism, Mechanism, ReactionMechanism
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Phases_Refactored import LiquidPhase
from PharmaPy.Streams_Refactored import LiquidStream


# Real fixture construction and independent qualification helpers.
class Conversion(Mechanism):
    """Analytical first-order A-to-B mass conversion with coefficient 0.5 /s."""

    def get_overrides(self, name=None):
        """Preserve the native no-property-override contract.

        Parameters
        ----------
        name : str
            Fixture name or requested property identifier.

        Returns
        -------
        dict or None
            Empty mapping for enumeration; None for any named property.
        """
        return {} if name is None else None

    def get_solver_state_rates(self, process, phase, **kwargs):
        """Evaluate the analytical fixture's actual material-rate equations.

        Parameters
        ----------
        process : IntraPhaseProcess
            Native process and phase reference for returned species rates [kg/s].
        phase : LiquidPhase
            Real liquid phase carrying component masses [kg] and temperature [K].
        **kwargs : dict
            Additional native call options; unused options do not alter this analytical fixture.

        Returns
        -------
        TransferResult
            Species mass rates [kg/s], native auxiliary handoff, and net mass rate [kg/s].
        """
        rate = .5 * phase.mass_j[0]
        return TransferResult({StateKey("mass_j", process.phaseref):
                               np.array([-rate, rate, 0., 0.])}, {}, 0.)


class PowerConversion(Conversion):
    """Analytical equal-mass A-to-B source for starvation and trial recovery."""

    def __init__(self, order):
        """Set the synthetic mass-action exponent and track actual trial states.

        Parameters
        ----------
        order : float
            Exponent [-], including half order with a nonnegative real domain.
        """
        super().__init__()
        self.order = order  # [-], declared synthetic kinetic exponent
        self.minimum = np.inf  # [kg], minimum actual A trial inventory

    def get_solver_state_rates(self, process, phase, completed_state, **kwargs):
        """Evaluate the unmodified polynomial on the native trial inventory.

        Parameters
        ----------
        process : IntraPhaseProcess
            Owner of the species mass state [kg].
        phase : LiquidPhase
            Native phase supplying thermodynamic properties.
        completed_state : dict
            Native state mapping; species inventories are [kg].
        **kwargs : dict
            Additional native evaluation arguments, unused.

        Returns
        -------
        TransferResult
            Conservative species sources [kg/s] and zero external mass source.
        """
        key = StateKey('mass_j', process.phaseref)
        amount = completed_state[key][0]  # [kg], including negative solver trials
        self.minimum = min(self.minimum, amount)  # [kg]
        coefficient = 1.0  # [kg**(1-order)/s], fixes a one-second initial timescale
        # A fractional power outside its real domain is an invalid trial.
        rate = (np.nan if amount < 0. and not float(self.order).is_integer()
                else coefficient * amount**self.order)  # [kg/s]
        return TransferResult({key: np.array([-rate, rate, 0., 0.])}, {}, 0.)


class RoundedBalance(Conversion):
    """A balanced source whose independently evaluated totals differ by one ulp."""

    def get_solver_state_rates(self, process, phase, **kwargs) -> TransferResult:
        """Report the signed cancellation error with its arithmetic budget.

        Parameters
        ----------
        process : IntraPhaseProcess
            Owner of the component masses [kg].
        phase : LiquidPhase
            Phase with an empty first component.
        **kwargs : dict
            Remaining native balance arguments.

        Returns
        -------
        TransferResult
            Component rates and absolute cancellation allowances [kg/s].
        """
        key = StateKey('mass_j', process.phaseref)
        supply = .3  # [kg/s], rounded independently of two decimal withdrawals
        residual = supply - (.1 + .2)  # [kg/s], exact balance in decimal arithmetic
        rates = np.array([residual, -residual, 0., 0.])  # [kg/s]
        budget = np.array([np.spacing(supply), 0., 0., 0.])  # [kg/s], one ulp
        return TransferResult({key: rates}, {'material_rate_error_budget': {key: budget}}, 0.)


def power_vessel(order, amount, first_step, tolerance, backend_class=AssimuloBackend):
    """Build a native CVode vessel for an independently soluble mass balance.

    Parameters
    ----------
    order : float
        Kinetic exponent [-].
    amount : float
        Initial A inventory [kg]; inert carrier inventory is 1 kg.
    first_step : float
        Requested first step [s].
    tolerance : float
        Relative tolerance [-]; absolute mass tolerance is tolerance * 1e-4 kg.

    backend_class : type
        SciPy, CVode or IDA integrator class.

    Returns
    -------
    tuple
        Native vessel and analytical mechanism with a recorded trial minimum [kg].
    """
    masses = np.array([amount, 0., 0., 1.])  # [kg], A, B, spectator, inert carrier
    phase = LiquidPhase(Path(__file__).parent / 'fixtures/native_four_species.json',
                        mass=masses.sum(), mass_frac=masses/masses.sum(), verbose=False)
    mechanism = PowerConversion(order)
    phase.mechanisms = mechanism
    options = {'rtol': tolerance, 'atol': tolerance * 1e-4,
               'inith': first_step, 'maxh': 10.}  # [-], [kg], [s], [s]
    options['report_continuously'] = True  # Preserve each requested reporting time.
    unit = MultiPhaseVessel(isothermal=True, integrator=backend_class(options))
    unit.Phases = phase
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), mechanism)]
    return unit, mechanism


class Exchange(CrossPhaseTransferMechanism):
    """Analytical paired species transfer with coefficient 2 /s and no generated heat."""

    def __init__(self):
        """Initialize the real analytical fixture and its declared native state contract.
        """
        super().__init__()
        self.aux = {}

    def get_overrides(self, name=None):
        """Preserve the native no-property-override contract.

        Parameters
        ----------
        name : str
            Fixture name or requested property identifier.

        Returns
        -------
        dict or None
            Empty mapping for enumeration; None for any named property.
        """
        return {} if name is None else None

    def get_solver_state_rates(self, source_phase, connection, **kwargs):
        """Evaluate the analytical fixture's actual material-rate equations.

        Parameters
        ----------
        source_phase : LiquidPhase
            Real donor phase carrying current species masses [kg].
        connection : PhaseConnection
            Actual source/sink phase references for the paired material rates.
        **kwargs : dict
            Additional native call options; unused options do not alter this analytical fixture.

        Returns
        -------
        TransferResult
            Species mass rates [kg/s], native auxiliary handoff, and net mass rate [kg/s].
        """
        rate = np.array([2. * source_phase.mass_j[0], 0., 0., 0.])
        self.aux["connection"] = connection
        return TransferResult({StateKey("mass_j", connection.source_phaseref): -rate,
                               StateKey("mass_j", connection.sink_phaseref): rate},
                              self.aux, rate.sum())



class ReactiveExchange(CrossPhaseTransferMechanism):
    """Consume donor reactants and release products into a receiving phase.

    PharmaPy has a native intraphase reaction model, but no corresponding
    cross-phase reaction adapter. This analytical extension delegates all
    kinetics and enthalpy calculations to that real native model. Its only
    additional rule assigns negative species rates to the source and positive
    rates to the sink; no rate or heat value is configured on the adapter.
    The solve_unit test below qualifies the full native cross-phase handoff.
    """

    def __init__(self, reaction: ReactionMechanism) -> None:
        """Bind the actual native reaction model.

        Parameters
        ----------
        reaction : ReactionMechanism
            Real kinetics, thermophysical phase, and reaction enthalpies.
        """
        super().__init__()
        self.reaction = reaction

    def get_overrides(self, name=None):
        """Preserve the native no-property-override contract.

        Parameters
        ----------
        name : str or None
            Requested property; None enumerates all overrides.

        Returns
        -------
        dict or None
            Empty enumeration, otherwise no named override.
        """
        return {} if name is None else None

    def get_solver_state_rates(self, source_phase: LiquidPhase, connection: PhaseConnection,
                               completed_state: dict, time: float, **kwargs) -> TransferResult:
        """Route actual native reaction rates to the two participating phases.

        Parameters
        ----------
        source_phase : LiquidPhase
            Reactant phase with component inventories [kg].
        connection : PhaseConnection
            Real source and sink phase references, sharing species order.
        completed_state : dict
            Native named state, including species masses [kg].
        time : float
            Native integration time [s].
        **kwargs : dict
            Other native transfer arguments, unused by this reaction rule.

        Returns
        -------
        TransferResult
            Paired component rates [kg/s], actual reaction auxiliary payload,
            and transferred mass rate [kg/s].

        Notes
        -----
        Splitting signs routes every signed source term exactly once; it does
        not clip a physical result. The synthetic reaction conserves mass.
        """
        self.reaction.positivity_horizon = self.positivity_horizon  # [s]
        process = IntraPhaseProcess(connection.source_phaseref, self.reaction)
        result = self.reaction.get_solver_state_rates(process, source_phase, time, completed_state)
        rates = result.state_rates[StateKey('mass_j', connection.source_phaseref)]  # [kg/s]
        consumed = np.minimum(rates, 0.)  # [kg/s], every negative term goes to the source
        produced = np.maximum(rates, 0.)  # [kg/s], every positive term goes to the sink
        aux = dict(result.aux, connection=connection)
        return TransferResult({StateKey('mass_j', connection.source_phaseref): consumed,
                               StateKey('mass_j', connection.sink_phaseref): produced},
                              aux, -consumed.sum())

    def get_heat_generation(self, aux: dict, completed_state: dict, time: float) -> float:
        """Use the actual native reaction enthalpy and returned reaction rates.

        Parameters
        ----------
        aux : dict
            Actual native reaction rates [kmol/(m3 s)] and phase metadata.
        completed_state : dict
            Native named state with temperature [K].
        time : float
            Native integration time [s].

        Returns
        -------
        float
            Real native reaction power [W], positive into the vessel.
        """
        return self.reaction.get_heat_generation(aux, completed_state, time)


def reaction_heat(rate_constant: float) -> tuple[ReactiveExchange, dict, LiquidPhase]:
    """Build a real reaction heat source for the material/heat scaling contract.

    Parameters
    ----------
    rate_constant : float
        First-order glucose conversion coefficient [1/s].

    Returns
    -------
    tuple
        Native-based ReactiveExchange, its actual rate-evaluation auxiliary payload,
        and the reacting LiquidPhase [kg, m3, K].

    Notes
    -----
    The synthetic, atom-balanced glucose -> 3 acetate reaction releases a
    declared 1000 J/mol. Initially 0.1 mol glucose and k=1 or 2 /s therefore
    give 100 or 200 W, independently of the material-scaling implementation.
    The low-level buffer fixture declares its transfer writes separately; this
    source exercises the real generic mechanism heat hook and thermal-property
    handoff, rather than a configured callback. Full native solve_unit paths
    are qualified below.
    """
    thermo = Path(__file__).parents[1] / "tests/fixtures/native_four_species.json"
    initial_moles = .1  # [mol], synthetic transparent 100 J initial reaction inventory
    substrate_mass = initial_moles * 180.156 / 1000.  # [kg], glucose MW from native_four_species.json
    phase = LiquidPhase(thermo, mass=1., mass_frac=[substrate_mass, 0., 0., 1.-substrate_mass], verbose=False)
    heat_capacity = 10.  # [J/(kg K)], synthetic constant for all four species
    phase.cp_liq = (heat_capacity * np.asarray(phase.mw) / 1000.)[:, None]  # [J/(mol K)]
    kinetics = RxnKinetics(str(thermo), k_params=[rate_constant], ea_params=[0.],
                          stoich_matrix=[[-1., 3.]], partic_species=['glucose', 'acetate'],
                          delta_hrxn=[-1000.])
    mechanism = ReactionMechanism(kinetics, phase)
    mechanism.positivity_horizon = .1  # [s], k*dt <= .2 keeps this rate evaluation away from depletion
    process = IntraPhaseProcess(PhaseRef('liquid', 0), mechanism)
    rates = mechanism.get_solver_state_rates(process, phase, 0., {})
    return ReactiveExchange(mechanism), rates.aux, phase


def system(inventories):
    """Build a real native material-buffer contract from explicit inventories.

    Parameters
    ----------
    inventories : sequence of array-like
        Per-phase species masses [kg], one vector for each liquid phase.

    Returns
    -------
    tuple
        Native vessel, named species states [kg], and material-rate buffer [kg/s].
    """
    unit = MultiPhaseVessel(isothermal=True)
    unit.solver_state_collection = StateCollection()
    state = {}
    for index, inventory in enumerate(inventories):
        ref = PhaseRef("liquid", index)
        unit.solver_state_collection.add(StateVariable(
            "mass_j", len(inventory), "kg", state_type="diff", phaseref=ref))
        state[StateKey("mass_j", ref)] = np.array(inventory, dtype=float)
    unit._compile_positivity_layout()
    unit._material_slice_by_phase = {key.phaseref: value for key, value in
                                    unit.solver_state_collection.material_slices.items()}
    return unit, state, MaterialContributionBuffer(unit.solver_state_collection.material_dim)


def limit(unit, state, buffer, dt=1.):
    """Apply the real native inventory-rate limiter without replacing collaborators.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Real native vessel used by the qualification.
    state : dict
        StateKey-indexed per-phase component mass vectors [kg].
    buffer : MaterialContributionBuffer
        Species-rate contributions [kg/s] and their real auxiliary payloads.
    dt : float
        Forward inventory-limiting horizon [s].

    Returns
    -------
    object
        The native limiter's return value; the supplied material buffer is updated in place [kg/s].
    """
    if np.any(buffer.contributions[buffer.CROSSPHASE]) and not buffer.aux[buffer.CROSSPHASE]:
        buffer.aux[buffer.CROSSPHASE].append({"material_writes": [
            (part, buffer.contributions[buffer.CROSSPHASE, part].copy())
            for part in unit.solver_state_collection.material_slices.values()]})
    return unit.apply_rate_scaling(buffer, state, dt)


def stop_before_depletion(time, state, unit, *, threshold=1e-6) -> float:
    """Locate a terminal surface just above exhaustion.

    Parameters
    ----------
    time : float
        Solver time [s].
    state : dict
        Completed species inventories [kg].
    unit : MultiPhaseVessel
        Vessel supplying the event.
    threshold : float, optional
        Stop inventory [kg], by default one part per million of 1 kg.

    Returns
    -------
    float
        Mass [kg] above the stop inventory.
    """
    return state[StateKey('mass_j', PhaseRef('liquid', 0))][0] - threshold


def test_no_depletion_and_bypass_leave_all_rates_unchanged():
    unit, state, buffer = system([[1., 1.]])
    buffer.contributions[buffer.INTRAPHASE] = [-.2, .2]
    before = buffer.contributions.copy()
    limit(unit, state, buffer)
    np.testing.assert_array_equal(buffer.contributions, before)
    buffer.contributions *= 10.
    before = buffer.contributions.copy()
    limit(unit, state, buffer, dt=0.)
    np.testing.assert_array_equal(buffer.contributions, before)


@pytest.mark.integration
@pytest.mark.parametrize("horizon", [0., .25, .5, 1.])
@pytest.mark.parametrize("backend_name", ["scipy", pytest.param(
    "assimulo", marks=[pytest.mark.assimulo, pytest.mark.integration])])
def test_competing_native_reactions_follow_exact_decay(horizon, backend_name):
    """Fast combined kinetics must not become a horizon-dependent fatal error.

    Parameters
    ----------
    horizon : float
        Transfer-limiting window [s]. Each native reaction has k*h <= .8,
        so its own extent limiter is inactive; their sum has k*h up to 1.6.
    backend_name : str
        Actual SciPy or optional CVode integration backend.
    """
    if backend_name == "assimulo":
        pytest.importorskip("assimulo")
    times = np.array([0., 1., 3., 5.])  # [s], spans eight combined decay time constants
    rate_constant = .8  # [1/s], per-consumer rate; the exact combined rate is 1.6 /s
    initial_glucose = .1 * 180.156 / 1000.  # [kg], fixture 0.1 mol and molar mass [g/mol]
    expected_glucose = initial_glucose * np.exp(-2. * rate_constant * times)  # [kg]
    errors = []  # [kg], maximum error against the exact first-order solution
    for relative_tolerance in (1e-8, 1e-10):  # [-], two-decade refinement
        absolute_tolerance = relative_tolerance * 1e-4  # [kg], resolves the minimum 6e-6 kg inventory
        options = {'rtol': relative_tolerance, 'atol': absolute_tolerance}
        backend = (ScipyBackend(options) if backend_name == "scipy"
                   else AssimuloBackend(options))
        first, _, phase = reaction_heat(rate_constant)
        second, _, _ = reaction_heat(rate_constant)
        unit = MultiPhaseVessel(isothermal=True, integrator=backend,
                                positivity_horizon=horizon)
        unit.Phases = phase
        ref = PhaseRef('liquid', 0)
        unit.intraphase_processes = [
            IntraPhaseProcess(ref, first.reaction),
            IntraPhaseProcess(ref, ReactionMechanism(second.reaction.kinetics, phase))]
        unit.solve_unit(time_grid=times, verbose=False)
        masses = unit.result.mass_j_liquid0  # [kg], native species order
        # One hundred local error budgets allow accumulated solver error;
        # this is a declared fixture allowance, checked by refinement below.
        error_budget = 100.  # [-], global/local error allowance, not a general theorem
        np.testing.assert_allclose(masses[:, 0], expected_glucose,
            rtol=error_budget * relative_tolerance,
            atol=error_budget * absolute_tolerance)
        np.testing.assert_allclose(masses[:, 1], initial_glucose - expected_glucose,
            rtol=error_budget * relative_tolerance,
            atol=error_budget * absolute_tolerance)
        np.testing.assert_allclose(masses.sum(axis=1), 1., rtol=relative_tolerance,
                                   atol=absolute_tolerance)
        errors.append(np.max(np.abs(masses[:, 0] - expected_glucose)))
    assert errors[1] < errors[0]


@pytest.mark.parametrize("inventory", [-2.e-12, -1.e-8, 0.])
@pytest.mark.parametrize("production", [0., 1.e-13])
def test_nonconsuming_trial_state_is_not_rejected_or_clipped(inventory, production):
    """Allow stationary/recovering trial states without certifying their accuracy.

    Parameters
    ----------
    inventory : float
        Trial species inventory [kg]. Negative cases remain far below
        ordinary solver tolerances and must not count as material supply.
    production : float
        Nonnegative species rate [kg/s]. The positive case does not restore
        the negative inventory within the one-second limiting horizon.
    """
    unit, state, buffer = system([[inventory, 1.]])  # [kg]
    buffer.contributions[buffer.INTRAPHASE] = [production, -production]  # [kg/s]
    original_state = {key: value.copy() for key, value in state.items()}  # [kg]
    original_rates = buffer.contributions.copy()  # [kg/s]
    assert not limit(unit, state, buffer)
    for key in state:
        np.testing.assert_array_equal(state[key], original_state[key])
    np.testing.assert_array_equal(buffer.contributions, original_rates)


@pytest.mark.parametrize("inventory", [-2.e-12, 0.])
def test_empty_trial_inventory_still_rejects_consumption(inventory):
    """Distinguish an exhausted physical pool from a consuming negative trial.

    Parameters
    ----------
    inventory : float
        Empty or slightly negative trial inventory [kg]. At zero the imposed
        sink is infeasible; at a negative trial a native solver may retry.
    """
    unit, state, buffer = system([[inventory, 1.]])  # [kg]
    buffer.contributions[buffer.INTRAPHASE] = [-1.e-4, 1.e-4]  # [kg/s]
    original_state = {key: value.copy() for key, value in state.items()}  # [kg]
    original_rates = buffer.contributions.copy()  # [kg/s]
    expected_error = RuntimeError if inventory == 0. else InventoryTrialError
    with pytest.raises(expected_error, match="Inventory depletion") as failure:
        limit(unit, state, buffer)
    assert type(failure.value) is expected_error
    for key in state:
        np.testing.assert_array_equal(state[key], original_state[key])
    np.testing.assert_array_equal(buffer.contributions, original_rates)


@pytest.mark.integration
@pytest.mark.parametrize('backend_class', [
    ScipyBackend, pytest.param(AssimuloBackend, marks=pytest.mark.assimulo),
    pytest.param(AssimuloDAEBackend, marks=pytest.mark.assimulo)])
@pytest.mark.parametrize('first_step', [0.1, 2., 5.])
@pytest.mark.parametrize('tolerance', [1e-8, 1e-10])
def test_native_solver_recovers_consuming_negative_trials(first_step, tolerance, backend_class):
    """Recover negative trials without changing the positive quadratic solution.

    Parameters
    ----------
    first_step : float
        Requested initial step [s]; values above 1 s force a negative trial.
    tolerance : float
        Relative error tolerance [-], refined over two decades.
    backend_class : type
        Real SciPy, CVode or IDA backend.
    """
    if backend_class is not ScipyBackend:
        pytest.importorskip('assimulo')
    unit, mechanism = power_vessel(2, 1., first_step, tolerance, backend_class)
    times = np.array([0., 0.25, 1., 10.])  # [s], spans early and late depletion
    expected = 1. / (1. + times)  # [kg], integrated dm/dt=-m**2/(kg*s), m0=1 kg
    unit.solve_unit(time_grid=times, verbose=False)
    masses = unit.result.mass_j_liquid0  # [kg], native species order
    allowance = 100. * tolerance  # [-], accumulated/local error allowance
    np.testing.assert_allclose(masses[:, 0], expected, rtol=allowance, atol=tolerance*1e-4)
    np.testing.assert_allclose(masses[:, 1], 1.-expected, rtol=allowance, atol=tolerance*1e-4)
    np.testing.assert_allclose(masses.sum(axis=1), 2., rtol=tolerance, atol=tolerance*1e-4)
    if first_step > 1.:
        assert mechanism.minimum < 0.  # Demonstrate the disputed trial path was entered.


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.parametrize('terminal', [False, True])
def test_cvode_empty_pool_consumption_remains_terminal(terminal):
    """An initial empty-pool sink is infeasible even with root finding enabled.

    Parameters
    ----------
    terminal : bool
        Register a terminal event before the solve.
    """
    pytest.importorskip('assimulo')
    unit, _ = power_vessel(0, 0., 0.1, 1e-8)
    if terminal:
        unit.state_event_list = [StateEvent('stop', stop_before_depletion, -1, True)]
    with pytest.raises(RuntimeError, match='Inventory depletion at an empty inventory'):
        unit.solve_unit(time_grid=np.array([0., 1.]), verbose=False)  # [s]


@pytest.mark.assimulo
@pytest.mark.integration
def test_cvode_constant_sink_before_exhaustion_matches_exact_inventory():
    """Preserve valid zero-order consumption before its known exhaustion time."""
    pytest.importorskip('assimulo')
    unit, _ = power_vessel(0, 1., 0.1, 1e-8)
    times = np.array([0., 0.25, 0.75])  # [s], strictly before exhaustion at 1 s
    unit.solve_unit(time_grid=times, verbose=False)
    actual = unit.result.mass_j_liquid0  # [kg], native species order
    np.testing.assert_allclose(actual[:, 0], 1.-times, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(actual[:, 1], times, rtol=1e-8, atol=1e-12)


def test_transfer_pairing_and_reaction_rates_are_preserved():
    unit, state, buffer = system([[1., 0.], [0., 0.]])
    buffer.contributions[buffer.INTRAPHASE] = [-.2, .2, 0., 0.]
    buffer.contributions[buffer.CROSSPHASE] = [-2., 0., 2., 0.]
    reaction = buffer.contributions[buffer.INTRAPHASE].copy()
    limit(unit, state, buffer)
    np.testing.assert_array_equal(buffer.contributions[buffer.INTRAPHASE], reaction)
    np.testing.assert_allclose(buffer.contributions[buffer.CROSSPHASE], [-.8, 0., .8, 0.])
    assert buffer.aux[buffer.CROSSPHASE][0]["transfer_scale"] == pytest.approx(.4)
    assert buffer.contributions.sum() == pytest.approx(0.)


def test_negative_spectator_does_not_block_conservative_transfer_limiting():
    """Preserve a paired transfer beside a negative, nonconsuming trial species."""
    unit, state, buffer = system([[.5, -2.e-12], [0., 0.]])  # [kg]
    buffer.contributions[buffer.CROSSPHASE] = [-2., 0., 2., 0.]  # [kg/s]
    original_state = {key: value.copy() for key, value in state.items()}  # [kg]
    assert limit(unit, state, buffer)
    # [kg/s] The half-kilogram donor supports 0.5 kg/s for one second.
    np.testing.assert_allclose(buffer.contributions[buffer.CROSSPHASE],
                               [-.5, 0., .5, 0.])
    for key in state:
        np.testing.assert_array_equal(state[key], original_state[key])


def test_receiver_depletion_cannot_be_hidden_by_scaling_donor():
    unit, state, buffer = system([[1.], [0.]])
    buffer.contributions[buffer.INTRAPHASE] = [0., -1.5]
    buffer.contributions[buffer.CROSSPHASE] = [-2., 2.]
    before = buffer.contributions.copy()
    with pytest.raises(RuntimeError, match="Inventory depletion"):
        limit(unit, state, buffer)
    np.testing.assert_array_equal(buffer.contributions, before)


def test_independent_transfers_keep_their_own_material_and_heat_factors():
    unit, state, buffer = system([[.5], [0.], [10.], [0.]])
    buffer.contributions[buffer.CROSSPHASE] = [-2., 2., -2., 2.]
    for offset, rate_constant in ((0, 1.), (2, 2.)):  # [1/s], gives 100 and 200 W
        mechanism, aux, _ = reaction_heat(rate_constant)
        buffer.aux[buffer.CROSSPHASE].append({
            **aux,
            "connection": PhaseConnection(PhaseRef("liquid", offset), PhaseRef("liquid", offset+1), mechanism.reaction.kinetics, mechanism=mechanism),
            "material_writes": [(slice(offset, offset + 1), np.array([-2.])),
                                (slice(offset + 1, offset + 2), np.array([2.]))],
        })
    limit(unit, state, buffer)
    np.testing.assert_allclose(buffer.contributions[buffer.CROSSPHASE], [-.5, .5, -2., 2.])
    energy = {"crossphase": 0.}
    unit.add_crossphase_energy_terms(energy, buffer.aux[buffer.CROSSPHASE], 0., state)
    assert energy["crossphase"] == pytest.approx(225.)


@pytest.mark.parametrize("available", [0., 1e-17, .25])
@pytest.mark.parametrize("temperature_difference", [0., 10.])
def test_outlet_species_volume_composition_and_energy_stay_consistent(available, temperature_difference):
    """Check limited outflow and its relative sensible-heat contribution.

    Parameters
    ----------
    available : float
        Inventory of each species [kg] over the one-second limiting horizon.
    temperature_difference : float
        Outlet minus vessel temperature [K]. Equal temperatures remove no
        sensible heat from the temperature balance, even with nonzero flow.
    """
    unit, state, buffer = system([[available] * 4])
    thermo = Path(__file__).parents[1] / "tests/fixtures/native_four_species.json"
    vessel = LiquidPhase(thermo, mass=1., temp=310., mass_frac=np.full(4, .25), verbose=False)  # [kg], [K], [-]
    stream = LiquidStream(thermo, mass_flow=4., temp=310. + temperature_difference,
                          mass_frac=np.full(4, .25), verbose=False)  # [kg/s], [K], [-]
    heat_capacity = 2000.  # [J/(kg K)] Constant, identical fixture value for each species.
    for phase in (vessel, stream):
        phase.cp_liq = (heat_capacity * np.asarray(phase.mw) / 1000.)[:, None]  # [J/(mol K)]
    transfer = ResolvedPhaseTransfer(None, PhaseMapping(source_phaseref=PhaseRef("liquid", 0), sink_phaseref=PhaseRef("liquid", 0)), vessel, stream, stream.vol_flow,
                                     stream.mass_j_flow.copy(), "outlet")
    original_volume = transfer.vol_flow
    buffer.aux[buffer.OUTLET].append(transfer)
    buffer.contributions[buffer.OUTLET] = -transfer.species_flow
    limit(unit, state, buffer)
    np.testing.assert_allclose(-buffer.contributions[buffer.OUTLET], stream.mass_j_flow, atol=0.)
    np.testing.assert_allclose(transfer.species_flow, stream.mass_j_flow)
    np.testing.assert_allclose(stream.mass_frac, [.25] * 4)
    assert transfer.vol_flow == pytest.approx(original_volume * available)
    assert stream.vol_flow == pytest.approx(transfer.vol_flow)
    energy = {"outlet": 0.}
    unit.add_outlet_energy_terms(energy, buffer.aux[buffer.OUTLET], 0., state)
    expected_heat = -stream.mass_flow * heat_capacity * temperature_difference  # [W]
    assert energy["outlet"] == pytest.approx(expected_heat)


def test_transfer_heat_is_scaled_with_material():
    """Verify paired heat scaling using real constant heat-capacity properties."""
    unit, state, buffer = system([[1.], [0.]])
    buffer.contributions[buffer.CROSSPHASE] = [-2., 2.]
    limit(unit, state, buffer)
    unit._timers = {}
    mechanism, aux, phase = reaction_heat(1.)
    buffer.aux[buffer.CROSSPHASE][0].update(aux)
    buffer.aux[buffer.CROSSPHASE][0]["connection"] = PhaseConnection(
        PhaseRef("liquid", 0), PhaseRef("liquid", 1), mechanism.reaction.kinetics, mechanism=mechanism)
    unit.Phases = phase
    result = unit.energy_balances(0., state, buffer)
    assert result[StateKey("global_temp")] == pytest.approx(5.)
    buffer.reset()
    assert buffer.aux[buffer.CROSSPHASE] == []


def test_native_reactive_transfer_conserves_mass_and_reaction_heat():
    """Qualify the cross-phase fixture with the pre-integration SciPy backend.

    The synthetic first-order coefficient is 0.1 /s, well away from depletion
    over the 0.1 s run. Initial glucose is 0.1 mol; its 1000 J/mol heat release
    warms a 2 kg holdup with constant Cp=10 J/(kg K). The independent exact
    conversion is 1-exp(-k*t), including both phase inventories and temperature.
    """
    rate_constant = .1  # [1/s], resolves this fixture away from inventory limiting
    duration = .1  # [s], one hundredth of the reaction timescale
    mechanism, _, source = reaction_heat(rate_constant)
    receiver = LiquidPhase(Path(__file__).parent / 'fixtures/native_four_species.json',
                           mass=1., mass_frac=[0., 0., 0., 1.], verbose=False)
    heat_capacity = 10.  # [J/(kg K)], same constant synthetic property in both phases
    receiver.cp_liq = (heat_capacity * np.asarray(receiver.mw) / 1000.)[:, None]  # [J/(mol K)]
    comparison_rtol = 1e-7  # [-], the established NumPy comparison default used by these tests
    relative_tolerance = 1e-10  # [-], three orders tighter than the comparison budget
    absolute_tolerance = 1e-12  # [kg, K], resolves the roughly 1.8e-4 kg transfer and 0.05 K rise
    backend = ScipyBackend({'rtol': relative_tolerance, 'atol': absolute_tolerance})
    unit = MultiPhaseVessel(isothermal=False, adiabatic=True, integrator=backend)
    unit.Phases = [source, receiver]
    unit.phase_connections = [PhaseConnection(PhaseRef('liquid', 0), PhaseRef('liquid', 1),
                                              mechanism.reaction.kinetics, mechanism=mechanism)]
    unit.solve_unit(time_grid=[0., duration], verbose=False)
    initial_glucose = .1 * 180.156 / 1000.  # [kg], 0.1 mol and fixture glucose MW [g/mol]
    converted = -np.expm1(-rate_constant * duration)  # [-], independent first-order solution
    np.testing.assert_allclose(unit.result.mass_j_liquid0[-1, 0],
                               (1.-converted) * initial_glucose, rtol=comparison_rtol)
    np.testing.assert_allclose(unit.result.mass_j_liquid1[-1, 1],
                               converted * initial_glucose, rtol=comparison_rtol)
    total_mass = unit.result.mass_j_liquid0.sum(axis=1) + unit.result.mass_j_liquid1.sum(axis=1)  # [kg]
    np.testing.assert_allclose(total_mass, 2.)
    expected_rise = .1 * 1000. * converted / (2. * heat_capacity)  # [K], released reaction energy / thermal holdup
    np.testing.assert_allclose(unit.result.global_temp[-1] - unit.result.global_temp[0],
                               expected_rise, rtol=comparison_rtol)


@pytest.mark.integration
@pytest.mark.parametrize("amount", [5.e-13, 2.e-12, 1.])
def test_fixed_step_rejects_overdraft_at_any_scale(amount):
    """Test both sides of the former absolute cutoff and a bulk inventory.

    Parameters
    ----------
    amount : float
        Starting reactant mass [kg] for conservative A to B conversion.
    """

    # At 1/s, Euler consumes exactly A in one second and twice A in two.
    masses = np.array([amount, 0., 0., 1.])  # [kg], reactant and 1 kg inert carrier
    thermo = Path(__file__).parent / "fixtures/native_four_species.json"
    unit = MultiPhaseVessel(isothermal=True, integrator=FixedStepBackend())
    unit.Phases = LiquidPhase(thermo, mass=masses.sum(), mass_frac=masses/masses.sum(), verbose=False)
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef("liquid", 0), PowerConversion(1))]
    with pytest.raises(RuntimeError, match="fixed-step propagation violated"):
        unit.solve_unit(time_grid=np.array([0., .5, 2.5]), verbose=False)  # [s]
    assert unit.elapsed_time == pytest.approx(0.)
    # Each half-second Euler step halves the remaining reactant.
    _, states = unit.solve_unit(time_grid=[0., .5, 1.], verbose=False)
    np.testing.assert_allclose(states[:, 0], amount * np.array([1., .5, .25]), atol=0.)


def test_native_batch_reactor_through_solve_unit():
    """Check Euler conversion against the exact geometric sequence."""
    thermo = Path(__file__).parents[1] / "tests/fixtures/native_four_species.json"
    unit = BatchReactor(isothermal=True, integrator=FixedStepBackend())
    unit.Phases = LiquidPhase(thermo, mass=1., mass_frac=np.full(4, .25), verbose=False)
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef("liquid", 0), Conversion())]
    times, states = unit.solve_unit(time_grid=np.linspace(0., 1., 11), verbose=False)
    expected = .25 * .95 ** np.arange(11)
    np.testing.assert_allclose(states[:, 0], expected)
    np.testing.assert_allclose(states[:, 1], .5 - expected)
    np.testing.assert_allclose(states.sum(axis=1), 1.)
    np.testing.assert_allclose(unit.result.mass_j_liquid0, states)


@pytest.mark.parametrize("step", [1., 25.])
def test_native_paired_transfer_through_solve_unit(step):
    """Check exact depletion when transferring the whole donor inventory.

    Parameters
    ----------
    step : float
        Step [s] requesting twice or fifty times the available donor mass.
        The larger request exposes cancellation in the scaled transfer.
    """
    thermo = Path(__file__).parents[1] / "tests/fixtures/native_four_species.json"
    unit = MultiPhaseVessel(isothermal=True, integrator=FixedStepBackend())
    unit.Phases = [LiquidPhase(thermo, mass=1., mass_frac=np.full(4, .25), verbose=False)
                   for _ in range(2)]
    unit.phase_connections = [PhaseConnection(PhaseRef("liquid", 0), PhaseRef("liquid", 1),
                                              None, mechanism=Exchange())]
    times, states = unit.solve_unit(time_grid=step * np.arange(3.), verbose=False)  # [s], [kg]
    np.testing.assert_allclose(states.sum(axis=1), 2.)
    np.testing.assert_allclose(states[1:, 0], 0.)
    np.testing.assert_allclose(states[1:, 4], .5)
    assert np.all(states >= 0.)
    buffer = unit._material_contributions
    assert buffer.aux[buffer.CROSSPHASE][0]["transfer_scale"] == 1.


@pytest.mark.parametrize("horizon", [-1., np.nan, np.inf, -np.inf])
def test_direct_limiter_rejects_invalid_horizons(horizon):
    """A numerical setting error must not silently disable physical checks.

    Parameters
    ----------
    horizon : float
        Invalid limiting window [s].
    """
    unit, state, buffer = system([[1.]])
    with pytest.raises(ValueError, match='limiter_dt must be finite and nonnegative'):
        limit(unit, state, buffer, dt=horizon)
    with pytest.raises(ValueError, match='limiter_dt must be finite and nonnegative'):
        unit.calculate_scale(buffer, state, limiter_dt=horizon)



@pytest.mark.parametrize('inventory', [1e-9, 1., 8740.36474799886, 1e5])
@pytest.mark.parametrize('rate_ratio', [1.2, 21719.64458146491 / 8740.36474799886, 50.])
def test_scaled_transfers_close_across_inventory_scales(inventory, rate_ratio):
    """A corrected transfer cannot become infeasible from projection roundoff.

    Parameters
    ----------
    inventory : float
        Donor inventory [kg], from a trace pool to an industrial charge;
        the non-round value is the review's reproducible counterexample.
    rate_ratio : float
        Requested transfer rate / donor inventory [1/s]. All cases lie in
        the limiter's linear ratio branch for a one-second horizon.
    """
    rate = inventory * rate_ratio  # [kg/s]
    unit, state, buffer = system([[inventory], [0.]])
    buffer.contributions[buffer.CROSSPHASE] = [-rate, rate]  # [kg/s]
    mechanism, aux, _ = reaction_heat(1.)
    connection = PhaseConnection(PhaseRef('liquid', 0), PhaseRef('liquid', 1),
                                 mechanism.reaction.kinetics, mechanism=mechanism)
    buffer.aux[buffer.CROSSPHASE].append({
        **aux, 'connection': connection,
        'material_writes': [(slice(0, 1), np.array([-rate])),
                            (slice(1, 2), np.array([rate]))]})
    assert limit(unit, state, buffer)
    rates = buffer.contributions[buffer.CROSSPHASE]  # [kg/s]
    # Division, multiplication and subtraction each round. Eight epsilon
    # times the unscaled rate bounds these few operations without treating
    # their cancellation error as physical depletion or modifying the result.
    roundoff_budget = 8. * np.finfo(float).eps * rate  # [kg/s]
    np.testing.assert_allclose(rates, [-inventory, inventory],
                               rtol=0., atol=roundoff_budget)
    assert abs(rates.sum()) <= roundoff_budget
    energy = {'crossphase': 0.}  # [W]
    unit.add_crossphase_energy_terms(energy, buffer.aux[buffer.CROSSPHASE], 0., state)
    # The actual native heat hook supplies 100 W for its independent thermal
    # fixture. This low-level contract checks the same dimensionless factor
    # on that heat payload; the public reactive-transfer solve checks full
    # material/thermal consistency of one physical process.
    expected_heat = 100. / rate_ratio  # [W], 100 W times inventory/(rate*1 s)
    np.testing.assert_allclose(energy['crossphase'], expected_heat,
                               rtol=8. * np.finfo(float).eps, atol=0.)


@pytest.mark.parametrize('consumption', [.5, 1.])
def test_empty_receiver_with_sufficient_replenishment_remains_feasible(consumption):
    """Judge net production after limiting, not gross reaction consumption.

    Parameters
    ----------
    consumption : float
        Receiver consumption [kg/s], below or equal to its limited inflow.
    """
    unit, state, buffer = system([[1.], [0.]])
    buffer.contributions[buffer.INTRAPHASE] = [0., -consumption]  # [kg/s]
    buffer.contributions[buffer.CROSSPHASE] = [-2., 2.]  # [kg/s]
    assert limit(unit, state, buffer)
    np.testing.assert_allclose(buffer.contributions[buffer.CROSSPHASE], [-1., 1.])
    np.testing.assert_array_equal(buffer.contributions[buffer.INTRAPHASE], [0., -consumption])


@pytest.mark.parametrize('inventory', [1e-9, 1., 8740.36474799886, 1e5])
@pytest.mark.parametrize('relative_deficit', [0., 1e-8])
def test_empty_receiver_distinguishes_roundoff_from_real_depletion(inventory, relative_deficit):
    """Balanced large and tiny flows pass; a resolvable rate deficit fails.

    Parameters
    ----------
    inventory : float
        Donor inventory [kg], including the review's industrial case.
    relative_deficit : float
        Excess receiver demand [-]; 1e-8 exceeds accumulated double-precision
        roundoff by several orders but remains small relative to gross flow.
    """
    rate = 1.2 * inventory  # [kg/s], transfer limiting gives inventory / 1 s
    consumption = inventory * (1. + relative_deficit)  # [kg/s], exact balance or a real shortfall
    unit, state, buffer = system([[inventory], [0.]])
    buffer.contributions[buffer.INTRAPHASE] = [0., -consumption]  # [kg/s]
    buffer.contributions[buffer.CROSSPHASE] = [-rate, rate]  # [kg/s]
    before = buffer.contributions.copy()  # [kg/s]
    if relative_deficit:
        with pytest.raises(RuntimeError, match='Inventory depletion at an empty inventory'):
            limit(unit, state, buffer)
        np.testing.assert_array_equal(buffer.contributions, before)
    else:
        assert limit(unit, state, buffer)
        np.testing.assert_array_equal(buffer.contributions[buffer.INTRAPHASE], [0., -consumption])
        np.testing.assert_allclose(buffer.contributions[buffer.CROSSPHASE], [-inventory, inventory],
                                   rtol=8. * np.finfo(float).eps, atol=0.)


def test_signed_inlet_only_rates_are_not_reclassified_as_local_consumption():
    """Preserve native trajectory noise without certifying the inlet as physical.

    The real continuous-to-semibatch flowsheet can interpolate an otherwise
    zero fourth-species concentration to a tiny negative value. Only an inlet
    contributes here; no mechanism or outlet consumes the empty species.
    Native input validation and output acceptance remain separate contracts.
    """
    unit, state, buffer = system([[0., 1.]])
    buffer.contributions[buffer.INLET] = [-2.19046836e-23, 8.58013333e-3]  # [kg/s], scale of the independently reproduced native flowsheet
    before = buffer.contributions.copy()  # [kg/s]
    original_state = {key: value.copy() for key, value in state.items()}  # [kg]
    assert not limit(unit, state, buffer)
    np.testing.assert_array_equal(buffer.contributions, before)
    for key in state:
        np.testing.assert_array_equal(state[key], original_state[key])


# Depletion, trial recovery and repeat solves through the public vessel.
@pytest.mark.integration
@pytest.mark.parametrize('backend', [ScipyBackend, FixedStepBackend,
                                     pytest.param(AssimuloBackend, marks=pytest.mark.assimulo)])
def test_native_decay_and_absent_reactant(backend):
    """Check the exact zero limit and default adaptive solves through 40 time constants.

    Parameters
    ----------
    backend : type
        Native solver class. Euler with k*dt=1 exhausts A in one step.
    """
    if backend is AssimuloBackend:
        pytest.importorskip('assimulo')
    for initial in (0., .1):  # [kg], absent and ten percent reactant in a kilogram
        exchange, _, phase = reaction_heat(1.)  # [1/s], unit decay time
        phase.updatePhase(mass=1., mass_frac=np.array([initial, 0., 0., 1.-initial]))
        unit = MultiPhaseVessel(isothermal=True, integrator=backend())
        unit.Phases = phase
        unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), exchange.reaction)]
        _, states = unit.solve_unit(time_grid=np.arange(41.), verbose=False)  # [s]
        if not initial:
            np.testing.assert_array_equal(states[:, :2], 0.)
        else:
            # Ten default absolute tolerances for accumulated integration error.
            np.testing.assert_allclose(states[-1, :2], [0., initial], atol=1e-5, rtol=0.)
            np.testing.assert_allclose(states[:, :2].sum(axis=1), initial, atol=1e-6, rtol=0.)


@pytest.mark.integration
@pytest.mark.parametrize("backend, step", [
    (ScipyBackend, .1), (ScipyBackend, 1.),
    pytest.param(AssimuloBackend, 1., marks=pytest.mark.assimulo),
    pytest.param(AssimuloBackend, 2., marks=pytest.mark.assimulo),
    pytest.param(AssimuloDAEBackend, 1., marks=pytest.mark.assimulo)])
def test_terminal_surface_precedes_empty_pool(backend, step):
    """A 1 kg/s sink from 1 kg must stop at the positive terminal root.

    Parameters
    ----------
    backend : type
        Adaptive solver locating the root.
    step : float
        First step [s] before, at or beyond the one-second exhaustion time.
    """
    if backend is not ScipyBackend:
        pytest.importorskip('assimulo')
    unit, _ = power_vessel(0, 1., step, 1e-8, backend)
    unit.state_event_list = [StateEvent('stop', stop_before_depletion, -1, True)]
    times, states = unit.solve_unit(time_grid=[0., 2.], verbose=False)
    # At 1 kg/s, require root and mass agreement to the 1e-12 kg solver atol.
    assert times[-1] == pytest.approx(1.-1e-6, rel=0., abs=1e-12)
    assert states[-1, 0] == pytest.approx(1e-6, rel=0., abs=1e-12)


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.parametrize('threshold, direction', [(0., -1), (0., 1), (-.1, -1), (-5e-13, -1)])
def test_cvode_terminal_inventory_crossing(threshold, direction):
    """Only a falling zero root may terminate the constant drain at exhaustion.

    Parameters
    ----------
    threshold : float
        Stop mass [kg]. Both a 10% deficit and half the absolute error
        budget below zero are deliberately infeasible.
    direction : int
        Signed crossing direction [-].
    """
    pytest.importorskip('assimulo')
    unit, _ = power_vessel(0, 1., .5, 1e-8)  # [kg], [s], [-], first step halves the charge
    stop = partial(stop_before_depletion, threshold=threshold)
    unit.state_event_list = [StateEvent('stop', stop, direction, True)]
    grid = [0., 2.]  # [s], twice the analytical depletion time
    if direction > 0 or threshold < 0.:
        with pytest.raises(RuntimeError, match='Inventory depletion'):
            unit.solve_unit(time_grid=grid, verbose=False)
        return
    times, states = unit.solve_unit(time_grid=grid, verbose=False)
    # At 1 kg/s the specified 1e-12 kg absolute budget also gives 1e-12 s.
    assert times[-1] == pytest.approx(1., rel=0., abs=1e-12)
    np.testing.assert_allclose(states[-1, :2], [0., 1.], rtol=0., atol=1e-12)


def test_wrong_direction_terminal_event_cannot_excuse_overdraft():
    """A rising event cannot stop a falling inventory."""
    unit, _ = power_vessel(0, 1., .1, 1e-8, ScipyBackend)
    unit.state_event_list = [StateEvent('stop', stop_before_depletion, 1, True)]
    with pytest.raises(RuntimeError, match='Inventory depletion'):
        unit.solve_unit(time_grid=[0., 2.], verbose=False)


@pytest.mark.integration
@pytest.mark.parametrize("step", [1.99, 2., 2.01])
def test_terminal_event_preserves_quadratic_decay(step):
    """The exact solution stays above the terminal surface throughout the run.

    Parameters
    ----------
    step : float
        First step [s] bracketing the spurious BDF predictor at
        A=-1 kg, where the trial derivative equals the initial derivative.
    """
    unit, _ = power_vessel(2, 1., step, 1e-8, ScipyBackend)
    unit.state_event_list = [StateEvent('stop', stop_before_depletion, -1, True)]
    grid = np.array([0., .25, 1., 10.])  # [s], well before A reaches 1e-6 kg
    times, states = unit.solve_unit(time_grid=grid, verbose=False)
    np.testing.assert_array_equal(times, grid)
    # Same 100 local error budgets as the event-free quadratic test.
    np.testing.assert_allclose(states[:, 0], 1. / (1. + grid), rtol=1e-6, atol=1e-12)


def test_fixed_step_origin_allows_roundoff_only():
    """Equivalent time expressions differ by one representable step at 0.3 s."""
    unit, _ = power_vessel(1, 1., .1, 1e-8, ScipyBackend)
    unit.integrator = FixedStepBackend()
    unit.solve_unit(time_grid=[0., .3])
    grid = np.array([.1 + .2, .5])  # [s], continuation after a decimal sum
    original = grid.copy()  # [s]
    with pytest.raises(ValueError, match='time_grid'):
        unit.solve_unit(time_grid=[np.nextafter(grid[0], np.inf), .5])
    times, states = unit.solve_unit(time_grid=grid)
    np.testing.assert_array_equal(grid, original)
    np.testing.assert_array_equal(times, [.3, .5])
    # The two steps remove 30% and 20% of the remaining 1 kg charge.
    assert states[-1, 0] == pytest.approx(.7 * .8)


def test_fixed_step_rejects_invalid_calls_before_mutation():
    """Check the time origin, continuity, unsupported events and cached options."""
    unit, mechanism = power_vessel(1, 1., .1, 1e-8)
    unit.integrator = FixedStepBackend()
    with pytest.raises(RuntimeError, match='compiled'):
        unit.integrator.fast_solve(unit, time_grid=[0., 1.])
    for grid in ([1., 2.], [0., .5, np.nan], [0., .5, np.inf]):
        with pytest.raises(ValueError, match='time_grid'):
            unit.solve_unit(time_grid=grid)
    assert np.isposinf(mechanism.minimum)
    unit.solve_unit(time_grid=[0., .5])
    with pytest.raises(ValueError, match='time_grid'):
        unit.solve_unit(time_grid=[0., 1.])
    for option in ('eval_sens', 'jac_v_prod'):
        with pytest.raises(NotImplementedError, match='sensitivities'):
            unit.solve_unit(time_grid=[.5, 1.], **{option: True})
    _, states = unit.solve_unit(time_grid=[.5, 1.])
    assert states[-1, 0] == pytest.approx(.25)  # [kg], two successive half steps
    unit.state_event_list = [StateEvent('stop', stop_before_depletion, -1, True)]
    unit.compile_events()
    with pytest.raises(NotImplementedError, match='events'):
        unit.solve_unit(time_grid=[1., 2.])


def test_small_competing_transfers_preserve_both_shares():
    """Two equal 1 kg/s requests share a donor below rounding precision at 1 kg."""
    amount = 1e-17  # [kg], smaller than one double-precision ulp at 1 kg
    unit, state, buffer = system([[amount], [0.], [0.]])
    buffer.contributions[buffer.CROSSPHASE] = [-2., 1., 1.]  # [kg/s]
    for receiver in (1, 2):
        buffer.aux[buffer.CROSSPHASE].append({'material_writes': [
            (slice(0, 1), np.array([-1.])), (slice(receiver, receiver+1), np.array([1.]))]})
    assert limit(unit, state, buffer)
    np.testing.assert_allclose(buffer.contributions[buffer.CROSSPHASE],
                               amount * np.array([-1., .5, .5]), atol=0.)
    unit.limiter_policy = 'typo'
    with pytest.raises(ValueError, match='limiter_policy'):
        unit.calculate_scale(buffer, state)

@pytest.mark.integration
@pytest.mark.parametrize('backend', [ScipyBackend,
                                     pytest.param(AssimuloBackend, marks=pytest.mark.assimulo)])
def test_nonfinite_trial_uses_solver_recovery(backend):
    """Recover a half-order trial outside the real domain before depletion.

    Parameters
    ----------
    backend : type
        Real adaptive solver used for the initial overshoot.
    """
    if backend is AssimuloBackend:
        pytest.importorskip('assimulo')
    # A 1.25 s predictor is negative although exhaustion occurs at 2 s.
    unit, source = power_vessel(.5, 1., 1.25, 1e-8, backend)
    times = np.array([0., .5, 1.5])  # [s], all on the positive branch
    _, states = unit.solve_unit(time_grid=times, verbose=False)
    assert source.minimum < 0.
    # Integrating dA/dt=-sqrt(A) gives sqrt(A)=1-t/2 in kg and seconds.
    np.testing.assert_allclose(states[:, 0], (1.-times/2.)**2, rtol=1e-6, atol=0.)


def test_signed_roundoff_survives_fixed_step_reporting():
    """A one-second step retains the exact signed ulp separately from phase data."""
    unit, _ = power_vessel(0, 0., .1, 1e-8)
    unit.integrator = FixedStepBackend()
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef("liquid", 0), RoundedBalance())]
    _, states = unit.solve_unit(time_grid=[0., 1.])
    residual = np.spacing(.3)  # [kg], one ulp of the integrated 0.3 kg supply
    np.testing.assert_array_equal(states[-1, :2], [-residual, residual])
    np.testing.assert_array_equal(unit.result.mass_j_liquid0[-1, :2], [0., residual])


def test_zero_factors_preserve_orders_and_first_order_derivative():
    """An absent zero-order product leaves the forward rate and Jacobian intact."""
    exchange, _, _ = reaction_heat(1.)  # [1/s], first-order conversion
    kinetics = exchange.reaction.kinetics
    conc = np.array([[0., 2.], [3., 0.]])  # [mol/L], one absent species per row
    extents, species = kinetics.get_rxn_rates(conc, return_both=True)  # [mol/L/s]
    np.testing.assert_allclose(extents, [[0.], [3.]], atol=0.)
    np.testing.assert_allclose(species, [[0., 0.], [-3., 9.]], atol=0.)
    np.testing.assert_allclose(kinetics.elem_df_dstates(conc[0]), [[1., 0.]], atol=0.)

def test_reversible_vessel_retains_reverse_rate_at_empty_reactant():
    """Unit equilibrium constant and unit product activity drive only reverse flow."""
    thermo = Path(__file__).parent / 'fixtures/native_four_species.json'
    # Unit rate and equilibrium constants isolate the signed concentration terms.
    kinetics = RxnKinetics(str(thermo), k_params=[1.], ea_params=[0.],  # [1/s], [J/mol]
                           stoich_matrix=[[-1., 3.]], partic_species=['glucose', 'acetate'],
                           keq_params=[1.], delta_hrxn=[0.])  # [-], [J/mol]
    conc = np.array([[0., 0.], [0., 1.]])  # [mol/L], no species then only product
    rates, _ = kinetics.get_rxn_rates(conc, return_both=True)  # [mol/L/s]
    np.testing.assert_allclose(rates, [[0.], [-1.]], atol=0.)


@pytest.mark.assimulo
@pytest.mark.integration
@pytest.mark.parametrize("backend", [AssimuloBackend, AssimuloDAEBackend])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_solver_respects_terminal_direction(backend, direction):
    """Check event direction on a strictly positive, falling inventory.

    Parameters
    ----------
    backend : type
        Native CVode or IDA integrator.
    direction : int
        Falling, either or rising crossing [-].
    """
    pytest.importorskip("assimulo")
    # A constant 1 kg/s sink crosses the 1e-6 kg stop surface halfway
    # through this microsecond and never reaches physical depletion.
    unit, _ = power_vessel(0, 1.5e-6, 1.e-7, 1e-8, backend)
    unit.state_event_list = [StateEvent('stop', stop_before_depletion, direction, True)]
    times, states = unit.solve_unit(time_grid=[0., 1.e-6], verbose=False)
    expected = 1.e-6 if direction > 0 else .5e-6  # [s], rising never occurs
    # Unit sink rate maps the configured absolute mass tolerance to 1e-12 s.
    assert times[-1] == pytest.approx(expected, rel=0., abs=1e-12)
    assert states[-1, 0] == pytest.approx(1.5e-6 - expected, rel=0., abs=1e-12)


# Solver trials may cross the domain before an accepted state does.
@pytest.mark.parametrize('method,order,end', [
    ('RK45', .5, 1.99), ('BDF', .5, 1.9999),
    ('BDF', 2, 1e6), ('Radau', 2, 1e6), ('RK45', 2, 1e6)])
def test_automatic_step_recovery(method, order, end):
    """Approach extinction or the quadratic tail without imposing a step.

    Parameters
    ----------
    method : str
        SciPy integration method.
    order : float
        Power-law exponent [-].
    end : float
        Endpoint [s] just before extinction or deep in the asymptotic tail.
    """
    unit, _ = power_vessel(order, 1., None, 1e-8, ScipyBackend)
    unit.integrator = ScipyBackend(method=method)
    _, states = unit.solve_unit(time_grid=[0., end], verbose=False)
    expected = (1. - end / 2.)**2 if order == .5 else 1. / (1. + end)  # [kg]
    # Default SciPy error scales for these small terminal masses.
    assert states[-1, 0] == pytest.approx(expected, abs=1e-6, rel=1e-3)
    np.testing.assert_allclose(states.sum(axis=1), 2., rtol=0., atol=1e-12)


class ReversingSink(Conversion):
    """Drain for one second then refill, hiding an overdraft between reports."""

    def get_solver_state_rates(self, process, time, **kwargs):
        """Return the prescribed conservative transfer.

        Parameters
        ----------
        process : IntraPhaseProcess
            Native phase owner.
        time : float
            Integration time [s].
        **kwargs : dict
            Other native arguments.

        Returns
        -------
        TransferResult
            Species rates [kg/s] with zero total rate.
        """
        rate = -1. if time < 1. else 2.  # [kg/s], switch after 1 s
        key = StateKey('mass_j', process.phaseref)
        return TransferResult({key: np.array([rate, -rate, 0., 0.])}, {}, 0.)


@pytest.mark.integration
@pytest.mark.parametrize("method, charge, steps", [
    ("RK45", 1., None), ("RK45", .1, 4), ("Radau", 2., None),
    ("Radau", 1e-5, None), ("BDF", 1e-5, 4), ("LSODA", .1, 4)])
def test_sparse_grid_distinguishes_exhaustion_from_overdraft(method, charge, steps):
    """A unit sink stops at exhaustion even when a step lands on the root.

    Parameters
    ----------
    method : str
        SciPy integrator.
    charge : float
        Initial reactant mass [kg] spanning trace and bulk inventories.
    steps : int or None
        Equal subdivisions of the depletion time, or automatic steps.
    """
    rate = 1.  # [kg/s], zero-order power_vessel fixture
    stop = charge / rate  # [s]
    unit, _ = power_vessel(0, charge, None, 1e-8, ScipyBackend)
    options = {} if steps is None else {'max_step': stop / steps}  # [s]
    unit.integrator = ScipyBackend(options, method=method)
    unit.state_event_list = [StateEvent('stop', partial(stop_before_depletion, threshold=0.), -1, True)]
    # The middle request lies between steps. The last request is beyond exhaustion.
    grid = np.array([0., stop / 3., 2. * stop])  # [s]
    times, states = unit.solve_unit(time_grid=grid, verbose=False)
    np.testing.assert_array_equal(times[:-1], grid[:-1])
    # Brent's absolute and relative time resolutions in solve_event_equation.
    resolution = 4 * np.finfo(float).eps * (1. + stop)  # [s]
    assert times[-1] == pytest.approx(stop, abs=resolution, rel=0.)
    np.testing.assert_allclose(states[:, 0], [charge, 2. * charge / 3., 0.],
                               atol=rate * resolution, rtol=0.)
    np.testing.assert_allclose(states[:, :2].sum(axis=1), charge, atol=rate * resolution, rtol=0.)


@pytest.mark.integration
@pytest.mark.parametrize("runtime", [False, True])
def test_root_on_step_boundary_is_reported_once(runtime):
    """A 0.1 kg charge drains in four equal steps at 1 kg/s.

    Parameters
    ----------
    runtime : bool
        Return native step times or request the exact terminal row.
    """
    unit, _ = power_vessel(0, .1, None, 1e-8, ScipyBackend)
    unit.integrator = ScipyBackend({'max_step': .025}, method='RK45')  # [s], quarter of drain time
    unit.state_event_list = [StateEvent('stop', partial(stop_before_depletion, threshold=0.), -1, True)]
    request = {'runtime': .2} if runtime else {'time_grid': [0., .1, .2]}  # [s], twice drain time
    times, states = unit.solve_unit(**request, verbose=False)
    assert np.all(np.diff(times) > 0.)
    assert times[-1] == pytest.approx(.1, rel=0., abs=1e-12)  # [s], original analytical stop budget
    assert states[-1, 0] == pytest.approx(0., abs=1e-12)  # [kg], unit sink over the same budget


def test_negative_target_cannot_excuse_an_overdraft():
    """A stop below zero is infeasible even inside the root time uncertainty."""
    unit, _ = power_vessel(0, 2., None, 1e-8, ScipyBackend)
    unit.integrator = ScipyBackend(method='Radau')
    threshold = -2 * np.spacing(2.)  # [kg], just beyond one spacing at the initial charge
    unit.state_event_list = [StateEvent('late', partial(stop_before_depletion, threshold=threshold), -1, True)]
    with pytest.raises(RuntimeError, match='Inventory depletion'):
        unit.solve_unit(time_grid=[0., 4.], verbose=False)  # [s], spans the 2 s exhaustion time


@pytest.mark.parametrize("backend", [
    ScipyBackend, pytest.param(AssimuloBackend, marks=pytest.mark.assimulo)])
def test_sparse_grid_detects_interior_overdraft(backend):
    """An unrelated terminal event cannot authorize a half-kilogram overdraft.

    Parameters
    ----------
    backend : type
        Adaptive solver checking the accepted steps between reports.
    """
    if backend is AssimuloBackend:
        pytest.importorskip('assimulo')
    unit, _ = power_vessel(0, .5, None, 1e-8, ScipyBackend)
    unit.Phases[0].updatePhase(mass=3., mass_frac=[1/6, .5, 0., 1/3])  # [kg], [-], ample B
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), ReversingSink())]
    unit.integrator = (ScipyBackend({'max_step': .05}, method='RK45') if backend is ScipyBackend
                       else AssimuloBackend({'maxh': .05}))  # [s], resolve switch
    unit.state_event_list = [StateEvent('unused', partial(stop_before_depletion, threshold=10.), 1, True)]
    with pytest.raises(RuntimeError, match='Inventory depletion'):
        unit.solve_unit(time_grid=[0., 2.], verbose=False)


class SequentialFirstOrder(Conversion):
    """Conservative A -> B -> C first-order decay with shared rate constant."""

    def __init__(self, rate_constant: float) -> None:
        """Store the first-order decay rate constant.

        Parameters
        ----------
        rate_constant : float
            First-order conversion constant [1/s].
        """
        super().__init__()
        self.rate_constant = rate_constant  # [1/s]

    def get_solver_state_rates(self, process, phase, completed_state=None, **kwargs) -> TransferResult:
        """Evaluate sequential first-order rates preserving total mass.

        Parameters
        ----------
        process : IntraPhaseProcess
            Owner of the component masses [kg].
        phase : LiquidPhase
            Native phase supplying species ordering.
        completed_state : dict
            Current packed state mapping.
        **kwargs : dict
            Additional native balance arguments.

        Returns
        -------
        TransferResult
            Component mass rates [kg/s] with zero net sum.
        """
        key = StateKey('mass_j', process.phaseref)
        mass = np.asarray(completed_state[key], dtype=float)  # [kg]
        k = self.rate_constant  # [1/s]
        rates = np.array([-k * mass[0], k * mass[0] - k * mass[1], k * mass[1], 0.])  # [kg/s]
        return TransferResult({key: rates}, {}, 0.)


class PairedConstantSink(Conversion):
    """Constant stoichiometric sink exhausting components 0 and 1 together."""

    def __init__(self, rate: float) -> None:
        """Store the per-reactant consumption rate.

        Parameters
        ----------
        rate : float
            Consumption rate for each of species 0 and 1 [kg/s].
        """
        super().__init__()
        self.rate = rate  # [kg/s]

    def get_solver_state_rates(self, process, phase, **kwargs) -> TransferResult:
        """Evaluate constant conservative rates [-rate, -rate, 2*rate, 0].

        Parameters
        ----------
        process : IntraPhaseProcess
            Owner of the component masses [kg].
        phase : LiquidPhase
            Native phase supplying species ordering.
        **kwargs : dict
            Additional native balance arguments.

        Returns
        -------
        TransferResult
            Component mass rates [kg/s].
        """
        key = StateKey('mass_j', process.phaseref)
        rate = self.rate  # [kg/s]
        return TransferResult({key: np.array([-rate, -rate, 2. * rate, 0.])}, {}, 0.)


def _paired_vessel(charge_a: float, charge_b: float, rate: float, backend):
    """Build a native four-species vessel for paired depletion checks.

    Parameters
    ----------
    charge_a, charge_b : float
        Initial reactant masses [kg].
    rate : float
        Equal constant consumption rate for reactants 0 and 1 [kg/s].
    backend : IntegratorBackend
        Adaptive solver backend under test.

    Returns
    -------
    MultiPhaseVessel
        Configured four-species vessel with an inert 1 kg carrier.
    """
    unit, _ = power_vessel(0, charge_a, None, 1e-8, ScipyBackend)
    inert = 1.  # [kg], inert solvent keeping total mass well-scaled
    total = charge_a + charge_b + inert  # [kg]
    unit.Phases[0].updatePhase(mass=total, mass_frac=[charge_a / total, charge_b / total, 0., inert / total])
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), PairedConstantSink(rate))]
    unit.integrator = backend
    return unit


def _stop_component(time, state, unit, column: int, threshold: float = 0.) -> float:
    """Return remaining mass above threshold [kg] for the selected species.

    Parameters
    ----------
    time : float
        Trial time [s], unused.
    state : Mapping
        Native state dictionary keyed by ``StateKey``.
    unit : MultiPhaseVessel
        Compiled vessel, unused.
    column : int
        Species column index.
    threshold : float, optional
        Target remaining mass [kg]. Defaults to zero.

    Returns
    -------
    float
        Signed mass above ``threshold`` [kg].
    """
    return float(state[StateKey('mass_j', PhaseRef('liquid', 0))][column] - threshold)


@pytest.mark.parametrize("grid", [np.linspace(0., 50., 41), np.array([0., 50.])])
def test_default_scipy_accepts_residuals_within_atol(grid):
    """Default ScipyBackend permits restoring residuals inside its 1e-6 kg atol.

    Parameters
    ----------
    grid : ndarray
        Reporting grid [s], covering dense and two-point sparse reporting.
    """
    unit, _ = power_vessel(1, 1., None, 1e-6, ScipyBackend)
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), SequentialFirstOrder(4.))]
    unit.integrator = ScipyBackend()
    times, states = unit.solve_unit(time_grid=grid, verbose=False)
    assert times[-1] == pytest.approx(50., abs=0., rel=0.)  # [s]
    assert states.min() >= -1e-6  # [kg], default ScipyBackend absolute tolerance
    np.testing.assert_allclose(states[-1], [0., 0., 1., 1.], atol=1e-6, rtol=0.)  # [kg]


@pytest.mark.parametrize("method", ["BDF", "RK45", "Radau", "LSODA"])
@pytest.mark.parametrize("both_events", [False, True])
@pytest.mark.parametrize("rate, charge", [(1.0, 0.3), (0.37, 0.1), (0.37, 0.7)])
def test_coincident_exact_zero_terminal_stop_scipy(method, both_events, rate, charge):
    """Co-depleting equal reactants stop cleanly at zero across SciPy methods.

    Parameters
    ----------
    method : str
        SciPy integration method.
    both_events : bool
        Attach zero events on both reactants or only on reactant 0.
    rate : float
        Equal per-reactant consumption rate [kg/s].
    charge : float
        Equal initial charge of reactants 0 and 1 [kg].
    """
    unit = _paired_vessel(charge, charge, rate, ScipyBackend(method=method))
    events = [StateEvent('stop_a', partial(_stop_component, column=0), -1, True)]
    if both_events:
        events.append(StateEvent('stop_b', partial(_stop_component, column=1), -1, True))
    unit.state_event_list = events
    expected_stop = charge / rate  # [s]
    times, states = unit.solve_unit(time_grid=[0., 2. * expected_stop], verbose=False)
    resolution = 4. * np.finfo(float).eps * (1. + expected_stop)  # [s], Brent event tolerance
    # LSODA's adaptive polynomial error adds ~1e-15 s beyond Brent's tolerance.
    time_tol = max(1e-12, resolution)  # [s]
    assert times[-1] == pytest.approx(expected_stop, abs=time_tol, rel=0.)
    np.testing.assert_allclose(states[-1, :3], [0., 0., 2. * charge], atol=max(1e-12, rate * time_tol), rtol=0.)


@pytest.mark.assimulo
@pytest.mark.parametrize("both_events", [False, True])
def test_coincident_exact_zero_terminal_stop_cvode(both_events):
    """Co-depleting equal reactants stop cleanly at zero under CVode.

    Parameters
    ----------
    both_events : bool
        Attach zero events on both reactants or only on reactant 0.
    """
    pytest.importorskip('assimulo')
    rate, charge = 0.37, 0.1  # [kg/s], [kg]
    unit = _paired_vessel(charge, charge, rate, AssimuloBackend())
    events = [StateEvent('stop_a', partial(_stop_component, column=0), -1, True)]
    if both_events:
        events.append(StateEvent('stop_b', partial(_stop_component, column=1), -1, True))
    unit.state_event_list = events
    expected_stop = charge / rate  # [s]
    times, states = unit.solve_unit(time_grid=[0., 2. * expected_stop], verbose=False)
    assert times[-1] == pytest.approx(expected_stop, abs=1e-12, rel=0.)  # [s]
    np.testing.assert_allclose(states[-1, :3], [0., 0., 2. * charge], atol=1e-12, rtol=0.)  # [kg]


@pytest.mark.parametrize("backend_cls", [
    ScipyBackend, pytest.param(AssimuloBackend, marks=pytest.mark.assimulo)])
def test_unequal_terminal_stop_rejects_earlier_overdraft(backend_cls):
    """A zero stop on reactant 0 cannot excuse an earlier overdraft on reactant 1.

    Parameters
    ----------
    backend_cls : type
        Adaptive ODE backend under test.
    """
    if backend_cls is AssimuloBackend:
        pytest.importorskip('assimulo')
    backend = ScipyBackend(method='Radau') if backend_cls is ScipyBackend else AssimuloBackend()
    unit = _paired_vessel(0.3, 0.2, 1.0, backend)  # [kg], [kg], [kg/s]
    unit.state_event_list = [StateEvent('stop_a', partial(_stop_component, column=0), -1, True)]
    with pytest.raises(RuntimeError, match='Inventory depletion'):
        unit.solve_unit(time_grid=[0., 0.6], verbose=False)  # [s]


@pytest.mark.assimulo
@pytest.mark.parametrize("threshold", [1e-6, 0.])
def test_default_ida_stops_at_near_zero_and_exact_zero(threshold):
    """Default AssimuloDAEBackend stops cleanly at near-zero and exact-zero targets.

    Parameters
    ----------
    threshold : float
        Stop inventory level [kg].
    """
    pytest.importorskip('assimulo')
    charge = 1.  # [kg]
    unit, _ = power_vessel(0, charge, None, 1e-6, ScipyBackend)
    unit.integrator = AssimuloDAEBackend()
    unit.state_event_list = [StateEvent('stop', partial(_stop_component, column=0, threshold=threshold), -1, True)]
    times, states = unit.solve_unit(time_grid=[0., 2.], verbose=False)  # [s]
    assert times[-1] == pytest.approx(charge - threshold, abs=1e-6, rel=0.)  # [s]
    assert states[-1, 0] == pytest.approx(threshold, abs=1e-6, rel=0.)  # [kg]


@pytest.mark.assimulo
def test_cvode_inert_terminal_event_preserves_restoring_accuracy():
    """An inert terminal event must not degrade restoring decay accuracy on CVode."""
    pytest.importorskip('assimulo')
    mins = []
    for has_event in (False, True):
        unit, _ = power_vessel(1, 1., None, 1e-6, ScipyBackend)
        unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), SequentialFirstOrder(4.))]
        unit.integrator = AssimuloBackend()
        if has_event:
            unit.state_event_list = [StateEvent('inert', partial(stop_before_depletion, threshold=10.), 1, True)]
        _, states = unit.solve_unit(time_grid=np.linspace(0., 20., 41), verbose=False)  # [s]
        mins.append(float(states.min()))  # [kg]
    assert mins[1] >= -1e-6  # [kg], default CVode absolute tolerance
    assert mins[1] == pytest.approx(mins[0], abs=1e-6, rel=0.)  # [kg]


def test_unscaled_outlet_keeps_unthrottled_roundoff_count():
    """Throttling one phase must not charge scaling operations to an unscaled outlet."""
    thermo = Path(__file__).parents[1] / "tests/fixtures/native_four_species.json"
    counts = []
    for first_inventory in (4., 0.25):  # [kg] per species in phase 0
        unit, state, buffer = system([[first_inventory] * 4, [4.] * 4])
        for phase_idx in range(2):
            vessel = LiquidPhase(thermo, mass=1., temp=310., mass_frac=np.full(4, .25), verbose=False)  # [kg], [K], [-]
            stream = LiquidStream(thermo, mass_flow=4., temp=310., mass_frac=np.full(4, .25), verbose=False)  # [kg/s], [K], [-]
            ref = PhaseRef("liquid", phase_idx)
            transfer = ResolvedPhaseTransfer(
                None, PhaseMapping(source_phaseref=ref, sink_phaseref=ref),
                vessel, stream, stream.vol_flow, stream.mass_j_flow.copy(), "outlet",
            )
            part = slice(4 * phase_idx, 4 * (phase_idx + 1))
            buffer.aux[buffer.OUTLET].append(transfer)
            buffer.contributions[buffer.OUTLET, part] = -transfer.species_flow
        scales = unit.calculate_scale(buffer, state, limiter_dt=1.0)
        if first_inventory == 0.25:
            assert scales is not None and scales[0] < 1. and scales[4] == 1.
        else:
            assert scales is None
            scales = np.ones(8, dtype=float)  # [-]
        operation_count = np.zeros(8, dtype=int)
        unit._withdrawal_rates(buffer, scales, operation_count)
        counts.append(operation_count[4:].copy())
    np.testing.assert_array_equal(counts[0], np.zeros(4, dtype=int))
    np.testing.assert_array_equal(counts[1], counts[0])


class SqrtDecay(Conversion):
    """Domain-restricted decay ``dm/dt = -sqrt(m)`` requiring nonnegative mass."""

    def get_solver_state_rates(self, process, phase, **kwargs) -> TransferResult:
        """Evaluate ``[-sqrt(m0), sqrt(m0), 0, 0]`` [kg/s].

        Parameters
        ----------
        process : IntraPhaseProcess
            Process carrying species masses [kg].
        phase : LiquidPhase
            Native phase reference.
        **kwargs : dict
            Additional balance arguments containing ``completed_state``.

        Returns
        -------
        TransferResult
            Component mass rates [kg/s].
        """
        key = StateKey('mass_j', process.phaseref)
        mass = float(kwargs['completed_state'][key][0])  # [kg]
        rate = math.sqrt(mass)  # [kg/s]
        return TransferResult({key: np.array([-rate, rate, 0., 0.])}, {}, 0.)


class RaisingCallback(Conversion):
    """Always raises ``ValueError`` even at valid nonnegative inventories."""

    def get_solver_state_rates(self, process, phase, **kwargs) -> TransferResult:
        """Raise an unrelated domain-independent ``ValueError``."""
        raise ValueError("unexpected model failure")


@pytest.mark.parametrize("method", ["BDF", "RK45", "Radau", "LSODA"])
@pytest.mark.parametrize("with_event", [False, True])
def test_default_scipy_rejects_sustained_sink_below_atol(method, with_event):
    """Default ScipyBackend rejects consumption past zero even inside 1e-6 kg atol.

    Parameters
    ----------
    method : str
        SciPy integration method.
    with_event : bool
        Include an unrelated terminal event to exercise both RHS modes.
    """
    unit, _ = power_vessel(0, 1e-7, None, 1e-6, ScipyBackend)  # [kg], below 1e-6 atol
    unit.Phases[0].updatePhase(mass=1. + 1e-7, mass_frac=[1e-7 / (1. + 1e-7), 0., 0., 1. / (1. + 1e-7)])
    # Use a single-reactant sink so reactant 1 (starting at 0) does not trigger first.
    class SingleConstantSink(Conversion):
        """Consume only species 0 at 5e-7 kg/s into species 1."""

        def get_solver_state_rates(self, process, phase, **kwargs) -> TransferResult:
            """Return constant [-5e-7, 5e-7, 0, 0] kg/s."""
            key = StateKey('mass_j', process.phaseref)
            return TransferResult({key: np.array([-5e-7, 5e-7, 0., 0.])}, {}, 0.)

    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), SingleConstantSink())]
    unit.integrator = ScipyBackend(method=method)
    if with_event:
        unit.state_event_list = [StateEvent('inert', partial(stop_before_depletion, threshold=10.), 1, True)]
    with pytest.raises(RuntimeError, match='Inventory depletion'):
        unit.solve_unit(time_grid=[0., 1.], verbose=False)  # [s]


def test_radau_restoring_decay_allows_atol_residual_with_firing_time_stop():
    """Asymmetric restoring sequential decay with a firing time stop passes default Radau."""
    class AsymmetricSequential(Conversion):
        """Sequential first-order decay ``A -> B -> C`` with distinct rate constants."""

        def get_solver_state_rates(self, process, phase, completed_state=None, **kwargs) -> TransferResult:
            """Return rates with ``k1 = 1/s`` and ``k2 = 10/s`` [kg/s]."""
            key = StateKey('mass_j', process.phaseref)
            mass = np.asarray(completed_state[key], dtype=float)  # [kg]
            first = 1. * mass[0]  # [kg/s]
            second = 10. * mass[1]  # [kg/s]
            return TransferResult({key: np.array([-first, first - second, second, 0.])}, {}, 0.)

    unit, _ = power_vessel(1, 1., None, 1e-6, ScipyBackend)
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), AsymmetricSequential())]
    unit.integrator = ScipyBackend(method='Radau')
    # Time-only terminal stop at 23 s inside [0, 46] s grid (red on R1, green on R2).
    unit.state_event_list = [StateEvent('stop', lambda time, state, unit: time - 23., 1, True)]
    times, states = unit.solve_unit(time_grid=np.linspace(0., 46., 41), verbose=False)  # [s]
    assert times[-1] == pytest.approx(23., abs=1e-9, rel=0.)  # [s]
    assert states.min() >= -1e-6  # [kg], default SciPy atol


@pytest.mark.parametrize("backend_cls, method", [
    (ScipyBackend, "BDF"), (ScipyBackend, "RK45"),
    (ScipyBackend, "Radau"), (ScipyBackend, "LSODA"),
    pytest.param(AssimuloBackend, None, marks=pytest.mark.assimulo),
    pytest.param(AssimuloDAEBackend, None, marks=pytest.mark.assimulo),
])
def test_domain_restricted_sqrt_decay_completes_with_terminal_event(backend_cls, method):
    """Domain-restricted ``-sqrt(m)`` completes while genuine errors still propagate."""
    if backend_cls in (AssimuloBackend, AssimuloDAEBackend):
        pytest.importorskip('assimulo')

    def make_backend():
        """Construct the selected SciPy, CVode, or IDA backend."""
        return ScipyBackend(method=method) if backend_cls is ScipyBackend else backend_cls()

    unit, _ = power_vessel(0, 1., None, 1e-6, ScipyBackend)
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), SqrtDecay())]
    unit.integrator = make_backend()
    target = 1e-6  # [kg], analytical stop at t = 2 * (1 - sqrt(1e-6)) = 1.998 s
    unit.state_event_list = [StateEvent('stop', partial(_stop_component, column=0, threshold=target), -1, True)]
    times, states = unit.solve_unit(time_grid=[0., 3.], verbose=False)  # [s]
    # Default rtol=1e-3 shifts the non-Lipschitz -sqrt(m) stop by ~6e-3 s on RK45.
    assert times[-1] == pytest.approx(2. * (1. - target**0.5), abs=1e-2, rel=0.)  # [s]
    assert states[-1, 0] == pytest.approx(target, abs=1e-6, rel=0.)  # [kg]

    broken, _ = power_vessel(0, 1., None, 1e-6, ScipyBackend)
    broken.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), RaisingCallback())]
    broken.integrator = make_backend()
    broken.state_event_list = [StateEvent('stop', partial(_stop_component, column=0, threshold=target), -1, True)]
    with pytest.raises(ValueError, match="unexpected model failure"):
        broken.solve_unit(time_grid=[0., 3.], verbose=False)  # [s]


@pytest.mark.assimulo
def test_default_ida_event_free_sequential_decay():
    """Event-free default IDA succeeds on custom-mechanism sequential decay."""
    pytest.importorskip('assimulo')
    unit, _ = power_vessel(1, 1., None, 1e-6, ScipyBackend)
    unit.intraphase_processes = [IntraPhaseProcess(PhaseRef('liquid', 0), SequentialFirstOrder(4.))]
    unit.integrator = AssimuloDAEBackend()
    times, states = unit.solve_unit(time_grid=np.linspace(0., 20., 41), verbose=False)  # [s]
    assert times[-1] == pytest.approx(20., abs=0., rel=0.)  # [s]
    assert states.min() >= -1e-6  # [kg], default IDA absolute tolerance


def _stop_sum(time, state, unit, offset: float = 0.) -> float:
    """Return ``m0 + m1 - offset`` [kg] for composite zero-surface checks."""
    masses = state[StateKey('mass_j', PhaseRef('liquid', 0))]  # [kg]
    return float(masses[0] + masses[1] - offset)


@pytest.mark.parametrize("backend_kind", [
    "BDF", "RK45", "Radau", "LSODA",
    pytest.param("CVode", marks=pytest.mark.assimulo),
    pytest.param("IDA", marks=pytest.mark.assimulo),
])
def test_composite_zero_surface_stop_and_negative_target_rejection(backend_kind):
    """Equal co-depleting sinks stop cleanly on ``A + B == 0`` while negative targets reject."""
    if backend_kind in ("CVode", "IDA"):
        pytest.importorskip('assimulo')
    charge, rate = 0.1, 0.37  # [kg], [kg/s]

    def make_backend():
        """Construct the selected SciPy, CVode, or IDA backend."""
        if backend_kind == "CVode":
            return AssimuloBackend()
        if backend_kind == "IDA":
            return AssimuloDAEBackend()
        return ScipyBackend(method=backend_kind)

    unit = _paired_vessel(charge, charge, rate, make_backend())
    unit.state_event_list = [StateEvent('sum_zero', _stop_sum, -1, True)]
    expected_stop = charge / rate  # [s]
    times, states = unit.solve_unit(time_grid=[0., 2. * expected_stop], verbose=False)  # [s]
    time_tol = max(1e-12, 4. * np.finfo(float).eps * (1. + expected_stop))  # [s]
    assert times[-1] == pytest.approx(expected_stop, abs=time_tol, rel=0.)
    np.testing.assert_allclose(states[-1, :3], [0., 0., 2. * charge], atol=max(1e-12, rate * time_tol), rtol=0.)

    neg_unit = _paired_vessel(charge, charge, rate, make_backend())
    neg_unit.state_event_list = [StateEvent('sum_neg', partial(_stop_sum, offset=-5e-13), -1, True)]
    with pytest.raises(RuntimeError, match='Inventory depletion'):
        neg_unit.solve_unit(time_grid=[0., 2. * expected_stop], verbose=False)  # [s]

    # Unequal charges within default atol (offset 1e-7 kg) exhaust species 1 before A + B == 0.
    asym_unit = _paired_vessel(0.3, 0.3 - 1e-7, 1.0, make_backend())  # [kg], [kg], [kg/s]
    asym_unit.state_event_list = [StateEvent('sum_asym', _stop_sum, -1, True)]
    with pytest.raises(RuntimeError, match='Inventory depletion'):
        asym_unit.solve_unit(time_grid=[0., 0.6], verbose=False)  # [s]
