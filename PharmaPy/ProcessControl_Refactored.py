from PharmaPy.DataClasses import (PhaseConnection,PhaseMapping,PhaseRef,PhaseStateCollection,PhaseStateVariable,
                                  IntraPhaseProcess,StateCollection,StateKey,StateVariable,StreamConnection,
                                  OperatingKey, StateEvent)
from PharmaPy.Errors import PharmaPyValueError
from typing import Any
import copy
from PharmaPy import xp as np

eps = np.finfo(float).eps


class Controller:
    """
    A vessel's controller: it sets manipulated variables and controlled states.

    A vessel has one controller, which may act on several variables.
    ``actuate`` sets manipulated variables in ``operating_conditions``, and
    ``update_state`` sets controlled states, such as an imposed temperature, in
    ``states``.

    A controller that needs memory, such as the integral of a PI loop,
    declares it in ``solver_states``, as a mechanism declares its own, and
    gives its rate in ``get_solver_state_rates``, or for a state declared
    ``state_type='alg'`` its residual in ``get_solver_state_residuals``. The
    vessel integrates these states with its others, so the memory follows the
    accepted trajectory only, is replayed with the results and is an input of
    a compiled right-hand side. The control law reads them from
    ``completed_state``. An attribute of the same name gives the starting
    value only (``initial_solver_state``). Memory kept in an attribute that
    ``actuate`` adds to would also add up the trial points an integrator
    evaluates and rejects, and a compiled right-hand side would freeze it.

    The vessel registers these states when its phases are set, so give the
    vessel its controller before that: in its constructor, or before
    assigning ``Phases``.

    Parameters
    ----------
    abs_tol : float or dict, optional
        Absolute integration tolerance of the controller's solver states, in
        each state's own units: one value for all of them, or
        ``{state name: value}`` for some. A state not given one keeps its
        template's ``StateVariable.abs_tol``, and None there leaves the
        solver's. Default None. See ``solver_state_abs_tols``.

    Notes
    -----
    A state's tolerance should follow its size. A PI level integral of about
    1e-3 m**3 s, under the solvers' default of 1e-6, is resolved to about a
    thousandth of itself.
    """

    # StateVariable templates of the controller's own solver states. The
    # vessel registers copies with no phase, as it registers global_temp.
    solver_states = ()

    # Absolute tolerance of those states (see solver_state_abs_tols); a
    # class attribute too, for a subclass that does not call __init__.
    abs_tol = None

    def __init__(self, abs_tol=None):
        self.states = {}
        self.operating_conditions = {}
        self.abs_tol = abs_tol  # [state units], dict of them, or None

    def reset(self):
        self.states.clear()
        self.operating_conditions.clear()

    @property
    def solver_state_keys(self):
        """
        Keys of the solver states this controller declares.

        Returns
        -------
        tuple of StateKey
            One key per entry of ``solver_states``, in that order, with no
            phase.
        """
        return tuple(StateKey(state.name) for state in self.solver_states)

    def solver_state_abs_tols(self):
        """
        Return the absolute tolerance of each of this controller's states.

        Returns
        -------
        dict
            ``{StateKey: abs_tol}`` for every entry of ``solver_states``, in
            the state's own units: the controller's ``abs_tol`` where it gives
            one, otherwise the template's ``StateVariable.abs_tol``. None
            leaves the solver's tolerance.

        Raises
        ------
        PharmaPyValueError
            If ``abs_tol`` names a state the controller does not declare, or
            a tolerance is not positive.

        Notes
        -----
        The vessel reads this when it compiles, before every solve, so a
        tolerance set after the controller's states were registered applies
        from the next solve.
        """
        templates = {state.name: state for state in self.solver_states}
        setting = self.abs_tol

        if setting is None:
            given = {}
        elif isinstance(setting, dict):
            unknown = sorted(set(setting) - set(templates))

            if unknown:
                raise PharmaPyValueError(
                    f"abs_tol of {type(self).__name__} names {unknown}, which "
                    f"are not its solver states {sorted(templates)}.")

            given = setting
        else:
            given = dict.fromkeys(templates, setting)

        tolerances = {}

        for name, template in templates.items():
            abs_tol = given.get(name, template.abs_tol)  # [state units]

            if abs_tol is not None and not all(
                    value > 0 for value in np.ravel(abs_tol)):
                raise PharmaPyValueError(
                    f"abs_tol of {name!r} must be positive, not {abs_tol!r}.")

            tolerances[StateKey(name)] = abs_tol

        return tolerances

    def owns_state(self, state_key):
        """
        Return whether a solver state is one this controller declares.

        Parameters
        ----------
        state_key : StateKey
            Key of a solver state.

        Returns
        -------
        bool
        """
        return state_key in self.solver_state_keys

    def add_solver_state_variables(self, collection, overwrite=False):
        """
        Register this controller's solver states with a vessel.

        Parameters
        ----------
        collection : StateCollection
            The vessel's solver states. Each state is added as a copy with no
            phase.
        overwrite : bool, optional
            Replace a state of the same key already in ``collection``. Default
            False.
        """
        for state in self.solver_states:
            copied = copy.deepcopy(state)
            copied.phaseref = None
            collection.add(copied, overwrite)

    def initial_solver_state(self, state_key, unit=None):
        """
        Return the value a solver state of this controller starts from.

        Parameters
        ----------
        state_key : StateKey
            One of ``solver_state_keys``.
        unit : MultiPhaseVessel, optional
            The vessel, for a subclass whose starting value comes from it,
            such as a filtered measurement that starts at the measurement.

        Returns
        -------
        float or numpy.ndarray or None
            The attribute of the state's name, in the state's units; None if
            there is none.

        Notes
        -----
        The vessel keeps that attribute at the value it evaluated last
        (``update_solver_states``). A solve that continues another therefore
        starts where it ended, and ``MultiPhaseVessel.reset()`` puts the
        attribute back to the value the first solve started from.
        """
        return getattr(self, state_key.name, None)

    def update_solver_states(self, completed_state, keys=None):
        """
        Hold each solver state's attribute at the value just evaluated.

        Parameters
        ----------
        completed_state : dict
            States keyed by ``StateKey``, each in its own units.
        keys : tuple of StateKey, optional
            States to copy; ``solver_state_keys`` by default. The vessel
            passes the keys it cached when it compiled.

        Notes
        -----
        The attribute gives the next solve its starting value only. A control
        law that read it instead of ``completed_state`` would follow the last
        point evaluated, which a compiled right-hand side cannot see.
        """
        if keys is None:
            keys = self.solver_state_keys

        for key in keys:
            if key in completed_state:
                setattr(self, key.name, completed_state[key])

    def get_solver_state_rates(
        self,
        time,
        completed_state,
        unit,
        resolved_inlets=None,
        resolved_outlets=None,
        operating_conditions=None,
    ):
        """
        Return the rates of this controller's differential solver states.

        Parameters
        ----------
        time : float
            Time [s].
        completed_state : dict
            States keyed by ``StateKey``, each in its own units, this
            controller's among them.
        unit : MultiPhaseVessel
            The vessel, its phases at ``completed_state``.
        resolved_inlets, resolved_outlets : StreamConditions, optional
            The streams of the same evaluation. The outlets are those after
            the no-backflow floor and the positivity limiter: what left.
        operating_conditions : dict, optional
            The operating conditions of the same evaluation, keyed by
            ``OperatingKey``.

        Returns
        -------
        dict
            ``{StateKey: rate}`` for each differential state of
            ``solver_states``, in its units per second. Empty here.

        Notes
        -----
        The vessel calls this after its balances, and only for a controller
        that declares solver states.
        """
        return {}

    def get_solver_state_residuals(
        self,
        time,
        completed_state,
        unit,
        resolved_inlets=None,
        resolved_outlets=None,
        operating_conditions=None,
    ):
        """
        Return the residuals of this controller's algebraic solver states.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets, operating_conditions
            As ``get_solver_state_rates``.

        Returns
        -------
        dict
            ``{StateKey: residual}`` for each state of ``solver_states``
            declared ``state_type='alg'``, zero where it is consistent, in the
            units of its constraint. Empty here.

        Notes
        -----
        An algebraic state, for a control law that is implicit, makes the
        vessel a differential-algebraic system. It needs a backend that solves
        one, such as ``AssimuloDAEBackend`` or ``CasadiBackend``.
        """
        return {}

    def compute_states(
        self,
        time,
        completed_state,
        unit,
    ):

        self.states = {}

        self.update_state(
            time,
            completed_state,
            unit,
        )

        return self.states.copy()


    def observe(
        self,
        time,
        completed_state,
        unit,
        resolved_inlets=None,
        resolved_outlets=None,
    ):
        """
        Update controller measurements/internal state.

        This should not modify operating conditions.
        """

        pass


    def compute_operating_conditions(
        self,
        time,
        completed_state,
        unit,
        resolved_inlets=None,
        resolved_outlets=None,
    )->dict[OperatingKey,Any]:

        self.operating_conditions = {}

        self.actuate(
            time,
            completed_state,
            unit,
            resolved_inlets,
            resolved_outlets,
        )

        return self.operating_conditions.copy()


    def actuate(
        self,
        time,
        completed_state,
        unit,
        resolved_inlets=None,
        resolved_outlets=None,
    ):
        """
        Set manipulated variables through operating_conditions.
        """

        pass


    def update_state(
        self,
        time,
        completed_state,
        unit,
    ):
        pass
    def get_events(self,unit):
            return []
class TemperatureProfileMixin:
    """
    Drive the vessel temperature from a time profile.

    Owning ``global_temp`` replaces the vessel's energy balance: the vessel
    checks whether the key is present in ``states`` (see
    ``MultiPhaseVessel.has_energy_balance``) while it lays out its solver
    states, so the key has to be registered at construction, long before any
    ``update_state`` call.

    Mix this in ahead of the controller it extends so that its ``reset`` and
    ``update_state`` run first and still defer to the base controller.
    """

    temp_func = None
    temp_0 = None

    def set_temperature_profile(self, temp_func, temp_0=None):

        self.temp_func = temp_func

        # The seed value is only what the key holds until the first
        # update_state overwrites it; evaluating the profile keeps a reset
        # vessel consistent with the run that follows.
        self.temp_0 = temp_func(0.0) if temp_0 is None else temp_0

        self.states[StateKey("global_temp")] = self.temp_0

    def reset(self):

        super().reset()

        if self.temp_func is not None:
            self.states[StateKey("global_temp")] = self.temp_0

    def update_state(self, time, completed_state, unit):
        """
        Set the vessel temperature to the profile's value at ``time``.

        Parameters
        ----------
        time : float
            Time [s].
        completed_state : dict
            Solver states keyed by ``StateKey``, passed on to the controller
            this extends.
        unit : MultiPhaseVessel
            The vessel, passed on likewise.

        Notes
        -----
        The profile depends on the time alone, so it goes through
        ``np.of_time`` and may be any Python function of a number, also when
        the time is traced.
        """

        super().update_state(time, completed_state, unit)

        if self.temp_func is not None:
            self.states[StateKey("global_temp")] = np.of_time(
                self.temp_func, time)  # [K]


class SimpleTemperatureController(TemperatureProfileMixin, Controller):
    """Follow a temperature profile; leave all flows alone."""

    def __init__(self, temp_func, temp_0=None):
        super().__init__()
        self.set_temperature_profile(temp_func, temp_0)


class DefaultContinuousVesselVolume(Controller):
    """
    Hold vessel volume by trimming the outlet around the inlet flow.

    The outlet request is ``inlet + K * (V - V_target)``, so the volume
    error decays with time constant ``1 / K``. That time constant is the
    fastest mode in the model, and it is created entirely by this
    controller rather than by the process: pushing it far below the
    residence time buys no extra level control and costs the integrator
    proportionally many steps.

    ``tau`` therefore sets the gain from a settling time rather than
    exposing a bare gain. The default settles a level upset in a hundredth
    of a residence time, which is tight control and still ~1e4 times less
    stiff than a gain of 1e4 on a vessel of this size.
    """

    def __init__(
        self,
        target_volume=None,
        tau=None,
        K=None,
    ):

        super().__init__()

        self.target_volume = target_volume
        self.tau = tau
        self.K = K

        # Blend width, as a fraction of the inlet flow, over which the
        # no-backflow floor is applied. A hard max() puts a kink in the
        # right-hand side at the point the controller normally sits on.
        self.floor_width = 1e-3


    def observe(
        self,
        time,
        completed_state,
        unit,
        resolved_inlets=None,
        resolved_outlets=None,
    ):

        if self.target_volume is None:
            self.target_volume = unit.Phases.vol


    def get_gain(self, inlet_flow):
        """
        Proportional gain, in 1/s.

        An explicit K wins. Otherwise the gain is derived from the
        residence time, so the controller stays equally tight on vessels of
        any size instead of being ferociously stiff on small ones.

        Parameters
        ----------
        inlet_flow : float
            Volumetric feed into the vessel [m**3/s].

        Returns
        -------
        float
            Gain [1/s]: ``K`` when it is set, otherwise ``1 / tau``. Without
            a ``tau`` [s], ``tau`` is a hundredth of the residence time
            ``target_volume / inlet_flow`` [s], or of 1 s when there is no
            feed or no target volume.

        Notes
        -----
        A traced feed or target volume has no value to test, so
        ``np.where`` selects the residence time instead.
        """

        if self.K is not None:
            return self.K

        tau = self.tau

        if tau is None:

            if np.is_traced((inlet_flow, self.target_volume)):
                target_volume = (0.0 if self.target_volume is None
                                 else self.target_volume)  # [m**3]
                flowing = (inlet_flow > 0) & (target_volume != 0)
                residence_time = np.where(
                    flowing,
                    target_volume / np.where(flowing, inlet_flow, 1.0),
                    1.0)  # [s]
            elif inlet_flow > 0 and self.target_volume:
                residence_time = self.target_volume / inlet_flow
            else:
                residence_time = 1.0

            tau = 0.01 * residence_time

        return 1.0 / tau

    @staticmethod
    def soft_floor(value, width):
        """
        C1-continuous stand-in for ``max(value, 0)``.

        Equals ``value`` above ``width`` and ``0`` below ``-width``, with a
        quadratic bridge whose slope matches at both ends. The controller
        sits near its floor whenever the vessel is at target, so a hard
        corner there is one the integrator keeps rediscovering.

        Parameters
        ----------
        value : float
            Quantity to floor at zero, in any units; ``actuate`` passes the
            outlet flow request [m**3/s].
        width : float
            Half-width of the quadratic bridge, in the units of ``value``.
            A width of zero or less gives the hard floor ``max(value, 0)``.

        Returns
        -------
        float
            ``value`` for ``value >= width``, 0 for ``value <= -width``, and
            ``(value + width)**2 / (4 * width)`` in between, in the units of
            ``value``.

        Notes
        -----
        A traced value or width cannot be compared, so every piece is
        evaluated and ``np.where`` selects among them.
        """

        if np.is_traced((value, width)):
            # The bridge takes a width of 1 where the width is not positive,
            # so the branch where discards stays finite.
            safe_width = np.where(width > 0, width, 1.0)  # [units of value]
            bridge = ((value + safe_width) ** 2
                      / (4.0 * safe_width))  # [units of value]
            smooth = np.where(
                value >= width, value,
                np.where(value <= -width, 0.0, bridge))  # [units of value]
            return np.where(width > 0, smooth, np.maximum(value, 0.0))

        if width <= 0:
            return max(value, 0.0)

        if value >= width:
            return value

        if value <= -width:
            return 0.0

        return (value + width) ** 2 / (4.0 * width)


    def actuate(
        self,
        time,
        completed_state,
        unit,
        resolved_inlets=None,
        resolved_outlets=None,
    ):
        """
        Request the outlet flow that holds the vessel volume.

        Parameters
        ----------
        time : float
            Integration time [s], unused here.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``, unused here.
        unit : MultiPhaseVessel
            Vessel whose volume ``unit.Phases.vol`` [m**3] is held at
            ``target_volume`` [m**3].
        resolved_inlets : StreamConditions, optional
            Inlets resolved for the current point, whose feed
            ``total_inlet_flow`` sums. When None, nothing is requested.
        resolved_outlets : StreamConditions, optional
            Unused here.

        Notes
        -----
        Sets the outlet connection's total ``vol_flow`` [m**3/s] in
        ``operating_conditions`` to the proportional request
        ``inlet + get_gain(inlet) * (V - target_volume)``, floored at zero
        by ``soft_floor`` over a width of ``floor_width`` times the feed. The
        feed is taken as at least machine epsilon there, so the width stays
        positive. A traced feed takes that larger value with
        ``np.maximum``.
        """

        if resolved_inlets is None:
            return

        inlet_flow = self.total_inlet_flow(unit, resolved_inlets)

        volume_error = unit.Phases.vol - self.target_volume

        outlet_flow = inlet_flow + self.get_gain(inlet_flow) * volume_error

        if np.is_traced(inlet_flow):
            floor_flow = np.maximum(inlet_flow, eps)  # [m**3/s]
        else:
            floor_flow = max(inlet_flow, eps)  # [m**3/s]

        self.operating_conditions[
            OperatingKey(
                "vol_flow",
                connection=0,
                port='outlet'
            )
        ] = self.soft_floor(
            outlet_flow,
            self.floor_width * floor_flow,
        )

    @staticmethod
    def total_inlet_flow(unit, resolved_inlets=None):
        """
        Volumetric feed into the vessel, summed over every inlet.

        Summed across all connections rather than reading the first one: a
        vessel may have several feeds, and a batch vessel has none at all, in
        which case indexing the first would raise.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Vessel whose feed is summed.
        resolved_inlets : StreamConditions, optional
            The inlets resolved for the current point, as
            ``MultiPhaseVessel.resolve_inlets`` returns them, carrying the
            feed that actually arrives. When None, the inlet connections'
            own streams are summed instead.

        Returns
        -------
        float
            Total volumetric inlet flow [m**3/s]; 0 for a vessel without an
            inlet.

        Notes
        -----
        The connections' own streams are the configured templates: they do
        not follow an upstream unit's outlet trajectory, a ``DynamicInlet``
        or a controller override. ``actuate`` and the outlet-floor event of
        ``get_events`` therefore both pass resolved inlets.
        """

        if resolved_inlets is None:
            # No resolved inlets supplied: sum the template streams, which
            # carry none of the time-varying feed (see Notes).
            return sum(
                phase.vol_flow
                for connection in unit.inlet_connections
                for phase in connection.stream
            )

        return sum(
            transfer.stream_phase.vol_flow
            for connection in resolved_inlets
            for transfer in connection
        )

    def requested_outlet_flow(self, unit, resolved_inlets=None,
                              completed_state=None):
        """
        The outlet the loop asks for before the no-backflow floor.

        Shared by actuate and the switching event so both describe the same
        surface.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Vessel whose volume ``unit.Phases.vol`` [m**3] is held.
        resolved_inlets : StreamConditions, optional
            Inlets resolved for the point; the template streams when None
            (``total_inlet_flow``).
        completed_state : dict, optional
            States of the point, keyed by ``StateKey``. Unused here; a
            subclass whose law reads its own solver states, such as an
            integral, reads them from it.

        Returns
        -------
        float
            ``inlet + K * (V - V_target)`` [m**3/s].
        """

        inlet_flow = self.total_inlet_flow(unit, resolved_inlets)

        target = self.target_volume

        if target is None:
            target = unit.Phases.vol

        return inlet_flow + self.get_gain(inlet_flow) * (unit.Phases.vol - target)

    def get_events(self, unit):
        """
        Switching surface of the outlet's no-backflow floor.

        The outlet switches between flow and no flow when the requested flow
        crosses zero, which is where soft_floor stops being the identity.
        Locating that crossing by root-finding is cheaper than discovering it
        through rejected steps.

        Skipped when there is nothing to control. On a vessel with no outlet
        the requested flow is identically zero, and a root function that is
        always zero is degenerate - Sundials warns about it and gains
        nothing.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Vessel this controller drives.

        Returns
        -------
        list of StateEvent
            One non-terminal event, ``outlet_flow_sign``, in both directions,
            whose function returns the requested outlet flow [m**3/s]; an
            empty list when ``unit`` has no outlet connection.

        Notes
        -----
        The event function resolves the inlets at its own time and state
        (``MultiPhaseVessel.resolve_current_inlets``), so the surface is
        placed with the feed that ``actuate`` sees in the right-hand side.
        The connections' template streams would place it with a flow the
        vessel never receives whenever the feed follows an upstream unit's
        outlet trajectory, a ``DynamicInlet`` or a controller override. It
        also passes the point's ``completed_state`` to
        ``requested_outlet_flow``, so a law that reads its own solver states
        places the surface with the values the right-hand side uses.
        """

        if not unit.outlet_connections:
            return []

        def outlet_flow_sign(time, completed_state, unit):
            """
            Requested outlet flow at one point, before the floor.

            Parameters
            ----------
            time : float
                Time of the point [s].
            completed_state : dict[StateKey, Any]
                Vessel state at ``time``, each state in its own units. The
                vessel phases already reflect it, as ``evaluate_events``
                updates them before calling any event function.
            unit : MultiPhaseVessel
                The vessel, as the event contract passes it.

            Returns
            -------
            float
                ``requested_outlet_flow`` [m**3/s] at the point, with the
                inlet flow resolved at ``time`` and the controller's solver
                states taken from ``completed_state``. Zero where the outlet
                opens or closes.
            """

            resolved_inlets = unit.resolve_current_inlets(
                time, completed_state)

            return np.as_float(self.requested_outlet_flow(
                unit, resolved_inlets, completed_state))

        # The floor passes the requested flow through zero continuously, so
        # the rates are continuous across the surface.
        return [
            StateEvent(
                name="outlet_flow_sign",
                function=outlet_flow_sign,
                direction=0,
                terminal=False,
                source=self,
                continuous_rates=True,
            )
        ]

class ContinuousVesselController(
    TemperatureProfileMixin,
    DefaultContinuousVesselVolume,
):
    """
    Hold vessel volume with the outlet while driving temperature on a profile.

    This is the pairing a continuous crystallizer normally wants: the outlet
    trims the level around the feed, and the jacket is assumed capable of
    tracking whatever temperature trajectory is asked for, so the energy
    balance is replaced by the profile rather than solved.

    Because ``global_temp`` becomes a controlled state, ``Utility`` is not
    consulted and the vessel carries one fewer differential state. Use
    DefaultContinuousVesselVolume on its own if you want the jacket duty to
    determine the temperature instead.

    Parameters
    ----------
    temp_func : callable
        ``temp_func(time) -> K``.
    temp_0 : float, optional
        Seed temperature. Defaults to ``temp_func(0)``.
    target_volume : float, optional
        Volume to hold. Defaults to the vessel's volume at the first
        evaluation.
    tau, K : float, optional
        Level-loop tuning, as in DefaultContinuousVesselVolume.
    """

    def __init__(
        self,
        temp_func,
        temp_0=None,
        target_volume=None,
        tau=None,
        K=None,
    ):

        super().__init__(
            target_volume=target_volume,
            tau=tau,
            K=K,
        )

        self.set_temperature_profile(temp_func, temp_0)


# ======================================================================
# PI(D) control: controllers whose memory is solver states
# ======================================================================

class PIDLoop:
    """
    The arithmetic of one PI(D) loop, its memory kept as solver states.

    ISA (standard) form, around a bias::

        u = bias + Kc * (e + I / Ti + Td * s * dy_f/dt)
        e = s * (y - y_set)

    with ``s = +1`` for direct action (an outlet holding a level: more
    level, more outflow) and ``s = -1`` for reverse action (a jacket heating
    a vessel: temperature below its set point, hotter jacket).

    ``I``, the integral of ``e``, and ``y_f``, the measurement through a
    first-order filter of time constant ``Tf``, are solver states named
    ``<name>_integral`` and ``<name>_filtered``. The derivative acts on the
    filtered measurement, so a set-point step does not kick the output, and
    ``dy_f/dt = (y - y_f) / Tf`` needs no derivative of the right-hand side.

    Anti-windup is back-calculation. While the applied output differs from
    the law's, held at a limit or throttled by the vessel::

        dI/dt = e + Ti / (Kc * Tt) * (u_applied - u)

    pulls the integral back until the law asks for what is applied, with the
    tracking time constant ``Tt`` (``Ti`` by default).

    The loop stores no tuning. The controller that owns it passes the gain
    and the times on every call, so they may follow the vessel, such as a
    residence time or a heat-transfer time constant.

    Parameters
    ----------
    name : str
        Prefix of the state names.
    action : {'direct', 'reverse'}, optional
        Sign ``s`` of the loop. Default 'reverse'.
    integral : bool, optional
        Integral action, and its state. Default True.
    derivative : bool, optional
        Derivative action on a filtered measurement, and the filter's state.
        Default False.
    units : str, optional
        Units of the measurement ``y``, for the states' metadata: the
        integral is in ``(units) s``, the filtered measurement in ``units``.

    Attributes
    ----------
    sign : float
        ``s``: 1.0 for direct action, -1.0 for reverse [-].
    integral_key, filtered_key : StateKey or None
        Keys of the loop's solver states; None for an action it does not
        have.
    solver_states : tuple of StateVariable
        Templates of the loop's solver states, the integral first, built
        once.
    DERIVATIVE_FILTER_FRACTION : float
        ``Tf / Td`` [-] that the controllers use when no filter time is
        given.

    Raises
    ------
    PharmaPyValueError
        If ``action`` is neither 'direct' nor 'reverse'.
    """

    # Tf / Td when no filter time is given. A design choice: the filter is
    # ten times faster than the derivative it serves, so it hardly delays
    # the derivative on its own time scale, and it caps the derivative's
    # gain on fast noise at Kc Td / Tf = 10 Kc.
    DERIVATIVE_FILTER_FRACTION = 0.1  # [-]

    def __init__(self, name, action="reverse", integral=True,
                 derivative=False, units=""):

        if action not in ("direct", "reverse"):
            raise PharmaPyValueError(
                f"action must be 'direct' or 'reverse', not {action!r}.")

        self.name = name
        self.sign = 1.0 if action == "direct" else -1.0  # [-]
        self.units = units

        self.integral_key = StateKey(f"{name}_integral") if integral else None
        self.filtered_key = (StateKey(f"{name}_filtered") if derivative
                             else None)

        # Built once: the vessel asks for the controller's states, and their
        # keys, whenever it lays out or checks its states.
        states = []

        if integral:
            states.append(StateVariable(
                name=self.integral_key.name, dim=1,
                units=f"({units}) s", state_type="diff",
                limit_negative_inventory=False))

        if derivative:
            states.append(StateVariable(
                name=self.filtered_key.name, dim=1, units=units,
                state_type="diff", limit_negative_inventory=False))

        self.solver_states = tuple(states)

    def error(self, setpoint, measurement):
        """
        Return the loop's error ``e = s * (y - y_set)``.

        Parameters
        ----------
        setpoint, measurement : float
            ``y_set`` and ``y``, in the measurement's units.

        Returns
        -------
        float
            In the measurement's units: positive where the output must rise.
        """
        return self.sign * (measurement - setpoint)

    def law(self, completed_state, setpoint, measurement, gain,
            integral_time=None, derivative_time=None, filter_time=None,
            bias=0.0):
        """
        Return the output the law asks for, before any limit.

        Parameters
        ----------
        completed_state : dict
            States of the point keyed by ``StateKey``, the loop's own among
            them: the integral [(measurement units) s] and the filtered
            measurement [measurement units].
        setpoint, measurement : float
            ``y_set`` and ``y``, in the measurement's units.
        gain : float
            ``Kc``, in output units per measurement unit.
        integral_time : float, optional
            ``Ti`` [s]; read only with integral action.
        derivative_time : float, optional
            ``Td`` [s]; read only with derivative action.
        filter_time : float, optional
            ``Tf`` [s]; read only with derivative action.
        bias : float, optional
            Output at zero action, in output units. Default 0.

        Returns
        -------
        float
            ``bias + Kc * (e + I / Ti + Td * s * (y - y_f) / Tf)``, in output
            units.

        Notes
        -----
        The memory is read from ``completed_state`` only, so the law
        follows the point being evaluated, as a compiled right-hand side
        does too.
        """
        action = self.error(setpoint, measurement)

        if self.integral_key is not None:
            action = action + completed_state[self.integral_key] / integral_time

        if self.filtered_key is not None:
            slope = ((measurement - completed_state[self.filtered_key])
                     / filter_time)  # [measurement units/s]
            action = action + derivative_time * self.sign * slope

        return bias + gain * action

    def rates(self, completed_state, setpoint, measurement, law, applied,
              gain, integral_time=None, filter_time=None, tracking_time=None):
        """
        Return the rates of the loop's solver states.

        Parameters
        ----------
        completed_state : dict
            States of the point keyed by ``StateKey``, the loop's own among
            them.
        setpoint, measurement : float
            ``y_set`` and ``y``, in the measurement's units.
        law : float
            The output the law asked for (``law``), in output units.
        applied : float
            The output applied after limits, floors and throttling, in output
            units.
        gain : float
            ``Kc``, in output units per measurement unit.
        integral_time : float, optional
            ``Ti`` [s]; read only with integral action.
        filter_time : float, optional
            ``Tf`` [s]; read only with derivative action.
        tracking_time : float, optional
            ``Tt`` [s] of the back-calculation; ``Ti`` when None.

        Returns
        -------
        dict
            ``{StateKey: rate}``: the integral's
            ``e + Ti / (Kc * Tt) * (applied - law)`` [measurement units] and
            the filter's ``(y - y_f) / Tf`` [measurement units/s].
        """
        rates = {}

        if self.integral_key is not None:
            tracking = (integral_time if tracking_time is None
                        else tracking_time)  # [s]

            rates[self.integral_key] = (
                self.error(setpoint, measurement)
                + integral_time / (gain * tracking) * (applied - law))

        if self.filtered_key is not None:
            rates[self.filtered_key] = (
                (measurement - completed_state[self.filtered_key])
                / filter_time)

        return rates

    def initial_filtered(self, measurement):
        """
        Return the filter's starting value: the measurement itself.

        Parameters
        ----------
        measurement : float
            ``y`` [measurement units].

        Returns
        -------
        float
            ``y``, so the derivative starts at zero and does not kick
            [measurement units].
        """
        return measurement


class PIDContinuousVesselVolume(DefaultContinuousVesselVolume):
    """
    Hold the vessel volume with a PI(D) loop on the outlet.

    The outlet asks for::

        F_out = F_in + Kc * (e + I / Ti + Td * dV_f/dt),   e = V - V_target

    then the same C1 no-backflow floor as ``DefaultContinuousVesselVolume``,
    whose proportional law this extends. The proportional law leaves an
    offset whenever the outflow has to differ from the inflow at steady
    state, as for a reacting liquid that densifies or a crystallizer whose
    slurry carries solid out: the volume settles ``(F_out - F_in) / Kc``
    away from its target. The integral removes the offset, so the volume is
    held at its target, and ``Kc * I / Ti`` carries ``F_out - F_in``.

    The integral and, with derivative action, the filtered volume are solver
    states of the vessel (``level_integral`` [m**3 s] and
    ``level_filtered`` [m**3]; see ``Controller.solver_states``). Their
    attributes of the same names give the first solve its starting values.

    Parameters
    ----------
    target_volume : float, optional
        Volume to hold [m**3]. Defaults to the vessel's volume at the first
        evaluation.
    tau, K : float, optional
        As in ``DefaultContinuousVesselVolume``: ``Kc`` [1/s] is ``K``, or
        ``1 / tau`` with ``tau`` [s] a hundredth of a residence time by
        default.
    integral_time : float, optional
        ``Ti`` [s]. Defaults to ``4 / Kc``, which damps the level
        critically: the level is an integrating process, so the error obeys
        ``e'' + Kc e' + (Kc / Ti) e = 0``, whose roots are equal at
        ``Ti = 4 / Kc``.
    derivative_time : float, optional
        ``Td`` [s]. None (the default) for a PI loop, which then has no
        filtered volume.
    filter_time : float, optional
        ``Tf`` [s] of the filter on the volume the derivative reads.
        Defaults to ``PIDLoop.DERIVATIVE_FILTER_FRACTION * Td``.
    tracking_time : float, optional
        ``Tt`` [s] of the back-calculation anti-windup. Defaults to ``Ti``.
    abs_tol : float or dict, optional
        Absolute tolerance of the loop's states, as ``Controller`` takes it:
        for example ``{'level_integral': 1e-9}`` [m**3 s]. Default None, the
        solver's.

    Notes
    -----
    The law reads its states from the ``completed_state`` it is given, never
    from the attributes. ``reset()`` of the vessel returns them to the
    values the first solve started from. Like ``target_volume``, a filtered
    volume the controller took from the vessel at its first evaluation is
    kept by ``reset()``.
    """

    def __init__(
        self,
        target_volume=None,
        tau=None,
        K=None,
        integral_time=None,
        derivative_time=None,
        filter_time=None,
        tracking_time=None,
        abs_tol=None,
    ):

        super().__init__(target_volume=target_volume, tau=tau, K=K)

        self.abs_tol = abs_tol  # [state units], dict of them, or None

        self.integral_time = integral_time  # [s], or None for 4 / Kc
        self.derivative_time = derivative_time  # [s], or None for none
        self.filter_time = filter_time  # [s], or None for Td / 10
        self.tracking_time = tracking_time  # [s], or None for Ti

        self.level_loop = PIDLoop("level", action="direct",
                                  derivative=derivative_time is not None,
                                  units="m3")

        # Starting values of the loop's solver states (see
        # Controller.initial_solver_state).
        self.level_integral = 0.0  # [m**3 s]
        self.level_filtered = None  # [m**3], the first volume seen if None

    @property
    def solver_states(self):
        """
        Templates of the controller's solver states.

        Returns
        -------
        tuple of StateVariable
            Those of the controller this extends, then the level loop's:
            ``level_integral`` [m**3 s] and, with derivative action,
            ``level_filtered`` [m**3].
        """
        return tuple(super().solver_states) + self.level_loop.solver_states

    def initial_solver_state(self, state_key, unit=None):
        """
        Return the value a solver state of this controller starts from.

        Parameters
        ----------
        state_key : StateKey
            One of ``solver_state_keys``.
        unit : MultiPhaseVessel, optional
            The vessel, whose volume [m**3] starts the filter when
            ``level_filtered`` is None.

        Returns
        -------
        float or None
            ``level_filtered`` [m**3], or the vessel's volume while it is
            None, for the filtered volume; otherwise as
            ``Controller.initial_solver_state``.
        """
        if state_key == self.level_loop.filtered_key:
            # The filter starts at the measurement, so the derivative starts
            # at zero.
            if self.level_filtered is None and unit is not None:
                return unit.Phases.vol  # [m**3]

            return self.level_filtered

        return super().initial_solver_state(state_key, unit)

    def observe(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """
        Take the target volume, and the filter's start, from the vessel.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.observe``.

        Notes
        -----
        At the first evaluation only: ``target_volume`` and, with derivative
        action, ``level_filtered`` take the vessel's volume [m**3] when they
        are None. Neither is cleared by ``reset()``.
        """
        super().observe(time, completed_state, unit, resolved_inlets,
                        resolved_outlets)

        if (self.level_loop.filtered_key is not None
                and self.level_filtered is None):
            self.level_filtered = self.level_loop.initial_filtered(
                unit.Phases.vol)  # [m**3]

    def level_tuning(self, inlet_flow):
        """
        Return the level loop's tuning at a feed flow.

        Parameters
        ----------
        inlet_flow : float
            Volumetric feed into the vessel [m**3/s].

        Returns
        -------
        gain : float
            ``Kc`` [1/s], from ``get_gain``.
        integral_time : float
            ``Ti`` [s]: ``integral_time``, or ``4 / Kc``.
        derivative_time : float or None
            ``Td`` [s].
        filter_time : float or None
            ``Tf`` [s]: ``filter_time``, or
            ``PIDLoop.DERIVATIVE_FILTER_FRACTION * Td`` with derivative
            action.
        """
        gain = self.get_gain(inlet_flow)  # [1/s]
        # Critical damping of e'' + Kc e' + (Kc / Ti) e = 0 (class
        # docstring).
        integral_time = (4.0 / gain if self.integral_time is None
                         else self.integral_time)  # [s]
        derivative_time = self.derivative_time  # [s]
        filter_time = self.filter_time  # [s]

        if derivative_time is not None and filter_time is None:
            filter_time = (PIDLoop.DERIVATIVE_FILTER_FRACTION
                           * derivative_time)  # [s]

        return gain, integral_time, derivative_time, filter_time

    def requested_outlet_flow(self, unit, resolved_inlets=None,
                              completed_state=None):
        """
        The outlet the loop asks for before the no-backflow floor.

        Shared by ``actuate``, the rates and the switching event, so all
        three describe the same law.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Vessel whose volume ``unit.Phases.vol`` [m**3] is held.
        resolved_inlets : StreamConditions, optional
            Inlets resolved for the point; the template streams when None
            (``total_inlet_flow``).
        completed_state : dict
            States of the point keyed by ``StateKey``, the loop's own among
            them. Required.

        Returns
        -------
        float
            ``F_in + Kc * (e + I / Ti + Td * dV_f/dt)`` [m**3/s].

        Raises
        ------
        PharmaPyValueError
            If ``completed_state`` is None: the law has no other source of
            its integral.
        """
        if completed_state is None:
            raise PharmaPyValueError(
                f"{type(self).__name__} reads its integral from the states "
                "of the point; pass them as completed_state.")

        inlet_flow = self.total_inlet_flow(unit, resolved_inlets)  # [m**3/s]

        target = self.target_volume  # [m**3]

        if target is None:
            target = unit.Phases.vol  # [m**3]

        gain, integral_time, derivative_time, filter_time = (
            self.level_tuning(inlet_flow))

        return self.level_loop.law(
            completed_state, target, unit.Phases.vol, gain, integral_time,
            derivative_time, filter_time, bias=inlet_flow)

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """
        Request the outlet flow that holds the vessel volume.

        Parameters
        ----------
        time : float
            Time [s], unused here.
        completed_state : dict
            States of the point keyed by ``StateKey``, the loop's own among
            them.
        unit : MultiPhaseVessel
            Vessel whose volume [m**3] is held.
        resolved_inlets : StreamConditions, optional
            Inlets resolved for the point. When None, nothing is requested.
        resolved_outlets : StreamConditions, optional
            Unused here.

        Notes
        -----
        Sets the outlet connection's total ``vol_flow`` [m**3/s] to
        ``requested_outlet_flow``, floored at zero by ``soft_floor`` over a
        width of ``floor_width`` times the feed, the feed taken as at least
        machine epsilon, as ``DefaultContinuousVesselVolume.actuate`` does.
        """
        if resolved_inlets is None:
            return

        inlet_flow = self.total_inlet_flow(unit, resolved_inlets)  # [m**3/s]

        if np.is_traced(inlet_flow):
            floor_flow = np.maximum(inlet_flow, eps)  # [m**3/s]
        else:
            floor_flow = max(inlet_flow, eps)  # [m**3/s]

        self.operating_conditions[
            OperatingKey("vol_flow", connection=0, port='outlet')
        ] = self.soft_floor(
            self.requested_outlet_flow(unit, resolved_inlets,
                                       completed_state),
            self.floor_width * floor_flow,
        )

    def get_solver_state_rates(self, time, completed_state, unit,
                               resolved_inlets=None, resolved_outlets=None,
                               operating_conditions=None):
        """
        Return the rates of the level loop's solver states.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets, operating_conditions
            As ``Controller.get_solver_state_rates``. The integral tracks
            the outflow in ``resolved_outlets``, what left after the floor
            and the positivity limiter.

        Returns
        -------
        dict
            Those of the controller this extends, and
            ``{level_integral: dI/dt}`` [m**3] and, with derivative action,
            ``{level_filtered: dV_f/dt}`` [m**3/s] (``PIDLoop.rates``).
        """
        rates = dict(super().get_solver_state_rates(
            time, completed_state, unit, resolved_inlets, resolved_outlets,
            operating_conditions))

        inlet_flow = self.total_inlet_flow(unit, resolved_inlets)  # [m**3/s]
        law = self.requested_outlet_flow(unit, resolved_inlets,
                                         completed_state)  # [m**3/s]
        gain, integral_time, _, filter_time = self.level_tuning(inlet_flow)

        rates.update(self.level_loop.rates(
            completed_state, self.target_volume, unit.Phases.vol, law,
            self.applied_outlet_flow(resolved_outlets, law), gain,
            integral_time, filter_time, self.tracking_time))

        return rates

    @staticmethod
    def applied_outlet_flow(resolved_outlets, law):
        """
        Return the outflow that left, after the floor and the limiter.

        That, not the requested flow, is what the integral must track: an
        outlet held shut by the floor, or throttled to protect an inventory,
        would otherwise wind the integral up.

        Parameters
        ----------
        resolved_outlets : StreamConditions or None
            The outlets of the evaluation, as the vessel discharged them.
        law : float
            The requested flow [m**3/s], returned when there are no outlets
            to read.

        Returns
        -------
        float
            The volumetric flow of every outlet transfer, summed [m**3/s]. A
            transfer whose flow is unset counts as zero.
        """
        if not resolved_outlets:
            return law

        return sum(
            0.0 if transfer.vol_flow is None else transfer.vol_flow
            for connection in resolved_outlets
            for transfer in connection
        )  # [m**3/s]


class PIDTemperatureMixin:
    """
    Track a temperature profile with a PI(D) loop on the jacket.

    The jacket's inlet temperature follows::

        T_jacket = T_set + Kc * (e + I / Ti + Td * dT_f/dt),   e = T_set - T

    clipped to ``jacket_limits``, and is applied as the utility's inlet
    temperature, the operating condition ``unit.UTILITY_TEMPERATURE``
    (``OperatingKey('temp_in', port='utility')``). The set point is the
    bias, so a vessel with no other heat load needs no integral at all.

    Unlike ``TemperatureProfileMixin``, which imposes the profile and
    replaces the energy balance, this keeps the energy balance and acts
    through the jacket. The temperature follows the profile as well as the
    jacket can make it, so the vessel needs a ``Utility`` and must be
    neither isothermal nor adiabatic.

    Default tuning, from the vessel at its first evaluation: the jacket time
    constant ``tau_ht = m cp / (U A)`` [s], with ``m cp`` the total heat
    capacity of the phases [J/K] and ``U A`` the jacket's conductance [W/K];
    ``Ti = tau_ht`` and ``Kc = tau_ht / lambda`` with the closed-loop time
    constant ``lambda = closed_loop_fraction * tau_ht``. That is the
    internal-model-control tuning of a PI loop for a first-order process of
    unit gain (Rivera, Morari and Skogestad, Ind. Eng. Chem. Process Des.
    Dev. 25, 252, 1986): ``Kc = 4`` by default.

    The integral and, with derivative action, the filtered temperature are
    solver states (``temperature_integral`` [K s] and
    ``temperature_filtered`` [K]). ``heat_transfer_time`` is taken at the
    first evaluation and kept, also through ``reset()``: a later change of
    the charge or of the jacket does not move the default ``Ti``.

    Mix this in ahead of the controller it extends, so that its methods run
    first and defer to that controller's.
    """

    # Key of the vessel temperature among the states [K].
    GLOBAL_TEMP = StateKey("global_temp")

    def set_temperature_loop(self, temp_func, gain=None, integral_time=None,
                             derivative_time=None, filter_time=None,
                             tracking_time=None, jacket_limits=(None, None),
                             closed_loop_fraction=0.25):
        """
        Set the temperature loop and its tuning.

        Parameters
        ----------
        temp_func : callable
            The set point, ``temp_func(time) -> K`` with the time [s]. It is
            called through ``np.of_time``, so it may be any Python function
            of the time.
        gain : float, optional
            ``Kc`` [-] (kelvin of jacket per kelvin of error). Defaults to
            ``1 / closed_loop_fraction``.
        integral_time : float, optional
            ``Ti`` [s]. Defaults to ``heat_transfer_time``.
        derivative_time : float, optional
            ``Td`` [s]. None (the default) for a PI loop.
        filter_time : float, optional
            ``Tf`` [s]. Defaults to
            ``PIDLoop.DERIVATIVE_FILTER_FRACTION * Td``.
        tracking_time : float, optional
            ``Tt`` [s] of the back-calculation anti-windup. Defaults to
            ``Ti``.
        jacket_limits : tuple of (float or None), optional
            Lowest and highest jacket inlet temperature [K]; None for no
            limit. Default ``(None, None)``.
        closed_loop_fraction : float, optional
            ``lambda / tau_ht`` [-] of the default gain. Default 0.25: a
            design choice, a closed loop four times faster than the
            vessel's own response to its jacket.

        Raises
        ------
        PharmaPyValueError
            If ``jacket_limits`` is not a pair, its lower limit is above its
            upper, or ``closed_loop_fraction`` is not positive.
        """
        limits = tuple(jacket_limits)

        if len(limits) != 2:
            raise PharmaPyValueError(
                "jacket_limits must be a pair (lowest, highest) [K], each "
                f"a number or None, not {jacket_limits!r}.")

        if (limits[0] is not None and limits[1] is not None
                and limits[0] > limits[1]):
            raise PharmaPyValueError(
                f"jacket_limits {jacket_limits!r} [K] has its lower limit "
                "above its upper.")

        if not closed_loop_fraction > 0:
            raise PharmaPyValueError(
                "closed_loop_fraction must be positive, not "
                f"{closed_loop_fraction!r}.")

        self.temp_func = temp_func
        self.temperature_gain = gain  # [-], or None for the default
        self.temperature_integral_time = integral_time  # [s], or None
        self.temperature_derivative_time = derivative_time  # [s], or None
        self.temperature_filter_time = filter_time  # [s], or None
        self.temperature_tracking_time = tracking_time  # [s], or None
        self.jacket_limits = limits  # [K], [K]
        self.closed_loop_fraction = closed_loop_fraction  # [-]

        self.temperature_loop = PIDLoop(
            "temperature", action="reverse",
            derivative=derivative_time is not None, units="K")

        # Starting values of the loop's solver states.
        self.temperature_integral = 0.0  # [K s]
        self.temperature_filtered = None  # [K], the first measurement if None
        # m cp / (U A), taken at the first evaluation.
        self.heat_transfer_time = None  # [s]

    @property
    def solver_states(self):
        """
        Templates of the controller's solver states.

        Returns
        -------
        tuple of StateVariable
            Those of the controller this extends, then the temperature
            loop's: ``temperature_integral`` [K s] and, with derivative
            action, ``temperature_filtered`` [K].
        """
        return (tuple(super().solver_states)
                + self.temperature_loop.solver_states)

    def initial_solver_state(self, state_key, unit=None):
        """
        Return the value a solver state of this controller starts from.

        Parameters
        ----------
        state_key : StateKey
            One of ``solver_state_keys``.
        unit : MultiPhaseVessel, optional
            The vessel, whose heat-transfer temperature [K] starts the filter
            while ``temperature_filtered`` is None.

        Returns
        -------
        float or None
            ``temperature_filtered`` [K], or the vessel's temperature while
            it is None, for the filtered temperature; otherwise as the
            controller this extends gives it.
        """
        if state_key == self.temperature_loop.filtered_key:
            if self.temperature_filtered is None and unit is not None:
                return unit.get_heat_transfer_temperature()  # [K]

            return self.temperature_filtered

        return super().initial_solver_state(state_key, unit)

    def observe(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """
        Take the jacket time constant, and the filter's start, from the
        vessel.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.observe``.

        Raises
        ------
        PharmaPyValueError
            If the vessel has no ``Utility`` or no utility energy balance
            (isothermal, adiabatic, or with its temperature imposed).

        Notes
        -----
        At the first evaluation only: ``heat_transfer_time`` [s] becomes
        ``Phases.get_total_heat_capacity() / (u_ht * A)``, with the heat
        capacity [J/K], the overall coefficient [W/(m**2 K)] and the
        heat-transfer area [m**2] of that point, and, with derivative
        action, ``temperature_filtered`` takes the measured temperature
        [K]. Neither is cleared by ``reset()``.
        """
        super().observe(time, completed_state, unit, resolved_inlets,
                        resolved_outlets)

        if self.heat_transfer_time is None:

            if unit.Utility is None or not unit.has_utility_balance:
                raise PharmaPyValueError(
                    f"{type(self).__name__} acts through the jacket, so the "
                    "vessel needs a Utility and an energy balance (not "
                    "isothermal, not adiabatic).")

            heat_capacity = unit.Phases.get_total_heat_capacity()  # [J/K]
            conductance = (unit.u_ht
                           * unit.get_heat_transfer_area())  # [W/K]
            self.heat_transfer_time = np.as_float(
                heat_capacity / conductance)  # [s]

        if (self.temperature_loop.filtered_key is not None
                and self.temperature_filtered is None):
            self.temperature_filtered = self.temperature_loop.initial_filtered(
                self.measured_temperature(completed_state, unit))  # [K]

    def temperature_tuning(self):
        """
        Return the temperature loop's tuning.

        Returns
        -------
        gain : float
            ``Kc`` [-]: ``temperature_gain``, or ``1 /
            closed_loop_fraction``.
        integral_time : float
            ``Ti`` [s]: ``temperature_integral_time``, or
            ``heat_transfer_time``.
        derivative_time : float or None
            ``Td`` [s].
        filter_time : float or None
            ``Tf`` [s]: ``temperature_filter_time``, or
            ``PIDLoop.DERIVATIVE_FILTER_FRACTION * Td`` with derivative
            action.
        """
        tau = self.heat_transfer_time  # [s]
        gain = (1.0 / self.closed_loop_fraction
                if self.temperature_gain is None
                else self.temperature_gain)  # [-]
        integral_time = (tau if self.temperature_integral_time is None
                         else self.temperature_integral_time)  # [s]
        derivative_time = self.temperature_derivative_time  # [s]
        filter_time = self.temperature_filter_time  # [s]

        if derivative_time is not None and filter_time is None:
            filter_time = (PIDLoop.DERIVATIVE_FILTER_FRACTION
                           * derivative_time)  # [s]

        return gain, integral_time, derivative_time, filter_time

    @classmethod
    def measured_temperature(cls, completed_state, unit):
        """
        Return the temperature the loop measures.

        Parameters
        ----------
        completed_state : dict
            States of the point keyed by ``StateKey``.
        unit : MultiPhaseVessel
            The vessel.

        Returns
        -------
        float
            The vessel temperature ``global_temp`` [K] of the point, or the
            vessel's heat-transfer temperature [K] when the states have
            none.
        """
        temp = completed_state.get(cls.GLOBAL_TEMP)  # [K]
        return unit.get_heat_transfer_temperature() if temp is None else temp

    def jacket_temperature(self, time, completed_state, unit):
        """
        Return the jacket temperature the law asks for, and the one applied.

        Parameters
        ----------
        time : float
            Time [s].
        completed_state : dict
            States of the point keyed by ``StateKey``, the loop's own among
            them.
        unit : MultiPhaseVessel
            The vessel.

        Returns
        -------
        law : float
            ``T_set + Kc * (e + I / Ti + Td * dT_f/dt)`` [K].
        applied : float
            ``law`` clipped to ``jacket_limits`` [K].
        """
        setpoint = np.of_time(self.temp_func, time)  # [K]
        measurement = self.measured_temperature(completed_state, unit)  # [K]
        gain, integral_time, derivative_time, filter_time = (
            self.temperature_tuning())

        law = self.temperature_loop.law(
            completed_state, setpoint, measurement, gain, integral_time,
            derivative_time, filter_time, bias=setpoint)  # [K]

        low, high = self.jacket_limits  # [K], [K]
        applied = law  # [K]

        if low is not None:
            if np.is_traced(applied):
                applied = np.maximum(applied, low)  # [K]
            else:
                applied = max(applied, low)  # [K]

        if high is not None:
            if np.is_traced(applied):
                applied = np.minimum(applied, high)  # [K]
            else:
                applied = min(applied, high)  # [K]

        return law, applied

    def actuate(self, time, completed_state, unit, resolved_inlets=None,
                resolved_outlets=None):
        """
        Set the jacket inlet temperature, and what the controller this
        extends sets.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets
            As ``Controller.actuate``.

        Notes
        -----
        The jacket temperature [K] is set on the first pass, without
        resolved inlets, with what does not depend on them, as the operating
        condition ``unit.UTILITY_TEMPERATURE``.
        """
        super().actuate(time, completed_state, unit, resolved_inlets,
                        resolved_outlets)

        if resolved_inlets is None:
            _, applied = self.jacket_temperature(time, completed_state, unit)
            self.operating_conditions[unit.UTILITY_TEMPERATURE] = applied

    def get_solver_state_rates(self, time, completed_state, unit,
                               resolved_inlets=None, resolved_outlets=None,
                               operating_conditions=None):
        """
        Return the rates of the temperature loop's solver states.

        Parameters
        ----------
        time, completed_state, unit, resolved_inlets, resolved_outlets, operating_conditions
            As ``Controller.get_solver_state_rates``.

        Returns
        -------
        dict
            Those of the controller this extends, and
            ``{temperature_integral: dI/dt}`` [K] and, with derivative
            action, ``{temperature_filtered: dT_f/dt}`` [K/s]
            (``PIDLoop.rates``). The integral tracks the jacket temperature
            after ``jacket_limits``.
        """
        rates = dict(super().get_solver_state_rates(
            time, completed_state, unit, resolved_inlets, resolved_outlets,
            operating_conditions))

        law, applied = self.jacket_temperature(time, completed_state, unit)
        gain, integral_time, _, filter_time = self.temperature_tuning()

        rates.update(self.temperature_loop.rates(
            completed_state, np.of_time(self.temp_func, time),
            self.measured_temperature(completed_state, unit), law, applied,
            gain, integral_time, filter_time,
            self.temperature_tracking_time))

        return rates


class PIDTemperatureController(PIDTemperatureMixin, Controller):
    """
    Track a temperature profile through the jacket with a PI(D) loop.

    The feedback counterpart of ``SimpleTemperatureController``, which
    imposes the profile on the vessel. See ``PIDTemperatureMixin`` for the
    law and its default tuning; the parameters are those of
    ``PIDTemperatureMixin.set_temperature_loop``.

    Parameters
    ----------
    temp_func : callable
        The set point, ``temp_func(time) -> K`` with the time [s].
    gain, integral_time, derivative_time, filter_time, tracking_time, jacket_limits, closed_loop_fraction : optional
        As ``PIDTemperatureMixin.set_temperature_loop``.
    abs_tol : float or dict, optional
        Absolute tolerance of the loop's states, as ``Controller`` takes it:
        for example ``{'temperature_integral': 1e-4}`` [K s]. Default None,
        the solver's.
    """

    def __init__(self, temp_func, gain=None, integral_time=None,
                 derivative_time=None, filter_time=None, tracking_time=None,
                 jacket_limits=(None, None), closed_loop_fraction=0.25,
                 abs_tol=None):

        super().__init__(abs_tol=abs_tol)

        self.set_temperature_loop(
            temp_func, gain=gain, integral_time=integral_time,
            derivative_time=derivative_time, filter_time=filter_time,
            tracking_time=tracking_time, jacket_limits=jacket_limits,
            closed_loop_fraction=closed_loop_fraction)


class PIDContinuousVesselController(TemperatureProfileMixin,
                                    PIDContinuousVesselVolume):
    """
    ``ContinuousVesselController`` with a PI(D) volume loop.

    Its drop-in counterpart: the temperature is imposed on ``temp_func`` as
    there, which replaces the energy balance and needs no ``Utility``, and
    the volume is held by ``PIDContinuousVesselVolume``, so at its target
    rather than with the proportional loop's offset.

    Parameters
    ----------
    temp_func : callable
        ``temp_func(time) -> K`` with the time [s].
    temp_0 : float, optional
        Seed temperature [K]. Defaults to ``temp_func(0)``.
    target_volume, tau, K, integral_time, derivative_time, filter_time, tracking_time, abs_tol : optional
        The volume loop, as in ``PIDContinuousVesselVolume``.
    """

    def __init__(self, temp_func, temp_0=None, target_volume=None, tau=None,
                 K=None, integral_time=None, derivative_time=None,
                 filter_time=None, tracking_time=None, abs_tol=None):

        super().__init__(
            target_volume=target_volume, tau=tau, K=K,
            integral_time=integral_time, derivative_time=derivative_time,
            filter_time=filter_time, tracking_time=tracking_time,
            abs_tol=abs_tol)

        self.set_temperature_profile(temp_func, temp_0)


class JacketPIDContinuousVesselController(PIDTemperatureMixin,
                                          PIDContinuousVesselVolume):
    """
    PI(D) temperature through the jacket, PI(D) volume through the outlet.

    The feedback version of ``ContinuousVesselController``: one controller
    running two loops, each with its own solver states, the volume loop's
    first. The volume is held at its target, and the temperature follows
    ``temp_func`` through the jacket rather than being imposed, so the
    vessel needs a ``Utility`` and keeps its energy balance.

    Parameters
    ----------
    temp_func : callable
        The temperature set point, ``temp_func(time) -> K`` with the time
        [s].
    target_volume, tau, K, integral_time, derivative_time, filter_time, tracking_time : optional
        The volume loop, as in ``PIDContinuousVesselVolume``.
    temperature : dict, optional
        Keyword arguments of the temperature loop (``gain``,
        ``integral_time``, ``derivative_time``, ``filter_time``,
        ``tracking_time``, ``jacket_limits``, ``closed_loop_fraction``), as
        ``PIDTemperatureMixin.set_temperature_loop`` takes them.
    abs_tol : float or dict, optional
        Absolute tolerance of both loops' states, as ``Controller`` takes
        it. Their sizes differ, so give each its own, for example
        ``{'level_integral': 1e-9, 'temperature_integral': 1e-4}``
        ([m**3 s], [K s]). Default None, the solver's.
    """

    def __init__(self, temp_func, target_volume=None, tau=None, K=None,
                 integral_time=None, derivative_time=None, filter_time=None,
                 tracking_time=None, temperature=None, abs_tol=None):

        super().__init__(
            target_volume=target_volume, tau=tau, K=K,
            integral_time=integral_time, derivative_time=derivative_time,
            filter_time=filter_time, tracking_time=tracking_time,
            abs_tol=abs_tol)

        self.set_temperature_loop(temp_func, **(temperature or {}))


class TankLevelController(Controller):
    """
    Hold a level by switching the outlet fully on or fully off.

    A worked example of the minimal controller: override ``actuate`` and set
    entries in ``self.operating_conditions``. Note the hard switch at the
    target volume is a discontinuity in the right-hand side, so pair it with
    the matching event (see DefaultContinuousVesselVolume.get_events) or
    expect the integrator to hunt for it.
    """

    def __init__(self, target_volume=2.0):
        super().__init__()
        self.target_volume = target_volume

    def actuate(
        self,
        time,
        completed_state,
        unit,
        resolved_inlets=None,
        resolved_outlets=None,
    ):
        """
        Open the outlet at or above the target volume, close it below.

        Parameters
        ----------
        time : float
            Time [s], unused here.
        completed_state : dict
            Solver and derived states keyed by ``StateKey``, unused here.
        unit : MultiPhaseVessel
            Vessel whose volume ``unit.Phases.vol`` [m**3] is compared with
            ``target_volume`` [m**3].
        resolved_inlets : StreamConditions, optional
            Inlets resolved for the current point. When None, nothing is
            requested.
        resolved_outlets : StreamConditions, optional
            Unused here.

        Notes
        -----
        Sets the outlet connection's total ``vol_flow`` [m**3/s] in
        ``operating_conditions`` to the feed's, or to zero. A traced volume
        cannot be compared, so ``np.where`` selects between the two.
        """

        if resolved_inlets is None:
            return

        inlet_flow = sum(
            transfer.stream_phase.vol_flow
            for connection in resolved_inlets
            for transfer in connection
        )

        filling = unit.Phases.vol < self.target_volume

        if np.is_traced(filling):
            outlet_flow = np.where(filling, 0.0, inlet_flow)  # [m**3/s]
        else:
            outlet_flow = 0.0 if filling else inlet_flow  # [m**3/s]

        self.operating_conditions[
            OperatingKey(
                "vol_flow",
                connection=0,
                port="outlet",
            )
        ] = outlet_flow

    def get_events(self, unit):
        """
        Switching surface of the outlet: the volume at its target.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Vessel this controller drives.

        Returns
        -------
        list of StateEvent
            ``tank_level``, whose function returns the volume minus
            ``target_volume`` [m**3]. The outlet switches from no flow to the
            feed's there, so the rates jump: ``continuous_rates`` is False.
        """

        def level_crossing(time, completed_state, unit):
            return np.as_float(unit.Phases.vol) - self.target_volume

        return [
            StateEvent(
                name="tank_level",
                function=level_crossing,
                direction=0,
                terminal=False,
                source=self,
            )
        ]


class ComplexController(Controller):
    """
    Template for a controller that manipulates both ends of a vessel.

    There is only ever one controller per vessel, so anything driving several
    variables does all of it here. The inlet is set on the first pass, when
    ``resolved_inlets`` is still None, and the outlet on the second, once the
    actual inlet is known; ``MultiPhaseVessel.get_operating_conditions``
    merges the two passes.
    """

    def actuate(
        self,
        time,
        completed_state,
        unit,
        resolved_inlets=None,
        resolved_outlets=None,
    ):

        if resolved_inlets is None:
            self.actuate_inlets(time, completed_state, unit)
        else:
            self.actuate_outlets(
                time, completed_state, unit, resolved_inlets,
            )

    def actuate_inlets(self, time, completed_state, unit):
        """Set OperatingKey(..., port='inlet') entries here."""

    def actuate_outlets(self, time, completed_state, unit, resolved_inlets):
        """Set OperatingKey(..., port='outlet') entries here."""
