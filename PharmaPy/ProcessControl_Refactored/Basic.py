"""The controller interface and the basic controllers.

``Controller`` is the base of every controller. The basic ones follow a
temperature profile, hold a vessel's volume by trimming its outlet around
the inlet flow, or switch an outlet fully on or off to hold a level.
"""
from PharmaPy.DataClasses import StateKey, OperatingKey, StateEvent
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
