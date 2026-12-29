"""PI(D) loops on the outlet flow and on the jacket, their memory kept as
solver states.
"""
from PharmaPy.DataClasses import StateKey, StateVariable, OperatingKey
from PharmaPy.Errors import PharmaPyValueError
from PharmaPy import xp as np
from PharmaPy.ProcessControl_Refactored.Basic import (
    eps, Controller, TemperatureProfileMixin, DefaultContinuousVesselVolume)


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
