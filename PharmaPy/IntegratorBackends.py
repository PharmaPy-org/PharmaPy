import importlib.util
from functools import partial
from typing import Optional
import numpy as np
from abc import ABC, abstractmethod
from scipy import integrate
from scipy.integrate import solve_ivp
from PharmaPy._assimulo import (CVode, Explicit_Problem, IDA,
                                Implicit_Problem)
from PharmaPy.Commons import TerminateSimulation
from PharmaPy.Errors import InventoryTrialError
from PharmaPy.DataClasses import *


# CVODE User Guide root-finding tolerance is ~100 * uround * (|t| + |h|);
# Assimulo does not expose the current step size |h|, so 1 s provides a unit floor.
_SUNDIALS_ROOT_TIME_EPS_FACTOR = 100.  # [-]
# Heuristic margin over the defining column's overshoot time so asymmetric
# parallel slopes crossing inside the same root step are treated as coincident.
_COINCIDENT_OVERSHOOT_FACTOR = 4.  # [-]
_DEFAULT_SCIPY_ATOL = 1e-6  # [native state units], scipy.integrate.solve_ivp default atol


# CVode and IDA report signed root crossings through the same callback.
def _event_values(unit, time, states, *solver_args) -> np.ndarray:
    """Evaluate the vessel surfaces for either Assimulo callback signature.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Compiled vessel.
    time : float
        Trial time [s].
    states : ndarray
        Packed state [native units per column].
    *solver_args : tuple
        IDA derivatives [state units/s] if present, then solver switches.

    Returns
    -------
    ndarray
        Surface values in event order [units defined by each event].
    """
    return unit.evaluate_events(time, states)


def _defines_zero_surface(eval_event, time: float, states: np.ndarray, column: int,
                          spacing: float) -> bool:
    """Return True when a state column defines a zero-level switching surface.

    Parameters
    ----------
    eval_event : callable
        Evaluates one scalar event surface as ``eval_event(time, states)``.
    time : float
        Root time [s].
    states : ndarray
        Signed solver vector [native units per component].
    column : int
        Packed inventory column to probe.
    spacing : float
        Representable increment at the column's initial inventory [native units].

    Returns
    -------
    bool
        True if zeroing ``column`` sets the event surface to zero and a
        positive perturbation moves it away from zero, excluding negative
        targets and time-only stops.
    """
    signed = eval_event(time, states)
    probe_zero = states.copy()  # [native state units], probe only
    probe_zero[column] = 0.
    if eval_event(time, probe_zero) != 0.:
        return False
    if signed != 0.:
        return True
    probe_pos = states.copy()  # [native state units], probe only
    probe_pos[column] = max(spacing, np.nextafter(0., 1.))  # [native inventory units]
    return eval_event(time, probe_pos) != 0.


def _joint_zero_columns(eval_event, time: float, states: np.ndarray,
                        candidates: set[int], spacings: dict[int, float]) -> set[int]:
    """Identify columns that jointly define a composite zero-level surface.

    Parameters
    ----------
    eval_event : callable
        Evaluates one scalar event surface as ``eval_event(time, states)``.
    time : float
        Root time [s].
    states : ndarray
        Signed solver vector [native units per component].
    candidates : set of int
        Packed inventory columns eligible as part of the root cluster.
    spacings : dict of int to float
        Representable increment at each column's initial inventory [native units].

    Returns
    -------
    set of int
        Minimal subset of ``candidates`` whose simultaneous zeroing sets the
        surface to zero and whose individual positive perturbations move it
        away from zero; empty if the surface is not a joint zero surface.
    """
    if not candidates:
        return set()
    probe_zero = states.copy()  # [native state units], probe only
    for col in candidates:
        probe_zero[col] = 0.
    if eval_event(time, probe_zero) != 0.:
        return set()
    active = set()
    for col in candidates:
        probe_pos = probe_zero.copy()  # [native state units], probe only
        probe_pos[col] = max(spacings[col], np.nextafter(0., 1.))  # [native inventory units]
        if eval_event(time, probe_pos) != 0.:
            active.add(col)
    if not active:
        return set()
    verify_zero = states.copy()  # [native state units], probe only
    for col in active:
        verify_zero[col] = 0.
    if eval_event(time, verify_zero) != 0.:
        return set()
    return active


def _boundary_rates(unit, time: float, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate balance rates at clamped physical states without mutating trial flags.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Compiled vessel.
    time : float
        Evaluation time [s].
    states : ndarray
        Signed solver vector [native units per component].

    Returns
    -------
    tuple of ndarray
        Physical rates [native state units/s] and active roundoff vector
        [native inventory units/s] evaluated at non-negative inventories.
    """
    backend = unit.integrator
    saved_trial = getattr(backend, '_trial_deficits', None)
    saved_roundoff = getattr(unit, '_material_rate_roundoff', None)
    physical = _boundary_values(unit, states)  # [native state units]
    backend._trial_deficits = {}
    try:
        rates = np.array(unit.unit_model(time=time, states=physical), dtype=float, copy=True)
        raw_roundoff = getattr(unit, '_material_rate_roundoff', None)
        roundoff = None if raw_roundoff is None else np.array(raw_roundoff, dtype=float, copy=True)
    finally:
        backend._trial_deficits = saved_trial
        unit._material_rate_roundoff = saved_roundoff
        unpacked = unit.solver_state_collection.unpack(states)
        unit.update_phases_from_state(unit.complete_state(unpacked, time))
    return rates, roundoff


def _handle_crossings(unit, solver, event_info) -> None:
    """Dispatch only roots crossing in the requested direction.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Vessel owning the event definitions.
    solver : CVode or IDA
        Solver located at the root time [s].
    event_info : tuple
        State crossing signs [-] and time-event flag.

    Raises
    ------
    TerminateSimulation
        A matching event stops the integration.
    RuntimeError
        A negative CVode or IDA residual does not belong to a terminal zero.
    """
    events = unit.compiled_events
    triggered = [i for i, sign in enumerate(event_info[0])
                 if sign and events[i].direction in (0, sign)]
    if triggered and unit.handle_event(solver.t, triggered):
        pending = getattr(unit.integrator, '_stop_columns', None)
        if pending:
            backend = unit.integrator
            initial = getattr(backend, '_initial_states', solver.y)  # [native state units]
            stop_atol = getattr(backend, '_stop_atol', None)
            terminal_indices = [i for i in triggered if events[i].terminal]
            # Consider negative deficit columns and near-zero columns that may
            # define a triggered terminal surface at exact zero or tiny positive residual.
            candidates = set(pending)
            if stop_atol is not None:
                for key in unit.solver_state_collection.material_slices:
                    part = unit.solver_state_collection.slices[key]
                    if not unit.solver_state_collection.states[key].limit_negative_inventory:
                        continue
                    for col in range(part.start, part.stop):
                        if -stop_atol[col] <= solver.y[col] <= max(float(stop_atol[col]), np.spacing(1.)):
                            candidates.add(col)

            def _single_event(event_index):
                """Bind evaluation of one compiled switching surface."""
                def _eval(t, y):
                    """Evaluate the bound event surface at ``t`` [s] and ``y`` [native units]."""
                    return unit.evaluate_events(t, y)[event_index]
                return _eval

            try:
                spacings = {col: np.spacing(abs(initial[col])) for col in candidates}  # [native inventory units]
                defining = set()
                for col in candidates:
                    if any(_defines_zero_surface(_single_event(i), solver.t, solver.y, col, spacings[col])
                           for i in terminal_indices):
                        defining.add(col)
                from_joint = False
                if not defining and candidates:
                    for i in terminal_indices:
                        defining.update(_joint_zero_columns(
                            _single_event(i), solver.t, solver.y, candidates, spacings,
                        ))
                    from_joint = bool(defining)
                if not defining:
                    raise RuntimeError("Inventory depletion outside the terminal surface")
                unmatched = pending - defining
                joint_pending = defining & pending if from_joint else set()
                if unmatched or joint_pending:
                    rates, _ = _boundary_rates(unit, solver.t, solver.y)
                    root_time_s = _SUNDIALS_ROOT_TIME_EPS_FACTOR * np.finfo(float).eps * (1. + abs(solver.t))  # [s]
                    # Composite roots must exhaust every participating column within root-time roundoff.
                    for col in joint_pending:
                        if abs(solver.y[col]) > max(spacings[col], abs(rates[col]) * root_time_s):
                            raise RuntimeError("Inventory depletion outside the terminal surface")
                    if unmatched:
                        overshoot_s = max(
                            (abs(solver.y[c] / rates[c]) for c in defining if rates[c] < 0.),
                            default=0.,
                        )  # [s]
                        window_s = max(root_time_s, _COINCIDENT_OVERSHOOT_FACTOR * overshoot_s)  # [s]
                        for col in unmatched:
                            spacing = np.spacing(abs(initial[col]))  # [native inventory units]
                            if abs(solver.y[col]) > max(spacing, abs(rates[col]) * window_s):
                                raise RuntimeError("Inventory depletion outside the terminal surface")
            finally:
                # Restore phases and the event cache after probing the surface.
                unit.evaluate_events(solver.t, solver.y)
            pending.clear()
        raise TerminateSimulation


def attach_assimulo_events(problem, unit, implicit: bool = False) -> None:
    """Attach direction-aware vessel events to a native Assimulo problem.

    Parameters
    ----------
    problem : Explicit_Problem or Implicit_Problem
        Problem receiving the root and event callbacks.
    unit : MultiPhaseVessel
        Vessel supplying the switching surfaces.
    implicit : bool, optional
        Retained for compatibility. Both signatures use the same state vector.
    """
    problem.state_events = partial(_event_values, unit)
    problem.handle_event = partial(_handle_crossings, unit)


class IntegratorBackend(ABC):

    def __init__(self):
        self._compiled = False

        # Neutral linear-solver request, set by the unit operation.
        self.linear_solver = None

        # Step cap [s] the unit asks for; the caller's own maxh wins.
        self.max_step_request = None

    # Backends that cannot integrate a differential-algebraic system set
    # this False, and refuse at compile time rather than silently treating a
    # residual row as a derivative.
    supports_algebraic = False

    def check_algebraic_support(self, unit):
        """
        Every backend accepts a residual-carrying state vector; only some can
        solve one.

        A unit with no algebraic states costs nothing here, which is the
        common case. A unit that has them and lands on an ODE-only backend is
        refused outright: CVode would integrate the residual rows as if they
        were derivatives and return numbers that look plausible and are
        wrong.
        """

        if not unit.has_algebraic_balance or self.supports_algebraic:
            return

        keys = [
            str(key)
            for key in unit.solver_state_collection.algebraic_keys
        ]

        raise NotImplementedError(
            f"{type(self).__name__} solves ODEs only, but this unit declares "
            f"algebraic state(s) {keys}. Use AssimuloDAEBackend, or "
            "DiffeqpyBackend, which handles them through a mass matrix."
        )

    def set_linear_solver(self, kind):
        """
        Ask for a class of linear solver by neutral name.

        Unit operations know the shape of their own Jacobian but should not
        know which integrator they were handed. Each backend translates the
        request into its own vocabulary, and a backend with no such choice
        keeps its default.

        Parameters
        ----------
        kind : str
            ``"dense"``, ``"krylov"`` or ``"sparse"``. A name the backend
            does not map is recorded and otherwise ignored.

        Notes
        -----
        The choice can change the answer, not only the cost. When a long
        step crosses a sharp onset, such as nucleation in a crystallizer,
        CVode's unpreconditioned Krylov solver settles on a wrong trajectory
        far more often than the dense solver, which is why crystallizers ask
        for ``"dense"``. On the case-study crystallizer a 10 s step cap
        removed the error for both.
        """

        self.linear_solver = kind

    def request_max_step(self, max_step):
        """
        Ask for a step cap that holds unless the caller's options set one.

        A unit knows when its own dynamics need a cap -- a crystallizer at
        nucleation onset -- but an explicit ``maxh`` in the backend's options
        is the caller's decision and always wins.

        Parameters
        ----------
        max_step : float
            Longest integrator step [s].

        Notes
        -----
        The CVode and IDA backends apply the request. The SciPy backend
        records it and keeps its own behaviour: on the case-study
        crystallizers LSODA gave the same answers with and without a 10 s
        cap, and BDF stalled or failed at nucleation onset in five of twelve
        cases with the cap against one without (team-update rerun, 14 Oct
        2026).
        """

        self.max_step_request = float(max_step)

    @staticmethod
    def declared_absolute_tolerances(unit, default):
        """Per-state absolute tolerances the unit declares, or None.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled unit. A unit without ``solver_absolute_tolerances``
            declares none.
        default : float or array-like
            Tolerance the backend would otherwise apply, in each state's
            units.

        Returns
        -------
        numpy.ndarray or None
            One tolerance per solver state, or None when the unit declares
            none and the backend should keep its own setting.
        """
        declare = getattr(unit, 'solver_absolute_tolerances', None)
        return None if declare is None else declare(default)

    @abstractmethod
    def compile_integrator(
        self,
        unit,
        eval_sens=False,
        jac_v_prod=False,
        options=None,
        verbose=True,
        any_event=True,
    ):
        pass

    @abstractmethod
    def solve(
        self,
        unit,
        runtime=None,
        time_grid=None,
        eval_sens=False,
        jac_v_prod=False,
        verbose=True,
        options=None,
        any_event=True,
    ):
        pass

    def fast_solve(
        self,
        unit,
        runtime=None,
        time_grid=None,
        verbose=True,
    ):
        """
        Optional optimization for already-compiled integrators.
        Default implementation simply calls solve().
        """
        return self.solve(
            unit,
            runtime=runtime,
            time_grid=time_grid,
            verbose=verbose,
        )
    

class _AssimuloOptions:
    """Option handling shared by the CVode and IDA backends.

    The caller's options are merged over ``DEFAULT_OPTIONS`` instead of
    replacing them, so a caller who sets only ``rtol`` keeps the default step
    cap; a unit's ``request_max_step`` sits between the two.
    """

    # The 1 s cap these backends have always applied by default. Until
    # 15 Oct 2026 any options the caller passed replaced it outright, and a
    # crystallizer left with no cap went hundreds of % wrong without a
    # warning (team-update rerun, 14 Oct 2026).
    DEFAULT_OPTIONS = {'maxh': 1.0}  # [s]
    supports_trial_recovery = True  # CVode and IDA accept recoverable callback errors.

    def solver_options(self, call_options=None):
        """Solver attributes to set, lowest precedence first.

        Parameters
        ----------
        call_options : dict, optional
            Options passed to ``compile_integrator`` for this compilation.

        Returns
        -------
        dict
            ``DEFAULT_OPTIONS``, then the unit's step-cap request as
            ``maxh`` [s], then ``call_options``, then the constructor's
            ``options``, each overriding the last.
        """

        merged = dict(self.DEFAULT_OPTIONS)

        if self.max_step_request is not None:
            merged['maxh'] = self.max_step_request  # [s]

        merged.update(call_options or {})
        merged.update(self.options)

        return merged

    def request_max_step(self, max_step):
        """Record a unit's step cap and apply it to a compiled solver.

        Parameters
        ----------
        max_step : float
            Longest integrator step [s].

        Notes
        -----
        Called from the unit's ``configure_solver``, after the solver has
        been built, so the cap goes straight onto it unless the caller's
        options set ``maxh``.
        """

        super().request_max_step(max_step)

        if self._solver is not None and 'maxh' not in self._caller_options:
            self._solver.maxh = self.max_step_request  # [s]


def _check_cvode_step(unit, solver) -> bool:
    """Reject accepted overdrafts even between requested output times.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Owner of the constrained material columns and terminal events.
    solver : CVode or IDA
        Accepted time [s] and signed states [native units per component].

    Returns
    -------
    bool
        False leaves event detection and restarting to CVode or IDA.

    Raises
    ------
    RuntimeError
        An accepted step overdraws a consuming inventory.
    """
    backend = unit.integrator
    if backend._stop_columns:
        raise RuntimeError("Inventory depletion before the terminal event")
    checked_rates = None
    group_slices = dict(unit._positivity_groups)
    for key, mask in backend._trial_deficits.items():
        part = unit.solver_state_collection.slices[key]
        group_slice = group_slices.get(key)
        for column in part.start + np.flatnonzero(mask):
            if solver.y[column] >= 0.:
                continue
            # step_events runs just before handle_event. Only a confirmed
            # terminal root may own a negative residual within the user budget.
            if solver.y[column] < -backend._stop_atol[column]:
                raise RuntimeError(f"Inventory depletion during integration for {key}")
            # Distinguish genuine empty-pool consumption from signed-state
            # coupling noise (for example A -> B -> C with an inert event).
            if checked_rates is None:
                checked_rates = _boundary_rates(unit, solver.t, solver.y)
            phys_rates, roundoff = checked_rates
            if roundoff is None or group_slice is None:
                tol_rate = 0.  # [native inventory units/s]
            else:
                mat_col = group_slice.start + (column - part.start)
                tol_rate = float(roundoff[mat_col])  # [native inventory units/s]
            if phys_rates[column] < -tol_rate:
                backend._stop_columns.add(column)
    return False


def _simulate_cvode(unit, end, grid, implicit: bool = False):
    """Allow CVode or IDA to bracket terminal roots with signed trial states.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Compiled native vessel.
    end : float
        Final time [s].
    grid : array_like or None
        Requested report times [s].
    implicit : bool, optional
        When True, discard IDA's returned derivative array and return ``(t, y)``.

    Returns
    -------
    tuple
        Time [s] and signed state history [native units per component].

    Raises
    ------
    RuntimeError
        An overdraft was accepted without a corresponding terminal zero.
    """
    backend = unit.integrator
    solver = backend._solver
    def _run():
        """Execute Assimulo simulation and drop derivative outputs for IDA."""
        out = solver.simulate(end, ncp_list=grid)
        return (out[0], out[1]) if implicit else out

    if not any(event.terminal for event in unit.compiled_events):
        return _run()

    backend._trial_deficits = {}
    backend._stop_columns = set()
    try:
        times, states = _run()
        if backend._stop_columns:
            raise RuntimeError("Inventory depletion without a terminal zero")
        # Requested rows may be interpolated between accepted steps.
        for key, mask in backend._trial_deficits.items():
            part = unit.solver_state_collection.slices[key]
            tol_slice = backend._stop_atol[part][mask]
            if np.any(states[:-1, part][:, mask] < -tol_slice):
                raise RuntimeError(f"Inventory depletion between steps for {key}")
        return times, states
    finally:
        backend._trial_deficits = None
        backend._stop_columns.clear()


def _needs_boundary_clamp(unit, states: np.ndarray, rates: np.ndarray) -> bool:
    """Return True when signed rates fail to restore a negative inventory.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Compiled vessel defining constrained inventories and rate roundoff.
    states : ndarray
        Signed solver vector [native state units].
    rates : ndarray
        Rates evaluated at ``states`` [native state units/s].

    Returns
    -------
    bool
        True if any constrained state is strictly negative and still being
        consumed beyond arithmetic roundoff (for example quadratic decay
        ``-m**2`` evaluated at ``m = -1``), or if any rate is nonfinite.
    """
    if not np.all(np.isfinite(rates)):
        return True
    roundoff = getattr(unit, '_material_rate_roundoff', None)
    if roundoff is None:
        return False
    collection = unit.solver_state_collection
    for key, state_slice in unit._positivity_groups:
        part = collection.slices[key]
        if np.any((states[part] < 0.) & (rates[part] < -roundoff[state_slice])):
            return True
    return False


def _eval_signed_or_boundary(unit, backend, time: float, states: np.ndarray,
                             eval_rates=None) -> np.ndarray:
    """Evaluate signed rates first, clamping only on domain or consuming failure.

    Preserves restoring linear decay (e.g. ``-k * m``) when an adaptive solver
    samples a small negative state alongside an unrelated terminal event, while
    still clamping nonfinite or non-restoring negative trials (e.g. ``-m**2``
    at ``m = -1`` or ``m**0.5`` at ``m < 0``).

    Parameters
    ----------
    unit : MultiPhaseVessel
        Native unit supplying its reusable derivative buffer.
    backend : IntegratorBackend
        Backend owning ``_trial_deficits``.
    time : float
        Simulation time [s].
    states : ndarray
        Signed solver vector [native state units].
    eval_rates : callable, optional
        Rate evaluator ``eval_rates(time, states)``; defaults to
        ``unit.unit_model``.

    Returns
    -------
    ndarray
        Independent derivative array [state units/s].

    Raises
    ------
    RuntimeError
        The unit returns the wrong number of rates or fails without clampable
        negative inventory states.
    """
    if eval_rates is None:
        def eval_rates(t_eval, y_eval):
            """Evaluate the native unit model at ``t_eval`` [s] and ``y_eval`` [native units]."""
            return unit.unit_model(time=t_eval, states=y_eval)

    if getattr(backend, '_trial_deficits', None) is None:
        try:
            rates = eval_rates(time, states)  # [native units/s]
        except InventoryTrialError:
            clamped = _boundary_values(unit, states)  # [native units]
            if clamped is states:
                raise
            rates, roundoff = _boundary_rates(unit, time, states)
            for key, material in unit._positivity_groups:
                part = unit.solver_state_collection.slices[key]
                tol_rate = 0. if roundoff is None else roundoff[material]  # [native inventory units/s]
                if np.any((clamped[part] == 0.) & (rates[part] < -tol_rate)):
                    raise
    else:
        try:
            rates = eval_rates(time, states)  # [native units/s]
            clamp = _needs_boundary_clamp(unit, states, np.asarray(rates, dtype=float))
        except (InventoryTrialError, ValueError, ZeroDivisionError, FloatingPointError):
            clamped = _boundary_values(unit, states)  # [native units]
            if clamped is states:
                raise
            for key, _ in unit._positivity_groups:
                part = unit.solver_state_collection.slices[key]
                neg = states[part] < 0.
                if np.any(neg):
                    backend._trial_deficits[key] = backend._trial_deficits.get(key, False) | neg
            rates = eval_rates(time, clamped)  # [native units/s]
        else:
            if clamp:
                clamped = _boundary_values(unit, states)  # [native units]
                if clamped is not states:
                    rates = eval_rates(time, clamped)  # [native units/s]
    if len(rates) != len(states):
        raise RuntimeError(f"Model returned {len(rates)} values for {len(states)} states.")
    return np.array(rates, dtype=float, copy=True)


def _assimulo_rates(time, states, sw=None, *, backend, unit):
    """Evaluate coupled rates without modifying CVode's signed trial vector.

    Parameters
    ----------
    time : float
        Simulation time [s].
    states : ndarray
        Packed states [native state units].
    sw : object, optional
        Native event switches, unused by this autonomous wrapper.
    backend : AssimuloBackend
        Owner of the terminal event checks.
    unit : MultiPhaseVessel
        Native unit supplying its reusable derivative buffer.

    Returns
    -------
    ndarray
        Independent derivative array [state units/s].

    Raises
    ------
    RuntimeError
        The unit returns the wrong number of rates or consumes an empty pool.
    """
    return _eval_signed_or_boundary(unit, backend, time, states)


class AssimuloBackend(_AssimuloOptions, IntegratorBackend):

    # Neutral name -> Assimulo/Sundials linear solver
    LINEAR_SOLVERS = {
        "krylov": "SPGMR",
        "dense": "DENSE",
        "sparse": "SPARSE",
    }

    def __init__(self, options=None):
        """CVode (Assimulo) backend for ODE units.

        Parameters
        ----------
        options : dict, optional
            CVode solver attributes, such as ``maxh`` [s], ``rtol`` [-] or
            ``atol``. Merged over ``DEFAULT_OPTIONS`` and copied, so later
            changes to the caller's dict do not leak in.
        """

        super().__init__()

        self._problem = None
        self._solver = None
        self.options = dict(options) if options else {}
        self._caller_options = dict(self.options)
        self.state_event_list = []

        self.eval_sens = False
        self.jac_v_prod = False

    def set_linear_solver(self, kind):

        super().set_linear_solver(kind)

        name = self.LINEAR_SOLVERS.get(kind)

        if name is not None and self._solver is not None:
            self._solver.linear_solver = name

    def compile_integrator(
            self,
            unit,
            eval_sens=False,
            jac_v_prod=False,
            options=None,
            verbose=True,
            any_event=True,
    ):

        self.eval_sens = eval_sens
        self.jac_v_prod = jac_v_prod

        unit.reset()

        states_init = unit.create_solver_init_states()
        unit.save_initial_solver_state(states_init,unit.elapsed_time)
        
        self.check_algebraic_support(unit)

        self.set_ode_problem(unit,states_init)

        solver = CVode(self._problem)

        solver.iter = "Newton"
        solver.discr = "BDF"

        # options is flagged for deprecation; it still outranks the defaults.
        self._caller_options = {**(options or {}), **self.options}

        for name, val in self.solver_options(options).items():

            setattr(solver, name, val)

            if name == "time_limit":
                solver.report_continuously = True

        # States that declare their own absolute tolerance get it, unless the
        # caller set atol, which then applies to every state as passed.
        if 'atol' not in (options or {}) and 'atol' not in (self.options or {}):
            atol = self.declared_absolute_tolerances(unit, solver.atol)

            if atol is not None:
                solver.atol = atol

        if eval_sens:

            solver.sensmethod = "SIMULTANEOUS"
            solver.suppress_sens = False
            solver.report_continuously = True

        if not verbose:
            solver.verbosity = 50


        self._solver = solver
        unit.configure_solver()

        self._compiled = True

        return states_init

    def solve(
            self,
            unit,
            runtime=None,
            time_grid=None,
            eval_sens=False,
            jac_v_prod=False,
            verbose=True,
            options=None,
            any_event=True,
    ):

        if (
            not self._compiled
            or eval_sens != self.eval_sens
            or jac_v_prod != self.jac_v_prod
        ):

            states_init = self.compile_integrator(
                unit,
                eval_sens,
                jac_v_prod,
                options,
                verbose,
                any_event,
            )

            unit.derivatives = self._problem.rhs(
                unit.elapsed_time,
                states_init,
            )

        time, states = self.fast_solve(
            unit,
            runtime=runtime,
            time_grid=time_grid,
            verbose=verbose,
        )

        unit.retrieve_results(time,states)

        return time, states

    def fast_solve(
            self,
            unit,
            runtime=None,
            time_grid=None,
            verbose=True,
    ):
        """Integrate a compiled native unit with terminal inventory checks.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled native unit.
        runtime : float, optional
            Duration [s], taking precedence over time_grid.
        time_grid : array_like, optional
            Report times [s], whose last value sets the endpoint.
        verbose : bool, optional
            Retained native verbosity argument.

        Returns
        -------
        tuple
            Times [s] and unmodified solver states [native state units].

        Raises
        ------
        ValueError
            No endpoint is supplied.
        RuntimeError
            Compilation is missing, empty-pool consumption is infeasible, or
            an accepted step overdraws a consuming inventory.
        """
        if not self._compiled:
            raise RuntimeError("Integrator has not been compiled.")

        states_init = unit.create_solver_init_states()

        if runtime is not None:
            final_time = unit.elapsed_time + runtime
        elif time_grid is not None:
            final_time = time_grid[-1]
        else:
            raise ValueError(
                "Either runtime or time_grid must be supplied."
            )

        self._solver.t = unit.elapsed_time
        self._solver.y = states_init

        self._solver.initialize()

        self._initial_states = states_init.copy()  # [native units per state]
        self._stop_atol = np.broadcast_to(
            np.asarray(self._solver.atol, dtype=float), states_init.shape
        ).copy()  # [native units per state]
        return _simulate_cvode(unit, final_time, time_grid)

    def set_ode_problem(
            self,
            unit,
            states_init,
    ):
        """Bind an owned derivative callback and existing native state events.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled unit providing balances and event handlers.
        states_init : ndarray
            Initial packed states [native state units].
        """
        model = partial(_assimulo_rates, backend=self, unit=unit)

        events = unit.compiled_events

        if events:
            problem = Explicit_Problem(
                model,
                states_init,
                t0=unit.elapsed_time,
                sw0=[True] * len(events),
            )

            attach_assimulo_events(problem, unit)
            if any(event.terminal for event in events):
                problem.step_events = partial(_check_cvode_step, unit)

        else:
            problem = Explicit_Problem(
                model,
                states_init,
                t0=unit.elapsed_time
            )

        self._problem = problem

    def unit_jacobian(self, t, y):
        return self.jac_states_fun(t, y)

    def jac_states_numerical(self, time, states, params, return_only=True):
        #TODO check if necessary
        if return_only:
            return self.jac_states_vals
        else:
            def wrap_states(st): return self.unit_model(time, st, params)

            abstol = self.sundials_opt['atol']
            reltol = self.sundials_opt['rtol']
            jac_states = numerical_jac_central(wrap_states, states,
                                               dx=dx_jac_x,
                                               abs_tol=abstol, rel_tol=reltol)

            return jac_states

    def jac_params_numerical(self, time, states, params):
        #TODO check if necessary
        def wrap_params(theta): return self.unit_model(time, states, theta)

        abstol = self.sundials_opt['atol']
        reltol = self.sundials_opt['rtol']
        p_bar = self.sundials_opt['pbar']

        dp = np.abs(p_bar) * np.sqrt(max(reltol, eps))

        jac_params = numerical_jac_central(wrap_params, params,
                                           dx=dp,
                                           abs_tol=abstol, rel_tol=reltol)

        return jac_params
    
    def rhs_sensitivity(self, time, states, sens, params):

        jac_params_vals = self.jac_params_fn(time, states, params)

        jac_states_vals = self.jac_states_fn(time, states, params,
                                             return_only=False)

        rhs_sens = np.dot(jac_states_vals, sens) + jac_params_vals

        self.jac_states_vals = jac_states_vals

        return rhs_sens
    

class AssimuloDAEBackend(_AssimuloOptions, IntegratorBackend):
    """
    Assimulo IDA backend for differential-algebraic units.

    CVode integrates explicit ODEs only, so a unit that declares algebraic
    states needs the implicit solver. The vessel's contract is unchanged:
    ``unit_model`` returns one vector holding derivatives in the
    differential slots and residuals in the algebraic ones. This backend
    turns that into IDA's residual form

        res = yd - f(y)   on differential rows
        res =      f(y)   on algebraic rows

    so no mechanism has to know which solver it ended up under.
    """

    supports_algebraic = True

    LINEAR_SOLVERS = {
        "krylov": "SPGMR",
        "dense": "DENSE",
        "sparse": "SPARSE",
    }

    def __init__(self, options=None):
        """IDA (Assimulo) backend for differential-algebraic units.

        Parameters
        ----------
        options : dict, optional
            IDA solver attributes, such as ``maxh`` [s], ``rtol`` [-] or
            ``atol``. Merged over ``DEFAULT_OPTIONS`` and copied, so later
            changes to the caller's dict do not leak in.
        """

        super().__init__()

        self._problem = None
        self._solver = None
        self.options = dict(options) if options else {}
        self._caller_options = dict(self.options)

        self.eval_sens = False
        self.jac_v_prod = False
        self._trial_deficits = None
        self._stop_columns = set()
        self._stop_atol = None
        self._initial_states = None

    def set_linear_solver(self, kind):

        super().set_linear_solver(kind)

        name = self.LINEAR_SOLVERS.get(kind)

        if name is not None and self._solver is not None:
            self._solver.linear_solver = name

    def make_residual(self, unit):
        """
        Wrap unit_model as an IDA residual.

        ``differential`` is precomputed because this runs on every residual
        evaluation; ``np.where`` on a cached mask is cheaper than branching
        per state.
        """

        algebraic = unit.solver_state_collection.algebraic_mask
        differential = ~algebraic

        def residual(time, states, derivatives, sw=None):
            """Compute the IDA residual vector [native units/s or algebraic units]."""
            values = _eval_signed_or_boundary(unit, self, time, states)  # [native units/s]

            return np.where(
                differential,
                derivatives - values,
                values,
            )

        return residual

    def initial_derivatives(self, unit, states_init):
        """
        Consistent yd0: f(y0) on differential rows, zero on algebraic ones.

        IDA only needs the differential entries to be right; the algebraic
        entries of yd never enter the residual.
        """

        algebraic = unit.solver_state_collection.algebraic_mask

        values = np.asarray(
            unit.unit_model(time=unit.elapsed_time, states=states_init),
            dtype=float,
        )

        return np.where(algebraic, 0.0, values)

    def compile_integrator(
            self,
            unit,
            eval_sens=False,
            jac_v_prod=False,
            options=None,
            verbose=True,
            any_event=True,
    ):
        """Compile the Assimulo IDA problem and attach vessel switching surfaces.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Vessel to compile.
        eval_sens, jac_v_prod : bool, optional
            Not supported for IDA; ``eval_sens=True`` raises ``NotImplementedError``.
        options : dict, optional
            Solver option overrides.
        verbose : bool, optional
            When False, suppresses solver verbosity.
        any_event : bool, optional
            Retained for backend interface compatibility.

        Returns
        -------
        ndarray
            Packed initial state vector [native state units].
        """

        if eval_sens:
            raise NotImplementedError(
                "AssimuloDAEBackend does not compute sensitivities."
            )

        self.eval_sens = eval_sens
        self.jac_v_prod = jac_v_prod

        unit.reset()

        states_init = unit.create_solver_init_states()
        unit.save_initial_solver_state(states_init, unit.elapsed_time)

        derivatives_init = self.initial_derivatives(unit, states_init)

        events = unit.compiled_events

        problem = Implicit_Problem(
            self.make_residual(unit),
            states_init,
            derivatives_init,
            t0=unit.elapsed_time,
            sw0=[True] * len(events) if events else None,
        )

        # 1 marks a differential state, 0 an algebraic one. suppress_alg
        # keeps the algebraic residuals out of the error test, which is the
        # usual choice for a semi-explicit index-1 system.
        problem.algvar = np.where(
            unit.solver_state_collection.algebraic_mask, 0.0, 1.0
        )

        if events:
            attach_assimulo_events(problem, unit, implicit=True)
            if any(event.terminal for event in events):
                problem.step_events = partial(_check_cvode_step, unit)

        self._problem = problem

        solver = IDA(problem)
        solver.suppress_alg = True

        # options is flagged for deprecation; it still outranks the defaults.
        self._caller_options = {**(options or {}), **self.options}

        for name, value in self.solver_options(options).items():
            setattr(solver, name, value)
            if name == "time_limit":
                solver.report_continuously = True

        if not verbose:
            solver.verbosity = 50

        self._solver = solver
        unit.configure_solver()

        self._compiled = True

        return states_init

    def solve(
            self,
            unit,
            runtime=None,
            time_grid=None,
            eval_sens=False,
            jac_v_prod=False,
            verbose=True,
            options=None,
            any_event=True,
    ):

        if (
            not self._compiled
            or eval_sens != self.eval_sens
            or jac_v_prod != self.jac_v_prod
        ):
            self.compile_integrator(
                unit, eval_sens, jac_v_prod, options, verbose, any_event,
            )

        time, states = self.fast_solve(
            unit,
            runtime=runtime,
            time_grid=time_grid,
            verbose=verbose,
        )

        unit.retrieve_results(time, states)

        return time, states

    def fast_solve(
            self,
            unit,
            runtime=None,
            time_grid=None,
            verbose=True,
    ):
        """Integrate the compiled IDA problem over ``runtime`` or ``time_grid``.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled vessel providing state initialization and event checks.
        runtime : float, optional
            Duration [s] from ``unit.elapsed_time``.
        time_grid : array_like, optional
            Absolute reporting times [s].
        verbose : bool, optional
            Retained for backend interface compatibility.

        Returns
        -------
        tuple of ndarray
            Times [s] and packed state trajectories [native state units].
        """

        if not self._compiled:
            raise RuntimeError("Integrator has not been compiled.")

        states_init = unit.create_solver_init_states()

        if runtime is not None:
            final_time = unit.elapsed_time + runtime
        elif time_grid is not None:
            final_time = time_grid[-1]
        else:
            raise ValueError(
                "Either runtime or time_grid must be supplied."
            )

        self._solver.t = unit.elapsed_time
        self._solver.y = states_init
        self._solver.yd = self.initial_derivatives(unit, states_init)

        self._solver.make_consistent('IDA_YA_YDP_INIT')

        self._initial_states = states_init.copy()  # [native units per state]
        self._stop_atol = np.broadcast_to(
            np.asarray(self._solver.atol, dtype=float), states_init.shape
        ).copy()  # [native units per state]
        # IDA returns derivatives as well; the vessel only consumes (t, y).
        return _simulate_cvode(unit, final_time, time_grid, implicit=True)

class DiffeqpyBackend(IntegratorBackend):
    """
    DifferentialEquations.jl backend, reached through diffeqpy.

    Interchangeable with AssimuloBackend: a unit operation can be handed
    either without changing anything else. Option names follow Assimulo's
    (``atol``, ``rtol``, ``maxh``) and are translated onto SciML's; SciML's
    own names pass through untouched, so anything the table does not cover is
    still reachable.

    The Julia runtime is started on first use rather than at import. Starting
    it costs seconds and loads a large dependency tree, and most sessions
    never touch this backend.

    Parameters
    ----------
    options : dict, optional
        Solver options, in either vocabulary.
    algorithm : str or Julia algorithm, optional
        A key of ``ALGORITHMS``, or an already-constructed Julia algorithm
        object for anything not listed there. Defaults to ``'bdf'``
        (Sundials CVODE_BDF), which is the integrator AssimuloBackend uses,
        so the two backends can be compared directly.
    """

    # Assimulo option -> SciML keyword
    OPTION_ALIASES = {
        "atol": "abstol",
        "rtol": "reltol",
        "maxh": "dtmax",
        "minh": "dtmin",
        "inith": "dt",
        "maxsteps": "maxiters",
    }

    # Assimulo controls with no SciML counterpart. Dropped rather than
    # forwarded, because SciML would reject them outright.
    IGNORED_OPTIONS = frozenset({
        "verbosity",
        "report_continuously",
        "time_limit",
        "iter",
        "discr",
        "num_threads",
        "clock_step",
    })

    # Julia constructor expressions, evaluated in the DifferentialEquations
    # namespace. Kept as source so a Symbol argument stays a Symbol.
    #
    # The pure-Julia stiff solvers are pinned to AutoFiniteDiff: their default
    # is forward-mode AD, which evaluates the right-hand side on Dual numbers,
    # and a Python right-hand side can only ever see Float64.
    ALGORITHMS = {
        "bdf": "CVODE_BDF()",
        "bdf_krylov": "CVODE_BDF(linear_solver=:GMRES)",
        "bdf_fgmres": "CVODE_BDF(linear_solver=:FGMRES)",
        "adams": "CVODE_Adams()",
        "fbdf": "FBDF(autodiff=AutoFiniteDiff())",
        "rodas5p": "Rodas5P(autodiff=AutoFiniteDiff())",
        "tsit5": "Tsit5()",
    }

    # Mass-matrix problems need an algorithm that accepts one; CVODE_BDF
    # does not, so a DAE falls back to a pure-Julia stiff solver.
    supports_algebraic = True

    ALGEBRAIC_ALGORITHM = "rodas5p"

    # Neutral linear-solver request -> algorithm key
    LINEAR_SOLVER_ALGORITHMS = {
        "krylov": "bdf_krylov",
        "dense": "bdf",
        "sparse": "bdf",
    }

    def __init__(self, options=None, algorithm=None):

        super().__init__()

        self.options = dict(options) if options else {}
        self.algorithm = algorithm

        self._de = None
        self._rhs = None
        self._solution = None
        self._vector_type = None
        self._mass_matrix = None
        self._callbacks = None
        self._diagonal_type = None

        self.eval_sens = False
        self.jac_v_prod = False

    # ------------------------------------------------------------------
    # Julia interop
    # ------------------------------------------------------------------

    @staticmethod
    def find_julia():
        """
        Put Julia on PATH if it is installed but not visible.

        diffeqpy locates Julia with shutil.which, and jill (which diffeqpy
        uses to install it) does not add its own bin directory to PATH. Left
        alone, diffeqpy concludes Julia is missing and tries to install a
        second copy, which then blocks on an interactive prompt.
        """

        import os
        import shutil

        if shutil.which("julia"):
            return True

        candidates = [
            os.path.join(os.path.expanduser("~"), ".local", "bin"),
            os.path.join(
                os.environ.get("LOCALAPPDATA", ""), "julias", "bin"
            ),
            os.path.join(os.path.expanduser("~"), "julias", "bin"),
        ]

        for directory in candidates:

            if not directory or not os.path.isdir(directory):
                continue

            if shutil.which("julia", path=directory):
                os.environ["PATH"] = directory + os.pathsep + os.environ["PATH"]
                return True

        return False

    @property
    def de(self):
        """The DifferentialEquations namespace, started on first access."""

        if self._de is None:

            if not self.find_julia():
                raise RuntimeError(
                    "DiffeqpyBackend needs a Julia runtime and none was "
                    "found on PATH. Install one with "
                    "'python -c \"import diffeqpy; diffeqpy.install()\"', "
                    "or put an existing Julia's bin directory on PATH."
                )

            try:
                from diffeqpy import de
            except ImportError as error:
                raise ImportError(
                    "DiffeqpyBackend needs the diffeqpy package. Install it "
                    "with 'pip install diffeqpy', then run "
                    "'python -c \"import diffeqpy; diffeqpy.install()\"' "
                    "once to fetch DifferentialEquations.jl."
                ) from error

            self._de = de

        return self._de

    def julia_eval(self, expression):
        """Evaluate Julia source in the DifferentialEquations namespace."""

        return self.de.seval(expression)

    def make_algorithm(self):
        """
        Build the Julia algorithm for this solve.

        An algorithm supplied by the caller wins. Otherwise the unit's
        linear-solver request picks one, defaulting to the same Sundials BDF
        that AssimuloBackend uses.
        """

        algorithm = self.algorithm

        if algorithm is None:

            if self._mass_matrix is not None:
                # CVODE_BDF cannot take a mass matrix, so the linear-solver
                # hint does not apply here.
                algorithm = self.ALGEBRAIC_ALGORITHM
            else:
                algorithm = self.LINEAR_SOLVER_ALGORITHMS.get(
                    self.linear_solver,
                    "bdf",
                )

        # Anything that is not one of our keys is taken to be an
        # already-constructed Julia algorithm and passed straight through.
        if not isinstance(algorithm, str):
            return algorithm

        try:
            expression = self.ALGORITHMS[algorithm]
        except KeyError:
            raise ValueError(
                f"Unknown algorithm {algorithm!r}. Choose one of "
                f"{sorted(self.ALGORITHMS)}, or pass a constructed Julia "
                "algorithm object."
            ) from None

        return self.julia_eval(expression)

    def translate_options(self):
        """Map the configured options onto SciML keyword arguments."""

        translated = {}

        for name, value in self.options.items():

            if name in self.IGNORED_OPTIONS:
                continue

            if name == "linear_solver":
                self.set_linear_solver(value)
                continue

            translated[self.OPTION_ALIASES.get(name, name)] = value

        # Assimulo's CVode defaults, so switching backends does not silently
        # change the accuracy a model was tuned against.
        translated.setdefault("abstol", 1e-6)
        translated.setdefault("reltol", 1e-6)

        return translated

    def make_rhs(self, unit):
        """
        Wrap the unit's model as an in-place SciML right-hand side.

        In-place rather than out-of-place for two reasons. SciML rejects an
        out-of-place Python right-hand side outright on every solver except
        Sundials ("non-constant types in an out-of-place ODE solve"), because
        it cannot infer the return type of a ``Py`` object. And writing
        through ``du`` copies the derivative out of the buffer that
        ``unit_model`` reuses on its next call, which an out-of-place form
        would have handed to the solver to keep.
        """

        def rhs(du, u, p, t):
            du[:] = unit.unit_model(
                time=float(t),
                states=np.asarray(u, dtype=float),
            )

        return rhs

    def to_julia_vector(self, values):
        """
        Copy a state vector into a Julia ``Vector{Float64}``.

        Sundials needs Julia-owned contiguous storage: handed a numpy array
        the problem's state type stays ``PyArray`` and CVODE cannot convert
        its own work vectors back into it.
        """

        if self._vector_type is None:
            self._vector_type = self.julia_eval("Vector{Float64}")

        return self._vector_type(np.asarray(values, dtype=float))

    def make_mass_matrix(self, unit):
        """
        Diagonal mass matrix marking which rows are constraints.

        ``M y' = f(y)`` with a 1 on every differential row and a 0 on every
        algebraic one turns the vector unit_model already returns into an
        index-1 DAE: the zero rows say "this entry of f is a residual to
        drive to zero", which is exactly the packing convention the vessel
        uses. Returns None for an ordinary ODE so nothing is allocated.
        """

        if not unit.has_algebraic_balance:
            return None

        mask = unit.solver_state_collection.algebraic_mask
        diagonal = np.where(mask, 0.0, 1.0)

        if self._diagonal_type is None:
            # Diagonal lives in LinearAlgebra, which is not in scope inside
            # diffeqpy's module, so it has to be imported explicitly. A
            # Diagonal rather than a dense matrix matters here: a
            # discretized phase can make this a few hundred rows square.
            self._diagonal_type = self.julia_eval(
                "import LinearAlgebra; LinearAlgebra.Diagonal"
            )

        return self._diagonal_type(self.to_julia_vector(diagonal))

    def make_callbacks(self, unit):
        """
        One ContinuousCallback per event, combined into a CallbackSet.

        VectorContinuousCallback would be the natural fit, but its event
        index arrives through PythonCall as raw bytes that cannot be
        converted to an int, so each event gets its own scalar callback
        instead and closes over its own index.
        """

        events = unit.compiled_events

        if not events:
            return None

        de = self.de
        callbacks = []

        for index, event in enumerate(events):

            def condition(u, t, integrator, index=index):
                return float(unit.evaluate_events(float(t), np.asarray(u))[index])

            def affect(integrator, index=index):
                if unit.handle_event(float(integrator.t), [index]):
                    de.seval("terminate!")(integrator)

            callbacks.append(de.ContinuousCallback(condition, affect))

        if len(callbacks) == 1:
            return callbacks[0]

        return de.CallbackSet(*callbacks)

    # ------------------------------------------------------------------
    # IntegratorBackend interface
    # ------------------------------------------------------------------

    def compile_integrator(
            self,
            unit,
            eval_sens=False,
            jac_v_prod=False,
            options=None,
            verbose=True,
            any_event=True,
    ):

        if eval_sens:
            raise NotImplementedError(
                "DiffeqpyBackend does not compute sensitivities. Use "
                "AssimuloBackend for parameter estimation."
            )

        self.eval_sens = eval_sens
        self.jac_v_prod = jac_v_prod

        unit.reset()

        states_init = unit.create_solver_init_states()
        unit.save_initial_solver_state(states_init, unit.elapsed_time)

        if options:
            self.options.update(options)

        self._rhs = self.make_rhs(unit)
        self._mass_matrix = self.make_mass_matrix(unit)
        self._callbacks = self.make_callbacks(unit)

        # Gives the unit its chance to request a linear solver before the
        # algorithm is built, which happens per solve.
        unit.configure_solver()

        self._compiled = True

        return states_init

    def solve(
            self,
            unit,
            runtime=None,
            time_grid=None,
            eval_sens=False,
            jac_v_prod=False,
            verbose=True,
            options=None,
            any_event=True,
    ):

        if (
            not self._compiled
            or eval_sens != self.eval_sens
            or jac_v_prod != self.jac_v_prod
        ):

            states_init = self.compile_integrator(
                unit,
                eval_sens,
                jac_v_prod,
                options,
                verbose,
                any_event,
            )

            unit.derivatives = unit.unit_model(
                time=unit.elapsed_time,
                states=states_init,
            )

        time, states = self.fast_solve(
            unit,
            runtime=runtime,
            time_grid=time_grid,
            verbose=verbose,
        )

        unit.retrieve_results(time, states)

        return time, states

    def fast_solve(
            self,
            unit,
            runtime=None,
            time_grid=None,
            verbose=True,
    ):

        if not self._compiled:
            raise RuntimeError("Integrator has not been compiled.")

        de = self.de

        states_init = self.to_julia_vector(
            unit.create_solver_init_states()
        )

        start_time = float(unit.elapsed_time)

        if runtime is not None:
            final_time = start_time + runtime
        elif time_grid is not None:
            final_time = float(time_grid[-1])
        else:
            raise ValueError(
                "Either runtime or time_grid must be supplied."
            )

        if self._mass_matrix is None:
            function = self._rhs
        else:
            function = de.seval("ODEFunction")(
                self._rhs,
                mass_matrix=self._mass_matrix,
            )

        problem = de.ODEProblem(
            function,
            states_init,
            (start_time, float(final_time)),
        )

        kwargs = self.translate_options()

        if time_grid is not None:
            kwargs["saveat"] = np.asarray(time_grid, dtype=float)

        if self._callbacks is not None:
            kwargs["callback"] = self._callbacks

        solution = de.solve(
            problem,
            self.make_algorithm(),
            **kwargs,
        )

        self._solution = solution

        retcode = str(solution.retcode)

        if retcode not in ("Success", "Terminated"):
            raise RuntimeError(
                f"DifferentialEquations.jl returned retcode {retcode!r} "
                f"after {len(solution.t)} saved points. The last time "
                f"reached was {float(solution.t[-1]):g} of {final_time:g}."
            )

        time = np.asarray(solution.t, dtype=float)

        states = np.array(
            [np.asarray(state, dtype=float) for state in solution.u],
            dtype=float,
        )

        return time, states

    @property
    def statistics(self):
        """
        Solver counters, under the names AssimuloBackend reports.

        Only the counters SciML actually tracks appear, so a caller
        comparing backends sees a missing key rather than a fabricated zero.
        """

        if self._solution is None:
            return {}

        stats = getattr(self._solution, "stats", None)

        if stats is None:
            stats = getattr(self._solution, "destats", None)

        if stats is None:
            return {}

        mapping = {
            "nsteps": "naccept",
            "nfcns": "nf",
            "njacs": "njacs",
            "nerrfails": "nreject",
            "nniters": "nnonliniter",
            "nnfails": "nnonlinconvfail",
        }

        out = {}

        for ours, theirs in mapping.items():

            value = getattr(stats, theirs, None)

            if value is not None:
                out[ours] = int(value)

        return out


def _compile_ode_backend(backend, unit, eval_sens, jac_v_prod, name):
    """Initialize a sequential ODE backend without changing validation or reset order.

    Parameters
    ----------
    backend : IntegratorBackend
        ``FixedStepBackend`` being compiled.
    unit : MultiPhaseVessel
        Unit to integrate.
    eval_sens, jac_v_prod : bool
        Must be False; neither backend provides sensitivities.
    name : str
        Backend name for error messages.

    Returns
    -------
    ndarray
        Packed initial solver states [native state units].

    Raises
    ------
    NotImplementedError
        Sensitivities or Jacobian-vector products are requested.
    """
    if eval_sens or jac_v_prod:
        raise NotImplementedError(f"{name} does not expose sensitivities")
    backend.check_algebraic_support(unit)
    unit.reset()
    states = unit.create_solver_init_states()
    unit.save_initial_solver_state(states, unit.elapsed_time)
    backend._unit = unit
    backend._compiled = True
    return states


def _boundary_values(unit, states: np.ndarray) -> np.ndarray:
    """Evaluate physical phases at zero outside their material domain.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Compiled vessel defining constrained inventories.
    states : ndarray
        Trial vector or accepted time-by-state history [native units per state].

    Returns
    -------
    ndarray
        Physical values in the same layout and units. Copy only if a constrained
        value is negative, leaving the signed numerical solution intact.
    """
    physical = states
    collection = unit.solver_state_collection
    for key in collection.material_slices:
        state_slice = collection.slices[key]
        if not collection.states[key].limit_negative_inventory:
            continue
        values = states[..., state_slice]  # [native units per state]
        if np.any(values < 0.0):
            if physical is states:
                physical = states.copy()
            physical[..., state_slice] = np.maximum(values, 0.0)
    return physical


class FixedStepBackend(IntegratorBackend):
    """Deterministic sequential propagation on a user-supplied native time grid.

    Each step calls every mechanism's ``prepare_step(dt)``, evaluates the
    unit with ``limiter_dt = dt``, applies an explicit Euler update, accepts
    the completed state and updates the phases. Events require an adaptive
    backend. On an event-free grid, disable event emission explicitly with
    ``emit_events=False`` if a controller registers an unused switching surface.
    Failed propagation restores the solver state at the grid origin.
    """

    def __init__(self):
        """Create an uncompiled backend."""
        super().__init__()
        self._unit = None

    def compile_integrator(self, unit, eval_sens=False, jac_v_prod=False,
                           options=None, verbose=True, any_event=True):
        """Reset the unit and record its initial solver state.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Unit to propagate.
        eval_sens, jac_v_prod : bool, optional
            Not supported; must be False.
        options, verbose, any_event : object, optional
            Accepted for interface compatibility; unused.

        Returns
        -------
        ndarray
            Packed initial states.
        """
        return _compile_ode_backend(self, unit, eval_sens, jac_v_prod, "FixedStepBackend")

    def solve(self, unit, runtime=None, time_grid=None, eval_sens=False,
              jac_v_prod=False, verbose=True, options=None, any_event=True) -> tuple[np.ndarray, np.ndarray]:
        """Propagate the unit and store native results.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Unit to propagate.
        runtime : float, optional
            Unused; a time grid is required.
        time_grid : array_like
            Finite, increasing absolute times [s]. A positive start within
            one floating-point step of elapsed time uses the vessel time.
        eval_sens, jac_v_prod : bool, optional
            Not supported.
        verbose, options, any_event : object, optional
            Unused.

        Returns
        -------
        tuple of ndarray
            Times [s] and signed solver states [native units per column].
            Native phase histories use zero for accepted depletion residuals.

        Raises
        ------
        NotImplementedError
            Sensitivities, Jacobian products or event location are requested.
        ValueError
            Invalid grid or initial inventory.
        RuntimeError
            The propagation violates an inventory constraint.
        """
        if eval_sens or jac_v_prod:
            raise NotImplementedError("FixedStepBackend does not expose sensitivities")
        if not self._compiled or self._unit is not unit:
            self.compile_integrator(unit, eval_sens, jac_v_prod, options,
                                    verbose, any_event)
        time, states = self.fast_solve(unit, runtime, time_grid, verbose)
        # Native phase histories use the physical boundary. The solver
        # trajectory returned to the caller retains every signed residual.
        unit.retrieve_results(time, _boundary_values(unit, states))
        return time, states

    def fast_solve(self, unit, runtime=None, time_grid=None, verbose=True) -> tuple[np.ndarray, np.ndarray]:
        """Propagate on the supplied grid.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled unit.
        runtime : float, optional
            Unused.
        time_grid : array_like
            Finite, increasing absolute times [s]. A positive start within
            one floating-point step of elapsed time uses the vessel time.
        verbose : bool, optional
            Unused.

        Returns
        -------
        tuple of ndarray
            ``(times, states)`` on the grid.

        Raises
        ------
        ValueError
            Invalid time grid, nonfinite initial state or negative inventory.
        NotImplementedError
            Compiled state events require an adaptive backend.
        RuntimeError
            Backend is uncompiled, a state is nonfinite or a deficit exceeds Euler
            roundoff plus the vessel's per-component rate budget times the step.
        """
        if not self._compiled or self._unit is not unit:
            raise RuntimeError("Integrator has not been compiled for this unit.")
        if unit.compiled_events:
            raise NotImplementedError("FixedStepBackend cannot locate state events")
        if time_grid is None:
            raise ValueError("FixedStepBackend requires an explicit time_grid")
        times = np.asarray(time_grid, dtype=float)  # [s]
        if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)):
            raise ValueError("time_grid must be a finite strictly increasing vector")
        # Allow adjacent floating-point representations of the same positive
        # origin. Keep the exact vessel time and never move the next endpoint.
        origin = float(unit.elapsed_time)  # [s]
        if times[0] != origin:
            if origin <= 0. or np.nextafter(times[0], origin) != origin or times[1] <= origin:
                raise ValueError("time_grid must start at the vessel's elapsed time")
            times = times.copy()
            times[0] = origin
        states = np.empty((len(times), unit.solver_state_collection.dim))  # [state units by column]
        states[0] = unit.create_solver_init_states()
        collection = unit.solver_state_collection
        constrained = [index for key, _ in unit._positivity_groups
                       for index in range(collection.slices[key].start, collection.slices[key].stop)]
        if not np.isfinite(states[0]).all() or np.any(states[0, constrained] < 0.0):
            raise ValueError("initial states must be finite and constrained inventories nonnegative")
        try:
            self._propagate(unit, times, states, constrained)
        except Exception:
            # Discard cached step-dependent rates before restoring solver states.
            for mechanism in unit.iter_mechanisms():
                if hasattr(mechanism, "prepare_step"):
                    mechanism.reset()
            initial = unit.complete_state(collection.unpack(states[0]), times[0])
            unit.update_phases_from_state(initial)
            raise
        return times, states

    @staticmethod
    def _propagate(unit, times, states, constrained):
        """Advance the vessel in place, retaining signed residuals.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled vessel with a fixed solver layout.
        times : ndarray
            Absolute grid [s].
        states : ndarray
            Time by state history [native units per column], first row initialized.
        constrained : list of int
            Material columns subject to nonnegativity.

        Raises
        ------
        RuntimeError
            A step is nonfinite or overdraws a material inventory.
        """
        eps = np.finfo(float).eps  # [-], relative roundoff for the Euler product and sum
        physical = states[0]  # [native units per state]
        for index, step in enumerate(np.diff(times)):  # [s]
            for process in unit.intraphase_processes:
                prepare = getattr(process.mechanism, "prepare_step", None)
                if prepare is not None:
                    prepare(step)
            rates = unit.unit_model(times[index], physical, limiter_dt=step)  # [state units/s]
            change = step * rates  # [native units per state]
            states[index + 1] = states[index] + change
            inventory = states[index + 1, constrained]  # [native units per state]
            if not np.isfinite(states[index + 1]).all():
                raise RuntimeError("fixed-step propagation produced a nonfinite inventory")
            physical = states[index + 1]
            if np.any(inventory < 0.0):
                # Keep signed residuals in the trajectory. Only the physical
                # evaluation of a depleted pool uses its zero boundary.
                allowance = eps * np.abs(states[index]) + eps * np.abs(change)  # [native units per state]
                for key, material_slice in unit._positivity_groups:
                    state_slice = unit.solver_state_collection.slices[key]
                    allowance[state_slice] += step * unit._material_rate_roundoff[material_slice]
                lower = np.minimum(states[index, constrained], 0.0) - allowance[constrained]
                if np.any(inventory < lower):
                    raise RuntimeError(
                        "fixed-step propagation violated a nonnegative inventory constraint; "
                        "check the material balance and step size"
                    )
                physical = _boundary_values(unit, physical)
            completed = unit.complete_state(
                unit.solver_state_collection.unpack(physical), times[index + 1],
            )
            unit.update_phases_from_state(completed)


class _SegmentSteps:
    """Observe public SciPy solver steps without changing the integration.

    solve_ivp accepts an OdeSolver subclass. Each segment owns its records.
    Keep only signed negative endpoints for the sparse-grid audit and the
    current interpolant for a terminal event, never a global OdeSolution.
    """

    def step(self):
        """Advance one adaptive step and retain possible deficits.

        Returns
        -------
        str or None
            Original SciPy step message, including any failure.
        """
        message = super().step()
        if self.status != 'failed' and self.deficits and np.any(self.y < 0.):
            self.negative.append((self.t, self.y.copy()))  # [s], [native state units]
        return message

    def dense_output(self):
        """Retain the local interpolation requested by solve_ivp.

        Returns
        -------
        DenseOutput
            SciPy interpolant from time [s] to the signed native state vector.
        """
        step = super().dense_output()
        self.last_step[:] = [step]
        return step


def _root_resolution(time: float) -> float:
    """Return the absolute plus relative time tolerance of solve_ivp events.

    Parameters
    ----------
    time : float
        Event time [s].

    Returns
    -------
    float
        Time resolution [s] from SciPy solve_event_equation, which sets
        Brent's absolute and relative tolerances to four machine epsilons.
    """
    return 4 * np.finfo(float).eps * (1. + abs(time))


class _ScipyStateEvent:
    """
    One of the vessel's switching surfaces, in the shape solve_ivp wants.

    Carries two surfaces and swaps between them once per segment:

        armed     ->  g(t, y)
        disarmed  ->  g(t, y)**2 - band**2

    The disarmed surface is negative while ``|g|`` stays inside ``band`` and
    roots exactly when ``|g|`` leaves it, which is what makes restarting at a
    root safe. scipy's ``prepare_events`` reads ``terminal`` and ``direction``
    off the callable itself, so those are plain attributes.
    """

    def __init__(self, unit, index, direction, terminal):

        self.unit = unit
        self.index = index

        self.native_direction = float(direction)

        self.disarmed = False
        self.band = 0.0

        self.terminal = terminal
        self.direction = float(direction)

    def __call__(self, time, states):

        # evaluate_events memoizes on (time, states.tobytes()), so asking N
        # events about one point costs one complete_state, not N.
        value = float(self.unit.evaluate_events(time, states)[self.index])

        if self.disarmed:
            return value * value - self.band * self.band

        return value


class ScipyBackend(IntegratorBackend):
    """
    scipy.integrate.solve_ivp backend.

    The one backend with nothing to install: scipy is already required by
    PharmaPy, whereas AssimuloBackend needs compiled SUNDIALS libraries and
    DiffeqpyBackend needs a Julia runtime. It covers the ODE reactors and
    crystallizers and is a drop-in for AssimuloBackend at any call site.

    ``method`` defaults to ``'BDF'``, the integrator AssimuloBackend uses
    (``iter='Newton'``, ``discr='BDF'``), so the two backends can be compared
    directly on the same model. Option names follow Assimulo's (``maxh``,
    ``atol``, ``rtol``) and are translated onto scipy's; genuine scipy
    keywords such as ``jac_sparsity`` pass through untouched.

    What it cannot do, and refuses rather than faking:

    - **Differential-algebraic systems.** solve_ivp has no DAE mode, so a unit
      declaring algebraic states is refused at compile time and pointed at
      AssimuloDAEBackend or DiffeqpyBackend.
    - **Sensitivities.** Parameter estimation still needs AssimuloBackend.
    - **A Krylov linear solver.** scipy's implicit methods always do a direct
      linear solve, so ``set_linear_solver("krylov")`` is recorded and not
      acted on. On a large discretized phase that dense finite-difference
      Jacobian is the main cost; passing ``jac_sparsity`` through
      ``options`` is how to recover it.

    Events
    ------
    Every StateEvent in the refactored vessel is non-terminal: they exist so
    the integrator stops at the switching surface and *restarts* there rather
    than shortening steps to stumble across a kink. solve_ivp only records a
    non-terminal event, so this backend drives the restart itself, treating
    every event as terminal for one segment and relaunching from the root.

    Restarting exactly at a root would re-trigger it: scipy's
    ``find_active_events`` counts ``g <= 0 and g_new >= 0`` as a crossing, and
    at a root ``g`` is zero to within brentq's tolerance and lands on either
    side of it. So at each segment start an event whose value sits inside a
    band around zero is *disarmed* - replaced by a surface that roots when the
    value leaves the band - and re-armed once it has. The band is hysteretic
    (disarm below ``band/2``, re-arm at ``band``) so a re-arm root cannot fall
    straight back through the disarm threshold.

    The same rule handles a surface that sits identically at zero over an
    interval, such as a level controller holding its target: it stays disarmed
    and never fires until the level genuinely moves. A crossing costs two
    restarts rather than one, the second being the re-arm.

    Parameters
    ----------
    options : dict, optional
        Solver options, in either vocabulary.
    method : str, optional
        A scipy solve_ivp method. Default ``'BDF'``.
    segment_events : bool, optional
        Stop and restart at each switching surface. Default True. Set False to
        hand the events to scipy as they are, which integrates straight
        through a non-terminal one.
    event_atol, event_rtol : float, optional
        Absolute and relative width of the disarm band. The relative part is
        scaled by the largest magnitude that event has reached, because event
        functions live on very different scales.
    max_restarts, max_short_segments, min_segment :
        Budgets that turn a degenerate switching surface into a diagnostic
        naming it, rather than a hang.
    """

    supports_algebraic = False

    METHODS = ("BDF", "LSODA", "Radau", "RK45", "RK23", "DOP853")

    # Assimulo option -> solve_ivp keyword. atol and rtol need no entry, scipy
    # spells them the same way.
    OPTION_ALIASES = {
        "maxh": "max_step",
        "inith": "first_step",
    }

    # Assimulo/Sundials controls with no scipy counterpart. scipy only warns
    # about a keyword it does not recognise, but that warning would fire on
    # every segment of every solve, so they are dropped here instead.
    IGNORED_OPTIONS = frozenset({
        "verbosity", "report_continuously", "time_limit", "clock_step",
        "iter", "discr", "maxord", "minh", "maxsteps", "num_threads",
        "usejac", "pbar", "sensmethod", "suppress_sens",
        "suppress_alg", "algvar", "make_consistent",
    })

    # Owned by fast_solve. Letting one through would produce "solve_ivp() got
    # multiple values for keyword argument", which says much less than this.
    RESERVED_OPTIONS = frozenset({
        "fun", "t_span", "y0", "method", "t_eval", "events", "dense_output",
        "args",
    })

    def __init__(self, options=None, method="BDF", segment_events=True,
                 event_atol=1e-10, event_rtol=1e-6,
                 max_restarts=200, max_short_segments=3, min_segment=None,
                 stall_calls=200000):

        super().__init__()

        if method not in self.METHODS:
            raise ValueError(
                f"Unknown method {method!r}. Choose one of "
                f"{sorted(self.METHODS)}."
            )

        # Copied, not stored, so later changes to the caller's dict do not
        # leak into this backend.
        self.options = dict(options) if options else {}

        self.method = method
        self.segment_events = bool(segment_events)

        self.event_atol = float(event_atol)
        self.event_rtol = float(event_rtol)

        self.max_restarts = int(max_restarts)
        self.max_short_segments = int(max_short_segments)
        self.min_segment = min_segment
        self.stall_calls = int(stall_calls)

        self._progress_time = -np.inf
        self._progress_tol = 0.0
        self._stalled_calls = 0
        self._stall_final = None

        self._rhs = None
        self._events = []
        self._scale = np.zeros(0)

        self._counters = {}
        self._nsegments = 0
        self._nrestarts = 0
        self._event_log = []

        self.eval_sens = False
        self.jac_v_prod = False

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def set_linear_solver(self, kind):
        """
        Record the request; scipy has no linear solver to select.

        BDF and Radau always form a Jacobian and do a direct LU, LSODA does
        dense or banded, and the explicit methods do no linear algebra at all,
        so there is nothing to translate a "krylov" request onto. The base
        class calls this a performance hint rather than a correctness
        requirement, and that is how it is treated: the hint is kept and
        reported by ``statistics``, so it is visibly received rather than
        silently lost.

        Synthesising a ``jac_sparsity`` from the hint was rejected. Only the
        model knows its own sparsity pattern, and a guessed one that misses a
        structurally nonzero entry gives a wrong Jacobian and a wrong answer -
        too much to risk for a performance hint.
        """

        super().set_linear_solver(kind)

    def translate_options(self):
        """Map the configured options onto solve_ivp keyword arguments."""

        translated = {}

        for name, value in self.options.items():

            if name in self.IGNORED_OPTIONS:
                continue

            if name in self.RESERVED_OPTIONS:
                raise ValueError(
                    f"{name!r} is set by ScipyBackend itself and cannot be "
                    "passed as an option. Use time_grid instead of t_eval, "
                    "and the unit's state events instead of events."
                )

            if name == "linear_solver":
                self.set_linear_solver(value)
                continue

            translated[self.OPTION_ALIASES.get(name, name)] = value

        # Assimulo's CVode defaults, so switching backends does not silently
        # change the accuracy a model was tuned against.
        translated.setdefault("atol", 1e-6)
        translated.setdefault("rtol", 1e-6)

        return translated

    def solve_ivp_options(self, unit):
        """Keyword arguments for solve_ivp on this unit.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled unit whose solver states may declare absolute
            tolerances.

        Returns
        -------
        dict
            ``translate_options()``, with ``atol`` replaced by the unit's
            per-state tolerances [state units], shape
            ``(num_solver_states,)``, when it declares any and the caller did
            not set ``atol``, which then applies to every state as passed.
            The same rule as AssimuloBackend.
        """
        kwargs = self.translate_options()

        if 'atol' not in self.options:
            atol = self.declared_absolute_tolerances(unit, kwargs['atol'])

            if atol is not None:
                kwargs['atol'] = atol

        return kwargs

    def make_rhs(self, unit):
        """
        Wrap the unit's model as a solve_ivp right-hand side.

        The copy is not optional. unit_model refills and returns the same
        ``_solver_rate_buffer`` on every call, and scipy wraps a right-hand
        side in ``np.asarray(fun(t, y), dtype=float)``, which does not copy an
        array that is already float64 - so the solver would be left holding a
        buffer the next evaluation overwrites.
        """

        def rhs(time, states):

            # scipy's implicit solvers do not fail when they cannot get past
            # a point: BDF clamps its step back up to min_step (about 1e-12
            # at t ~ 1e3) and keeps going, so a right-hand side it cannot
            # cross becomes an integration that runs for hours rather than
            # one that raises. Watching the furthest time reached catches
            # that, and unlike a plain call budget it will not fire on a
            # problem that is merely large, because such a problem still
            # advances.
            if time > self._progress_time + self._progress_tol:
                self._progress_time = time
                self._stalled_calls = 0
            else:
                self._stalled_calls += 1

                if self._stalled_calls > self.stall_calls:
                    reached = (
                        f"{self._progress_time:g}"
                        if np.isfinite(self._progress_time) else "the start"
                    )
                    of_final = (
                        f" of {self._stall_final:g}"
                        if self._stall_final is not None else ""
                    )
                    raise RuntimeError(
                        f"scipy {self.method} stalled at t={reached}"
                        f"{of_final}: {self._stalled_calls} right-hand side "
                        "evaluations without advancing, so the step size has "
                        "collapsed. That usually means the model is not "
                        "smooth enough there for an implicit solver to step "
                        "across, a kinetic regime change being the common "
                        "cause. Try another method, or use AssimuloBackend, "
                        "whose CVode can root-find the switch and restart on "
                        "it. Raise stall_calls if the model really is this "
                        "expensive per unit of time."
                    )

            return np.array(
                unit.unit_model(time=time, states=states),
                dtype=float,
            )

        return rhs

    def make_events(self, unit):
        """Wrap each of the unit's StateEvents for solve_ivp."""

        events = unit.compiled_events

        if not events:
            return []

        return [
            _ScipyStateEvent(
                unit,
                index,
                event.direction,
                # In segmenting mode every event ends its segment, because
                # this backend performs the restart itself. Otherwise scipy's
                # own meaning of terminal applies.
                terminal=1 if self.segment_events
                else int(bool(event.terminal)),
            )
            for index, event in enumerate(events)
        ]

    # ------------------------------------------------------------------
    # Event bookkeeping
    # ------------------------------------------------------------------

    def event_bands(self):
        """Half-width of the dead band around zero, per event."""

        return self.event_atol + self.event_rtol * self._scale

    def arm_events(self, unit, time, states):
        """
        Choose each event's surface for the segment starting at (time, states).

        An event sitting inside half a band of zero is disarmed, so the
        segment cannot terminate on the root it just restarted from. The
        disarmed surface is given ``direction=1`` because only ``|g|`` growing
        out of the band is a boundary; falling back in is not.
        """

        if not self._events:
            return

        values = np.abs(
            np.asarray(unit.evaluate_events(time, states), dtype=float)
        )

        self._scale = np.maximum(self._scale, values)
        bands = self.event_bands()

        for index, event in enumerate(self._events):

            if values[index] < 0.5 * bands[index]:
                event.disarmed = True
                event.band = bands[index]
                event.direction = 1.0
            else:
                event.disarmed = False
                event.band = 0.0
                event.direction = event.native_direction

    def find_boundary(self, solution):
        """
        The root that ended this segment, and the state there.

        scipy's handle_events sorts the roots it found and truncates at the
        first terminating one, so the largest reported root is the one the
        segment stopped at. y_events carries the state there, which is why
        dense output is not needed.
        """

        index = None
        time = None

        for candidate, roots in enumerate(solution.t_events):

            if len(roots) == 0:
                continue

            root = float(roots[-1])

            if time is None or root > time:
                index, time = candidate, root

        if index is None:
            raise RuntimeError(
                "scipy reported an event stop but recorded no root."
            )

        states = np.asarray(solution.y_events[index][-1], dtype=float)

        return index, time, states

    def find_triggered(self, unit, index, time, states):
        """
        Every armed surface at zero here, not just the one scipy named.

        scipy reports the event it terminated on; Assimulo hands handle_event
        a flag per event and can report several at once. This recovers the
        rest, so a unit sees the same set under either backend.
        """

        triggered = [index]

        if len(self._events) > 1:

            values = np.abs(
                np.asarray(unit.evaluate_events(time, states), dtype=float)
            )
            bands = self.event_bands()

            for candidate, event in enumerate(self._events):

                if candidate == index or event.disarmed:
                    continue

                if values[candidate] <= bands[candidate]:
                    triggered.append(candidate)

        return sorted(triggered)

    def describe_event(self, unit, index):
        """Name an event the way the model declared it."""

        events = unit.compiled_events
        position = self._events[index].index

        if position >= len(events):
            return f"event {position}"

        event = events[position]

        return f"{event.name!r} (source {type(event.source).__name__})"

    # ------------------------------------------------------------------
    # IntegratorBackend interface
    # ------------------------------------------------------------------

    def compile_integrator(self, unit, eval_sens=False, jac_v_prod=False,
                           options=None, verbose=True, any_event=True):

        if eval_sens:
            raise NotImplementedError(
                "ScipyBackend does not compute sensitivities. Use "
                "AssimuloBackend for parameter estimation."
            )

        # Checked before unit.reset(), unlike AssimuloBackend, so a unit this
        # backend cannot solve is left exactly as the caller had it.
        self.check_algebraic_support(unit)

        self.eval_sens = eval_sens
        self.jac_v_prod = jac_v_prod

        unit.reset()

        states_init = unit.create_solver_init_states()
        unit.save_initial_solver_state(states_init, unit.elapsed_time)

        if options:
            self.options.update(options)

        self._rhs = self.make_rhs(unit)
        self._events = self.make_events(unit)
        self._scale = np.zeros(len(self._events))

        # The unit's chance to request a linear solver before the first solve.
        unit.configure_solver()

        self._compiled = True

        return states_init

    def solve(self, unit, runtime=None, time_grid=None, eval_sens=False,
              jac_v_prod=False, verbose=True, options=None, any_event=True):

        if (
            not self._compiled
            or eval_sens != self.eval_sens
            or jac_v_prod != self.jac_v_prod
        ):

            states_init = self.compile_integrator(
                unit,
                eval_sens,
                jac_v_prod,
                options,
                verbose,
                any_event,
            )

            unit.derivatives = np.array(
                unit.unit_model(time=unit.elapsed_time, states=states_init),
                dtype=float,
            )

        time, states = self.fast_solve(
            unit,
            runtime=runtime,
            time_grid=time_grid,
            verbose=verbose,
        )

        unit.retrieve_results(time, states)

        return time, states

    def _event_rates(self, unit, start, deficits, terminal, settings, time, states):
        """Record trial deficits separately from accepted solver states.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled vessel.
        start, time : float
            Segment origin and trial time [s].
        deficits : dict
            Component masks checked against accepted states and event roots.
        terminal : bool
            Extend the RHS to the physical boundary when locating a stop.
        settings : dict
            Current integration options, including any imposed first step [s].
        states : ndarray
            Signed trial vector [native state units].

        Returns
        -------
        ndarray
            Coupled rates [native state units/s]. Only the RHS sees boundary
            values. The event functions and integrator retain the signed trial.
        """
        if time <= start:
            return self._rhs(time, states)
        self._trial_deficits = deficits
        try:
            if terminal:
                rates = _eval_signed_or_boundary(unit, self, time, states, eval_rates=self._rhs)
            else:
                rates = self._rhs(time, states)
            if settings.get('first_step') is not None and not terminal:
                if deficits or not np.all(np.isfinite(rates)):
                    raise InventoryTrialError("Retry without the imposed first step")
            return rates
        finally:
            self._trial_deficits = None

    def _at_empty_root(self, result, column: int, spacing: float,
                       candidate_columns: tuple[int, ...] = (),
                       initial: Optional[np.ndarray] = None) -> bool:
        """Check a negative terminal residual against the actual event surface.

        Parameters
        ----------
        result : OdeResult
            Completed SciPy segment with native signed states and time [s].
        column : int
            Packed inventory index.
        spacing : float
            One representable increment at the initial inventory [native units].
        candidate_columns : tuple of int, optional
            Other material columns that experienced trial deficits on this
            segment and may define the triggering terminal surface.
        initial : ndarray, optional
            Segment-start packed state vector [native state units] for computing
            per-column spacing.

        Returns
        -------
        bool
            True if this component defines the stop at zero (or crossed zero
            coincidently with a defining deficit column within Brent's time
            resolution) and was still feasible just before the root.
        """
        index, time, states = self.find_boundary(result)
        event = self._events[index]
        if event.disarmed or not event.unit.compiled_events[index].terminal:
            return False

        # Use the local interpolant over Brent's time uncertainty instead of
        # assuming a constant depletion rate or relaxing the whole trajectory.
        step = result.last_step
        earlier = max(step.t_old, time - _root_resolution(time))  # [s]
        earlier_states = step(earlier)  # [native state units]
        if earlier_states[column] < -spacing:
            return False
        try:
            # First check whether this column itself defines the triggered
            # terminal surface (or any other active terminal surface).
            if _defines_zero_surface(event, time, states, column, spacing):
                return True
            for other_index, other_event in enumerate(self._events):
                if (other_index == index or other_event.disarmed
                        or not other_event.unit.compiled_events[other_index].terminal):
                    continue
                if _defines_zero_surface(other_event, time, states, column, spacing):
                    return True
            # Otherwise accept a co-depleting column when another candidate
            # column genuinely defines the triggered terminal surface and this
            # column was still feasible just before the root window.
            for other in candidate_columns:
                if other == column:
                    continue
                other_spacing = (np.spacing(abs(initial[other]))
                                 if initial is not None else spacing)  # [native inventory units]
                if earlier_states[other] < -other_spacing:
                    continue
                if _defines_zero_surface(event, time, states, other, other_spacing):
                    return True
            # Finally recognize composite zero surfaces such as A + B == 0 over
            # the subset of candidate columns still feasible before the root.
            all_candidates = {column, *candidate_columns}
            spacings = {
                col: (np.spacing(abs(initial[col])) if initial is not None else spacing)
                for col in all_candidates
            }  # [native inventory units]
            feasible = {col for col in all_candidates if earlier_states[col] >= -spacings[col]}
            joint = _joint_zero_columns(event, time, states, feasible, spacings)
            if not joint:
                for other_index, other_event in enumerate(self._events):
                    if (other_index == index or other_event.disarmed
                            or not other_event.unit.compiled_events[other_index].terminal):
                        continue
                    joint = _joint_zero_columns(other_event, time, states, feasible, spacings)
                    if joint:
                        break
            if joint and column in feasible:
                return True
            return False
        finally:
            # Native event evaluation also updates the phase and event cache.
            event(time, states)

    def _solve_segment(self, unit, start, end, initial, grid, options):
        """Integrate one segment, allowing trial points beyond a terminal root.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled vessel.
        start, end : float
            Segment endpoints [s].
        initial : ndarray
            Packed initial state [native units per component].
        grid : ndarray or None
            Requested reporting times [s].
        options : dict
            SciPy tolerances and step controls.

        Returns
        -------
        OdeResult
            Segment trajectory [s, native units per state] and event records.

        Raises
        ------
        InventoryTrialError
            Automatic step selection also encounters an invalid rate or trial.
        RuntimeError
            A trial deficit survives into the reported solution.
        """
        deficits = {}
        terminal = any(event.terminal for event in unit.compiled_events)

        # solve_ivp has no recoverable callback status. If an imposed
        # first step leaves the model domain, let SciPy select it once.
        settings = options.copy()
        rhs = partial(self._event_rates, unit, start, deficits, terminal, settings)
        while True:
            try:
                # Extend only the selected public OdeSolver class. A fresh
                # subclass owns the step records for this attempt alone.
                solver = type(self.method, (_SegmentSteps, getattr(integrate, self.method)),
                              dict(deficits=deficits, negative=[], last_step=[]))
                result = solve_ivp(rhs, (start, end), initial, method=solver, t_eval=grid,
                                   events=self._events or None, **settings)
                break
            except InventoryTrialError:
                if settings.pop('first_step', None) is None:
                    raise
                deficits.clear()

        stop = end  # [s]
        if result.status == 1:
            _, stop, state = self.find_boundary(result)
            result.last_step = solver.last_step[0]
            # A root at the previous endpoint can appear twice in runtime
            # mode. The terminating event owns that instant.
            if grid is None and len(result.t) > 1 and result.t[-2] == stop:
                result.t, result.y = result.t[:-1], result.y[:, :-1]
            if len(result.t) and result.t[-1] == stop:
                result.y[:, -1] = state

        # A step bracketing a terminal root may end outside the physical run.
        histories = [(result.t, np.asarray(result.y).T)]
        if result.t_events is not None:
            histories.extend(zip(result.t_events, result.y_events))
        if solver.negative:
            times, rows = map(np.asarray, zip(*solver.negative))
            inside = times < stop if result.status == 1 else times <= stop
            histories.append((times[inside], rows[inside]))
        atol_vec = np.broadcast_to(
            np.asarray(settings.get('atol', _DEFAULT_SCIPY_ATOL), dtype=float),
            initial.shape,
        )  # [native state units]
        deficit_columns = tuple(
            unit.solver_state_collection.slices[key].start + int(col)
            for key, components in deficits.items()
            for col in np.flatnonzero(components)
        )
        at_terminal_stop = terminal and result.status == 1
        groups = dict(unit._positivity_groups)
        for key, components in deficits.items():
            part = unit.solver_state_collection.slices[key]
            for column in part.start + np.flatnonzero(components):
                spacing = np.spacing(abs(initial[column]))  # [native inventory units]
                tol_bound = max(spacing, float(atol_vec[column]))  # [native inventory units]
                material_slice = groups[key]
                for times, rows in histories:
                    if not len(times):
                        continue
                    beyond_tol = rows[:, column] < -tol_bound
                    if beyond_tol.any():
                        if not (at_terminal_stop and np.all(times[beyond_tol] == stop)
                                and self._at_empty_root(result, column, spacing, deficit_columns, initial)):
                            raise RuntimeError(f"Inventory depletion during integration for {key}")
                    in_tol = (rows[:, column] < -spacing) & ~beyond_tol
                    for idx in np.flatnonzero(in_tol):
                        if (at_terminal_stop and times[idx] == stop
                                and self._at_empty_root(result, column, spacing, deficit_columns, initial)):
                            continue
                        rates, roundoff = _boundary_rates(unit, float(times[idx]), rows[idx])
                        tol_rate = (0. if roundoff is None
                                    else float(roundoff[material_slice.start + column - part.start]))  # [native inventory units/s]
                        if not np.isfinite(rates[column]) or rates[column] < -tol_rate:
                            raise RuntimeError(f"Inventory depletion during integration for {key}")
        return result

    def fast_solve(self, unit, runtime=None, time_grid=None,
                   verbose=True) -> tuple[np.ndarray, np.ndarray]:
        """Integrate the compiled vessel between state-event roots.

        Parameters
        ----------
        unit : MultiPhaseVessel
            Compiled vessel at the start of the segment.
        runtime : float, optional
            Duration [s] from elapsed time. Defaults to the remaining grid span.
        time_grid : array_like, optional
            Nondecreasing absolute report times [s] within the run.
        verbose : bool, optional
            Unused.

        Returns
        -------
        tuple of ndarray
            Report times [s] and packed history [native units per state column].

        Raises
        ------
        ValueError
            Missing duration and grid, or decreasing report times.
        RuntimeError
            Uncompiled backend, failed integration, inventory deficit or stalled events.
        """
        if not self._compiled:
            raise RuntimeError("Integrator has not been compiled.")

        states_init = np.asarray(
            unit.create_solver_init_states(), dtype=float
        )

        start_time = float(unit.elapsed_time)

        if runtime is not None:
            final_time = start_time + float(runtime)
        elif time_grid is not None:
            final_time = float(time_grid[-1])
        else:
            raise ValueError(
                "Either runtime or time_grid must be supplied."
            )

        grid = None

        if time_grid is not None:

            grid = np.asarray(time_grid, dtype=float).reshape(-1)

            if np.any(np.diff(grid) < 0):
                raise ValueError("time_grid must be non-decreasing.")

            # solve_ivp rejects a t_eval that leaves t_span, where Assimulo's
            # ncp_list simply ignores the excess. Clip rather than hand the
            # caller a scipy error about an argument they did not pass.
            grid = grid[(grid >= start_time) & (grid <= final_time)]

        kwargs = self.solve_ivp_options(unit)

        min_segment = self.min_segment

        if min_segment is None:
            # brentq resolves a root to about 4*eps*|t|. Anything an order
            # below that is not a new boundary, it is the same one again.
            min_segment = max(
                16 * np.finfo(float).eps * max(1.0, abs(final_time)),
                1e-12 * (final_time - start_time),
            )

        self._counters = {}
        self._nsegments = 0
        self._nrestarts = 0
        self._event_log = []

        # Progress is measured against the span, so the stall detector means
        # the same thing whether the run covers 10 seconds or 10 hours.
        self._progress_time = -np.inf
        self._progress_tol = 1e-9 * max(final_time - start_time, 1.0)
        self._stalled_calls = 0
        self._stall_final = final_time

        times = []
        states = []

        # Requested grids omit each segment origin. Emit the initial row once.
        if grid is not None:
            times.append(np.array([start_time]))
            states.append(states_init[None, :].copy())

        segment_time = start_time
        segment_states = states_init
        short_segments = 0

        while True:

            if self.segment_events:
                self.arm_events(unit, segment_time, segment_states)

            segment_grid = None

            if grid is not None:
                segment_grid = grid[
                    np.searchsorted(grid, segment_time, side="right"):
                ]

            solution = self._solve_segment(
                unit, segment_time, final_time, segment_states, segment_grid, kwargs)

            self._nsegments += 1

            for name in ("nfev", "njev", "nlu"):
                self._counters[name] = (
                    self._counters.get(name, 0)
                    + int(getattr(solution, name, 0) or 0)
                )

            segment_times = np.asarray(solution.t, dtype=float).reshape(-1)

            if segment_times.size:
                times.append(segment_times)
                states.append(np.asarray(solution.y, dtype=float).T)

            if solution.status == -1:

                reached = (
                    segment_times[-1] if segment_times.size else segment_time
                )

                raise RuntimeError(
                    f"scipy {self.method} failed: {solution.message} The last "
                    f"time reached was {reached:g} of {final_time:g}."
                )

            if solution.status == 0:
                break

            index, event_time, event_states = self.find_boundary(solution)
            was_rearm = self._events[index].disarmed

            if event_time <= segment_time:
                raise RuntimeError(
                    f"ScipyBackend made no progress at t={event_time:g}: "
                    f"state event {self.describe_event(unit, index)} roots at "
                    "the point the segment started from."
                )

            triggered = self.find_triggered(
                unit, index, event_time, event_states
            )

            # Assimulo reports the event point; so does this. The guard is for
            # a root that coincided with a grid point already emitted.
            if not times or times[-1][-1] != event_time:
                times.append(np.array([event_time]))
                states.append(event_states[None, :].copy())

            # A re-arm is bookkeeping, not a regime change, so the unit is not
            # asked about it.
            if not was_rearm:
                if unit.handle_event(event_time, triggered):
                    break

            self._nrestarts += 1
            self._event_log.append(
                (
                    event_time,
                    self._events[index].index,
                    "rearm" if was_rearm else "event",
                    tuple(self._events[i].index for i in triggered),
                )
            )

            if self._nrestarts > self.max_restarts:
                raise RuntimeError(
                    f"ScipyBackend restarted {self._nrestarts} times, the "
                    f"last at t={event_time:g} of {final_time:g} on state "
                    f"event {self.describe_event(unit, index)}. That is event "
                    "chatter rather than progress. Raise max_restarts if the "
                    "model really switches this often, raise event_rtol "
                    f"(currently {self.event_rtol:g}) to widen the re-arm "
                    "band, or pass ScipyBackend(segment_events=False) to "
                    "integrate straight through the switching surfaces."
                )

            # A re-arm segment is legitimately tiny and cannot chain, since
            # re-arming leaves |g| at the band and the next segment is armed.
            if not was_rearm:

                if event_time - segment_time < min_segment:

                    short_segments += 1

                    if short_segments > self.max_short_segments:
                        raise RuntimeError(
                            f"ScipyBackend stalled at t={event_time:g}: "
                            f"{short_segments} consecutive segments shorter "
                            f"than {min_segment:g}, all on state event "
                            f"{self.describe_event(unit, index)}. The surface "
                            "is not crossing transversally. Raise event_rtol "
                            f"(currently {self.event_rtol:g}), or pass "
                            "ScipyBackend(segment_events=False)."
                        )
                else:
                    short_segments = 0

            segment_time = event_time
            segment_states = event_states

        if not times:
            return (
                np.array([start_time]),
                states_init[None, :].copy(),
            )

        return np.concatenate(times), np.vstack(states)

    @property
    def statistics(self):
        """
        Solver counters, under the names AssimuloBackend reports.

        scipy's OdeResult carries only nfev, njev and nlu. The counters CVode
        prints and scipy does not track - nsteps, nerrfails, nniters, nnfails
        - are absent rather than zero, so a caller comparing backends sees a
        missing key instead of a fabricated number.

        nsegments and nrestarts are this backend's own rather than the
        solver's: they count how often the run stopped at a switching surface
        and started again, which is the cost of the event handling rather than
        of the integration.
        """

        if not self._counters and not self._nsegments:
            return {}

        mapping = {
            "nfcns": "nfev",
            "njacs": "njev",
            "nlus": "nlu",
        }

        out = {
            ours: int(self._counters[theirs])
            for ours, theirs in mapping.items()
            if theirs in self._counters
        }

        out["nsegments"] = self._nsegments
        out["nrestarts"] = self._nrestarts

        if self.linear_solver is not None:
            out["linear_solver_hint"] = self.linear_solver

        return out


def assimulo_installed():
    """Whether the optional Assimulo package can be found, without importing it.

    Returns
    -------
    bool
        True when an ``assimulo`` package is on the import path. A broken
        installation still counts, so that its own error surfaces when the
        unit is solved instead of a silent switch to another integrator.
    """

    try:
        return importlib.util.find_spec('assimulo') is not None
    except (ImportError, ValueError):
        return False


def default_integrator():
    """The backend a vessel gets when it is built without one.

    Returns
    -------
    IntegratorBackend
        ``AssimuloBackend()`` (CVode) when Assimulo is installed, otherwise
        ``ScipyBackend(method='LSODA')``.

    Notes
    -----
    On the case-study units (team-update rerun, 14 Oct 2026: twelve units and
    stress cases against SciPy LSODA at rtol 1e-10) CVode was right on every
    case at a 10 s cap and LSODA on all but an instant moment-form shock,
    while BDF, the SciPy backend's own default method, stalled or failed at
    nucleation onset.
    """

    if assimulo_installed():
        return AssimuloBackend()

    return ScipyBackend(method='LSODA')
