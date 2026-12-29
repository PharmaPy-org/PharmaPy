"""
Integrator backends that compile a unit's right-hand side with JAX.

``JaxBackend`` is ``ScipyBackend`` and ``JaxAssimuloBackend`` is
``AssimuloBackend`` (CVode), each on the compiled right-hand side with its
exact Jacobian. ``CasadiBackend`` integrates it with CasADi's CVODES, or IDAS
when the unit has algebraic states. Give one to a unit as its integrator; see
``_CompiledModelBackend`` for what they share and refuse.

``TracedModel`` records the ``unit_model`` of a ``MultiPhaseVessel`` or a
``ConcurrentVessel`` once, with stand-in values (a trace), and compiles the
record. Nothing about the vessel is rewritten for this: the code it runs
through follows the rules of ``PharmaPy.xp``. The result runs without the
Python objects and gives exact Jacobians, which the other integrator backends
form by difference quotients. It can also be used on its own.

Solving again
-------------
A compiled model is meant to be kept and reused over many solves, because
compiling takes about a second and a call takes well under a millisecond.

- Numbers declared as parameters (``PharmaPy.Parameters``) are inputs of the
  compiled functions. They are read from their owners before each solve
  (``refresh_parameters``), so changing them costs nothing.
- Every other number the right-hand side reads is frozen when the model is
  compiled. ``TracedModel.reusable_for`` compares the compiled model with the
  unit before each solve, and compiles again with a warning if one has
  changed. ``check_undeclared=False`` on a backend leaves the comparison out,
  and inside the backend's ``compared_once()``, as during
  ``ParameterEstimation.estimate``, only the first solve is compared.

Sensitivities
-------------
``JaxAssimuloBackend`` computes the sensitivities to the declared parameters
exactly (``eval_sens=True``): ``TracedModel.sens_rhs`` for the solver states,
``TracedOutputs`` for the output states, and ``TracedEvents`` for the jump
at an event whose rates jump.

JAX and CasADi are optional. They are imported when a backend is built or a
model is compiled, not when this module is imported.
"""

import contextlib
import warnings
from time import perf_counter

import numpy as np

from PharmaPy import xp
from PharmaPy._assimulo import Explicit_Problem
from PharmaPy.Errors import PharmaPyNonImplementedError, PharmaPyTypeError
from PharmaPy.IntegratorBackends import (AssimuloBackend, IntegratorBackend,
                                         ScipyBackend, _AssimuloOptions,
                                         attach_assimulo_events)
from PharmaPy.Parameters import Parameters

# ---------------------------------------------------------------------
# Comparing the compiled model with the unit (TracedModel.mismatch)
# ---------------------------------------------------------------------

# Largest difference between the compiled and the numeric rate of one state
# that still counts as rounding [-], relative to the size of the terms that
# make up the rate (``_term_sizes``). Measured on the 18 vessel forms of
# tests/test_traced_right_hand_side.py, at the start and along 600 s solves:
# at most 5e-15 when nothing changed, and 1e-9 to 6e-6 when a feed flow or a
# kinetic constant that acts at the point changed by one part in a million.
# The value lies in the gap between the two.
MATCH_RTOL = 1e-10

# The same, relative to the largest term in the state's block [-]. It matters
# only where a state's own terms are next to nothing, such as the empty size
# classes of a distribution: there the difference reached 5e-5 of the state's
# own terms, but 5e-24 of the block's. Machine epsilon rounded down, so the
# largest states of a block are not judged more loosely than by rounding.
MATCH_BLOCK_RTOL = 1e-16

# Relative size of the random move from the start state to the nudged one
# [-]. A design choice: large enough that a controller's error is no longer
# zero, small enough to stay in the same regime.
NUDGE = 1e-3

# Seconds of production that fill a state that is zero in the nudged state,
# and how often this is repeated [s], [-]. Crystals make their higher moments
# from the lower ones, so mu_0 to mu_3 take four rounds. Only that the states
# are no longer zero matters, not by how much.
FILL_TIME = 1.0  # [s]
FILL_ROUNDS = 4  # [-]

# Times compared over the coming solve, besides its start [-]. A design
# choice between seeing short changes of a profile and the cost of a check,
# one numeric evaluation each. A whole check takes some 35 of them, where
# building the results of a solve takes one per reported time.
WINDOW_POINTS = 16

# Points of the last solve that are kept for the next comparison [-], at
# least; at most twice as many.
KEPT_POINTS = 8

# Share of the Jacobian columns of one solve that may be difference
# quotients before a backend warns [-] (TracedModel.jac). A design choice. A
# column is patched where an exact derivative is not finite: a power below
# one of a quantity at zero, such as a square root of a concentration in a
# custom rate law while the species is absent. The built-in rate laws keep
# such powers finite, and in one-hour solves of seven reactor and
# crystallizer forms on both JAX backends no column was patched. One state in
# twenty patched for a whole solve, or every state for one Jacobian in twenty,
# is past it: then the Jacobian is often not the exact one, which costs
# evaluations and may mean that an equation needs care at its boundary.
PATCHED_SHARE = 0.05

# CVODE's root tolerance in time, in roundings of the larger of the time and
# the last step [-]: SUNDIALS cvode.c sets ttol = (|t_n| + |h|) * uround *
# 100. The jump of the sensitivities at an event (JaxAssimuloBackend._side)
# looks for the two sides of the surface that far from the located event.
ROOT_TIME_ROUNDINGS = 100.0

# How often that distance is doubled before giving up [-]: 2**10, some 1000
# root tolerances, 2e-8 s at t = 1000 s, a design choice far below any step
# the solver takes. On the tank of tests/test_sensitivities.py four and five
# doublings took the volume past the rounding of the level.
SIDE_TRIES = 10

# Largest relative move of a coordinate in a central difference of the
# compiled Jacobians along a direction (TracedModel.jac_tangents) [-]: the
# cube root of machine epsilon, which balances the truncation error of a
# central difference, of order step**2, with its rounding error, of order
# eps / step.
CENTRAL_STEP = np.cbrt(np.finfo(float).eps)


def import_jax():
    """
    Import JAX and set it to double precision.

    Returns
    -------
    module
        ``jax``.

    Raises
    ------
    ImportError
        If JAX is not installed, with how to install it.

    Notes
    -----
    JAX computes in single precision by default, which would cost eight
    digits without a word, so the setting is not optional. It is a setting of
    the whole process: other JAX code in it then computes in double precision
    too.
    """
    try:
        import jax
    except ImportError as error:
        raise ImportError(
            "Compiling a right-hand side needs JAX, which is not installed. "
            "Install it with: python -m pip install \"jax>=0.7.1\" "
            "(Python 3.11 or newer; the CPU version is enough)."
        ) from error

    jax.config.update("jax_enable_x64", True)

    return jax


def import_casadi():
    """
    Import CasADi.

    Returns
    -------
    module
        ``casadi``.

    Raises
    ------
    ImportError
        If CasADi is not installed, with how to install it.
    """
    try:
        import casadi
    except ImportError as error:
        raise ImportError(
            "CasadiBackend needs CasADi, which is not installed. Install it "
            "with: python -m pip install \"casadi>=3.7.2\"."
        ) from error

    return casadi


def _own_event_handlers(unit):
    """
    Return the vessels of a unit that handle events in their own way.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        A unit, with the members of a ConcurrentVessel.

    Returns
    -------
    list of str
        ``Class.handle_event`` for each vessel whose ``handle_event`` is not
        that of ``MultiPhaseVessel`` or ``ConcurrentVessel``, on its class or
        on the vessel itself.
    """
    from PharmaPy.ConcurrentVessel import ConcurrentVessel
    from PharmaPy.MultiPhaseVessel import MultiPhaseVessel

    found = []

    for vessel in [unit] + list(getattr(unit, 'members', {}).values()):
        base = (ConcurrentVessel if isinstance(vessel, ConcurrentVessel)
                else MultiPhaseVessel)

        if ('handle_event' in vars(vessel)
                or type(vessel).handle_event is not base.handle_event):
            found.append(f"{type(vessel).__name__}.handle_event")

    return found


def _time_argument(time):
    """
    Return a time in the form the compiled functions take.

    Parameters
    ----------
    time : float
        Time [s].

    Returns
    -------
    numpy.ndarray
        Zero-dimensional, float64. Always the same type, because a Python
        float and a float64 are different inputs to JAX, and the second would
        start another trace.
    """
    return np.asarray(time, dtype=np.float64)


def _vector_argument(values):
    """
    Return states or parameters in the form the compiled functions take.

    Parameters
    ----------
    values : array-like
        Values in their own units.

    Returns
    -------
    numpy.ndarray
        One-dimensional, contiguous, float64.
    """
    return np.ascontiguousarray(values, dtype=np.float64).reshape(-1)


class TracedModel:
    """
    A unit's right-hand side compiled by JAX, with its exact derivatives.

    Parameters
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        Unit to compile, after ``compile_structure()`` and ``reset()``, as a
        solve leaves it before integrating.
    time : float
        Time the solve starts at [s].
    states : array-like
        Solver states at ``time``, shape ``(num_states,)``, each in its own
        units, as ``unit.create_solver_init_states()`` returns them.
    parameters : PharmaPy.Parameters.Parameters, optional
        Numbers to pass in rather than freeze.
    end_time : float, optional
        Time the solve ends at [s]. The compiled model is then also compared
        with the unit at times up to it.
    allow_hidden_state : bool, optional
        Compile, with a warning, a unit that keeps or changes state where the
        compiled model cannot see it, instead of refusing it: rates that
        depend on where it was evaluated before (``_check_memory``), or an
        event handler that may change the unit (``_check_event_handling``).
        Default False. A backend then guards its solves with ``guard``.

    Attributes
    ----------
    unit : MultiPhaseVessel or ConcurrentVessel
        The unit it was compiled from.
    counts : dict
        How often ``rhs``, ``jac`` and, for sensitivities, ``tangents``
        (``'sens'``) and ``jac_tangents`` (``'second'``) were called.
    patched_columns : int
        How many Jacobian columns were replaced by difference quotients
        because the exact derivative was not finite (see ``jac``).
    patched_directions : int
        How many directions of ``jac_tangents`` had entries replaced by
        central differences because the exact ones were not finite.
    traces : int
        How often the right-hand side was recorded; always 1.
    trace_seconds, jacobian_seconds : float
        Time taken to compile the right-hand side and the Jacobian [s].

    Raises
    ------
    ImportError
        If JAX is not installed.
    PharmaPyNonImplementedError
        If the unit holds something that cannot be recorded yet, naming it;
        or, without ``allow_hidden_state``, if its rates depend on the points
        it was evaluated at before (``_check_memory``) or an event handler
        may change it (``_check_event_handling``).
    RuntimeError
        If the compiled model does not reproduce the unit (``mismatch``).

    Notes
    -----
    Compiled in four steps:

    1. One numeric evaluation of the unit itself. A controller may set itself
       up on its first call, as ``DefaultContinuousVesselVolume`` takes its
       target from the first volume it sees. Were the trace the first call,
       it would keep a traced value.
    2. The unit is copied (``create_pseudo``), and the copy is recorded. A
       trace leaves traced values on the objects it runs through, and the
       unit has to stay numeric for its events and results.
    3. The first recording only notes the functions of time that a trace
       cannot follow, such as a temperature profile with an ``if``. Their
       values become inputs (``xp.time_inputs``) that are evaluated before
       each call.
    4. The second recording, of another copy, is compiled. Derivatives are
       taken from the compiled function, never by running the Python objects
       again.

    The scales of algebraic tear states (``ConcurrentVessel.tear_scales``) are
    chosen anew for every solve, so they are always inputs, beside the
    declared parameters.

    Methods take and return NumPy arrays.
    """

    def __init__(self, unit, time, states, parameters=None, end_time=None,
                 allow_hidden_state=False):
        self._jax = import_jax()
        self.unit = unit
        self.allow_hidden_state = bool(allow_hidden_state)
        self._check_event_handling(unit)

        states = _vector_argument(states)
        self.n_states = states.size
        self.start_time = float(time)  # [s]

        self.parameters = parameters
        self._all_inputs = Parameters(
            () if parameters is None else parameters.blocks)

        # As declared now: the caller may add to the same object later.
        self._signature = self._all_inputs.signature()

        if getattr(unit, '_tear_slices', None):
            self._all_inputs.add('tear_scales', unit, 'tear_scales')

        self._bound = None
        self.refresh_parameters()

        self.counts = {'rhs': 0, 'jac': 0, 'sens': 0, 'second': 0}
        self.patched_columns = 0
        self.patched_directions = 0
        self.traces = 0

        # Points (time [s], states) of the calls of ``rhs``, one in every
        # ``_keep_every``.
        self._kept = []
        self._keep_every = 1

        started = perf_counter()
        unit.unit_model(time, states)
        self._compile(unit, states)
        self.trace_seconds = perf_counter() - started  # [s]

        self._jac = None
        self.jacobian_seconds = None  # [s]
        self._jac_time = None

        # Compiled on first use, by jac_params, tangents and jac_tangents.
        self._jac_params = None
        self._tangents = None
        self._jac_tangents = {}
        self._directions = {}

        problem, start_rates = self._compare(unit, time, states, end_time)

        # With memory the comparison cannot tell anything else apart.
        if self._check_memory(unit, *start_rates):
            problem = None

        if problem is not None:
            raise RuntimeError(
                f"The compiled right-hand side of this {type(unit).__name__} "
                f"does not reproduce the unit's own: {problem}. The unit "
                "reads something a trace cannot follow, such as a live "
                "object through a plain function, or a controller branches "
                "on the type of the time or of a state.")

    # ------------------------------------------------------------------
    # Compiling
    # ------------------------------------------------------------------

    def _copy(self, unit):
        """
        Copy the unit for recording.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit to copy.

        Returns
        -------
        copied : MultiPhaseVessel or ConcurrentVessel
            The copy.
        bound : Parameters
            The parameters on the copy.
        """
        memo = {}
        copied = unit.create_pseudo(memo)

        return copied, self._all_inputs.bind(memo)

    def _record(self, copied, bound, function, time, states, params,
                **inputs):
        """
        Run a function of a copy of the unit on traced values.

        Parameters
        ----------
        copied : MultiPhaseVessel or ConcurrentVessel
            The copy to run.
        bound : Parameters
            The parameters on the copy.
        function : callable
            ``function(copied, time, states)``: the copy's right-hand side
            (``_unit_rates``), its output states (``TracedOutputs``) or its
            event functions (``TracedEvents``), as one array.
        time : traced array
            Time [s].
        states : traced array
            Solver states, each in its own units.
        params : traced array
            Parameters, each in its owner's units.
        **inputs
            ``record`` or ``supply``, as ``xp.time_inputs`` takes them.

        Returns
        -------
        values : traced array
            What ``function`` returns, in its units.
        context : xp.time_inputs
            The context it ran in.
        """

        def on_numbers(function, time):
            """Evaluate a function of time with numbers on the owners."""
            bound.assign(self.parameter_values)

            try:
                return function(time)
            finally:
                bound.assign(params)

        if bound.size:
            bound.assign(params)

            # As a solve does after its caller changed the unit, so that
            # what is derived from the parameters follows them, such as the
            # working copies of the feed streams. It forgets the tear scales,
            # which a solve sets afterwards too.
            copied.compile_structure()
            bound.assign(params)

        with xp.time_inputs(evaluate=on_numbers, **inputs) as context:
            values = self._jax.numpy.asarray(function(copied, time, states))

        return values, context

    @staticmethod
    def _unit_rates(copied, time, states):
        """
        Return a copy's right-hand side.

        Parameters
        ----------
        copied : MultiPhaseVessel or ConcurrentVessel
            The copy to run.
        time : traced array
            Time [s].
        states : traced array
            Solver states, each in its own units.

        Returns
        -------
        array-like
            ``copied.unit_model(time, states)``, in the states' units per
            second.
        """
        return copied.unit_model(time, states)

    def _compile(self, unit, states):
        """
        Record the right-hand side and compile it.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit to copy and record.
        states : numpy.ndarray
            Solver states at the start, each in its own units.

        Raises
        ------
        RuntimeError
            If the second recording meets other functions of time than the
            first.
        """
        start = _time_argument(self.start_time)
        recorded = []
        copied, bound = self._copy(unit)

        with xp.tracing_at(self.start_time):
            self._jax.eval_shape(
                lambda *args: self._record(copied, bound, self._unit_rates,
                                           *args, record=recorded)[0],
                start, states, self.parameter_values)

        self._input_shapes = [shape for shapes in recorded
                              for shape in shapes]
        self._time_functions = []
        copied, bound = self._copy(unit)

        def function(time, states, inputs, params):
            # Runs only while JAX records. Another run would start from the
            # traced values this one leaves on the copy, so it is refused.
            self.traces += 1

            if self.traces > 1:
                raise RuntimeError(
                    "The right-hand side was traced a second time. Call the "
                    "compiled functions through TracedModel's methods, which "
                    "keep the type and shape of the arguments fixed.")

            rates, context = self._record(copied, bound, self._unit_rates,
                                          time, states, params,
                                          supply=inputs)

            if context.used != len(inputs):
                raise RuntimeError(
                    "The trace met different functions of time the second "
                    "time through, so they cannot be passed in as inputs.")

            self._time_functions = context.functions

            return rates

        self._rhs = self._jax.jit(function)
        placeholder = [np.zeros(shape) for shape in self._input_shapes]

        with xp.tracing_at(self.start_time):
            self._rhs(start, states, placeholder,
                      self.parameter_values).block_until_ready()

        # The functions of time belong to the copy and may read declared
        # parameters, so its owners hold numbers from here on.
        self._bound = bound
        self.refresh_parameters()

    def refresh_parameters(self):
        """Read the parameters' current values from their owners."""
        self.parameter_values = _vector_argument(self._all_inputs.values())

        if self._bound is not None:
            self._bound.assign(self.parameter_values)

    # ------------------------------------------------------------------
    # Compiled functions
    # ------------------------------------------------------------------

    def _inputs(self, time):
        """
        Evaluate the functions of time that the trace could not follow.

        Parameters
        ----------
        time : float
            Time [s].

        Returns
        -------
        list of numpy.ndarray
            Their values in the order the compiled function takes them, each
            in its own units.

        Raises
        ------
        RuntimeError
            If a function returns another structure or shape than at the time
            the model was compiled.
        """
        values = []

        for function in self._time_functions:
            leaves, _ = xp._flatten(function(float(time)))
            values += [np.asarray(leaf, dtype=np.float64) for leaf in leaves]

        shapes = [value.shape for value in values]

        if shapes != self._input_shapes:
            raise RuntimeError(
                f"The functions of time return values of shapes {shapes} at "
                f"t={float(time):g} s, but {self._input_shapes} at "
                f"t={self.start_time:g} s, where the model was compiled.")

        return values

    def _arguments(self, time, states, params=None):
        """
        Return the arguments of the compiled functions.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, each in its own units.
        params : array-like, optional
            Every input in ``parameter_values``' order and units, to use
            instead of the values ``refresh_parameters`` last read.

        Returns
        -------
        tuple
            Time, states, values of the functions of time, and parameters.
        """
        return (_time_argument(time), _vector_argument(states),
                self._inputs(time),
                self.parameter_values if params is None
                else _vector_argument(params))

    def _rates(self, time, states, params=None):
        """
        Evaluate the compiled right-hand side, without counting the call.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, each in its own units.
        params : array-like, optional
            As ``_arguments`` takes it.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_states,)``, in the states' units per second.
        """
        return np.array(self._rhs(*self._arguments(time, states, params)),
                        dtype=float)

    def rhs(self, time, states, params=None):
        """
        Return the compiled right-hand side.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.
        params : array-like, optional
            Every input, shape ``(parameter_values.size,)``, in the order
            and units of ``parameter_values``, instead of the values
            ``refresh_parameters`` last read.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_states,)``: each state's derivative, in its units per
            second, and the residual of an algebraic state.

        Notes
        -----
        Some of the points are kept for ``mismatch``, spread evenly over the
        calls.
        """
        if self.counts['rhs'] % self._keep_every == 0:
            self._kept.append((float(time), np.array(states, dtype=float)))

            if len(self._kept) > 2 * KEPT_POINTS:
                self._kept = self._kept[::2]
                self._keep_every *= 2

        self.counts['rhs'] += 1

        return self._rates(time, states, params)

    def _jacobian(self, time, states, params=None):
        """
        Evaluate the Jacobian of ``jac``, without counting the call.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, each in its own units.
        params : array-like, optional
            As ``_arguments`` takes it.

        Returns
        -------
        jacobian : numpy.ndarray
            As ``jac`` returns it.
        patched : int
            How many columns are difference quotients.
        """
        arguments = self._arguments(time, states, params)

        if self._jac is None:
            started = perf_counter()
            self._jac = self._jax.jit(self._jax.jacfwd(self._rhs, argnums=1))
            self._jac(*arguments).block_until_ready()
            self.jacobian_seconds = perf_counter() - started  # [s]

        jacobian = np.array(self._jac(*arguments), dtype=float)
        bad = np.flatnonzero(~np.isfinite(jacobian).all(axis=0))

        if bad.size:
            states = arguments[1]
            base = self._rates(time, states, params)

            for column in bad:
                step = self._difference_step(states[column])
                shifted = states.copy()
                shifted[column] += step
                jacobian[:, column] = (self._rates(time, shifted, params)
                                       - base) / step

        return jacobian, bad.size

    def jac(self, time, states, params=None):
        """
        Return the exact derivative of the right-hand side by the states.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.
        params : array-like, optional
            Every input, as ``rhs`` takes it.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_states, n_states)``, row i and column j in the units of
            state i per second and per unit of state j.

        Notes
        -----
        The exact derivative is infinite where a fractional power meets zero,
        such as a square root of a concentration at zero in a custom rate
        law. Such a
        column is replaced by a forward difference, the finite slope that
        any other backend would use there, and counted in
        ``patched_columns``.
        """
        jacobian, patched = self._jacobian(time, states, params)

        self.counts['jac'] += 1
        self.patched_columns += patched

        return jacobian

    @staticmethod
    def _difference_step(value):
        """
        Return the step of a forward difference.

        Parameters
        ----------
        value : float
            The number that is varied, in its own units.

        Returns
        -------
        float
            ``sqrt(eps) * max(1, |value|)``, in the units of ``value``: the
            usual balance between the truncation and the rounding error of a
            forward difference.
        """
        return np.sqrt(np.finfo(float).eps) * max(1.0, abs(float(value)))

    def jac_time(self, time, states, params=None, rates=None):
        """
        Return the derivative of the right-hand side by the time.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.
        params : array-like, optional
            Every input, as ``rhs`` takes it.
        rates : array-like, optional
            The rates at this point [state units/s], when known: the
            forward difference below then evaluates the rates once.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_states,)``, in the states' units per second squared.

        Notes
        -----
        Exact when the trace followed everything that depends on the time.
        JAX cannot differentiate a function of time that is evaluated outside
        the compiled function (``xp.time_inputs``), so with one of those this
        is a forward difference.
        """
        if self._time_functions:
            step = self._difference_step(time)  # [s]
            base = (self._rates(time, states, params) if rates is None
                    else np.asarray(rates, dtype=float))  # [units/s]

            return (self._rates(time + step, states, params) - base) / step

        if self._jac_time is None:
            self._jac_time = self._jax.jit(
                self._jax.jacfwd(self._rhs, argnums=0))

        return np.array(self._jac_time(*self._arguments(time, states,
                                                        params)),
                        dtype=float)

    # ------------------------------------------------------------------
    # Sensitivities
    # ------------------------------------------------------------------

    def jac_params(self, time, states, params=None):
        """
        Return the exact derivative of the right-hand side by the inputs.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.
        params : array-like, optional
            Every input, as ``rhs`` takes it.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_states, parameter_values.size)``, row i and column j
            in the units of state i per second and per unit of input j:
            every declared parameter, then the tear scales.

        Notes
        -----
        A column whose exact derivative is not finite is replaced by a
        forward difference, as ``jac`` does: a reaction order declared as a
        parameter, with the species at zero, gives 0 times infinity.
        """
        arguments = self._arguments(time, states, params)

        if self._jac_params is None:
            self._jac_params = self._jax.jit(
                self._jax.jacfwd(self._rhs, argnums=3))

        jacobian = np.array(self._jac_params(*arguments), dtype=float)
        bad = np.flatnonzero(~np.isfinite(jacobian).all(axis=0))

        if bad.size:
            values = arguments[3].copy()
            base = self._rates(time, states, values)

            for column in bad:
                step = self._difference_step(values[column])
                shifted = values.copy()
                shifted[column] += step
                jacobian[:, column] = (self._rates(time, states, shifted)
                                       - base) / step

        return jacobian

    def _parameter_directions(self, free_index):
        """
        Return unit directions along the free inputs.

        Parameters
        ----------
        free_index : array-like of int
            Positions of the free parameters in ``parameter_values``.

        Returns
        -------
        numpy.ndarray
            Shape ``(len(free_index), parameter_values.size)``, one row of
            the identity per free parameter [-]; kept for the next call.
        """
        key = tuple(int(index) for index in free_index)

        if key not in self._directions:
            self._directions[key] = np.ascontiguousarray(
                np.eye(self.parameter_values.size)[list(key)])

        return self._directions[key]

    def tangents(self, time, states, state_directions, parameter_directions,
                 params=None):
        """
        Return the rates' derivatives along pairs of directions, exactly.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.
        state_directions : array-like
            Shape ``(n_states, k)``: column j moves every state, in its own
            units per unit of the direction.
        parameter_directions : array-like
            Shape ``(k, parameter_values.size)``: row j moves every input,
            in its own units per unit of the direction.
        params : array-like, optional
            Every input, as ``rhs`` takes it.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_states, k)``: column j is d(rhs)/d(states) times
            column j of ``state_directions`` plus d(rhs)/d(inputs) times row
            j of ``parameter_directions``, in the states' units per second
            per unit of the direction.

        Notes
        -----
        One forward-mode derivative per column, mapped over the columns in
        one compiled call; neither Jacobian is formed. Where a result is not
        finite (see ``jac``), the Jacobians with their non-finite columns
        replaced are used instead.
        """
        if self._tangents is None:
            self._tangents = _tangent_function(self._jax, self._rhs)

        state_directions = np.ascontiguousarray(
            np.reshape(state_directions, (self.n_states, -1)),
            dtype=np.float64)
        parameter_directions = np.ascontiguousarray(
            np.reshape(parameter_directions, (state_directions.shape[1], -1)),
            dtype=np.float64)
        arguments = self._arguments(time, states, params)

        self.counts['sens'] += 1

        out = np.array(self._tangents(*arguments, state_directions,
                                      parameter_directions), dtype=float)

        if not np.isfinite(out).all():
            values = arguments[3]
            out = (self._jacobian(time, states, values)[0] @ state_directions
                   + self.jac_params(time, states, values)
                   @ parameter_directions.T)

        return out

    def sens_rhs(self, time, states, sens, free_index, params=None):
        """
        Return the right-hand side of the forward sensitivity equations.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.
        sens : array-like
            Shape ``(n_states, len(free_index))``: d(states)/d(free
            parameters), each in its state's units per unit of its
            parameter.
        free_index : array-like of int
            Positions of the free parameters in ``parameter_values``.
        params : array-like, optional
            Every input, as ``rhs`` takes it.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_states, len(free_index))``: d(rhs)/d(states) @ sens +
            d(rhs)/d(params)[:, free_index], exact, in the states' units per
            second per unit of each parameter.
        """
        return self.tangents(time, states, sens,
                             self._parameter_directions(free_index), params)

    def jac_tangents(self, time, states, time_directions, state_directions,
                     parameter_directions, params=None,
                     blocks=("time", "states", "params")):
        """
        Return the Jacobians' derivatives along directions, exactly.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.
        time_directions : array-like
            Shape ``(k,)``: entry j moves the time, in seconds per unit of
            direction j.
        state_directions : array-like
            Shape ``(n_states, k)``: column j moves every state, in its own
            units per unit of the direction.
        parameter_directions : array-like
            Shape ``(k, parameter_values.size)``: row j moves every input,
            in its own units per unit of the direction.
        params : array-like, optional
            Every input, as ``rhs`` takes it.
        blocks : sequence of str, optional
            The Jacobians to differentiate: ``'time'`` (``jac_time``),
            ``'states'`` (``jac``) and ``'params'`` (``jac_params``).

        Returns
        -------
        dict
            ``{block: array}``, ``'time'`` of shape ``(n_states, k)``,
            ``'states'`` of ``(n_states, n_states, k)`` and ``'params'`` of
            ``(n_states, parameter_values.size, k)``. Slice ``[..., j]`` is
            the derivative of that Jacobian along direction j, in its units
            per unit of the direction: the second derivatives of the rates.

        Raises
        ------
        PharmaPyNonImplementedError
            If a direction moves the time and the model reads a function of
            time the trace could not follow (``xp.time_inputs``), which JAX
            cannot differentiate.

        Notes
        -----
        One forward-mode derivative of each compiled Jacobian per
        direction, mapped over the directions in one compiled call per
        block, compiled at its first use once per model (and, as JAX
        compiles, once per number of directions).

        An entry that is not finite, as next to a Jacobian entry that is
        itself infinite (see ``jac``), is replaced by the central
        difference of the Jacobians, those of ``jac`` and ``jac_params``
        with their patched columns, at the point moved by plus and minus
        h along its direction. The step h moves no coordinate z_i by more
        than ``CENTRAL_STEP`` times the larger of 1 and |z_i|. Each such
        direction is counted in ``patched_directions``.
        """
        jax = self._jax
        time_directions = np.ascontiguousarray(
            np.reshape(time_directions, -1), dtype=np.float64)
        directions = time_directions.size
        state_directions = np.ascontiguousarray(
            np.reshape(state_directions, (self.n_states, directions)),
            dtype=np.float64)
        parameter_directions = np.ascontiguousarray(
            np.reshape(parameter_directions, (directions, -1)),
            dtype=np.float64)

        if self._time_functions and np.any(time_directions):
            raise PharmaPyNonImplementedError(
                "The second derivatives along the time are not available "
                "for a model that reads functions of time the trace could "
                "not follow, which JAX cannot differentiate.")

        arguments = self._arguments(time, states, params)
        self.counts['second'] += 1
        derivatives = {}

        for block in blocks:
            if block not in self._jac_tangents:
                self._jac_tangents[block] = _jacobian_tangent_function(
                    jax, self._rhs, JACOBIAN_ARGUMENTS[block])

            derivatives[block] = np.array(self._jac_tangents[block](
                *arguments, time_directions, state_directions,
                parameter_directions), dtype=float)

        patched = sorted({
            int(column) for values in derivatives.values()
            for column in np.flatnonzero(~np.isfinite(
                values.reshape(-1, directions)).all(axis=0))})

        for column in patched:
            differences = self._jacobian_differences(
                time, arguments[1], arguments[3], time_directions[column],
                state_directions[:, column], parameter_directions[column],
                blocks)

            for block, values in derivatives.items():
                entries = values[..., column]  # a view into values
                bad = ~np.isfinite(entries)
                entries[bad] = differences[block][bad]

        self.patched_directions += len(patched)

        return derivatives

    def _jacobian_differences(self, time, states, params, time_direction,
                              state_direction, parameter_direction, blocks):
        """
        Return central differences of the Jacobians along one direction.

        Parameters
        ----------
        time : float
            Time [s].
        states : numpy.ndarray
            Solver states, each in its own units.
        params : numpy.ndarray
            Every input, in the order and units of ``parameter_values``.
        time_direction : float
            How far the direction moves the time [s per unit of it].
        state_direction : numpy.ndarray
            How far it moves each state, in its units per unit of it.
        parameter_direction : numpy.ndarray
            How far it moves each input, in its units per unit of it.
        blocks : sequence of str
            As ``jac_tangents`` takes them.

        Returns
        -------
        dict
            ``{block: array}``, shaped as ``jac_tangents`` gives one
            direction of each: zero for a direction that moves nothing.
        """
        point = np.concatenate(([float(time)], states, params))
        direction = np.concatenate(([time_direction], state_direction,
                                    parameter_direction))
        reach = np.max(np.abs(direction) / np.maximum(1.0, np.abs(point)),
                       initial=0.0)  # [-] per unit of the direction

        jacobians = {
            "time": lambda *point: self.jac_time(*point),
            "states": lambda *point: self._jacobian(*point)[0],
            "params": lambda *point: self.jac_params(*point),
        }

        if not reach > 0:
            return {block: np.zeros_like(jacobians[block](time, states,
                                                          params))
                    for block in blocks}

        step = CENTRAL_STEP / reach  # [units of the direction]
        ends = []

        for sign in (1.0, -1.0):
            moved = (time + sign * step * time_direction,
                     states + sign * step * state_direction,
                     params + sign * step * parameter_direction)
            ends.append({block: jacobians[block](*moved)
                         for block in blocks})

        return {block: (ends[0][block] - ends[1][block]) / (2.0 * step)
                for block in blocks}

    def casadi_function(self, name="pharmapy_rhs", free_index=None):
        """
        Return the compiled right-hand side as a CasADi function.

        Parameters
        ----------
        name : str, optional
            Name of the function in CasADi.
        free_index : array-like of int, optional
            Positions of the free parameters in ``parameter_values``, for
            CasADi's forward sensitivities. None gives the function of time
            and states only.

        Returns
        -------
        casadi.Function
            ``f(t, x)``: time [s], shape ``(1, 1)``, and solver states, shape
            ``(n_states, 1)``, each in its own units, to ``rhs`` [state
            units/s]. Its Jacobian is ``jac_time`` and ``jac``. Keep the
            object as long as anything built on it is used: CasADi does not
            keep the Python objects behind it alive. With ``free_index``,
            ``f(t, x, p)``, with the free parameters ``p``, shape ``(k,
            1)``, each in its owner's units, and their Jacobian block from
            ``jac_params`` (``_casadi_sensitivity_rhs``).

        Raises
        ------
        ImportError
            If CasADi is not installed.

        Notes
        -----
        CasADi evaluates it numerically, through Python, and cannot see
        inside it: no sparsity, no generated code. Without ``free_index``
        it has no second derivatives. Declared parameters enter with the
        values ``refresh_parameters`` last read, except the free ones of
        ``p``.
        """
        if free_index is None:
            return _casadi_rhs(self, name)

        return _casadi_sensitivity_rhs(self, name, free_index)

    # ------------------------------------------------------------------
    # Still the unit's model?
    # ------------------------------------------------------------------

    def _nudged(self, time, states):
        """
        Move every state a little, and fill those that are zero.

        Parameters
        ----------
        time : float
            Time [s].
        states : numpy.ndarray
            Solver states, each in its own units.

        Returns
        -------
        numpy.ndarray
            ``states`` with each entry moved by up to ``NUDGE`` of itself,
            always by the same random numbers. An entry at zero gets what the
            compiled model produces of it in ``FILL_TIME``, in up to
            ``FILL_ROUNDS`` rounds.
        """
        moves = np.random.default_rng(0).uniform(-NUDGE, NUDGE, states.size)
        nudged = states * (1 + moves)

        for _ in range(FILL_ROUNDS):
            empty = nudged == 0

            if not empty.any():
                break

            made = self._rates(time, nudged) * FILL_TIME  # [state units]
            fill = empty & np.isfinite(made) & (made > 0)
            nudged[fill] = made[fill]

        return nudged

    def _term_sizes(self, time, states):
        """
        Return the size of the terms each rate is the sum of.

        Parameters
        ----------
        time : float
            Time [s].
        states : numpy.ndarray
            Solver states, each in its own units.

        Returns
        -------
        numpy.ndarray
            ``sum_j |d f_i / d y_j| |y_j|``, shape ``(n_states,)``, in the
            states' units per second.

        Notes
        -----
        A rate can be nearly zero while inflow, outflow and reaction are not,
        so rounding has to be measured against the terms. To first order this
        sum is how much rate i moves when every state moves by its own size,
        so machine epsilon times it is the effect of rounding the states, the
        standard componentwise condition estimate of a function.
        """
        jacobian, _ = self._jacobian(time, states)
        sizes = np.abs(jacobian) @ np.abs(states)

        return np.where(np.isfinite(sizes), sizes, 0.0)

    def mismatch(self, unit, time, states, end_time=None):
        """
        Compare the compiled model with the unit.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit to compare with, after ``compile_structure()`` and
            ``create_solver_init_states()``. It is evaluated at each point
            and left at ``time`` and ``states``.
        time : float
            Time the coming solve starts at [s].
        states : array-like
            Solver states at ``time``, each in its own units.
        end_time : float, optional
            Time the coming solve ends at [s].

        Returns
        -------
        str or None
            None when the two agree at every point. Otherwise the point and
            the state that differ the most.

        Notes
        -----
        The points are the start state; a nudged state, in which no error of
        a controller is zero and crystals are present wherever the model
        makes some; that state at ``WINDOW_POINTS`` times spread evenly up to
        ``end_time``; and up to ``2 * KEPT_POINTS`` points of the last solve.

        Each state is compared on its own scale: the rates of state i may
        differ by ``MATCH_RTOL`` times the size of its own terms
        (``_term_sizes``), plus ``MATCH_BLOCK_RTOL`` times the largest terms
        in its block. One scale for the whole vector would let the number
        density, with rates of 1e11, hide any change in a species mass, with
        rates of 1e-5, and one scale per block would let the solvent hide a
        trace species.

        What this does not see:

        - a change too small to pass the tolerance;
        - a change of a profile that begins and ends between two of the
          compared times;
        - a number that has no effect at any of the points, such as a
          dissolution constant when the solution was supersaturated
          throughout the last solve and is so at the start;
        - a small change where a term nearly vanishes by itself, such as the
          exponent 1e-5 of a secondary nucleation law, which moved the rates
          by 1e-11 when it changed by one part in a million.

        Declare such numbers as parameters.
        """
        return self._compare(unit, time, states, end_time)[0]

    def _compare(self, unit, time, states, end_time=None):
        """
        Compare the compiled model with the unit; see ``mismatch``.

        Parameters
        ----------
        unit, time, states, end_time
            As ``mismatch`` takes them.

        Returns
        -------
        problem : str or None
            As ``mismatch`` returns it.
        start_rates : tuple of numpy.ndarray
            The unit's own rates at the start state, evaluated first and
            evaluated last, each in the states' units per second.
        """
        states = _vector_argument(states)
        start_sizes = self._term_sizes(time, states)
        nudged = self._nudged(time, states)
        nudged_sizes = self._term_sizes(time, nudged)

        # The start state first, because a controller may set itself up from
        # the first point it sees.
        points = [(time, states, start_sizes), (time, nudged, nudged_sizes)]

        if end_time is not None:
            window = np.linspace(time, end_time, WINDOW_POINTS + 1)[1:]  # [s]
            points += [(when, nudged, nudged_sizes) for when in window]

        points += [(when, at, self._term_sizes(when, at))
                   for when, at in self._kept]

        # And last, which leaves the unit there. It also shows a unit whose
        # rates depend on the point evaluated before, not only on this one.
        points.append((time, states, start_sizes))

        worst = 1.0  # [-], difference over tolerance
        problem = None
        numeric_rates = []  # [state units/s]

        for when, at, sizes in points:
            excess, description, numeric = self._point_gap(unit, when, at,
                                                           sizes)
            numeric_rates.append(numeric)

            if excess > worst:
                worst, problem = excess, description

        return problem, (numeric_rates[0], numeric_rates[-1])

    def _point_gap(self, unit, time, states, sizes):
        """
        Compare the compiled and the unit's rates at one point.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit to compare with; it is evaluated at the point.
        time : float
            Time [s].
        states : numpy.ndarray
            Solver states, each in its own units.
        sizes : numpy.ndarray
            ``_term_sizes`` at the point [state units/s].

        Returns
        -------
        excess : float
            The largest gap over what it may be (``mismatch``) [-]. Above 1
            the two differ.
        description : str
            Where it is, with both rates and the gap.
        numeric : numpy.ndarray
            The unit's rates [state units/s].
        """
        numeric = np.array(unit.unit_model(time, states), dtype=float)
        compiled = self._rates(time, states)

        same = (numeric == compiled) | (np.isnan(numeric)
                                        & np.isnan(compiled))
        sizes = np.where(np.isfinite(numeric), np.abs(numeric), 0) + sizes
        worst, description = 0.0, ""

        for key, block in unit.solver_state_collection.slices.items():
            allowed = (MATCH_RTOL * sizes[block]
                       + MATCH_BLOCK_RTOL * np.max(sizes[block], initial=0.0))
            gap = np.abs(numeric[block] - compiled[block])
            gap = np.where(np.isfinite(gap), gap, np.inf)

            with np.errstate(divide='ignore', invalid='ignore'):
                excess = np.where(same[block], 0.0, gap / allowed)  # [-]

            index = int(np.argmax(excess))

            if excess[index] > worst:
                worst = float(excess[index])
                name = unit.solver_state_collection.format_key(key)
                description = (
                    f"at t={float(time):g} s the rate of {name}[{index}] is "
                    f"{numeric[block][index]:.6g} for the unit and "
                    f"{compiled[block][index]:.6g} compiled, a gap of "
                    f"{gap[index]:.3g} where {allowed[index]:.3g} is "
                    "rounding")

        return worst, description, numeric

    def guard(self, unit, time, states):
        """
        Compare the compiled model with the unit at one point of a solve.

        For a unit compiled with ``allow_hidden_state``; the backends
        call it at every located event and at the end of every solve.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            The unit being solved. It is evaluated at the point.
        time : float
            Time [s].
        states : array-like
            Solver states, each in its own units.

        Returns
        -------
        str or None
            None when the two agree by ``mismatch``'s rule, else where they
            differ most.

        Notes
        -----
        The comparison is at the nudged state (``_nudged``), as after
        compiling. An event lies on a switching surface, where the two can
        take different branches by rounding alone, such as an outlet that
        opens at a target volume; memory moves the rates on either side.

        Costs one evaluation of the unit and of the compiled rates and
        Jacobian, and up to ``FILL_ROUNDS`` more of the compiled rates.
        """
        nudged = self._nudged(time, _vector_argument(states))
        excess, description, _ = self._point_gap(
            unit, time, nudged, self._term_sizes(time, nudged))

        return description if excess > 1 else None

    def _check_event_handling(self, unit):
        """
        Find event handling that may change the unit within a solve.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit to compile, after ``compile_structure()``.

        Raises
        ------
        PharmaPyNonImplementedError
            Without ``allow_hidden_state``, if the unit or a member of it
            overrides ``handle_event``, or a compiled event has a callback,
            naming them.

        Warns
        -----
        RuntimeWarning
            For the same, with ``allow_hidden_state``.

        Notes
        -----
        Events are handled on the unit, not on the compiled model. The
        handlers of ``MultiPhaseVessel`` and ``ConcurrentVessel`` change
        nothing; they only decide whether the run ends. Another handler may
        change a number the compiled model froze, and the solve would go on
        with the old one. The backends read the declared parameters again
        after every event, so a handler that changes a declared number takes
        effect at once.
        """
        found = _own_event_handlers(unit)

        for event in unit.compiled_events:
            # StateEvent spells the field ``callbakc``; nothing calls it yet.
            if (getattr(event, 'callbakc', None) is not None
                    or getattr(event, 'callback', None) is not None):
                found.append(f"the callback of event {event.name!r}")

        if not found:
            return

        what = (f"This {type(unit).__name__} handles events in its own way "
                f"({', '.join(found)}), on the unit, where the compiled "
                "model cannot see what the handler changes.")

        if self.allow_hidden_state:
            warnings.warn(
                f"{what} It is compiled because allow_hidden_state is set: "
                "the declared parameters are read again after every event, "
                "and every located event and the end of every solve compare "
                "the compiled model with the unit.", RuntimeWarning,
                stacklevel=3)
            return

        raise PharmaPyNonImplementedError(
            f"{what} A change to a number that is not declared would be "
            "ignored for the rest of the solve. Declare what the handler "
            "changes (PharmaPy.Parameters), which is read again after every "
            "event, and give the backend allow_hidden_state=True, which also "
            "compares the compiled model with the unit after every event "
            "and at the end of every solve.")

    def _check_memory(self, unit, first, last):
        """
        Find a unit whose rates depend on where it was evaluated before.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            The unit compiled.
        first, last : numpy.ndarray
            Its own rates at the start state, evaluated first and evaluated
            last by ``_compare``, with the other points in between [state
            units/s].

        Returns
        -------
        bool
            True if the two differ and ``allow_hidden_state`` is set.

        Raises
        ------
        PharmaPyNonImplementedError
            If the two are not exactly equal and the unit is not allowed to
            depend on its history, naming the state that moved most.

        Warns
        -----
        RuntimeWarning
            If they differ and it is allowed.

        Notes
        -----
        Memory kept as a Python attribute, such as an integral term that a
        controller adds to at each call, or read from the live vessel, whose
        phases hold the last point evaluated, is frozen by the trace at its
        value at compiling, and the compiled model would then be wrong within
        a solve without a warning. The same evaluation at the same point gives
        the same numbers bit for bit unless something kept memory, so no
        tolerance is used. It costs no evaluation of its own and runs once
        per compilation, not before every solve.

        Memory that only moves in conditions none of the compared points
        reaches is not seen. Without ``end_time`` every point is at the start
        time, so memory of time differences is not seen either; the backends
        always give it.
        """
        if np.array_equal(first, last, equal_nan=True):
            return False

        with np.errstate(invalid='ignore'):
            moved = np.abs(last - first)  # [state units/s]

        index = int(np.argmax(np.where(np.isnan(moved), np.inf, moved)))
        key = next(key for key, block in
                   unit.solver_state_collection.slices.items()
                   if block.start <= index < block.stop)
        name = unit.solver_state_collection.format_key(key)
        position = index - unit.solver_state_collection.slices[key].start

        found = (
            f"The rates of this {type(unit).__name__} at its start state "
            "changed after it was evaluated at other points: the rate of "
            f"{name}[{position}] went from {first[index]:.6g} to "
            f"{last[index]:.6g}.")

        if self.allow_hidden_state:
            warnings.warn(
                f"{found} It is compiled as it is now, because "
                "allow_hidden_state is set: every located event and "
                "the end of every solve compare the compiled model with the "
                "unit, warn if they differ and compile again for the next "
                "solve.", RuntimeWarning, stacklevel=3)

            return True

        raise PharmaPyNonImplementedError(
            f"{found} Something on the unit keeps memory between "
            "evaluations, such as a controller that adds to an integral "
            "term in actuate or update_state, or one that reads the live "
            "vessel, whose phases hold the last point evaluated. A compiled "
            "model would freeze it and give wrong results without a "
            "warning. Read the vessel through the arguments a controller is "
            "given, and keep memory as solver states: a controller declares "
            "them in Controller.solver_states, gives their rates in "
            "get_solver_state_rates and reads them from completed_state, "
            "and the compiled model receives them. To run it "
            "anyway, give the backend allow_hidden_state=True: each "
            "located event and the end of each solve then cost one more "
            "evaluation of the unit and of the compiled model, and a "
            "difference gives a warning and a new compilation.")

    def reusable_for(self, unit, time, states, parameters=None,
                     end_time=None, check=True):
        """
        Return a model that computes what the unit does now.

        Integrator backends call this at the start of every solve after the
        first, once the unit's ``compile_structure()`` and
        ``create_solver_init_states()`` have run.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit about to be solved.
        time : float
            Time the solve starts at [s].
        states : array-like
            Solver states at ``time``, each in its own units.
        parameters : PharmaPy.Parameters.Parameters, optional
            Declared parameters of the coming solve.
        end_time : float, optional
            Time the solve ends at [s].
        check : bool, optional
            Compare the model with the unit. Default True. False trusts that
            every number that changed is declared: the change of another one
            is ignored without a word.

        Returns
        -------
        TracedModel
            This model with the declared parameters' current values, or a new
            one.

        Warns
        -----
        RuntimeWarning
            If a number that is not declared has changed, so that the model
            had to be compiled again.

        Notes
        -----
        Another unit, another number of states or another declaration needs a
        new model, which is compiled without a warning. Otherwise
        ``mismatch`` decides; see there for what it does not see.
        """
        states = _vector_argument(states)
        declared = () if parameters is None else parameters.signature()

        if (unit is self.unit and states.size == self.n_states
                and declared == self._signature):
            self.refresh_parameters()
            problem = (self.mismatch(unit, time, states, end_time) if check
                       else None)

            if problem is None:
                # The next comparison is about the solve that starts now.
                self._kept = []
                self._keep_every = 1

                return self

            warnings.warn(
                f"This {type(unit).__name__} changed since its right-hand "
                f"side was compiled: {problem}. It is compiled again, which "
                f"took {self.trace_seconds + self.jacobian_seconds:.1f} s "
                "last time. To change a number from solve to solve without "
                "compiling, declare it (PharmaPy.Parameters).",
                RuntimeWarning, stacklevel=2)

        return TracedModel(unit, time, states, parameters, end_time,
                           self.allow_hidden_state)


# ---------------------------------------------------------------------
# Sensitivities: derivatives of compiled functions
# ---------------------------------------------------------------------

def _tangent_function(jax, compiled, primal=False):
    """
    Compile the derivatives of a function along pairs of directions.

    Parameters
    ----------
    jax : module
        JAX.
    compiled : callable
        Compiled ``f(time, states, inputs, params)``, as
        ``TracedModel._rhs``.
    primal : bool, optional
        Also return ``f`` itself.

    Returns
    -------
    callable
        Compiled ``tangents(time, states, inputs, params, dy, dp)``. Column
        j of its result is df/dy @ dy[:, j] + df/dp @ dp[j], one
        forward-mode derivative per column, mapped over the columns, in the
        units of f per unit of the direction. With ``primal``, the pair
        ``(f, tangents)``.
    """

    def tangents(time, states, inputs, params, dy, dp):
        """Return the derivatives of f along each pair (dy[:, j], dp[j])."""

        def column(state_direction, parameter_direction):
            """Return the derivative of f along one pair of directions."""
            return jax.jvp(
                lambda moved_states, moved_params: compiled(
                    time, moved_states, inputs, moved_params),
                (states, params),
                (state_direction, parameter_direction))[1]

        mapped = jax.vmap(column, in_axes=(1, 0), out_axes=-1)(dy, dp)

        if primal:
            return compiled(time, states, inputs, params), mapped

        return mapped

    return jax.jit(tangents)


# The argument of ``TracedModel._rhs(time, states, inputs, params)`` each
# Jacobian of ``TracedModel.jac_tangents`` is taken by.
JACOBIAN_ARGUMENTS = {"time": 0, "states": 1, "params": 3}


def _jacobian_tangent_function(jax, compiled, argnums):
    """
    Compile the derivatives of one Jacobian of a function along directions.

    Parameters
    ----------
    jax : module
        JAX.
    compiled : callable
        Compiled ``f(time, states, inputs, params)``, as
        ``TracedModel._rhs``.
    argnums : int
        The argument the Jacobian is taken by: 0 (time), 1 (states) or 3
        (parameters).

    Returns
    -------
    callable
        Compiled ``tangents(time, states, inputs, params, dt, dy, dp)``.
        Slice ``[..., j]`` of its result is the derivative of df/d(argument)
        along the direction ``(dt[j], dy[:, j], dp[j])`` of the time, the
        states and the parameters: one forward-mode derivative of the
        forward-mode Jacobian per direction, mapped over the directions, in
        the units of the Jacobian per unit of the direction. The values of
        the functions of time (``inputs``) are held.
    """
    jacobian = jax.jacfwd(compiled, argnums=argnums)

    def tangents(time, states, inputs, params, dt, dy, dp):
        """Return the Jacobian's derivatives along each (dt, dy, dp)."""

        def column(time_direction, state_direction, parameter_direction):
            """Return the Jacobian's derivative along one direction."""
            return jax.jvp(
                lambda moved_time, moved_states, moved_params: jacobian(
                    moved_time, moved_states, inputs, moved_params),
                (time, states, params),
                (time_direction, state_direction, parameter_direction))[1]

        return jax.vmap(column, in_axes=(0, 1, 0), out_axes=-1)(dt, dy, dp)

    return jax.jit(tangents)


class _Recording:
    """
    A function of a copy of a unit, recorded and compiled.

    The steps 2 to 4 of ``TracedModel``, for another function of the unit
    than its right-hand side: its output states (``TracedOutputs``) or an
    event function (``TracedEvents``). Each recording runs through copies of
    its own and takes the model's inputs.

    Parameters
    ----------
    model : TracedModel
        The compiled model; its copies and inputs are used.
    unit : MultiPhaseVessel
        Unit to copy.
    function : callable
        ``function(copied, time, states)``, returning an array.
    time : float
        Time [s] to record at.
    states : array-like
        Solver states at ``time``, each in its own units.

    Attributes
    ----------
    compiled : callable
        Compiled ``f(time, states, inputs, params)``.
    input_shapes : list of tuple
        Shapes of the values of the functions of time the trace could not
        follow, which are inputs of ``compiled``.
    traces : int
        How often ``function`` was recorded; always 1.
    """

    def __init__(self, model, unit, function, time, states):
        jax = model._jax
        self.model = model
        self.traces = 0
        self.time_functions = []
        self._assigned = None

        start = _time_argument(time)
        states = _vector_argument(states)
        recorded = []
        copied, bound = model._copy(unit)

        with xp.tracing_at(float(time)):
            jax.eval_shape(
                lambda *args: model._record(copied, bound, function, *args,
                                            record=recorded)[0],
                start, states, model.parameter_values)

        self.input_shapes = [shape for shapes in recorded
                             for shape in shapes]
        copied, bound = model._copy(unit)

        def recorded_function(time, states, inputs, params):
            """Run ``function`` on the copy while JAX records it."""
            self.traces += 1

            if self.traces > 1:
                raise RuntimeError(
                    "A compiled function of the unit was traced a second "
                    "time; call it with the arguments TracedModel builds.")

            values, context = model._record(copied, bound, function, time,
                                            states, params, supply=inputs)

            if context.used != len(inputs):
                raise RuntimeError(
                    "The trace met different functions of time the second "
                    "time through, so they cannot be passed in as inputs.")

            self.time_functions = context.functions

            return values

        self.compiled = jax.jit(recorded_function)
        placeholder = [np.zeros(shape) for shape in self.input_shapes]

        with xp.tracing_at(float(time)):
            self.compiled(start, states, placeholder,
                          model.parameter_values).block_until_ready()

        self._bound = bound

    def inputs(self, time):
        """
        Evaluate the functions of time the trace could not follow.

        Parameters
        ----------
        time : float
            Time [s].

        Returns
        -------
        list of numpy.ndarray
            Their values, in the order ``compiled`` takes them.

        Notes
        -----
        They belong to this recording's copy and may read declared
        parameters, so the copy is given the model's current values first
        when they changed.
        """
        values = self.model.parameter_values

        if self.time_functions and (self._assigned is None or
                                    not np.array_equal(values,
                                                       self._assigned)):
            self._bound.assign(values)
            self._assigned = values.copy()

        inputs = []

        for function in self.time_functions:
            leaves, _ = xp._flatten(function(float(time)))
            inputs += [np.asarray(leaf, dtype=np.float64) for leaf in leaves]

        return inputs


class TracedOutputs:
    """
    The output states of a unit compiled, with their sensitivities.

    What is measured is mostly an output state, such as a concentration, the
    volume or the supersaturation, computed from the solver states by the
    replay (``MultiPhaseVessel.output_states_at``). Its sensitivity to a
    parameter is dh/dy S + dh/dp, which this gives exactly.

    Parameters
    ----------
    model : TracedModel
        The compiled model of the unit; its inputs are those of the outputs.
    unit : MultiPhaseVessel
        The unit, as it is after a solve.
    time : float
        A time of the solve [s].
    states : array-like
        Solver states at ``time``, each in its own units.

    Attributes
    ----------
    model : TracedModel
        The model it was compiled with.
    layout : list of tuple
        ``(StateKey, shape, slice)`` of every output state in the flat
        vector the compiled function returns.

    Raises
    ------
    ImportError
        If JAX is not installed.
    """

    def __init__(self, model, unit, time, states):
        jnp = model._jax.numpy
        self.model = model
        states = _vector_argument(states)
        sample = unit.create_pseudo().output_states_at(
            float(time), unit.solver_state_collection.unpack(states))

        self.layout = []
        start = 0

        for key, value in sample.items():
            shape = np.shape(value)
            size = int(np.prod(shape, dtype=int))
            self.layout.append((key, shape, slice(start, start + size)))
            start += size

        keys = [key for key, _, _ in self.layout]

        def outputs(copied, time, states):
            """Return the copy's output states as one flat array."""
            values = copied.output_states_at(
                time, copied.solver_state_collection.unpack(states))

            return jnp.concatenate([jnp.ravel(jnp.asarray(values[key],
                                                          dtype=float))
                                    for key in keys])

        self._recording = _Recording(model, unit, outputs, time, states)
        self._tangents = _tangent_function(model._jax,
                                           self._recording.compiled,
                                           primal=True)

    def evaluate(self, time, states, sens, free_index):
        """
        Return the output states and their sensitivities at one point.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.
        sens : array-like
            Shape ``(n_states, len(free_index))``: d(states)/d(free
            parameters).
        free_index : array-like of int
            Positions of the free parameters in the model's inputs.

        Returns
        -------
        values : dict
            ``{StateKey: value}``, each in the units its ``StateVariable``
            declares.
        tangents : dict
            ``{StateKey: array of shape (*shape, len(free_index))}``:
            dh/dy @ sens + dh/dp[:, free_index], in the output's units per
            unit of each parameter.
        """
        model = self.model
        sens = np.ascontiguousarray(
            np.reshape(sens, (model.n_states, -1)), dtype=np.float64)
        directions = model._parameter_directions(free_index)
        primal, out = self._tangents(
            _time_argument(time), _vector_argument(states),
            self._recording.inputs(time), model.parameter_values, sens,
            directions)
        primal = np.array(primal, dtype=float)
        out = np.array(out, dtype=float)
        columns = out.shape[-1]

        values = {key: primal[part].reshape(shape)
                  for key, shape, part in self.layout}
        tangents = {key: out[part].reshape(shape + (columns,))
                    for key, shape, part in self.layout}

        return values, tangents

    def along(self, time, solver_states, sensitivities, free_index):
        """
        Return the output states and their sensitivities along a solve.

        Parameters
        ----------
        time : array-like
            Output times [s], shape ``(num_times,)``.
        solver_states : array-like
            Shape ``(num_times, n_states)``, each in its own units.
        sensitivities : array-like
            Shape ``(num_times, n_states, len(free_index))``.
        free_index : array-like of int
            Positions of the free parameters in the model's inputs.

        Returns
        -------
        values : dict
            ``{StateKey: array of shape (num_times, *shape)}``.
        tangents : dict
            ``{StateKey: array of shape (num_times, *shape,
            len(free_index))}``; see ``evaluate``.
        """
        rows = [self.evaluate(when, states, sens, free_index)
                for when, states, sens in zip(time, solver_states,
                                              sensitivities)]
        keys = [key for key, _, _ in self.layout]

        return ({key: np.stack([row[0][key] for row in rows])
                 for key in keys},
                {key: np.stack([row[1][key] for row in rows])
                 for key in keys})


class TracedEvents:
    """
    One event function of a unit compiled, with its exact gradient.

    For the jump of the sensitivities at an event whose rates jump
    (``StateEvent.continuous_rates`` False): the event time tau moves with a
    parameter by dtau/dp = -(g_y s + g_p) / (g_t + g_y f), which needs the
    exact derivatives of the event function g.

    Parameters
    ----------
    model : TracedModel
        The compiled model of the unit; its inputs are those of g.
    unit : MultiPhaseVessel
        The unit being solved.
    index : int
        Position of the event in ``unit.compiled_events``.
    time : float
        Time of the event [s].
    states : array-like
        Solver states there, each in its own units.

    Attributes
    ----------
    model : TracedModel
        The model it was compiled with.

    Raises
    ------
    PharmaPyNonImplementedError
        If the event function cannot be traced, or reads a function of time
        the trace cannot follow, whose derivative by the time is not known.
    """

    def __init__(self, model, unit, index, time, states):
        jax = model._jax
        self.model = model
        name = unit.compiled_events[index].name

        def event(copied, time, states):
            """Return the copy's event function, its own closure's."""
            # The unit's events are closures over the unit's objects; the
            # copy's own read the copy's, which hold the traced inputs.
            function = copied.get_events()[index].function
            completed = copied.complete_state(
                copied.solver_state_collection.unpack(states), time)
            copied.update_phases_from_state(completed)

            return jax.numpy.reshape(
                jax.numpy.asarray(function(time, completed, copied),
                                  dtype=float), ())

        try:
            self._recording = _Recording(model, unit, event, time, states)
        except jax.errors.JAXTypeError as error:
            raise PharmaPyNonImplementedError(
                f"The function of event {name!r} cannot be traced, and the "
                "rates jump there (continuous_rates=False), so the jump of "
                "the sensitivities needs its exact derivatives. Write it "
                "with np.as_float and np.where (AGENTS.md, 'Traceable "
                "right-hand-side code'), or declare continuous_rates=True "
                "if the rates do not jump there.") from error

        if self._recording.input_shapes:
            raise PharmaPyNonImplementedError(
                f"The function of event {name!r} reads a function of time "
                "that a trace cannot follow, so its derivative by the time, "
                "which the jump of the sensitivities at this event needs, is "
                "not known. Write that function of time as arithmetic a "
                "trace can follow, or declare continuous_rates=True if the "
                "rates do not jump there.")

        self._gradient = jax.jit(jax.grad(self._recording.compiled,
                                          argnums=(0, 1, 3)))

    def gradient(self, time, states):
        """
        Return the exact derivatives of the event function.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.

        Returns
        -------
        by_time : float
            dg/dt, in g's units per second.
        by_states : numpy.ndarray
            dg/dy, shape ``(n_states,)``, per unit of each state.
        by_params : numpy.ndarray
            dg/dp, shape ``(parameter_values.size,)``, per unit of each
            input.
        """
        by_time, by_states, by_params = self._gradient(
            _time_argument(time), _vector_argument(states), [],
            self.model.parameter_values)

        return (float(by_time), np.array(by_states, dtype=float),
                np.array(by_params, dtype=float))


def _casadi_rhs(model, name):
    """
    Wrap a compiled model as a CasADi function with its exact Jacobian.

    Parameters
    ----------
    model : TracedModel
        The compiled model.
    name : str
        Name of the function in CasADi.

    Returns
    -------
    casadi.Callback
        ``f(t, x)``, as ``TracedModel.casadi_function`` describes it.

    Notes
    -----
    Both functions work on CasADi's buffers directly (``eval_buffer``), which
    saves converting every argument to and from CasADi's matrices. CasADi
    stores a matrix column by column.

    CasADi forms forward derivatives from the Jacobian in chunks of 64
    directions, and asks for the whole Jacobian for each chunk at the same
    point: four times per Newton matrix at 205 states. The last one is kept
    and given again for the same time and states.
    """
    ca = import_casadi()
    n = model.n_states
    sizes = (1, n)  # inputs: time [s], states
    # (time [s], states as bytes) and d f / d x there.
    last = {'point': None, 'jacobian': None}

    def time_and_states(arg):
        """Return the time [s] and states of CasADi's input buffers."""
        time, states = (np.zeros(size) if buffer is None
                        else np.frombuffer(buffer, dtype=float, count=size)
                        for buffer, size in zip(arg, sizes))

        return float(time[0]), states

    class Jacobian(ca.Callback):
        """``d f / d t`` and ``d f / d x``, from inputs ``t``, ``x``, ``f``."""

        def __init__(self, name, opts):
            """Build it under the name and options CasADi gives."""
            ca.Callback.__init__(self)
            self.construct(name, opts)

        def get_n_in(self):
            """Return 3: ``t``, ``x`` and the value of ``f``."""
            return 3

        def get_n_out(self):
            """Return 2: ``d f / d t`` and ``d f / d x``."""
            return 2

        def get_sparsity_in(self, index):
            """Return the dense shape of input ``index``."""
            return ca.Sparsity.dense((1, n, n)[index], 1)

        def get_sparsity_out(self, index):
            """Return the dense shape of output ``index``."""
            return ca.Sparsity.dense(n, sizes[index])

        def has_eval_buffer(self):
            """Return True: evaluate on CasADi's buffers."""
            return True

        def eval_buffer(self, arg, res):
            """Write the blocks CasADi asks for into ``res``; return 0."""
            time, states = time_and_states(arg)

            # CasADi passes None for a block it does not need; an integrator
            # needs the states' block only.
            if res[0] is not None:
                np.frombuffer(res[0], dtype=float)[:] = model.jac_time(
                    time, states)

            if res[1] is not None:
                point = (time, states.tobytes())

                if last['point'] != point:
                    last['jacobian'] = model.jac(time, states)
                    last['point'] = point

                np.frombuffer(res[1], dtype=float).reshape(
                    (n, n), order="F")[:] = last['jacobian']

            return 0

    class RightHandSide(ca.Callback):
        """``f(t, x)``, evaluated by the compiled model."""

        def __init__(self):
            """Build it under the function's name."""
            ca.Callback.__init__(self)
            # CasADi keeps no reference to the Jacobians it asks for.
            self.derivatives = []
            self.construct(name, {})

        def get_n_in(self):
            """Return 2: ``t`` and ``x``."""
            return 2

        def get_n_out(self):
            """Return 1: the rates."""
            return 1

        def get_name_in(self, index):
            """Return the name of input ``index``."""
            return ("t", "x")[index]

        def get_name_out(self, index):
            """Return the name of the output."""
            return "ode"

        def get_sparsity_in(self, index):
            """Return the dense shape of input ``index``."""
            return ca.Sparsity.dense(sizes[index], 1)

        def get_sparsity_out(self, index):
            """Return the dense shape of the output."""
            return ca.Sparsity.dense(n, 1)

        def has_eval_buffer(self):
            """Return True: evaluate on CasADi's buffers."""
            return True

        def eval_buffer(self, arg, res):
            """Write the rates [state units/s] into ``res``; return 0."""
            np.frombuffer(res[0], dtype=float)[:] = model.rhs(
                *time_and_states(arg))

            return 0

        def has_jacobian(self):
            """Return True: the exact Jacobian is available."""
            return True

        def get_jacobian(self, name, inames, onames, opts):
            """Return the Jacobian function, and keep it alive."""
            jacobian = Jacobian(name, opts)
            self.derivatives.append(jacobian)

            return jacobian

    return RightHandSide()


def _casadi_sensitivity_rhs(model, name, free_index):
    """
    Wrap a compiled model as a CasADi function of its free parameters.

    Parameters
    ----------
    model : TracedModel
        The compiled model.
    name : str
        Name of the function in CasADi.
    free_index : array-like of int
        Positions of the free parameters in ``model.parameter_values``.

    Returns
    -------
    casadi.Callback
        ``f(t, x, p)``: time [s], solver states, each in its own units, and
        the free parameters, each in its owner's units, to ``rhs`` [state
        units/s], with the other inputs at the values ``refresh_parameters``
        last read.

    Notes
    -----
    For CasADi's forward sensitivities. They integrate J_x s + J_p, the
    first derivatives of a Jacobian callback as in ``_casadi_rhs``, with
    the free columns of ``jac_params`` as J_p. With Sundials'
    ``second_order_correction`` (on by default in CasADi 3.7.2, off by
    default in ``CasadiBackend``), CasADi also differentiates those
    Jacobians once more along the sensitivities, for the Newton matrix of
    the system they add, and asks that of the Jacobian callback in forward
    mode: ``TracedModel.jac_tangents``, JAX's forward derivative of the
    compiled Jacobians, exact. Nothing is differenced but the entries JAX
    gives as not finite, as there. Without the correction the callback's
    forward derivatives are never asked for.

    The callbacks work on CasADi's buffers (``eval_buffer``), which store a
    matrix column by column, and the forward derivatives of a matrix output
    for m directions side by side. The last Jacobians are kept and given
    again for the same time, states and parameters, at which CasADi asks
    for each several times.
    """
    ca = import_casadi()
    n = model.n_states
    free = np.asarray(free_index, dtype=int).reshape(-1)
    k = free.size
    sizes = (1, n, k)  # inputs: time [s], states, free parameters
    # Rows of the identity that put the free parameters among every input.
    directions = np.eye(model.parameter_values.size)[free]  # [-]
    # Per block, (time [s], states and parameters as bytes) and the block.
    last = {"time": (None, None), "states": (None, None),
            "params": (None, None)}

    def point_of(arg):
        """Return the time [s], states and every input of CasADi's inputs."""
        time, states, values = (
            np.zeros(size) if buffer is None
            else np.frombuffer(buffer, dtype=float, count=size)
            for buffer, size in zip(arg, sizes))
        params = model.parameter_values.copy()
        params[free] = values

        return float(time[0]), states, params

    def kept(block, time, states, params, rates=None):
        """Return a Jacobian block at a point, the last one if the same."""
        key = (time, states.tobytes(), params.tobytes())

        if last[block][0] != key:
            if block == "time":
                value = model.jac_time(time, states, params, rates)
            elif block == "states":
                value = model.jac(time, states, params)
            else:
                value = model.jac_params(time, states, params)[:, free]

            last[block] = (key, value)

        return last[block][1]

    class JacobianForward(ca.Callback):
        """Forward derivatives of the Jacobian blocks, ``m`` directions."""

        def __init__(self, directions_count, name, opts):
            """Build it for a number of directions, as CasADi asks."""
            ca.Callback.__init__(self)
            self.m = directions_count
            self.construct(name, opts)

        def get_n_in(self):
            """Return 11: t, x, p and f; the three blocks; four seeds."""
            return 11

        def get_n_out(self):
            """Return 3: the derivatives of the three blocks."""
            return 3

        def get_sparsity_in(self, index):
            """Return the dense shape of input ``index``."""
            rows, columns = (
                [(1, 1), (n, 1), (k, 1), (n, 1),
                 (n, 1), (n, n), (n, k),
                 (1, self.m), (n, self.m), (k, self.m), (n, self.m)][index])

            return ca.Sparsity.dense(rows, columns)

        def get_sparsity_out(self, index):
            """Return the dense shape of output ``index``."""
            return ca.Sparsity.dense(n, sizes[index] * self.m)

        def has_eval_buffer(self):
            """Return True: evaluate on CasADi's buffers."""
            return True

        def eval_buffer(self, arg, res):
            """Write the blocks' derivatives CasADi asks for; return 0."""
            time, states, params = point_of(arg[:3])
            m = self.m
            # Seeds of t, x and p, a column per direction; f's are not
            # needed, the Jacobians do not depend on it.
            seed_time, seed_states, seed_params = (
                np.zeros(size * m) if buffer is None
                else np.frombuffer(buffer, dtype=float, count=size * m)
                for buffer, size in zip(arg[7:10], sizes))
            wanted = [block for block, buffer
                      in zip(("time", "states", "params"), res)
                      if buffer is not None]

            derivatives = model.jac_tangents(
                time, states, seed_time,
                seed_states.reshape(m, n).T,
                seed_params.reshape(m, k) @ directions, params,
                blocks=wanted)

            # Direction j's block is stored column by column after the
            # blocks of the directions before it.
            if res[0] is not None:
                np.frombuffer(res[0], dtype=float).reshape(m, n)[:] = (
                    derivatives["time"].T)

            if res[1] is not None:
                np.frombuffer(res[1], dtype=float).reshape(m, n, n)[:] = (
                    derivatives["states"].transpose(2, 1, 0))

            if res[2] is not None:
                np.frombuffer(res[2], dtype=float).reshape(m, k, n)[:] = (
                    derivatives["params"][:, free, :].transpose(2, 1, 0))

            return 0

    class Jacobian(ca.Callback):
        """d f / d t, d f / d x and d f / d p, from t, x, p and f."""

        def __init__(self, name, opts):
            """Build it under the name and options CasADi gives."""
            ca.Callback.__init__(self)
            # CasADi keeps no reference to the derivatives it asks for.
            self.derivatives = []
            self.construct(name, opts)

        def get_n_in(self):
            """Return 4: ``t``, ``x``, ``p`` and the value of ``f``."""
            return 4

        def get_n_out(self):
            """Return 3: d f / d t, d f / d x and d f / d p."""
            return 3

        def get_sparsity_in(self, index):
            """Return the dense shape of input ``index``."""
            return ca.Sparsity.dense((1, n, k, n)[index], 1)

        def get_sparsity_out(self, index):
            """Return the dense shape of output ``index``."""
            return ca.Sparsity.dense(n, sizes[index])

        def has_eval_buffer(self):
            """Return True: evaluate on CasADi's buffers."""
            return True

        def eval_buffer(self, arg, res):
            """Write the blocks CasADi asks for into ``res``; return 0."""
            time, states, params = point_of(arg[:3])

            # CasADi asks for d f / d t too, because the start time is in
            # the integrator's p, though it seeds no direction there.
            if res[0] is not None:
                rates = (None if arg[3] is None
                         else np.frombuffer(arg[3], dtype=float, count=n))
                np.frombuffer(res[0], dtype=float)[:] = kept(
                    "time", time, states, params, rates)

            if res[1] is not None:
                np.frombuffer(res[1], dtype=float).reshape(
                    (n, n), order="F")[:] = kept("states", time, states,
                                                 params)

            if res[2] is not None:
                np.frombuffer(res[2], dtype=float).reshape(
                    (n, k), order="F")[:] = kept("params", time, states,
                                                 params)

            return 0

        def has_forward(self, nfwd):
            """Return True: exact second derivatives, in forward mode."""
            return True

        def get_forward(self, nfwd, name, inames, onames, opts):
            """Return the forward derivatives, and keep them alive."""
            forward = JacobianForward(nfwd, name, opts)
            self.derivatives.append(forward)

            return forward

    class RightHandSide(ca.Callback):
        """``f(t, x, p)``, evaluated by the compiled model."""

        def __init__(self):
            """Build it under the function's name."""
            ca.Callback.__init__(self)
            # CasADi keeps no reference to the Jacobians it asks for.
            self.derivatives = []
            self.construct(name, {})

        def get_n_in(self):
            """Return 3: ``t``, ``x`` and ``p``."""
            return 3

        def get_n_out(self):
            """Return 1: the rates."""
            return 1

        def get_name_in(self, index):
            """Return the name of input ``index``."""
            return ("t", "x", "p")[index]

        def get_name_out(self, index):
            """Return the name of the output."""
            return "ode"

        def get_sparsity_in(self, index):
            """Return the dense shape of input ``index``."""
            return ca.Sparsity.dense(sizes[index], 1)

        def get_sparsity_out(self, index):
            """Return the dense shape of the output."""
            return ca.Sparsity.dense(n, 1)

        def has_eval_buffer(self):
            """Return True: evaluate on CasADi's buffers."""
            return True

        def eval_buffer(self, arg, res):
            """Write the rates [state units/s] into ``res``; return 0."""
            np.frombuffer(res[0], dtype=float)[:] = model.rhs(
                *point_of(arg))

            return 0

        def has_jacobian(self):
            """Return True: the exact Jacobian is available."""
            return True

        def get_jacobian(self, name, inames, onames, opts):
            """Return the Jacobian function, and keep it alive."""
            jacobian = Jacobian(name, opts)
            self.derivatives.append(jacobian)

            return jacobian

    return RightHandSide()


class _CompiledModelBackend:
    """
    What the integrator backends on a ``TracedModel`` have in common.

    Comes before an ``IntegratorBackend`` among the bases of a class. The
    parent integrates, handles the events and stores the results as always.
    Events and the replay of the results run on the unit itself, not on the
    compiled model.

    Parameters
    ----------
    options : dict, optional
        The parent's solver options.
    check_undeclared : bool, optional
        Compare the compiled model with the unit before every solve after the
        first, to find a changed number that was not declared. Default True.
        May also be set between solves. Inside ``compared_once()`` only the
        first solve of the block is compared.
    allow_hidden_state : bool, optional
        Compile a unit that keeps or changes state where the compiled model
        cannot see it, instead of refusing it: one whose rates depend on
        where it was evaluated before, such as with a controller that keeps
        an integral term as an attribute, or one with its own event handler.
        Default False. Each located event and the end of each solve then cost
        one more evaluation of the unit and of the compiled model
        (``TracedModel.guard``); a difference gives a warning, is counted in
        ``statistics`` and makes the next solve compile again. Read when the
        model is compiled.
    **kwargs
        The parent's other arguments.

    Attributes
    ----------
    model : TracedModel or None
        The compiled model of the last solve.
    parameters : PharmaPy.Parameters.Parameters or None
        The declaration in force.
    compilations : int
        How often a model was compiled. Stays at 1 in a loop that declares
        what it changes, also when it switches sensitivities on and off.
    outputs : TracedOutputs or None
        The compiled output states of the last sensitivity solve.

    Raises
    ------
    ImportError
        If JAX is not installed.

    Warnings
    --------
    With ``check_undeclared=False`` a change of a number that is not declared
    is ignored, and the solve returns the answer for the old value without a
    warning. ``invalidate()`` makes the next solve compile again, and start
    from the unit's initial state.

    Notes
    -----
    The comparison that follows every compilation is always made.

    After every event the unit handled, the declared parameters are read
    again (``_after_event``), so a handler that changes a declared number
    takes effect at once. With ``allow_hidden_state`` the compiled model is
    then also compared with the unit; on a difference the solve goes on with
    the model as compiled and only the next one compiles again. Without it,
    nothing is compared during a solve.

    Refused: sensitivities, except on a backend that
    ``supports_sensitivities``, and Jacobian-vector products; algebraic
    states and recycles, except algebraic ones on a backend that
    ``supports_algebraic``; and what ``TracedModel`` cannot compile.
    """

    # Whether the backend computes sensitivities (eval_sens=True).
    supports_sensitivities = False

    def __init__(self, options=None, check_undeclared=True,
                 allow_hidden_state=False, **kwargs):
        import_jax()
        super().__init__(options=options, **kwargs)

        self.check_undeclared = check_undeclared
        self.allow_hidden_state = bool(allow_hidden_state)
        self.parameters = None
        self.model = None
        self.compilations = 0

        # The compiled replay of the output states and the compiled event
        # functions, each for one model (``TracedOutputs``,
        # ``TracedEvents``), built when sensitivities first need them.
        self.outputs = None
        self._events = {}

        # (runtime, time_grid) while ``solve`` runs, else None.
        self._duration = None
        # The model was just compiled for the solve that is about to start.
        self._fresh = False
        # A guard found the model out of date: compile before the next solve.
        self._stale = False
        # Comparisons made during solves, and those that found a difference.
        self._guards = {'checks': 0, 'differences': 0}
        # Comparisons made before solves (check_undeclared).
        self._undeclared_checks = 0
        # Inside compared_once, and whether its first solve has been compared.
        self._compare_once = False
        self._compared = False
        # The Jacobians of the last solve (``_count_jacobians``).
        self._jacobians = {}
        # The boundary just found was an event, not a re-arm (JaxBackend).
        self._handled = False

    @contextlib.contextmanager
    def compared_once(self):
        """
        Compare the compiled model with the unit at the first solve only.

        For a loop of solves between which only the declared parameters
        change, such as ``ParameterEstimation.estimate`` or a control loop
        that declares what it sets: the first solve inside the block is
        compared as always (``check_undeclared``), and the others trust the
        model. Leaving the block restores the comparison before every solve.

        Yields
        ------
        _CompiledModelBackend
            This backend.

        Warnings
        --------
        A number changed before the block is found at its first solve. One
        changed inside it, by anything other than the declared parameters,
        is not: the solves give the answer for the old value without a
        warning, as with ``check_undeclared=False``.

        Notes
        -----
        The comparison costs some 35 evaluations of the unit's own
        right-hand side, several milliseconds for a reactor; a short solve of
        a compiled model can cost less.
        """
        saved = self._compare_once, self._compared
        self._compare_once, self._compared = True, False

        try:
            yield self
        finally:
            self._compare_once, self._compared = saved

    def _refuse_unsupported(self, unit, eval_sens, jac_v_prod):
        """
        Refuse what this backend cannot do, before the unit is touched.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit to solve, after ``compile_structure()``.
        eval_sens, jac_v_prod : bool
            As ``IntegratorBackend.solve`` takes them.

        Raises
        ------
        NotImplementedError
            Naming the request or the states concerned.
        """
        name = type(self).__name__

        if eval_sens and not self.supports_sensitivities:
            raise PharmaPyNonImplementedError(
                f"{name} does not compute sensitivities yet (eval_sens=True; "
                "https://github.com/PharmaPy-org/PharmaPy/issues/588). Use "
                "JaxAssimuloBackend, which gives them exactly, or, without "
                "JAX, AssimuloBackend, which takes them by difference "
                "quotients and is much slower.")

        if eval_sens:
            self.check_sensitivity_support(unit)

        if jac_v_prod:
            raise PharmaPyNonImplementedError(
                f"{name} has no Jacobian-vector products (jac_v_prod=True): "
                "it gives the solver the exact Jacobian. Leave jac_v_prod "
                "out.")

        self.check_algebraic_support(unit)

        # The links that close a recycle of a ConcurrentVessel.
        tears = getattr(unit, 'tears', None)

        if not tears:
            return

        labels = ', '.join(link.label for link in tears)

        if not self.supports_algebraic:
            raise PharmaPyNonImplementedError(
                f"{name} cannot solve a ConcurrentVessel with a recycle "
                f"({labels}): converged by iteration it cannot be compiled, "
                "and as algebraic states it needs a DAE solver. Use "
                "CasadiBackend or AssimuloDAEBackend with "
                "tear_mode='algebraic'.")

        if unit.active_tear_mode != 'algebraic':
            raise PharmaPyNonImplementedError(
                f"{name} cannot solve a ConcurrentVessel whose recycle "
                f"({labels}) is converged by iteration: that cannot be "
                "compiled. Use tear_mode='algebraic'.")

    @staticmethod
    def _end_time(unit, runtime, time_grid):
        """
        Return when a solve ends.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit at the start of the solve.
        runtime : float or None
            Duration [s].
        time_grid : array-like or None
            Output times [s].

        Returns
        -------
        float
            End time [s].

        Raises
        ------
        ValueError
            If both are None.
        """
        if runtime is not None:
            return float(unit.elapsed_time + runtime)

        if time_grid is None:
            raise ValueError("Either runtime or time_grid must be supplied.")

        return float(time_grid[-1])

    def compile_integrator(self, unit, eval_sens=False, jac_v_prod=False,
                           options=None, verbose=True, any_event=True):
        """
        Reset the unit, set the solver up and compile the model.

        Parameters
        ----------
        unit, eval_sens, jac_v_prod, options, verbose, any_event
            As ``solve`` takes them.

        Returns
        -------
        numpy.ndarray
            Solver states at the start, each in its own units.
        """
        self._refuse_unsupported(unit, eval_sens, jac_v_prod)

        states = super().compile_integrator(
            unit, eval_sens, jac_v_prod, options, verbose, any_event)

        # Not ready for a solve until the model exists.
        self._compiled = False
        end_time = (None if self._duration is None
                    else self._end_time(unit, *self._duration))  # [s]
        self.model = TracedModel(unit, unit.elapsed_time, states,
                                 self.parameters, end_time,
                                 self.allow_hidden_state)
        self.compilations += 1
        self._fresh = end_time is not None
        self._stale = False
        self._compiled = True

        return states

    def evaluate_rhs(self, unit, time, states):
        """
        Evaluate the compiled right-hand side.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit being solved; not evaluated.
        time : float
            Time [s].
        states : numpy.ndarray
            Solver states, each in its own units.

        Returns
        -------
        numpy.ndarray
            Rates in the states' units per second.
        """
        return self.model.rhs(time, states)

    def solve(self, unit, runtime=None, time_grid=None, eval_sens=False,
              jac_v_prod=False, verbose=True, options=None, any_event=True,
              parameters=None):
        """
        Integrate a unit on the compiled model.

        Parameters
        ----------
        unit, runtime, time_grid, verbose, options, any_event
            As ``IntegratorBackend.solve`` takes them.
        eval_sens : bool, optional
            Compute sensitivities with respect to the free declared
            parameters, every kinetic parameter when nothing is declared, on
            a backend that ``supports_sensitivities``; refused elsewhere.
            Switching it from one solve to the next compiles nothing and
            resets nothing.
        jac_v_prod : bool, optional
            Refused when True.
        parameters : PharmaPy.Parameters.Parameters, optional
            Numbers that may change from solve to solve without compiling.
            None keeps the last declaration; ``Parameters()`` drops it.
            Another declaration compiles a new model; another ``free`` mask
            does not.

        Returns
        -------
        time, states : numpy.ndarray
            As ``IntegratorBackend.solve``.

        Warns
        -----
        RuntimeWarning
            If a number that is not declared has changed, so that the model
            was compiled again (``TracedModel.reusable_for``).
        """
        self._refuse_unsupported(unit, eval_sens, jac_v_prod)
        self._end_time(unit, runtime, time_grid)  # refuses two Nones

        if parameters is not None:
            if not isinstance(parameters, Parameters):
                raise PharmaPyTypeError(
                    "parameters must be a PharmaPy.Parameters.Parameters, "
                    f"not a {type(parameters).__name__}.")

            self.parameters = parameters

        if self.model is not None and self.model.unit is not unit:
            # The parent's events belong to the unit it was set up for.
            self.invalidate()

        self._duration = (runtime, time_grid)

        try:
            return super().solve(
                unit, runtime=runtime, time_grid=time_grid,
                eval_sens=eval_sens, verbose=verbose, options=options,
                any_event=any_event)
        finally:
            self._duration = None

    def fast_solve(self, unit, runtime=None, time_grid=None, verbose=True):
        """
        Integrate from the unit's current state, without storing results.

        Parameters
        ----------
        unit, runtime, time_grid, verbose
            As ``solve`` takes them.

        Returns
        -------
        time, states : numpy.ndarray
            As ``solve`` returns them.

        Raises
        ------
        RuntimeError
            Before ``compile_integrator`` has run.

        Notes
        -----
        Every solve passes here. After the first it reads the declared
        numbers again and, with ``check_undeclared``, compares the model with
        the unit, inside ``compared_once`` at the block's first solve only.
        A model a guard found out of date during the last solve is
        compiled again. With ``allow_hidden_state`` the end of the
        solve is guarded (``_guard``).
        """
        if not self._compiled:
            raise RuntimeError("Integrator has not been compiled.")

        end_time = self._end_time(unit, runtime, time_grid)  # [s]

        if self._stale:
            model = TracedModel(
                unit, unit.elapsed_time, unit.create_solver_init_states(),
                self.parameters, end_time,
                self.model.allow_hidden_state)
        elif not self._fresh:
            check = self.check_undeclared and not (self._compare_once
                                                   and self._compared)
            self._undeclared_checks += bool(check)
            model = self.model.reusable_for(
                unit, unit.elapsed_time, unit.create_solver_init_states(),
                self.parameters, end_time, check=check)
        else:
            model = self.model

        self.compilations += model is not self.model
        self.model = model
        self._fresh = self._stale = False
        # Compared now, or when the model was compiled for this solve.
        self._compared = True
        before = (model.counts['jac'], model.patched_columns)

        time, states = super().fast_solve(unit, runtime=runtime,
                                          time_grid=time_grid,
                                          verbose=verbose)

        self._count_jacobians(unit, *before)

        if self.model.allow_hidden_state:
            self._guard(unit, time[-1], states[-1])

        return time, states

    def _count_jacobians(self, unit, evaluations, patched):
        """
        Count the Jacobians of the solve that just ended.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            The unit solved.
        evaluations, patched : int
            ``TracedModel.counts['jac']`` and ``patched_columns`` before the
            solve.

        Warns
        -----
        RuntimeWarning
            If more than ``PATCHED_SHARE`` of the columns evaluated were
            difference quotients (``TracedModel.jac``).
        """
        model = self.model
        evaluations = model.counts['jac'] - evaluations
        columns = evaluations * model.n_states
        patched = model.patched_columns - patched
        self._jacobians = {'jacobian_evaluations': evaluations,
                           'jacobian_columns': columns,
                           'patched_columns': patched}

        if patched > PATCHED_SHARE * columns:
            warnings.warn(
                f"{patched} of the {columns} Jacobian columns of this solve "
                f"of a {type(unit).__name__} were difference quotients, "
                "because their exact derivatives were not finite, as for a "
                "power below one of a concentration at zero in a custom rate "
                "law. The solver gets on, but such a column is not exact and "
                "costs evaluations; the equation may need care at its "
                "boundary.", RuntimeWarning, stacklevel=2)

    def _after_event(self, unit, time, states):
        """
        Bring the compiled model up to date after the unit handled an event.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            The unit being solved.
        time : float
            Time of the event [s].
        states : array-like
            Solver states there, each in its own units.

        Notes
        -----
        Reads the declared parameters again, a few microseconds, and with
        ``allow_hidden_state`` compares the compiled model with the unit
        (``_guard``).
        """
        self.model.refresh_parameters()

        if self.model.allow_hidden_state:
            self._guard(unit, time, states)

    def _guard(self, unit, time, states):
        """
        Compare the compiled model with the unit during a solve.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            The unit being solved.
        time : float
            Time of a located event or of the end of the solve [s].
        states : array-like
            Solver states there, each in its own units.

        Warns
        -----
        RuntimeWarning
            If they differ, with the state, the time and the gap. The solve
            goes on; the next one compiles again.
        """
        self._guards['checks'] += 1
        problem = self.model.guard(unit, time, states)

        if problem is None:
            return

        self._guards['differences'] += 1
        self._stale = True

        warnings.warn(
            f"The compiled model of this {type(unit).__name__} no longer "
            f"matches the unit: {problem}. The unit keeps state the compiled "
            "model cannot see (allow_hidden_state): this solve goes on with "
            "the model as compiled, and the next one compiles it again.",
            RuntimeWarning, stacklevel=2)

    @property
    def statistics(self):
        """
        Return the parent's counters and those of the guards.

        Returns
        -------
        dict
            The parent's ``statistics`` where it has them. For the last
            solve: ``jacobian_evaluations`` of the compiled Jacobian,
            ``jacobian_columns`` evaluated and ``patched_columns``, those that
            were difference quotients (``TracedModel.jac``). Since the
            backend was built: ``undeclared_checks``, the comparisons made
            before solves (``check_undeclared``); ``hidden_state_guards``,
            those made during solves; and ``hidden_state_differences``, those
            that found a difference.
        """
        try:
            counters = dict(super().statistics)
        except AttributeError:
            counters = {}

        counters.update(self._jacobians)
        counters.update(undeclared_checks=self._undeclared_checks,
                        hidden_state_guards=self._guards['checks'],
                        hidden_state_differences=self._guards['differences'])

        return counters

    def output_tangents(self, unit):
        """
        Return how the output states move along the sensitivities.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            The unit solved.

        Returns
        -------
        callable or None
            As ``MultiPhaseVessel.retrieve_sensitivities`` takes it, from
            the compiled replay (``TracedOutputs``). None for a
            ConcurrentVessel, whose members' output states get none.

        Warns
        -----
        RuntimeWarning
            For a unit whose output states cannot be compiled yet, such as
            QMOM's (issue 603): they then get no sensitivities.
        """
        from PharmaPy.ConcurrentVessel import ConcurrentVessel
        from PharmaPy.Mechanisms import QMOMPopulationBalance

        if isinstance(unit, ConcurrentVessel):
            return None

        qmom = [type(mechanism).__name__ for mechanism
                in unit.iter_mechanisms()
                if isinstance(mechanism, QMOMPopulationBalance)]

        if qmom:
            return self._no_output_tangents(
                unit, f"the moment inversion of {qmom} cannot be compiled "
                "yet (https://github.com/PharmaPy-org/PharmaPy/issues/603)")

        backend = self

        def tangents(time, solver_states, sensitivities, values):
            """Return the output states' tangents along the solve."""
            free = backend.parameters.free_index

            try:
                outputs = backend._outputs_for(unit, time[0],
                                               solver_states[0])
            except backend.model._jax.errors.JAXTypeError as error:
                return backend._no_output_tangents(unit, str(error))(
                    time, solver_states, sensitivities, values)

            primal, fields = outputs.along(time, solver_states,
                                           sensitivities, free)
            problem = _replay_gap(unit, time, primal)

            if problem is not None:
                warnings.warn(
                    f"The compiled output states of this "
                    f"{type(unit).__name__} differ from its replay: "
                    f"{problem}. A number they read that is not declared "
                    "has changed; they are compiled again. Declare it "
                    "(PharmaPy.Parameters) to change it without compiling.",
                    RuntimeWarning, stacklevel=5)
                backend.outputs = TracedOutputs(
                    backend.model, unit, time[0], solver_states[0])
                _, fields = backend.outputs.along(time, solver_states,
                                                  sensitivities, free)

            return fields

        return tangents

    def _outputs_for(self, unit, time, states):
        """
        Return the compiled output states for the current model.

        Parameters
        ----------
        unit : MultiPhaseVessel
            The unit solved.
        time : float
            A time of the solve [s].
        states : numpy.ndarray
            Solver states at ``time``, each in its own units.

        Returns
        -------
        TracedOutputs
            Kept, and compiled again when the model is.
        """
        if self.outputs is None or self.outputs.model is not self.model:
            self.outputs = TracedOutputs(self.model, unit, time, states)

        return self.outputs

    @staticmethod
    def _no_output_tangents(unit, reason):
        """
        Warn that the output states get no sensitivities.

        Parameters
        ----------
        unit : MultiPhaseVessel
            The unit solved.
        reason : str
            Why.

        Returns
        -------
        callable
            Tangents that give no output state.

        Warns
        -----
        RuntimeWarning
            Naming the output states that get none, and why.
        """
        names = [unit.output_state_collection.format_key(key)
                 for key in unit.output_state_collection.states]

        warnings.warn(
            f"The output states {names} of this {type(unit).__name__} get "
            f"no sensitivities, only its solver states: {reason}.",
            RuntimeWarning, stacklevel=5)

        return lambda time, solver_states, sensitivities, values: {}


class JaxBackend(_CompiledModelBackend, ScipyBackend):
    """
    ``ScipyBackend`` on the compiled right-hand side.

    The implicit methods get the exact Jacobian. Events, options and limits
    are those of ``ScipyBackend``.

    Parameters
    ----------
    options : dict, optional
        Solver options, as ``ScipyBackend`` takes them.
    method : str, optional
        A solve_ivp method. Default ``'LSODA'``, as ``default_integrator``
        uses: ``ScipyBackend``'s own default, BDF, stalled or failed at
        nucleation onset.
    check_undeclared : bool, optional
        Look for changed numbers that were not declared before each solve.
        Default True; see ``_CompiledModelBackend``.
    allow_hidden_state : bool, optional
        Compile and guard a unit that keeps or changes state the compiled
        model cannot see instead of refusing it. Default False; see
        ``_CompiledModelBackend``.
    **kwargs
        Other arguments of ``ScipyBackend``, such as ``event_rtol``.
    """

    IMPLICIT_METHODS = ("BDF", "LSODA", "Radau")

    def __init__(self, options=None, method="LSODA", check_undeclared=True,
                 allow_hidden_state=False, **kwargs):
        super().__init__(options=options, method=method,
                         check_undeclared=check_undeclared,
                         allow_hidden_state=allow_hidden_state,
                         **kwargs)

    def find_triggered(self, unit, index, time, states):
        """
        Note whether a boundary is an event, then find what it triggers.

        A boundary that only re-arms an event is not one: the unit is not
        asked to handle it.

        Parameters
        ----------
        unit, index, time, states
            As ``ScipyBackend.find_triggered`` takes them.

        Returns
        -------
        list of int
            As ``ScipyBackend.find_triggered``.
        """
        self._handled = not self._events[index].disarmed

        return super().find_triggered(unit, index, time, states)

    def arm_events(self, unit, time, states):
        """
        Update the compiled model after an event, then arm the next segment.

        Parameters
        ----------
        unit, time, states
            As ``ScipyBackend.arm_events`` takes them: the start of the next
            segment, after an event the unit has handled.
        """
        if self._handled:
            self._handled = False
            self._after_event(unit, time, states)

        super().arm_events(unit, time, states)

    def solve_ivp_options(self, unit):
        """
        Return the keyword arguments for solve_ivp.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Compiled unit.

        Returns
        -------
        dict
            ``ScipyBackend.solve_ivp_options``, with the exact Jacobian for
            an implicit method unless the caller's options set ``jac``, or
            ``lband`` or ``uband``, with which LSODA takes a packed one.
        """
        kwargs = super().solve_ivp_options(unit)

        if (self.method in self.IMPLICIT_METHODS
                and not kwargs.keys() & {'lband', 'uband'}):
            kwargs.setdefault('jac', self.model.jac)

        return kwargs


class JaxAssimuloBackend(_CompiledModelBackend, AssimuloBackend):
    """
    ``AssimuloBackend`` (CVode) on the compiled right-hand side.

    CVode gets the exact Jacobian. Events, options, the unit's step cap,
    linear solver and absolute tolerances are handled by
    ``AssimuloBackend``.

    Sensitivities (``eval_sens=True``) are CVODES's forward sensitivities
    with an exact right-hand side (``TracedModel.sens_rhs``), with respect
    to the free declared parameters, every kinetic parameter when nothing
    is declared. The output states' sensitivities come from their compiled
    replay (``TracedOutputs``). Across an event whose rates are continuous
    (``StateEvent.continuous_rates``) they are carried unchanged; across
    another they jump by (f- - f+) dtau/dp (``_jump``).

    Parameters
    ----------
    options : dict, optional
        CVode options, as ``AssimuloBackend`` takes them.
    check_undeclared : bool, optional
        Look for changed numbers that were not declared before each solve.
        Default True; see ``_CompiledModelBackend``.
    allow_hidden_state : bool, optional
        Compile and guard a unit that keeps or changes state the compiled
        model cannot see instead of refusing it. Default False; see
        ``_CompiledModelBackend``.
    """

    supports_sensitivities = True
    exact_sensitivities = True

    def check_sensitivity_support(self, unit):
        """
        Refuse sensitivities this backend cannot take for a unit.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            The unit, after ``compile_structure()``.

        Raises
        ------
        PharmaPyNonImplementedError
            For event handling of the unit's own (a ``handle_event`` of its
            own or an event callback), which may change a free parameter in
            the middle of a solve, where CVODES keeps its own copy; and for
            an event of a ConcurrentVessel's member whose rates jump, whose
            event function is not compiled.
        """
        from PharmaPy.ConcurrentVessel import ConcurrentVessel

        found = _own_event_handlers(unit)

        for event in unit.compiled_events:
            if (getattr(event, 'callbakc', None) is not None
                    or getattr(event, 'callback', None) is not None):
                found.append(f"the callback of event {event.name!r}")

        if found:
            raise PharmaPyNonImplementedError(
                f"This {type(unit).__name__} handles events in its own way "
                f"({', '.join(found)}), and sensitivities (eval_sens=True) "
                "are refused with that: a handler may change a free "
                "parameter in the middle of a solve, where CVODES keeps its "
                "own copy of the parameters.")

        if not isinstance(unit, ConcurrentVessel):
            return

        jumping = [event.name for event in unit.compiled_events
                   if not getattr(event, 'continuous_rates', False)]

        if jumping:
            raise PharmaPyNonImplementedError(
                f"The rates jump at the events {jumping} of members of this "
                "ConcurrentVessel (StateEvent.continuous_rates is False), "
                "and the jump of the sensitivities there needs the event "
                "functions of the coupled system compiled, which they are "
                "not yet. Solve the member on its own for its sensitivities, "
                "or declare continuous_rates=True on an event whose rates "
                "do not jump.")

    def set_ode_problem(self, unit, states_init):
        """
        Build the Assimulo problem, with the exact Jacobian.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit to integrate, at its start time.
        states_init : numpy.ndarray
            Solver states at the start, each in its own units.
        """
        if self.eval_sens:
            self._set_sensitivity_problem(unit, states_init)
            return

        super().set_ode_problem(unit, states_init)

        def jac(time, states, sw=None):
            """Return d rates / d states at a time [s]; ``sw`` is unused."""
            # Looked up at each call: a later solve may replace the model.
            return self.model.jac(time, states)

        self._problem.jac = jac

        if unit.compiled_events:
            handle = self._problem.handle_event

            def handled(solver, event_info):
                """Handle a located event, then update the compiled model."""
                handle(solver, event_info)
                self._after_event(unit, solver.t, solver.y)

            self._problem.handle_event = handled

    def _set_sensitivity_problem(self, unit, states_init):
        """
        Build the Assimulo problem with the exact sensitivity equations.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit to integrate, at its start time.
        states_init : numpy.ndarray
            Solver states at the start, each in its own units.

        Notes
        -----
        The problem has the free parameters as ``p0``, and CVode passes
        them to every callback: positionally as ``(t, y, p)`` without
        switches, by keyword as ``(t, y, sw=, p=)`` with them. They are the
        free entries of the compiled model's inputs, whose other entries
        keep the values ``refresh_parameters`` last read. The callbacks
        look the model up at each call, so a model compiled again takes
        over in place.
        """
        backend = self
        free = self.parameters.free_index
        settings = {"p0": self.parameters.free_values()}
        events = unit.compiled_events

        if events:
            settings["sw0"] = [True] * len(events)

        def full(p):
            """Return every input, with the free ones from CVODES's p."""
            values = backend.model.parameter_values.copy()

            if p is not None:
                values[free] = p

            return values

        def rhs(time, states, p=None, sw=None):
            """Return the rates [state units/s]; ``sw`` is unused."""
            return backend.model.rhs(time, states, full(p))

        def jac(time, states, p=None, sw=None):
            """Return d rates / d states; ``sw`` is unused."""
            return backend.model.jac(time, states, full(p))

        def rhs_sens(time, states, sens, p=None, sw=None):
            """Return the sensitivities' rates; ``sw`` is unused."""
            return backend.model.sens_rhs(time, states, sens, free, full(p))

        problem = Explicit_Problem(rhs, states_init, t0=unit.elapsed_time,
                                   **settings)
        problem.jac = jac
        problem.rhs_sens = rhs_sens

        if events:
            attach_assimulo_events(
                problem, unit, carry_sensitivities=True,
                jump=lambda solver, flags, carried: backend._jump(
                    unit, solver, flags, carried))
            handle = problem.handle_event

            def handled(solver, event_info):
                """Handle a located event, then update the compiled model."""
                handle(solver, event_info)
                backend._after_event(unit, solver.t, solver.y)

            problem.handle_event = handled

        self._problem = problem
        self._sensitivity_layout = self._layout()

    def _jump(self, unit, solver, flags, carried):
        """
        Return the sensitivities after an event, from those before it.

        Parameters
        ----------
        unit : MultiPhaseVessel
            The unit being solved.
        solver : CVode
            The solver, stopped at the event.
        flags : sequence of int
            Assimulo's event flags: +1 where an event function rose through
            zero, -1 where it fell, 0 elsewhere.
        carried : numpy.ndarray
            Sensitivities just before the event, shape ``(free parameters,
            states)``, each in its state's units per unit of its parameter.

        Returns
        -------
        numpy.ndarray
            The same, just after the event.

        Raises
        ------
        PharmaPyNonImplementedError
            If the rates jump at more than one of the events located, or the
            event function crosses zero without a slope along the
            trajectory, or cannot be compiled (``TracedEvents``).

        Notes
        -----
        Where every event located is declared ``continuous_rates``, the
        sensitivities are carried unchanged. Otherwise the event time tau
        moves with the parameters by dtau/dp = -(g_y s- + g_p) / (g_t + g_y
        f-), with g the event function, s- the sensitivities and f- the
        rates before the event, and the states then carry the difference of
        the rates on the two sides: s+ = s- + (f- - f+) dtau/dp. The
        derivatives of g are exact (``TracedEvents``). f- and f+ are the
        compiled rates at points of the trajectory just before and just
        after the surface (``_side``), within 100 roundings of the time,
        where CVode locates the event.

        Costs two evaluations of the compiled rates, a few of the event
        functions and one of g's gradient; the first event of each kind
        compiles g, once per model.
        """
        events = unit.compiled_events
        jumping = [index for index, flag in enumerate(flags)
                   if flag and not getattr(events[index], 'continuous_rates',
                                           False)]

        if not jumping:
            return carried

        time = float(solver.t)  # [s]

        if len(jumping) > 1:
            names = [events[index].name for index in jumping]
            raise PharmaPyNonImplementedError(
                f"The events {names} were located at once at t={time:g} s, "
                "and the rates jump at each (StateEvent.continuous_rates is "
                "False). The jump of the sensitivities is known for one such "
                "event at a time.")

        index = jumping[0]
        name = events[index].name
        rising = flags[index] > 0
        model = self.model
        states = np.array(solver.y, dtype=float)

        traced = self._events.get(index)

        if traced is None or traced.model is not model:
            traced = TracedEvents(model, unit, index, time, states)
            self._events[index] = traced

        by_time, by_states, by_params = traced.gradient(time, states)

        # The rounding of g at the event, from the size of its terms to
        # first order, n roundings of their sum for n terms [g units]: on a
        # point nearer the surface the compiled rates may take the other
        # side than g evaluated on the unit, as an outlet that opens at a
        # target volume did.
        values = model.parameter_values
        rounding = ((states.size + values.size + 1) * np.finfo(float).eps
                    * (abs(by_time * time) + np.sum(np.abs(by_states * states))
                       + np.sum(np.abs(by_params * values))))

        before = model._rates(*self._side(unit, solver, index, rising,
                                          rounding, after=False))  # [units/s]

        # g along the trajectory before the event, and the size of its
        # terms, against which rounding is judged [g units/s].
        speed = by_time + by_states @ before
        terms = abs(by_time) + np.sum(np.abs(by_states * before))

        if not abs(speed) > states.size * np.finfo(float).eps * terms:
            raise PharmaPyNonImplementedError(
                f"Event {name!r} crosses zero at t={time:g} s without a "
                f"slope along the trajectory (dg/dt = {speed:.3g}): its time "
                "does not move smoothly with the parameters, so the jump of "
                "the sensitivities is not defined there. Declare "
                "continuous_rates=True on the event if the rates do not jump "
                "at it.")

        # The point after is reached along the rates before, which cross the
        # surface (just checked). The rates after may run along it, as in a
        # tank whose outlet, once open, passes exactly its feed.
        after = model._rates(*self._side(unit, solver, index, rising,
                                         rounding, after=True,
                                         rates=before))  # [units/s]

        free = self.parameters.free_index
        moves = -(carried @ by_states + by_params[free]) / speed  # [s/unit]

        return carried + np.outer(moves, before - after)

    def _side(self, unit, solver, index, rising, rounding, after,
              rates=None):
        """
        Return a point of the trajectory on one side of an event's surface.

        Parameters
        ----------
        unit : MultiPhaseVessel
            The unit being solved.
        solver : CVode
            The solver, stopped at the event.
        index : int
            Position of the event in ``unit.compiled_events``.
        rising : bool
            Whether the event function rose through zero.
        rounding : float
            The rounding of the event function at the event, in its units:
            the point is farther from the surface than that.
        after : bool
            The side after the event, else the one before.
        rates : numpy.ndarray, optional
            Rates just before the event, in the states' units per second,
            along which the point after is moved across the surface. Needed
            when ``after`` is True.

        Returns
        -------
        time : float
            Time of the point [s].
        states : numpy.ndarray
            Solver states there, each in its own units.

        Raises
        ------
        PharmaPyNonImplementedError
            If no point within ``2**SIDE_TRIES`` root tolerances of the
            event is on that side.

        Notes
        -----
        CVode places the event within ``ROOT_TIME_ROUNDINGS`` roundings of
        the larger of the time and the last step, its root tolerance, and
        usually on the far side. The point before is interpolated back by
        that tolerance; the point after is the event itself, or, while it
        is still on the near side, the state moved on by the tolerance
        along the rates before the event. Those cross the surface. The
        rates at the event itself would not do: the compiled model may put
        it on either side, and the rates after may run along the surface.
        The step doubles until the event function, evaluated on the unit,
        has the sign of that side and is larger than its rounding.
        """
        time = float(solver.t)  # [s]
        states = np.array(solver.y, dtype=float)
        sign = 1.0 if rising == after else -1.0
        step = (ROOT_TIME_ROUNDINGS * np.finfo(float).eps
                * max(abs(time), abs(solver.get_last_step())))  # [s]

        if (after and sign * unit.evaluate_events(time, states)[index]
                > rounding):
            return time, states

        for _ in range(SIDE_TRIES):
            if after:
                point = (time + step, states + step * rates)
            else:
                point = (time - step,
                         np.array(solver.interpolate(time - step, 0),
                                  dtype=float))

            if sign * unit.evaluate_events(*point)[index] > rounding:
                return point

            step *= 2.0

        raise PharmaPyNonImplementedError(
            f"No point of the trajectory within {step:.3g} s of the event "
            f"{unit.compiled_events[index].name!r} at t={time:g} s lies "
            f"{'after' if after else 'before'} it, so the rates on that "
            "side, which the jump of the sensitivities needs, are not "
            "known.")


def _replay_gap(unit, time, compiled):
    """
    Compare the compiled output states with the unit's replay.

    Parameters
    ----------
    unit : MultiPhaseVessel
        The unit, with its result of the solve.
    time : numpy.ndarray
        Output times of the solve [s], shape ``(num_times,)``.
    compiled : dict
        ``{StateKey: array of shape (num_times, *shape)}``, from
        ``TracedOutputs.along``.

    Returns
    -------
    str or None
        None when every value agrees with the replay's to ``MATCH_RTOL`` of
        itself plus of the largest value of its output over the solve;
        otherwise where they differ most.

    Notes
    -----
    The points of located events, which a solve reports more than once,
    are left out: they lie on a switching surface, where the two can take
    different branches by rounding alone, such as an outlet that opens at a
    target volume.
    """
    worst, problem = 1.0, None
    times, counts = np.unique(time, return_counts=True)
    kept = ~np.isin(time, times[counts > 1])

    if not kept.any():
        return None

    for key, values in compiled.items():
        name = unit.output_state_collection.format_key(key)
        replay = np.asarray(getattr(unit.result, name), dtype=float)
        values = np.reshape(values, replay.shape)[kept]
        replay = replay[kept]
        scale = np.max(np.abs(replay[np.isfinite(replay)]), initial=0.0)
        allowed = MATCH_RTOL * (np.abs(replay) + scale)
        gap = np.abs(values - replay)
        same = (values == replay) | (np.isnan(values) & np.isnan(replay))

        with np.errstate(divide='ignore', invalid='ignore'):
            excess = np.where(same, 0.0, gap / allowed)  # [-]

        excess = np.where(np.isnan(excess), np.inf, excess)
        place = np.unravel_index(int(np.argmax(excess)), excess.shape)

        if excess[place] > worst:
            worst = float(excess[place])
            problem = (f"{name}{list(place)} is {replay[place]:.6g} in the "
                       f"replay and {values[place]:.6g} compiled")

    return problem


# ---------------------------------------------------------------------
# CasADi
# ---------------------------------------------------------------------

# How far apart two output grids may be and still count as one [-], relative
# to the largest time: a few roundings of ``time - start``, so that a grid of
# the same steps after another start time reuses the integrator.
GRID_ROUNDING = 8 * np.finfo(float).eps

# How much slower CasADi's forward sensitivities were with Sundials'
# second-order correction (CasadiBackend with second_order_correction=True)
# than without it, the default [-]: the median second solve of paired runs,
# each pinned to its own core, on a laptop, CasADi 3.7.2, rtol and atol 1e-6
# (tests/test_sensitivities.py's FVM batch crystallizer, 25 states over
# 1200 s): 2.6 to 3.6 with 5 free parameters, 6.1 with 13; 1.5 on a CSTR
# with 4. The sensitivities agreed to the tolerance, and the steps and
# Newton iterations to within 3 %.
SECOND_ORDER_SLOWDOWN = (2.6, 6.1)  # [-]
SECOND_ORDER_SLOWDOWN_CASE = ("a batch crystallizer of 25 states with 5 to "
                              "13 free parameters")


def _inner_statistics(function):
    """
    Return the counters of the sensitivity integrator inside a function.

    Parameters
    ----------
    function : casadi.Function
        ``_CasadiIntegrator._sensitivity_integrator``'s, after a call.

    Returns
    -------
    dict
        ``stats()`` of the CVODES integrator CasADi built for the forward
        sensitivities (the one not named ``pharmapy_sensitivities``), such
        as ``nsteps``, ``nniters`` and ``nncfails``; empty if it reports
        none.

    Notes
    -----
    CasADi keeps a function's counters with the memory a call ran on: 0
    for a call of its own, and another, checked out when it was built, for
    a call from inside another function, as here (CasADi 3.7.2).
    """
    for inner in function.find_functions():
        if (inner.class_name() != "CvodesInterface"
                or inner.name() == "pharmapy_sensitivities"):
            continue

        for memory in (1, 0):
            try:
                return dict(inner.stats(memory))
            except RuntimeError:
                continue

    return {}


class _CasadiIntegrator(_AssimuloOptions, IntegratorBackend):
    """
    CasADi's CVODES, or IDAS for algebraic states, on a compiled model.

    The integrating half of ``CasadiBackend``, which supplies the model
    (``self.model``), the declared parameters (``self.parameters``) and the
    output states' sensitivities (``output_tangents``); see there. Events
    are not located.

    Parameters
    ----------
    options : dict, optional
        Solver options, merged as ``AssimuloBackend`` merges them, in
        Assimulo's names (``ALIASES``) or CasADi's.
    n_points : int, optional
        Output times of a solve given ``runtime`` and no ``time_grid``,
        the start included [-].

    Raises
    ------
    ValueError
        If ``n_points`` is below 2.
    """

    supports_algebraic = True

    # CVode's and IDA's defaults under Assimulo, so that equal options give
    # this backend the settings AssimuloBackend has: the 1 s step cap of
    # ``_AssimuloOptions`` and tolerances of 1e-6 [-] and 1e-6 [state units].
    # CasADi's own abstol is 1e-8.
    DEFAULT_OPTIONS = {'maxh': 1.0, 'rtol': 1e-6, 'atol': 1e-6}

    # Assimulo's option names -> CasADi's. Other names go to CasADi as they
    # are, and CasADi refuses one it does not know, naming it.
    ALIASES = {
        'rtol': 'reltol',
        'maxh': 'max_step_size',  # [s]
        'maxsteps': 'max_num_steps',
        'inith': 'step0',  # [s]
        'maxord': 'max_multistep_order',
    }

    # Assimulo's direct linear solvers -> CasADi's. CSparse's LU, because
    # with CasADi's default sparse QR, CVODES gave up (CV_TOO_MUCH_WORK) at
    # 4.6 s on the moments crystallizer and at 1.5e-4 s on the QMOM one of
    # tests/test_traced_right_hand_side.py, whose states span some thirty
    # orders of magnitude; with CSparse they took 405 and 139 steps to 10 s
    # (CasADi 3.7.2).
    LINEAR_SOLVERS = {'DENSE': 'csparse', 'SPARSE': 'csparse'}

    def __init__(self, options=None, n_points=201):
        if int(n_points) < 2:
            raise ValueError(
                f"n_points must be 2 or more (the start and the end), not "
                f"{n_points}.")

        super().__init__()

        self.options = dict(options) if options else {}
        self._caller_options = dict(self.options)
        self._solver = None  # CasADi builds its solver inside a call
        self.n_points = int(n_points)

        # CasADi's settings, and each state's scale [state units].
        self._settings = None
        self._scales = None
        # The built integrator, its model, grid and CasADi functions.
        self._built = None
        self._stats = {}

        # Whether the solve under way takes sensitivities; the integrator
        # built for them, beside ``_built``; and those of the last solve.
        self.eval_sens = False
        self._built_sensitivities = None
        self._sensitivities = None
        # Whether the slowness of second_order_correction=True was told.
        self._warned_correction = False

    def compile_integrator(self, unit, eval_sens=False, jac_v_prod=False,
                           options=None, verbose=True, any_event=True):
        """
        Reset the unit and work out the solver's settings.

        Parameters
        ----------
        unit, eval_sens, jac_v_prod, options, verbose, any_event
            As ``IntegratorBackend.solve`` takes them; ``options`` are for
            this compilation and rank below the constructor's.

        Returns
        -------
        numpy.ndarray
            Solver states at the start, each in its own units.
        """
        unit.reset()

        states_init = unit.create_solver_init_states()
        unit.save_initial_solver_state(states_init, unit.elapsed_time)

        self.check_algebraic_support(unit)

        self._caller_options = {**(options or {}), **self.options}
        self._built = None
        self._built_sensitivities = None

        unit.configure_solver()
        self._settings, self._scales = self._solver_settings(unit, options)
        self._compiled = True

        return states_init

    def _solver_settings(self, unit, call_options):
        """
        Translate the merged options into CasADi's, with scaled states.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Compiled unit.
        call_options : dict or None
            Options of this compilation.

        Returns
        -------
        settings : dict
            CasADi's integrator options.
        scales : numpy.ndarray
            Shape ``(n_states,)`` [state units]: the solver integrates each
            state divided by its scale.

        Raises
        ------
        ValueError
            If an absolute tolerance is not positive.

        Notes
        -----
        CasADi takes one absolute tolerance, ``abstol``. A unit's per-state
        tolerances (``declared_absolute_tolerances``, unless the caller set
        ``atol``) and an array ``atol`` are honoured by integrating
        ``x_i / s_i`` with ``s_i = atol_i / abstol``: the error test then
        weighs state i by ``1 / (rtol |x_i| + atol_i)``, as CVode does with
        the same tolerances. ``abstol`` is the scalar ``atol``, or the
        largest entry of an array one.
        """
        merged = self.solver_options(call_options)
        default = merged.pop('atol')  # [state units]
        atol = default

        if 'atol' not in self._caller_options:
            declared = self.declared_absolute_tolerances(unit, default)

            if declared is not None:
                atol = declared

        tolerances = np.array(np.broadcast_to(
            np.asarray(atol, dtype=float),
            (unit.solver_state_collection.dim,)))  # [state units]

        if not np.all(tolerances > 0):
            raise ValueError(
                "CasadiBackend needs positive absolute tolerances (atol).")

        abstol = float(np.max(default))  # [state units]

        settings = {self.ALIASES.get(name, name): value
                    for name, value in merged.items()}
        settings['abstol'] = abstol

        solver = settings.get('linear_solver', 'csparse')
        settings['linear_solver'] = self.LINEAR_SOLVERS.get(solver, solver)

        return settings, tolerances / abstol

    def _output_times(self, start, runtime, time_grid):
        """
        Return the times a solve reports.

        Parameters
        ----------
        start : float
            Time the solve starts at [s].
        runtime : float or None
            Duration [s]; it sets the end when given.
        time_grid : array-like or None
            Output times [s]; those after the start and up to the end are
            reported.

        Returns
        -------
        times : numpy.ndarray
            Output times [s], the start first and the end last.
        relative : numpy.ndarray
            The same after the start, less the start [s].

        Raises
        ------
        ValueError
            If both are None, or the end is not after the start.
        """
        if time_grid is None:
            if runtime is None:
                raise ValueError(
                    "Either runtime or time_grid must be supplied.")

            relative = np.linspace(0.0, float(runtime),
                                   self.n_points)[1:]  # [s]

            return np.concatenate(([start], start + relative)), relative

        grid = np.asarray(time_grid, dtype=float).reshape(-1)  # [s]
        end = grid[-1] if runtime is None else start + float(runtime)  # [s]

        if not end > start:
            raise ValueError(
                f"The solve would end at t={end:g} s, not after its start "
                f"at t={start:g} s.")

        points = grid[(grid > start) & (grid <= end)]  # [s]

        if not points.size or points[-1] < end:
            points = np.append(points, end)

        return np.concatenate(([start], points)), points - start

    def _integrator(self, unit, relative, start):
        """
        Return the CasADi integrator for a solve, built once per grid.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit being solved.
        relative : numpy.ndarray
            Output times less the start [s].
        start : float
            Time the solve starts at [s].

        Returns
        -------
        casadi.Function
            Takes ``x0`` (and ``z0``) as scaled states and ``p`` as the start
            time [s].

        Notes
        -----
        The integrator runs on the time since the start, ``tau``, and passes
        ``p + tau`` to the model, so the next solve with the same output
        times counted from its start, a control step, reuses it. That saved
        about 1 ms per 10 s step at 5 to 40 states and 11 ms at 205.
        """
        built = self._built
        rounding = GRID_ROUNDING * (abs(start) + abs(start + relative[-1]))

        if (built is not None and built['model'] is self.model
                and built['relative'].shape == relative.shape
                and np.all(np.abs(built['relative'] - relative) <= rounding)):
            return built['integrator']

        ca = import_casadi()
        algebraic = np.asarray(unit.solver_state_collection.algebraic_mask,
                               dtype=bool)
        differential = np.flatnonzero(~algebraic)
        residual = np.flatnonzero(algebraic)

        tau = ca.MX.sym("t")  # [s] since the start
        start_time = ca.MX.sym("t0")  # [s]
        x = ca.MX.sym("x", differential.size)
        z = ca.MX.sym("z", residual.size)

        # The solver's states, scaled, back in the unit's order.
        position = np.empty(algebraic.size, dtype=int)
        position[differential] = np.arange(differential.size)
        position[residual] = differential.size + np.arange(residual.size)
        scales = ca.DM(self._scales)  # [state units]
        states = scales * ca.vertcat(x, z)[position.tolist()]

        function = self.model.casadi_function()
        rates = function(start_time + tau, states)

        dae = {'t': tau, 'x': x, 'p': start_time,
               'ode': (rates / scales)[differential.tolist()]}
        settings = dict(self._settings)

        if residual.size:
            dae['z'] = z
            dae['alg'] = rates[residual.tolist()]
            # Out of the error test, as AssimuloDAEBackend leaves them.
            settings.setdefault('suppress_algebraic', True)

        integrator = ca.integrator(
            "pharmapy", "idas" if residual.size else "cvodes", dae, 0.0,
            relative.tolist(), settings)

        self._built = {'model': self.model, 'relative': relative,
                       'integrator': integrator,
                       'function': function}

        return integrator

    def _sensitivity_integrator(self, unit, relative, start):
        """
        Return the CasADi function of a sensitivity solve, built once.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit being solved, without algebraic states.
        relative : numpy.ndarray
            Output times less the start [s].
        start : float
            Time the solve starts at [s].

        Returns
        -------
        casadi.Function
            ``(x0, p, t0) -> (xf, jac_xf_p)``: the scaled states at the
            start, the free parameters, each in its owner's units, and the
            start time [s], to the scaled states at the output times after
            the start, shape ``(n_states, num_times)``, and their derivative
            by ``p``, shape ``(n_states * num_times, k)``, the states of one
            time after another.

        Notes
        -----
        A second CVODES integrator, beside ``_integrator``'s, on
        ``TracedModel.casadi_function(free_index=...)``, with ``p`` =
        ``vertcat(t0, free parameters)``. The derivative is CasADi's forward
        sensitivities, one direction per free parameter. The start time
        gets no direction, so nothing is integrated for its column, which
        would be dropped. Kept beside ``_built`` and reused by every solve
        with the same model, free parameters and output times counted from
        its start, as a control step with sensitivities.

        Sundials' ``second_order_correction`` is False here unless the
        options set it: the second derivatives it adds to the Newton matrix
        changed how the iteration converged, not the sensitivities, and cost
        ``SECOND_ORDER_SLOWDOWN``. CVODES under ``JaxAssimuloBackend``
        leaves them out too. The plain integrator gets the options as they
        are; the correction does nothing there, as it has no sensitivities.
        """
        free = tuple(int(index) for index in self.parameters.free_index)
        layout = (self.parameters.size, free)
        built = self._built_sensitivities
        # As in _integrator [s].
        rounding = GRID_ROUNDING * (abs(start) + abs(start + relative[-1]))

        if (built is not None and built['model'] is self.model
                and built['layout'] == layout
                and built['relative'].shape == relative.shape
                and np.all(np.abs(built['relative'] - relative) <= rounding)):
            return built['sensitivities']

        ca = import_casadi()
        n = self.model.n_states

        tau = ca.MX.sym("t")  # [s] since the start
        start_time = ca.MX.sym("t0")  # [s]
        x = ca.MX.sym("x", n)
        p = ca.MX.sym("p", len(free))
        scales = ca.DM(self._scales)  # [state units]

        function = self.model.casadi_function(free_index=free)
        rates = function(start_time + tau, scales * x, p)
        dae = {'t': tau, 'x': x, 'p': ca.vertcat(start_time, p),
               'ode': rates / scales}
        settings = dict(self._settings)
        settings.setdefault('second_order_correction', False)
        integrator = ca.integrator("pharmapy_sensitivities", "cvodes", dae,
                                   0.0, relative.tolist(), settings)

        # The same integrator, differentiated by the free parameters only.
        x0 = ca.MX.sym("x0", n)
        values = ca.MX.sym("p", len(free))
        begin = ca.MX.sym("t0")  # [s]
        final = integrator(x0=x0, p=ca.vertcat(begin, values))['xf']
        sensitivities = ca.Function(
            "pharmapy_sensitivity_solve", [x0, values, begin],
            [final, ca.jacobian(final, values)], ["x0", "p", "t0"],
            ["xf", "jac_xf_p"])

        self._built_sensitivities = {
            'model': self.model, 'relative': relative, 'layout': layout,
            'integrator': integrator, 'function': function,
            'sensitivities': sensitivities}

        return sensitivities

    def solve(self, unit, runtime=None, time_grid=None, eval_sens=False,
              jac_v_prod=False, verbose=True, options=None, any_event=True,
              parameters=None):
        """
        Integrate a unit and store the results on it.

        Parameters
        ----------
        unit, runtime, time_grid, eval_sens, jac_v_prod, verbose, options
            As ``IntegratorBackend.solve`` takes them. With ``eval_sens``
            the result also holds ``sensitivities`` and ``param_names``
            (``MultiPhaseVessel.retrieve_sensitivities``), for the free
            declared parameters, or every kinetic one when nothing is
            declared. Switching it from one solve to the next builds or
            reuses the other integrator, where the unit stands.
        any_event, parameters
            Not used here.

        Returns
        -------
        time, states : numpy.ndarray
            As ``IntegratorBackend.solve``.
        """
        if eval_sens:
            self._declare_sensitivities(unit)

        if not self._compiled:
            self.compile_integrator(unit, eval_sens, jac_v_prod, options,
                                    verbose, any_event)

        if eval_sens:
            self._warn_second_order_correction()

        self.eval_sens = eval_sens
        time, states = self.fast_solve(unit, runtime=runtime,
                                       time_grid=time_grid, verbose=verbose)

        unit.retrieve_results(time, states)

        if eval_sens:
            unit.retrieve_sensitivities(time, states, self._sensitivities,
                                        self.parameters,
                                        self.output_tangents(unit))

        return time, states

    def fast_solve(self, unit, runtime=None, time_grid=None, verbose=True):
        """
        Integrate from the unit's current state, without storing results.

        Parameters
        ----------
        unit, runtime, time_grid
            As ``solve`` takes them.
        verbose : bool, optional
            Not used: CasADi prints no report.

        Returns
        -------
        time : numpy.ndarray
            Output times [s] (``_output_times``).
        states : numpy.ndarray
            Solver states at those times, shape ``(num_times, num_states)``,
            each in its own units.

        Raises
        ------
        RuntimeError
            Before ``compile_integrator`` has run, or if CasADi's solver
            fails.

        Notes
        -----
        While ``eval_sens`` is set, the solve also takes the sensitivities
        (``_solve_with_sensitivities``).
        """
        if not self._compiled:
            raise RuntimeError("Integrator has not been compiled.")

        start = float(unit.elapsed_time)  # [s]
        times, relative = self._output_times(start, runtime, time_grid)

        if self.eval_sens:
            return self._solve_with_sensitivities(unit, times, relative,
                                                  start)

        integrator = self._integrator(unit, relative, start)

        algebraic = np.asarray(unit.solver_state_collection.algebraic_mask,
                               dtype=bool)
        states_init = _vector_argument(unit.create_solver_init_states())
        scaled = states_init / self._scales  # [-]
        inputs = {'x0': scaled[~algebraic], 'p': start}

        if algebraic.any():
            inputs['z0'] = scaled[algebraic]

        result = integrator(**inputs)
        self._stats = integrator.stats()

        states = np.empty((times.size, states_init.size))
        states[0] = states_init
        states[1:, ~algebraic] = np.asarray(result['xf'].full()).T

        if algebraic.any():
            states[1:, algebraic] = np.asarray(result['zf'].full()).T

        states[1:] *= self._scales

        return times, states

    def _warn_second_order_correction(self):
        """
        Tell, once per backend, that the second-order correction is slow.

        Warns
        -----
        RuntimeWarning
            At the first sensitivity solve with ``second_order_correction``
            set True in the options.
        """
        if (self._warned_correction
                or not self._settings.get('second_order_correction', False)):
            return

        self._warned_correction = True
        low, high = SECOND_ORDER_SLOWDOWN

        warnings.warn(
            "second_order_correction=True adds the second derivatives of the "
            "rates to the Newton matrix of CasADi's sensitivity equations. "
            "It changes how the Newton iteration converges, not the "
            "sensitivities, and it is usually slower (measured: about "
            f"{low:.1f}x to {high:.0f}x on {SECOND_ORDER_SLOWDOWN_CASE}). "
            "Leave the option out, or set it False, for the faster default.",
            RuntimeWarning, stacklevel=5)

    def _solve_with_sensitivities(self, unit, times, relative, start):
        """
        Integrate with the forward sensitivities of the free parameters.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit being solved, without algebraic states.
        times : numpy.ndarray
            Output times [s], the start first.
        relative : numpy.ndarray
            The same after the start, less the start [s].
        start : float
            Time the solve starts at [s].

        Returns
        -------
        time, states : numpy.ndarray
            As ``fast_solve``.

        Notes
        -----
        The free parameters go in as ``p``, read from their owners at every
        solve; nothing is compiled for new values. The sensitivities,
        stored as ``_sensitivities``, shape ``(num_times, num_states,
        num_free)``, each in its state's units per unit of its parameter,
        are zero at the start, whose states are fixed, and the solver's,
        which are of the scaled states, times each state's scale after it.
        """
        function = self._sensitivity_integrator(unit, relative, start)

        states_init = _vector_argument(unit.create_solver_init_states())
        scaled = states_init / self._scales  # [-]
        values = _vector_argument(self.parameters.free_values())

        final, derivative = function(scaled, values, start)
        self._stats = _inner_statistics(function)

        states = np.empty((times.size, states_init.size))
        states[0] = states_init
        states[1:] = np.asarray(final.full()).T
        states[1:] *= self._scales

        sensitivities = np.zeros((times.size, states_init.size, values.size))
        sensitivities[1:] = np.asarray(derivative.full()).reshape(
            relative.size, states_init.size, values.size)
        sensitivities[1:] *= self._scales[:, None]
        self._sensitivities = sensitivities

        return times, states

    @property
    def statistics(self):
        """
        Return CasADi's counters of the last solve.

        Returns
        -------
        dict
            ``integrator.stats()``, such as ``nsteps`` and ``nfevals``. For
            a sensitivity solve, those of the integrator CasADi builds for
            the sensitivities (``_inner_statistics``).
        """
        return dict(self._stats)


class CasadiBackend(_CompiledModelBackend, _CasadiIntegrator):
    """
    CasADi's CVODES, or IDAS for algebraic states, on the compiled model.

    The model reaches CasADi as a function with its exact Jacobian
    (``TracedModel.casadi_function``), which CasADi factorizes with CSparse;
    a unit's request for another linear solver is recorded only. A
    ``ConcurrentVessel`` with ``tear_mode='algebraic'`` goes to IDAS, which
    makes the tear states consistent before the first step. This is the
    only compiled route for a recycle.

    Parameters
    ----------
    options : dict, optional
        Solver options, merged as ``AssimuloBackend`` merges them: a 1 s step
        cap, then the unit's (10 s for a crystallizer), then the caller's.
        Assimulo's names ``atol``, ``rtol``, ``maxh`` [s], ``maxsteps``,
        ``inith`` [s] and ``maxord`` are translated; other names go to CasADi
        as they are. Tolerances default to 1e-6, as CVode's, and the unit's
        per-state absolute tolerances apply unless ``atol`` is given.
        CasADi's ``second_order_correction`` is False for sensitivities
        unless given; True warns (see Notes).
    n_points : int, optional
        Output times, the start included, of a solve given ``runtime`` and
        no ``time_grid``. Default 201. CasADi cannot report every step, as
        CVode does then.
    check_undeclared : bool, optional
        Look for changed numbers that were not declared before each solve.
        Default True; see ``_CompiledModelBackend``.
    allow_hidden_state : bool, optional
        Compile and guard a unit whose rates depend on its history instead
        of refusing it. Default False; see ``_CompiledModelBackend``. CasADi
        locates no events, so only the end of each solve is guarded, and a
        unit with its own event handler is refused all the same.

    Raises
    ------
    ImportError
        If JAX or CasADi is not installed.

    Notes
    -----
    Events are not located: the solver steps through them under its error
    control and step cap. An event of a unit in this base only marks where
    the right-hand side has a corner and changes no state, and stepping
    through gave CVode's answers to the integration tolerance. CasADi
    3.7.2's own event support, which it calls experimental, did not stop at
    a crossing even on ``x' = 1``, so a unit with an event that ends the run
    is refused.

    A solve with the output times of the last one, counted from its start,
    reuses the CasADi integrator; see ``_CasadiIntegrator._integrator``.

    Sensitivities (``eval_sens=True``), with respect to the free declared
    parameters, every kinetic parameter when nothing is declared, are
    CasADi's forward sensitivities on a second CVODES integrator, which
    takes the free parameters as inputs, so that new values compile
    nothing (``_CasadiIntegrator._sensitivity_integrator``). CasADi forms
    their right-hand side from the exact Jacobians. Their Newton matrix
    leaves out the second derivatives, as CVODES does under
    ``JaxAssimuloBackend``: that changes how the iteration converges, not
    the sensitivities. ``second_order_correction=True`` in the options puts
    them in, exactly, from JAX (``TracedModel.jac_tangents``), with a
    warning at the first sensitivity solve that it is usually slower
    (``SECOND_ORDER_SLOWDOWN``). The output states'
    sensitivities come from their compiled replay (``TracedOutputs``), as
    on ``JaxAssimuloBackend``. Switching ``eval_sens`` or the free mask
    between solves compiles nothing and resets nothing. Refused with them,
    by ``check_sensitivity_support``: algebraic states, and any event whose
    rates are not declared continuous (``StateEvent.continuous_rates``).
    Stepped through, an event whose rates are continuous leaves the
    sensitivities right to the integration tolerance, but where the rates
    jump the sensitivities jump too, which needs the event located
    (``JaxAssimuloBackend``).
    """

    supports_sensitivities = True

    def __init__(self, options=None, n_points=201, check_undeclared=True,
                 allow_hidden_state=False):
        import_casadi()
        super().__init__(options=options, check_undeclared=check_undeclared,
                         allow_hidden_state=allow_hidden_state,
                         n_points=n_points)

    def check_sensitivity_support(self, unit):
        """
        Refuse sensitivities this backend cannot take for a unit.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            The unit, after ``compile_structure()``.

        Raises
        ------
        PharmaPyNonImplementedError
            For algebraic states, among them those of a ConcurrentVessel
            with ``tear_mode='algebraic'``: IDAS's sensitivities are not
            taken. And for an event whose rates are not declared continuous
            (``StateEvent.continuous_rates`` False): CasADi steps through
            events without locating them, and the sensitivities jump at
            such an event, which only a located event gives.
        """
        if unit.has_algebraic_balance:
            keys = [str(key) for key
                    in unit.solver_state_collection.algebraic_keys]

            raise PharmaPyNonImplementedError(
                f"CasadiBackend takes sensitivities (eval_sens=True) of "
                f"differential states only, and this {type(unit).__name__} "
                f"has the algebraic states {keys}, such as the tear states "
                "of a recycle with tear_mode='algebraic': sensitivities on "
                "IDAS are not taken.")

        jumping = [event.name for event in unit.compiled_events
                   if not getattr(event, 'continuous_rates', False)]

        if jumping:
            raise PharmaPyNonImplementedError(
                f"CasadiBackend steps through events without locating "
                f"them, and the rates may jump at the events {jumping} of "
                f"this {type(unit).__name__} (StateEvent.continuous_rates "
                "is False). The sensitivities jump there too, which the "
                "stepped-through solve would leave out. Use "
                "JaxAssimuloBackend, which locates the event and applies "
                "the jump, or declare continuous_rates=True on an event "
                "whose rates do not jump.")

    def _refuse_unsupported(self, unit, eval_sens, jac_v_prod):
        """
        Refuse what this backend cannot do, before the unit is touched.

        Parameters
        ----------
        unit : MultiPhaseVessel or ConcurrentVessel
            Unit to solve, after ``compile_structure()``.
        eval_sens, jac_v_prod : bool
            As ``IntegratorBackend.solve`` takes them.

        Raises
        ------
        NotImplementedError
            As ``_CompiledModelBackend`` refuses, and for an event that ends
            the run or a handler of its own, naming them.
        """
        super()._refuse_unsupported(unit, eval_sens, jac_v_prod)

        handlers = _own_event_handlers(unit)

        if handlers:
            raise PharmaPyNonImplementedError(
                f"CasadiBackend locates no events, so {', '.join(handlers)} "
                "would never run. Use JaxAssimuloBackend or JaxBackend.")

        terminal = [event.name for event in unit.compiled_events
                    if getattr(event, 'terminal', False)]

        if terminal:
            raise PharmaPyNonImplementedError(
                f"CasadiBackend cannot end a run at an event, and "
                f"{terminal} would end this one. Use JaxAssimuloBackend or "
                "JaxBackend, which stop there.")
