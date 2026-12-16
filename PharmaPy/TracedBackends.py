"""
A unit's right-hand side compiled by JAX, with its exact derivatives.

``TracedModel`` records the ``unit_model`` of a ``MultiPhaseVessel`` or a
``ConcurrentVessel`` once, with stand-in values (a trace), and compiles the
record. Nothing about the vessel is rewritten for this: the code it runs
through follows the rules of ``PharmaPy.xp``. The result runs without the
Python objects and gives exact Jacobians, which the other integrator backends
form by difference quotients.

Integrator backends that use it are not part of PharmaPy yet
(https://github.com/PharmaPy-org/PharmaPy/issues/588). Until then this module
is for developers, and for anyone who wants the compiled functions
themselves.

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
  changed.

JAX is optional. It is imported when a model is compiled, not when this
module is imported.
"""

import warnings
from time import perf_counter

import numpy as np

from PharmaPy import xp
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

    Attributes
    ----------
    counts : dict
        How often ``rhs`` and ``jac`` were called.
    patched_columns : int
        How many Jacobian columns were replaced by difference quotients
        because the exact derivative was not finite (see ``jac``).
    traces : int
        How often the right-hand side was recorded; always 1.
    trace_seconds, jacobian_seconds : float
        Time taken to compile the right-hand side and the Jacobian [s].

    Raises
    ------
    ImportError
        If JAX is not installed.
    PharmaPyNonImplementedError
        If the unit holds something that cannot be recorded yet, naming it.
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

    def __init__(self, unit, time, states, parameters=None, end_time=None):
        self._jax = import_jax()
        self._unit = unit

        states = _vector_argument(states)
        self.n_states = states.size
        self.start_time = float(time)  # [s]

        self.parameters = parameters
        self._all_inputs = Parameters(
            () if parameters is None else parameters.blocks)

        if getattr(unit, '_tear_slices', None):
            self._all_inputs.add('tear_scales', unit, 'tear_scales')

        self._bound = None
        self.refresh_parameters()

        self.counts = {'rhs': 0, 'jac': 0}
        self.patched_columns = 0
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

        problem = self.mismatch(unit, time, states, end_time)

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

    def _record(self, copied, bound, time, states, params, **inputs):
        """
        Run a copy's right-hand side on traced values.

        Parameters
        ----------
        copied : MultiPhaseVessel or ConcurrentVessel
            The copy to run.
        bound : Parameters
            The parameters on the copy.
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
        rates : traced array
            Right-hand side, in the states' units per second.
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
            rates = self._jax.numpy.asarray(copied.unit_model(time, states))

        return rates, context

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
                lambda *args: self._record(copied, bound, *args,
                                           record=recorded)[0],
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

            rates, context = self._record(copied, bound, time, states,
                                          params, supply=inputs)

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

    def _arguments(self, time, states):
        """
        Return the arguments of the compiled functions.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, each in its own units.

        Returns
        -------
        tuple
            Time, states, values of the functions of time, and parameters.
        """
        return (_time_argument(time), _vector_argument(states),
                self._inputs(time), self.parameter_values)

    def _rates(self, time, states):
        """
        Evaluate the compiled right-hand side, without counting the call.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, each in its own units.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_states,)``, in the states' units per second.
        """
        return np.array(self._rhs(*self._arguments(time, states)),
                        dtype=float)

    def rhs(self, time, states):
        """
        Return the compiled right-hand side.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.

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

        return self._rates(time, states)

    def _jacobian(self, time, states):
        """
        Evaluate the Jacobian of ``jac``, without counting the call.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, each in its own units.

        Returns
        -------
        jacobian : numpy.ndarray
            As ``jac`` returns it.
        patched : int
            How many columns are difference quotients.
        """
        arguments = self._arguments(time, states)

        if self._jac is None:
            started = perf_counter()
            self._jac = self._jax.jit(self._jax.jacfwd(self._rhs, argnums=1))
            self._jac(*arguments).block_until_ready()
            self.jacobian_seconds = perf_counter() - started  # [s]

        jacobian = np.array(self._jac(*arguments), dtype=float)
        bad = np.flatnonzero(~np.isfinite(jacobian).all(axis=0))

        if bad.size:
            states = arguments[1]
            base = self._rates(time, states)

            for column in bad:
                step = self._difference_step(states[column])
                shifted = states.copy()
                shifted[column] += step
                jacobian[:, column] = (self._rates(time, shifted)
                                       - base) / step

        return jacobian, bad.size

    def jac(self, time, states):
        """
        Return the exact derivative of the right-hand side by the states.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_states, n_states)``, row i and column j in the units of
            state i per second and per unit of state j.

        Notes
        -----
        The exact derivative is infinite where a fractional power meets zero,
        such as a reaction order below one at a zero concentration. Such a
        column is replaced by a forward difference, the finite slope that
        any other backend would use there, and counted in
        ``patched_columns``.
        """
        jacobian, patched = self._jacobian(time, states)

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

    def jac_time(self, time, states):
        """
        Return the derivative of the right-hand side by the time.

        Parameters
        ----------
        time : float
            Time [s].
        states : array-like
            Solver states, shape ``(n_states,)``, each in its own units.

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

            return (self._rates(time + step, states)
                    - self._rates(time, states)) / step

        if self._jac_time is None:
            self._jac_time = self._jax.jit(
                self._jax.jacfwd(self._rhs, argnums=0))

        return np.array(self._jac_time(*self._arguments(time, states)),
                        dtype=float)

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

        slices = unit.solver_state_collection.slices
        worst = 1.0  # [-], difference over tolerance
        problem = None

        for when, at, sizes in points:
            numeric = np.array(unit.unit_model(when, at), dtype=float)
            compiled = self._rates(when, at)

            same = (numeric == compiled) | (np.isnan(numeric)
                                            & np.isnan(compiled))
            sizes = np.where(np.isfinite(numeric), np.abs(numeric), 0) + sizes

            for key, block in slices.items():
                allowed = (MATCH_RTOL * sizes[block]
                           + MATCH_BLOCK_RTOL * np.max(sizes[block],
                                                       initial=0.0))
                gap = np.abs(numeric[block] - compiled[block])
                gap = np.where(np.isfinite(gap), gap, np.inf)

                with np.errstate(divide='ignore', invalid='ignore'):
                    excess = np.where(same[block], 0.0, gap / allowed)  # [-]

                index = int(np.argmax(excess))

                if excess[index] > worst:
                    worst = excess[index]
                    name = unit.solver_state_collection.format_key(key)
                    problem = (
                        f"at t={float(when):g} s the rate of {name}[{index}] "
                        f"is {numeric[block][index]:.6g} for the unit and "
                        f"{compiled[block][index]:.6g} compiled")

        return problem

    def reusable_for(self, unit, time, states, parameters=None,
                     end_time=None):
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
        known = (() if self.parameters is None
                 else self.parameters.signature())

        if (unit is self._unit and states.size == self.n_states
                and declared == known):
            self.refresh_parameters()
            problem = self.mismatch(unit, time, states, end_time)

            if problem is None:
                return self

            warnings.warn(
                f"This {type(unit).__name__} changed since its right-hand "
                f"side was compiled: {problem}. It is compiled again, which "
                f"took {self.trace_seconds + self.jacobian_seconds:.1f} s "
                "last time. To change a number from solve to solve without "
                "compiling, declare it (PharmaPy.Parameters).",
                RuntimeWarning, stacklevel=2)

        return TracedModel(unit, time, states, parameters, end_time)
