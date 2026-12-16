"""
Array namespace for the right-hand side of the refactored vessels.

The modules a vessel's right-hand side runs through import this module in
place of NumPy::

    from PharmaPy import xp as np

Outside a trace ``xp`` is NumPy itself. A NumPy name looked up here is
NumPy's own object (``xp.where is numpy.where``), and the first lookup of a
name stores it in this module's namespace, so every later lookup is a plain
module attribute lookup, exactly as on ``numpy``. Numeric callers run the
same functions, get the same results and pay the same cost.

The indirection exists so that the same right-hand side can also be
recorded by a tracer, such as JAX's, to be compiled and differentiated. A
traced array has no value while it is being recorded, and it cannot be
written in place. Code on the right-hand-side path therefore follows three
rules:

1. Import the array namespace as ``from PharmaPy import xp as np``.
2. Write into an array with ``array = np.set_at(array, index, value)`` or
   ``array = np.add_at(array, index, value)`` and use the returned array.
   Under NumPy they write in place and return the same array; a traced
   array is immutable, so they return a new one.
3. Branch in Python on a computed value (``if``, ``and``/``or``,
   ``float()``, builtin ``max``/``min``) only when
   ``not np.is_traced(value)``; otherwise use an array expression such as
   ``np.where``. ``np.as_float`` stands in for ``float()``.

``AGENTS.md`` lists the modules that follow the convention and how a
numeric branch is kept unchanged beside its traced alternative.

This module never imports JAX. A tracer can only exist once something else
has imported JAX, so in a process without JAX ``is_traced`` is always
``False``, the helpers take their NumPy branch, and JAX need not be
installed.

Building a trace needs two more pieces, which only the code that records one
(``PharmaPy.TracedBackends``) uses:

- ``tracing_at``. The NumPy functions found here do not accept tracers.
  Inside this context each of them is replaced by a dispatcher, which calls
  the function of the same name in ``jax.numpy`` when an argument is traced
  and NumPy's own otherwise. On leaving it they are NumPy's own again.
- ``time_inputs``. A function of time alone, such as a temperature profile,
  is called as ``np.of_time(function, time)``. One that a trace cannot look
  inside is evaluated on the number and its values passed to the recorded
  function as inputs.
"""

import functools as _functools
import sys as _sys

import numpy as _np

# JAX's tracer class once JAX has been imported and the class looked up by
# ``_tracer``; None until then.
_tracer_type = None


def _tracer():
    """
    Look up JAX's tracer class, if JAX has been imported.

    Returns
    -------
    type or None
        ``jax.core.Tracer``, kept in ``_tracer_type`` once found, or ``None``
        when JAX is not imported in this process (or its import is blocked
        with ``sys.modules['jax'] = None``).

    Notes
    -----
    Never imports JAX itself. Once JAX is imported, the class is taken from
    ``jax.core``, or from ``jax._src.core`` should a JAX release stop
    exporting it publicly.
    """
    global _tracer_type

    if _tracer_type is None:
        jax = _sys.modules.get("jax")

        if jax is None:
            return None

        try:
            _tracer_type = jax.core.Tracer
        except AttributeError:
            from jax._src.core import Tracer as _tracer_type

    return _tracer_type


def _contains(value, tracer):
    """
    Return whether a value is, or holds, an instance of ``tracer``.

    Parameters
    ----------
    value : object
        A number, an array, or a list, tuple or dict of them, nested to any
        depth, in any units.
    tracer : type
        JAX's tracer class.

    Returns
    -------
    bool
        ``True`` if ``value``, an item of a list or tuple in it, or a value
        of a dict in it is a ``tracer``.
    """
    if isinstance(value, tracer):
        return True

    if isinstance(value, (list, tuple)):
        for item in value:
            if _contains(item, tracer):
                return True

    elif isinstance(value, dict):
        for item in value.values():
            if _contains(item, tracer):
                return True

    return False


def is_traced(value):
    """
    Return whether a value is, or holds, a traced array.

    Parameters
    ----------
    value : object
        A number, an array, or a list, tuple or dict of them, nested to any
        depth, in any units.

    Returns
    -------
    bool
        ``True`` if ``value``, or any item of a list, tuple or dict in it,
        is a JAX tracer. Always ``False`` in a process that has not imported
        JAX.

    Notes
    -----
    The check is by type, so it gives the same answer inside and outside a
    trace. It runs on every guarded branch of the right-hand side, so the
    common case, no JAX in the process, is answered here with one lookup in
    ``sys.modules`` and never imports anything.
    """
    tracer = _tracer_type

    if tracer is None:
        if "jax" not in _sys.modules:
            return False

        tracer = _tracer()

        if tracer is None:
            return False

    return _contains(value, tracer)


def _jnp():
    """
    Return ``jax.numpy``.

    Returns
    -------
    module
        ``jax.numpy``. Called only after ``is_traced`` has found a tracer,
        so JAX is already imported and this import only looks it up.
    """
    import jax.numpy

    return jax.numpy


def as_float(value):
    """
    Convert a number to a Python float, passing a traced value through.

    Parameters
    ----------
    value : float, numpy.number, numpy.ndarray or traced array
        A number, or an array holding one, in any units.

    Returns
    -------
    float or traced array
        ``float(value)``, in the units of ``value``. A traced value is
        returned unchanged, because it has no number to convert.

    Raises
    ------
    TypeError, ValueError
        Where ``float(value)`` raises them, for example for an array of
        more than one element.
    """
    if is_traced(value):
        return value

    return float(value)


def set_at(array, index, value):
    """
    Write ``value`` into ``array[index]`` and return the result.

    Parameters
    ----------
    array : numpy.ndarray or traced array
        Array written into, in any units.
    index : int, slice, tuple or numpy.ndarray
        Where to write, as in ``array[index] = value``: integers, slices,
        tuples of them, a boolean mask or an integer array. Not a list:
        NumPy reads a list as an integer array, a traced array refuses it.
        Under a trace the index itself must not be traced: a traced mask
        selects a number of elements that is not known until it has
        values.
    value : float, numpy.ndarray or traced array
        Values written, in the units of ``array``, broadcastable to
        ``array[index]``.

    Returns
    -------
    numpy.ndarray or traced array
        Under NumPy, ``array`` itself, written in place exactly as
        ``array[index] = value`` writes it. If ``array`` or ``value`` is
        traced, a new traced array with the write applied, also when a
        NumPy ``array`` receives a traced ``value``; ``array`` is then left
        unchanged, so the caller must use the returned array.

    Notes
    -----
    A write through a view (``row = buffer[k]``, then
    ``np.set_at(row, ...)``) reaches ``buffer`` under NumPy only: a traced
    write produces a new array and ``buffer`` keeps its old values. Write
    into ``buffer`` itself with a tuple index instead.
    """
    if is_traced((array, value)):
        return _jnp().asarray(array).at[index].set(value)

    array[index] = value

    return array


def add_at(array, index, value):
    """
    Add ``value`` to ``array[index]`` and return the result.

    Parameters
    ----------
    array : numpy.ndarray or traced array
        Array added to, in any units.
    index : int, slice, tuple or numpy.ndarray
        Where to add, as in ``array[index] += value``; see ``set_at``.
    value : float, numpy.ndarray or traced array
        Values added, in the units of ``array``, broadcastable to
        ``array[index]``.

    Returns
    -------
    numpy.ndarray or traced array
        Under NumPy, ``array`` itself, updated in place exactly as
        ``array[index] += value`` updates it. If ``array`` or ``value`` is
        traced, a new traced array with the sum applied, as for ``set_at``.

    Notes
    -----
    The two branches differ at an integer-array index that names an
    element more than once. NumPy's ``array[index] += value`` reads the
    elements, adds and writes them back, so a repeated element gains
    ``value`` once. A traced update (``.at[index].add``) adds once per
    occurrence, as ``numpy.add.at`` does. Integers, slices, masks and
    integer arrays without repeats give the same result on both, so code on
    the right-hand-side path does not repeat an index.
    """
    if is_traced((array, value)):
        return _jnp().asarray(array).at[index].add(value)

    array[index] += value

    return array


def __getattr__(name):
    """
    Look up a NumPy name and keep it in this module (PEP 562).

    Python calls this only for a name the module does not hold yet. The
    NumPy object is stored in the module's namespace, so later lookups of
    ``name`` find it there, at the cost of a lookup on ``numpy``, and never
    come back here. A function is also registered with its dispatcher, which
    takes its place while a trace is being built (``tracing_at``).

    Parameters
    ----------
    name : str
        Attribute name, such as ``'where'``, ``'ndarray'`` or ``'linalg'``.

    Returns
    -------
    object
        ``getattr(numpy, name)``: NumPy's own function, class, constant or
        submodule. Inside ``tracing_at``, a function's dispatcher instead.

    Raises
    ------
    AttributeError
        NumPy's own error, with its message, if NumPy has no attribute
        ``name``; nothing is stored then. Also for a dunder name such as
        ``__path__`` or ``__version__``: those describe a module rather
        than an array operation, and taken from NumPy they would make this
        module look like the NumPy package (a package path, NumPy's
        version).
    """
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}")

    attr = getattr(_np, name)

    if callable(attr) and not isinstance(attr, type):
        _functions[name] = (attr, _dispatcher(name, attr))
        attr = _functions[name][_open_traces > 0]

    globals()[name] = attr

    return attr


# ---------------------------------------------------------------------
# Building a trace
# ---------------------------------------------------------------------

# name -> (NumPy's function, its dispatcher), for every function looked up.
_functions = {}

# How many ``tracing_at`` contexts are open.
_open_traces = 0

# Time [s] at which ``of_time`` evaluates a function the trace cannot follow,
# to learn the shape of its result. Set by ``tracing_at``.
_probe_time = 0.0  # [s]

# The ``time_inputs`` context in force, or None; see ``of_time``.
_inputs = None


def _dispatcher(name, numpy_function):
    """
    Return a stand-in for a NumPy function that also accepts tracers.

    Parameters
    ----------
    name : str
        Name of the function, the same in NumPy and in ``jax.numpy``.
    numpy_function : callable
        NumPy's own function.

    Returns
    -------
    callable
        Calls ``jax.numpy``'s function when an argument is, or holds, a
        traced array, and ``numpy_function`` otherwise.
    """
    @_functools.wraps(numpy_function)
    def dispatch(*args, **kwargs):
        if is_traced(args) or (kwargs and is_traced(kwargs)):
            return getattr(_jnp(), name)(*args, **kwargs)

        return numpy_function(*args, **kwargs)

    return dispatch


def _install(dispatching):
    """
    Put every function looked up so far, or its dispatcher, in the module.

    Parameters
    ----------
    dispatching : bool
        ``True`` installs the dispatchers, ``False`` NumPy's own functions.
    """
    namespace = globals()

    for name, pair in _functions.items():
        namespace[name] = pair[dispatching]


class tracing_at:
    """
    Context in which the right-hand side can be recorded by a tracer.

    Inside it the NumPy functions of this module dispatch traced arguments to
    ``jax.numpy``; on leaving it, also through an exception, they are NumPy's
    own objects again. Contexts may nest. Numbers give the same results
    inside and outside, so code running in another thread meanwhile is only
    slowed down.

    Only recording needs this. Running the recorded function does not go
    through the Python objects again.

    Parameters
    ----------
    time : float
        Time [s] at which ``of_time`` evaluates the functions of time that
        the trace cannot follow, to learn the shapes of their results. The
        start of the run is always a valid choice.
    """

    def __init__(self, time):
        self.time = float(time)  # [s]
        self._previous = None  # [s], probe time of the enclosing context

    def __enter__(self):
        """
        Install the dispatchers and the probe time.

        Returns
        -------
        tracing_at
            This context.
        """
        global _probe_time, _open_traces

        self._previous = _probe_time
        _probe_time = self.time
        _open_traces += 1

        if _open_traces == 1:
            _install(dispatching=True)

        return self

    def __exit__(self, *exc):
        """
        Put NumPy's functions and the previous probe time back.

        Parameters
        ----------
        *exc : tuple
            Exception type, value and traceback, all ``None`` without one.

        Returns
        -------
        bool
            ``False``: an exception carries on.
        """
        global _probe_time, _open_traces

        _probe_time = self._previous
        _open_traces -= 1

        if _open_traces == 0:
            _install(dispatching=False)

        return False


def _flatten(tree):
    """
    Split nested dicts, lists and tuples into their leaves and a structure.

    Parameters
    ----------
    tree : object
        A number, an array, ``None``, or nested dicts, lists and tuples of
        them, in any units.

    Returns
    -------
    leaves : list
        The numbers and arrays, in order; ``None`` is not a leaf.
    structure : object
        What ``_unflatten`` needs to rebuild ``tree`` from its leaves.

    Notes
    -----
    Written out rather than taken from ``jax.tree_util``, which sorts dict
    keys: inlet values are keyed by tuples holding a ``PhaseRef``, and those
    have no order.
    """
    if tree is None:
        return [], None

    if isinstance(tree, dict):
        keys = tuple(tree)
        items = list(tree.values())
        kind = dict
    elif isinstance(tree, (list, tuple)):
        keys = None
        items = tree
        kind = type(tree)
    else:
        return [tree], "leaf"

    parts = [_flatten(item) for item in items]
    leaves = [leaf for part in parts for leaf in part[0]]

    return leaves, (kind, keys, tuple(part[1] for part in parts),
                    tuple(len(part[0]) for part in parts))


def _unflatten(leaves, structure):
    """
    Rebuild what ``_flatten`` took apart, with other leaves.

    Parameters
    ----------
    leaves : list
        As many leaves as ``_flatten`` returned, in the same order.
    structure : object
        The structure ``_flatten`` returned.

    Returns
    -------
    object
        Nested dicts, lists and tuples holding ``leaves``.
    """
    if structure is None:
        return None

    if structure == "leaf":
        return leaves[0]

    kind, keys, structures, sizes = structure
    items = []
    start = 0

    for part, size in zip(structures, sizes):
        items.append(_unflatten(leaves[start:start + size], part))
        start += size

    return dict(zip(keys, items)) if kind is dict else kind(items)


def of_time(function, time):
    """
    Return ``function(time)`` for a function of time alone.

    Parameters
    ----------
    function : callable
        ``function(time)``, with the time [s], returning a number, an array,
        or nested dicts, lists and tuples of them, in any units. It must not
        read the state of the vessel.
    time : float or traced array
        Time [s].

    Returns
    -------
    object
        ``function(time)``; under a trace, the same structure holding traced
        values.

    Raises
    ------
    RuntimeError
        If a trace cannot follow ``function`` and no ``time_inputs`` context
        is open to pass its values in.

    Notes
    -----
    A function that a trace can follow, such as a constant or arithmetic on
    the time, is recorded like the rest of the model. Temperature profiles
    and recorded upstream trajectories are usually ordinary Python (``if
    time < switch``, an interpolant), which raises on a traced time. Since
    they do not depend on the state, nothing is lost by evaluating them on
    the number before each call: ``time_inputs`` makes their values inputs of
    the recorded function. Only a derivative with respect to time is then no
    longer exact.
    """
    if not is_traced(time):
        return function(time)

    try:
        return function(time)
    except Exception:
        # Whatever stopped the trace, the function is evaluated on a number
        # next, where a genuine error is raised again.
        pass

    if _inputs is None:
        raise RuntimeError(
            f"{getattr(function, '__qualname__', function)!r} cannot be "
            "evaluated on a traced time, and no xp.time_inputs context is "
            "open to pass its values in.")

    return _inputs.stand_in(function)


class time_inputs:
    """
    Context that turns functions of time into inputs of a recorded function.

    Concerns the functions ``of_time`` meets that a trace cannot follow.
    Calling back into Python from the compiled function would cost about
    0.2 ms per call, more than many right-hand sides take. The model is
    recorded twice instead:

    1. ``time_inputs(record=[])`` notes the shapes of each such function's
       result, in the order they are met. Its value at the probe time stands
       in for it; only the shapes matter in this pass.
    2. ``time_inputs(supply=[...])`` hands out the traced arguments of the
       recorded function, in the same order, and collects the functions
       themselves in ``functions``, to be evaluated on the number before each
       call.

    Parameters
    ----------
    record : list, optional
        Receives one list of shapes (tuples of int) per function met.
    supply : list of traced array, optional
        Values to hand out, one per number or array, in the units of the
        functions that will provide them.
    evaluate : callable, optional
        ``evaluate(function, time)``, used to evaluate a function at the
        probe time [s]. By default ``function(time)``. A caller whose model
        holds traced values outside the state, such as declared parameters,
        puts numbers back for the call here.

    Attributes
    ----------
    functions : list of callable
        The functions met while supplying, in order.
    used : int
        How many of the supplied values have been handed out.
    """

    def __init__(self, record=None, supply=None, evaluate=None):
        self.record = record
        self.supply = supply
        self.evaluate = evaluate
        self.functions = []
        self.used = 0
        self._previous = None

    def stand_in(self, function):
        """
        Return the values that stand in for one function's result.

        Parameters
        ----------
        function : callable
            Function of time [s] that a trace cannot follow.

        Returns
        -------
        object
            The structure ``function`` returns, holding its values at the
            probe time while recording, or supplied traced values.

        Raises
        ------
        RuntimeError
            If more values are asked for than were supplied, because the
            model met other functions of time than when it was recorded.
        """
        template = (function(_probe_time) if self.evaluate is None
                    else self.evaluate(function, _probe_time))
        leaves, structure = _flatten(template)

        if self.record is not None:
            self.record.append([_np.shape(leaf) for leaf in leaves])
            return template

        start = self.used
        self.used += len(leaves)

        if self.used > len(self.supply):
            raise RuntimeError(
                "The trace met more functions of time than when they were "
                "recorded, so they cannot be passed in as inputs.")

        self.functions.append(function)

        return _unflatten(list(self.supply[start:self.used]), structure)

    def __enter__(self):
        """
        Make this the context ``of_time`` uses.

        Returns
        -------
        time_inputs
            This context.
        """
        global _inputs

        self._previous = _inputs
        _inputs = self

        return self

    def __exit__(self, *exc):
        """
        Put the previous context back.

        Parameters
        ----------
        *exc : tuple
            Exception type, value and traceback, all ``None`` without one.

        Returns
        -------
        bool
            ``False``: an exception carries on.
        """
        global _inputs

        _inputs = self._previous

        return False
