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
installed. Building a trace is not part of this module: the NumPy functions
found here do not accept tracers, so a backend that traces the right-hand
side must send them to ``jax.numpy`` while it records (#588).
"""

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
    come back here.

    Parameters
    ----------
    name : str
        Attribute name, such as ``'where'``, ``'ndarray'`` or ``'linalg'``.

    Returns
    -------
    object
        ``getattr(numpy, name)``: NumPy's own function, class, constant or
        submodule.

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
    globals()[name] = attr

    return attr
