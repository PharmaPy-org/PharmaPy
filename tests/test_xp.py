"""PharmaPy.xp outside a trace: NumPy itself, plus the convention's helpers.

The right-hand-side modules import ``PharmaPy.xp`` as ``np`` (see
``AGENTS.md``, "Traceable right-hand-side code"). Without a tracer it must be
NumPy itself, so these tests pin, on NumPy values only:

- every NumPy name is NumPy's own object and is stored in the module after
  its first lookup, so later lookups cost what a lookup on ``numpy`` costs;
  dunder names are not taken from NumPy, so ``xp`` stays a plain module;
- ``set_at`` and ``add_at`` write in place and return the array they were
  given, exactly as ``array[index] = value`` and ``array[index] += value``,
  including NumPy's single addition at a repeated index;
- ``is_traced`` is ``False`` for numbers, arrays, containers and ``None``,
  also when JAX's import is blocked;
- ``as_float`` is ``float`` and ``of_time`` calls the function;
- ``tracing_at`` puts NumPy's own functions back when it ends, and what it
  installs meanwhile gives numbers the same results.

The traced branches need JAX and are exercised in
``tests/test_traced_right_hand_side.py``. Arrays have
distinct entries and unequal dimensions, so a write in the wrong place or
along the wrong axis shows. One test runs in a child process (about a
second); the rest take milliseconds.
"""

import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from PharmaPy import xp

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]

# Names of each kind NumPy offers: functions, a class, a submodule, a scalar
# type, a constant and a function returning machine limits.
NUMPY_NAMES = ("where", "ndarray", "linalg", "float64", "nan", "finfo")

# Dunder names NumPy has but a plain module must not borrow from it.
NUMPY_MODULE_DUNDERS = ("__path__", "__version__", "__all__")

# Index forms the right-hand side uses, on a (3, 4) array.
INDEXES = {
    "integer": 1,
    "slice": slice(1, 3),
    "row_and_slice": (1, slice(0, 2)),
    "mask": np.array([[True, False, False, True],
                      [False, True, False, False],
                      [False, False, False, True]]),
    "integer_array": np.array([2, 0]),
    "element_pairs": (np.array([0, 2]), np.array([3, 1])),
}


def _grid():
    """
    Return a fresh (3, 4) array of distinct entries.

    Returns
    -------
    numpy.ndarray
        ``0.0, 1.0, ..., 11.0`` in row-major order [-], shape ``(3, 4)``.
    """
    return np.arange(12.0).reshape(3, 4)


def _values_for(array, index):
    """
    Return distinct negative values shaped like ``array[index]``.

    Parameters
    ----------
    array : numpy.ndarray
        Array to be written [-].
    index : int, slice, tuple or numpy.ndarray
        Index the values are written at.

    Returns
    -------
    numpy.ndarray
        ``-1.0, -2.0, ...`` [-], shaped like ``array[index]``, so none of
        them equals an entry of ``array``.
    """
    target_shape = array[index].shape
    count = int(np.prod(target_shape))
    return -1.0 - np.arange(float(count)).reshape(target_shape)


def test_xp_leaves_numeric_callers_alone():
    values = np.array([0.0, 1.0, -2.0])

    assert type(xp.exp(values)) is np.ndarray
    assert type(xp.where(values > 0, values, 0.0)) is np.ndarray
    assert not xp.is_traced(values)

    # In place, on the same object, exactly as the plain assignment.
    out = xp.set_at(values, 1, 5.0)
    assert out is values and values[1] == 5.0

    out = xp.add_at(values, slice(0, 2), 1.0)
    assert out is values and list(values[:2]) == [1.0, 6.0]

    assert type(xp.as_float(np.float64(2.5))) is float


@pytest.mark.parametrize("name", NUMPY_NAMES)
def test_a_name_is_numpys_own_object(name):
    assert getattr(xp, name) is getattr(np, name)


@pytest.mark.parametrize("name", NUMPY_NAMES)
def test_a_name_is_kept_in_the_module_after_its_first_lookup(name):
    getattr(xp, name)

    assert name in vars(xp)
    assert vars(xp)[name] is getattr(np, name)


def test_a_name_numpy_lacks_raises_numpys_attribute_error():
    name = "not_a_numpy_name"

    with pytest.raises(AttributeError, match=f"'numpy'.*'{name}'"):
        getattr(xp, name)

    assert name not in vars(xp)


@pytest.mark.parametrize("name", NUMPY_MODULE_DUNDERS)
def test_a_dunder_name_is_not_taken_from_numpy(name):
    assert hasattr(np, name)
    assert not hasattr(xp, name)


@pytest.mark.parametrize("index", INDEXES.values(), ids=INDEXES.keys())
def test_set_at_writes_in_place_and_returns_the_array(index):
    array = _grid()
    value = _values_for(array, index)
    expected = _grid()
    expected[index] = value

    out = xp.set_at(array, index, value)

    assert out is array
    np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize("index", INDEXES.values(), ids=INDEXES.keys())
def test_add_at_matches_augmented_assignment(index):
    array = _grid()
    value = _values_for(array, index)
    expected = _grid()
    expected[index] += value

    out = xp.add_at(array, index, value)

    assert out is array
    np.testing.assert_array_equal(array, expected)


def test_add_at_adds_once_at_a_repeated_index():
    """NumPy's ``a[idx] += v`` adds once per element, not per occurrence."""
    array = np.zeros(3)

    out = xp.add_at(array, np.array([0, 0, 2]), 1.0)

    assert out is array
    np.testing.assert_array_equal(array, [1.0, 0.0, 1.0])


@pytest.mark.parametrize(
    "value",
    [
        2.5,
        3,
        np.float64(2.5),
        np.zeros((2, 3)),
        [np.zeros(2), 1.0],
        (np.zeros(2), [np.ones(1), (np.ones(1),)]),
        {"rates": np.zeros(3), "nested": [np.ones(2)]},
        None,
    ],
    ids=["float", "int", "numpy_scalar", "array", "list", "nested_tuple",
         "dict", "none"],
)
def test_is_traced_is_false_for_numpy_values(value):
    assert xp.is_traced(value) is False


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.float64(2.5), 2.5),
        (np.array(2.5), 2.5),
        (np.int64(3), 3.0),
        (2, 2.0),
    ],
    ids=["numpy_scalar", "zero_d_array", "numpy_int", "int"],
)
def test_as_float_returns_a_python_float(value, expected):
    result = xp.as_float(value)

    assert type(result) is float
    assert result == expected


def test_as_float_raises_where_float_raises():
    values = np.array([1.0, 2.0])

    with pytest.raises(TypeError) as plain:
        float(values)

    with pytest.raises(TypeError, match=re.escape(str(plain.value))):
        xp.as_float(values)


def test_of_time_calls_the_function_on_a_number():
    seen = []

    def profile(time):
        """Record the time [s] and return a temperature [K] for it."""
        seen.append(time)
        return 300.0 + time

    assert xp.of_time(profile, 12.5) == 312.5
    assert seen == [12.5]


def test_tracing_at_restores_numpys_functions():
    """Nested, and for a name first looked up inside."""
    xp.maximum
    values = np.array([-1.0, 2.0])

    with xp.tracing_at(0.0):
        assert xp.maximum is not np.maximum
        np.testing.assert_array_equal(xp.maximum(values, 0.0), [0.0, 2.0])

        with xp.tracing_at(5.0):
            # Not looked up by any module before.
            np.testing.assert_array_equal(xp.fliplr(_grid()),
                                          np.fliplr(_grid()))

        assert xp.maximum is not np.maximum

        # Classes and constants are never replaced.
        assert xp.ndarray is np.ndarray
        assert xp.nan is np.nan

    assert xp.maximum is np.maximum
    assert xp.fliplr is np.fliplr


def test_tracing_at_restores_numpys_functions_after_an_error():
    xp.maximum

    with pytest.raises(ZeroDivisionError):
        with xp.tracing_at(0.0):
            1 / 0

    assert xp.maximum is np.maximum


def test_is_traced_is_false_when_jax_is_blocked(tmp_path):
    """``sys.modules['jax'] = None`` blocks an import; nothing is traced then.

    With the entry present but ``None``, ``'jax' in sys.modules`` is true
    while there is no tracer class to compare with, so ``is_traced`` must
    answer ``False`` instead of failing in ``isinstance``.
    """
    script = textwrap.dedent("""
        import sys

        sys.modules["jax"] = None

        import numpy
        from PharmaPy import xp

        values = numpy.zeros(3)
        assert xp.is_traced(values) is False
        assert xp.is_traced([values, {"rates": values}]) is False
        assert xp.set_at(values, 0, 1.0) is values
        assert xp.add_at(values, 0, 1.0) is values
        assert values[0] == 2.0
        assert type(xp.as_float(values[0])) is float
        print("ok")
        """)
    environment = dict(os.environ, MPLCONFIGDIR=str(tmp_path))
    result = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT,
                            env=environment, capture_output=True, text=True,
                            check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["ok"]
