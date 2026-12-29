"""Rule 1 of the traced-array convention: right-hand-side modules use xp.

Each module on a refactored vessel's right-hand-side path (``AGENTS.md``,
"Traceable right-hand-side code") must bind ``np`` to ``PharmaPy.xp``.
``MultiPhaseVessel``, ``Reactors_Refactored`` and ``Crystallizers_Refactored``
star-import ``DataClasses``, which has no ``__all__``, so the star import
rebinds their ``np`` to whatever ``DataClasses`` binds, after their own
import. Checking those modules catches a ``DataClasses`` that goes back to
``import numpy as np``. A new module on the path joins
``RIGHT_HAND_SIDE_MODULES``; a package is listed by the modules that hold
its code, since its ``__init__`` only re-exports them.

Importing these modules must not import JAX: ``xp`` only recognizes a tracer
once something else has imported JAX. That check runs in a child process,
which imports the modules afresh (a few seconds); the namespace checks only
import the modules.
"""

import importlib
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from PharmaPy import xp

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]

RIGHT_HAND_SIDE_MODULES = (
    "PharmaPy.ConcurrentVessel",
    "PharmaPy.DataClasses",
    "PharmaPy.Kinetics",
    "PharmaPy.Mechanisms.Base",
    "PharmaPy.Mechanisms.Crystallization.FVM",
    "PharmaPy.Mechanisms.Crystallization.Kernels",
    "PharmaPy.Mechanisms.Crystallization.Moments",
    "PharmaPy.Mechanisms.Crystallization.PopulationBalance",
    "PharmaPy.Mechanisms.Crystallization.QMOM",
    "PharmaPy.Mechanisms.Reactions",
    "PharmaPy.MixedPhases_Refactored",
    "PharmaPy.MultiPhaseVessel",
    "PharmaPy.Phases_Refactored",
    "PharmaPy.ProcessControl_Refactored.AdvancedControl.PID",
    "PharmaPy.ProcessControl_Refactored.Basic",
    "PharmaPy.Streams_Refactored",
    "PharmaPy.ThermoModule",
)

# Vessel modules with no NumPy import of their own; their ``np`` comes from
# the DataClasses star import.
STAR_IMPORTING_MODULES = (
    "PharmaPy.Crystallizers_Refactored",
    "PharmaPy.Reactors_Refactored",
)


@pytest.mark.parametrize("module_name",
                         RIGHT_HAND_SIDE_MODULES + STAR_IMPORTING_MODULES)
def test_right_hand_side_module_uses_xp(module_name):
    module = importlib.import_module(module_name)

    assert module.np is xp


def test_right_hand_side_modules_never_import_jax(tmp_path):
    """Importing the modules and using the helpers attempts no JAX import.

    A meta-path finder in the child process records every attempt to find
    ``jax`` or a submodule, whether or not JAX is installed, and lets the
    import continue as it would.
    """
    modules = RIGHT_HAND_SIDE_MODULES + STAR_IMPORTING_MODULES
    script = textwrap.dedent(f'''
        import importlib
        import sys


        class _RecordJax:
            """Record attempts to import JAX in this child process."""

            attempts = []

            @classmethod
            def find_spec(cls, fullname, path=None, target=None):
                """Record a JAX module name, then defer to later finders.

                Parameters
                ----------
                fullname : str
                    Fully qualified name of the requested module.
                path : sequence of str or None, optional
                    Parent package search path.
                target : module or None, optional
                    Existing module supplied when resolving a reload.

                Returns
                -------
                None
                    Always, so the import proceeds unchanged.
                """
                if fullname == "jax" or fullname.startswith("jax."):
                    cls.attempts.append(fullname)
                return None


        sys.meta_path.insert(0, _RecordJax)

        for module_name in {modules!r}:
            importlib.import_module(module_name)

        import numpy
        from PharmaPy import xp

        values = numpy.zeros(3)
        xp.set_at(values, 0, 1.0)
        xp.add_at(values, slice(0, 2), 1.0)
        xp.as_float(values[0])
        assert xp.is_traced([values, {{"rates": values}}]) is False

        print("attempts:", _RecordJax.attempts)
        print("jax imported:", "jax" in sys.modules)
        ''')
    environment = dict(os.environ, MPLCONFIGDIR=str(tmp_path))
    result = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT,
                            env=environment, capture_output=True, text=True,
                            check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-2:] == ["attempts: []",
                                               "jax imported: False"]
