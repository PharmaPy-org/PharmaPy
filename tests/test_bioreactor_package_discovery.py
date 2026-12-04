"""Bioreactor subpackages must be discoverable in source and wheel installs."""

import importlib
from pathlib import Path

import PharmaPy
import pytest


@pytest.mark.parametrize('module_name', [
    'PharmaPy.Bioreactors',
    'PharmaPy.Metabolic.pathways',
    'PharmaPy.Metabolic.closures.reconciled',
])
def test_bioreactor_subpackages_ship_with_the_native_package(module_name):
    """Resolve a biological module within the selected PharmaPy installation.

    Parameters
    ----------
    module_name : str
        Public builder or metabolic implementation module to import.
    """
    module = importlib.import_module(module_name)
    assert Path(module.__file__).is_relative_to(Path(PharmaPy.__file__).parent)


def test_bioreactor_package_exposes_only_forward_workflows():
    """Keep forward modeling on the native estimation and experiment APIs."""
    import PharmaPy.Bioreactors as package
    import importlib.util

    assert callable(package.build_bioreactor)
    for name in ('estimation', 'design', 'experiments'):
        assert importlib.util.find_spec('PharmaPy.Bioreactors.' + name) is None
    for name in ('estimate_bioreactor_parameters', 'evaluate_bioreactor_design',
                 'BioreactorEstimationProblem', 'BioreactorDesignProblem'):
        assert not hasattr(package, name)
