"""Guard evaluated annotations on the hosted interpreter and real Python 3.9.

The AST guard protects Python 3.9 imports even when CI runs newer Python.
It is limited to evaluated annotation expressions, not all Python-version
compatibility. Actual imports remain necessary (Refs #565).
"""

import ast
from pathlib import Path
from typing import get_args, get_type_hints

import pytest


pytestmark = pytest.mark.unit
PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "PharmaPy"


# Discover definition-time annotations without executing package imports.
def evaluated_unions(source: str) -> list:
    """Locate PEP 604 unions evaluated without postponed annotations.

    Parameters
    ----------
    source : str
        Python module source to inspect.

    Returns
    -------
    list of int
        Source line numbers containing union operators in evaluated function,
        module or class annotations. Quoted annotations and function-local
        variable annotations are not evaluated and are excluded.
    """
    tree = ast.parse(source)
    if any(isinstance(node, ast.ImportFrom) and node.module == "__future__"
           and any(alias.name == "annotations" for alias in node.names)
           for node in tree.body):
        return []
    parents = {child: node for node in ast.walk(tree)
               for child in ast.iter_child_nodes(node)}
    annotations = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            arguments += [arg for arg in (node.args.vararg, node.args.kwarg)
                          if arg is not None]
            annotations.extend(arg.annotation for arg in arguments)
            annotations.append(node.returns)
        elif isinstance(node, ast.AnnAssign):
            scope = parents[node]
            while not isinstance(scope, (ast.Module, ast.ClassDef,
                                         ast.FunctionDef, ast.AsyncFunctionDef)):
                scope = parents[scope]
            if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                annotations.append(node.annotation)
    return sorted({node.lineno for annotation in annotations
                   if annotation is not None for node in ast.walk(annotation)
                   if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr)})


# Syntax fixtures include every argument position and evaluated lexical scope.
@pytest.mark.parametrize("source", [
    "def function(value: int | bool): pass",
    "def function(value: int | bool, /): pass",
    "def function(*, value: int | bool): pass",
    "def function(*values: int | bool): pass",
    "def function(**values: int | bool): pass",
    "def function() -> int | bool: pass",
    "async def function(value: list[int | bool]): pass",
    "value: int | bool = 1",
    "class Container:\n    value: int | bool = 1",
    "if True:\n    value: int | bool = 1",
    "def outer():\n    def inner(value: int | bool): pass",
    "def outer():\n    class Inner:\n        value: int | bool = 1",
])
def test_evaluated_union_is_detected(source):
    """Reject union syntax in every evaluated annotation position.

    Parameters
    ----------
    source : str
        Module with one unsupported evaluated union.
    """
    assert len(evaluated_unions(source)) == 1


@pytest.mark.parametrize("source", [
    "from __future__ import annotations\ndef function(value: int | bool): pass",
    "from __future__ import annotations\nvalue: int | bool = 1",
    "from __future__ import annotations\nclass Container:\n    value: int | bool = 1",
    "def function(value: 'int | bool') -> 'int | bool': pass",
    "value: 'int | bool' = 1",
    "class Container:\n    value: 'int | bool' = 1",
    "def function():\n    value: int | bool = 1",
    "class Container:\n    def method(self):\n        value: int | bool = 1",
    "def function():\n    if True:\n        value: int | bool = 1",
    "value = 1 | 2",
    "def function(): return 1 | 2",
    "def function(value: int = 1 | 2): pass",
    "def function(value: Union[int, bool]): pass",
])
def test_unevaluated_annotations_and_runtime_operators_are_excluded(source):
    """Exclude postponed, quoted and local annotations and runtime operators.

    Parameters
    ----------
    source : str
        Module without unsupported evaluated annotation unions.
    """
    assert evaluated_unions(source) == []


def test_package_annotations_support_python39():
    """Audit all package modules even on CI's newer Python interpreter."""
    modules = sorted(PACKAGE_ROOT.rglob("*.py"))
    assert modules
    failures = [(str(path.relative_to(PACKAGE_ROOT)), line)
                for path in modules
                for line in evaluated_unions(path.read_text(encoding="utf-8"))]
    assert not failures, f"Python 3.9 cannot evaluate these annotation unions: {failures}"


def test_estimator_verbosity_annotations_import_and_resolve_integer_or_boolean():
    """Resolve both public verbosity annotations with the actual interpreter."""
    from PharmaPy.ParamEstim import ParameterEstimation

    for method in (ParameterEstimation.optimize_fn,
                   ParameterEstimation.estimate_parameters):
        annotation = get_type_hints(method)["verbose"]
        assert set(get_args(annotation)) == {int, bool}
