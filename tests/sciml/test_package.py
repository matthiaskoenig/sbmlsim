"""Tests of the package `sbmlsim.sciml` and its optional dependency."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import sbmlsim
import sbmlsim.sciml
from sbmlsim.sciml import NetworkError, NetworkImportError, UnsupportedLayerError


def _python(code: str, path: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run code in a new interpreter, the imports of the tests do not count."""
    if path is not None:
        code = f"import sys; sys.path.insert(0, {str(path)!r})\n{code}"
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def test_rust_workflow_without_authoring_dependencies() -> None:
    """The shipped example runs with just the core wheel and its array interface."""
    directory = Path(__file__).resolve().parents[2] / "examples/sciml/lotka_volterra"
    result = _python(f"""
import sys
from pathlib import Path
blocked = ('h5py', 'sympy', 'petab', 'petab_sciml', 'torch', 'pandas', 'pint',
           'libsbml', 'scipy', 'yaml', 'sbmlsim.sciml.compiler')
for name in blocked:
    sys.modules[name] = None
from sbmlsim.sciml import Problem, predict
from sbmlsim_core import petab, sciml
assert Problem is petab.Problem and predict is sciml.predict
root = Path({str(directory)!r})
problem = Problem.from_yaml(root / 'problem.yaml', parameter_jacobian=True)
assert problem.networks[0]['parameters'] == 51
assert abs(problem.llh() - 33.02909629) < 1e-4
fit = problem.fit({{'algorithm': 'lbfgsb', 'max_iterations': 50}})
assert fit['error'] is None and fit['objective'] < -33.1
assert fit['status'] != 'SolverFailed'
assert problem.network_arrays(fit['x']).startswith(bytes.fromhex('894844460d0a1a0a'))
y, = predict((root / 'net1.yaml').read_bytes(), [[1., 1.]], (root / 'net1_ps.hdf5').read_bytes())
assert abs(y[0] - 0.26135195) < 1e-7
""")
    assert result.returncode == 0, result.stderr


def test_the_missing_extra_is_named() -> None:
    """Without `petab_sciml` the import says how to install it."""
    result = _python(
        "import sys; sys.modules['petab_sciml'] = None; from sbmlsim.sciml import Network"
    )
    assert result.returncode != 0
    assert "ImportError" in result.stderr
    assert "pip install sbmlsim[sciml-authoring]" in result.stderr


def test_a_missing_module_of_the_extra_is_not_the_extra(tmp_path: Path) -> None:
    """A module which `petab_sciml` misses is reported as it is."""
    (tmp_path / "petab_sciml").mkdir()
    (tmp_path / "petab_sciml" / "__init__.py").write_text(
        "import not_a_module_xyz\n", encoding="utf-8"
    )
    result = _python("from sbmlsim.sciml import Network", path=tmp_path)
    assert result.returncode != 0
    assert "No module named 'not_a_module_xyz'" in result.stderr
    assert "sbmlsim[sciml-authoring]" not in result.stderr


def test_the_package_does_not_import_the_networks() -> None:
    """`sbmlsim` works without the extra, nothing imports `sbmlsim.sciml`."""
    result = _python(
        "import sys; sys.modules['petab_sciml'] = None\n"
        "import sbmlsim, sbmlsim.fit, sbmlsim.testsuite, sbmlsim.fit.petab_v2\n"
        "import sbmlsim.fit.cli, sbmlsim.fit.derived, sbmlsim.fit.runner\n"
        "from sbmlsim.fit.petab_v2.extension import known_extensions\n"
        "assert known_extensions() == {'sbmlsim'}, known_extensions()\n"
        "assert 'sbmlsim.sciml' not in sys.modules\n"
        "assert 'sbmlsim.fit.petab_v2.sciml' not in sys.modules\n"
    )
    assert result.returncode == 0, result.stderr


def _imported_modules(path: Path) -> set[str]:
    """Get the top level packages a module imports."""
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            modules.add(node.module.split(".")[0])
    return modules


@pytest.mark.parametrize(
    ("code", "imported"),
    [
        ("import torch", True),
        ("import numpy, torch", True),
        ("import torch.nn as nn", True),
        ("from torch import nn", True),
        ("def f():\n    import torch\n", True),
        ("import torchvision", False),
        ("from . import torch", False),
        ("x = 'import torch'", False),
    ],
)
def test_the_imports_of_a_module(tmp_path: Path, code: str, imported: bool) -> None:
    """The imports are read from the syntax tree, not from the text."""
    path = tmp_path / "module.py"
    path.write_text(code, encoding="utf-8")
    assert ("torch" in _imported_modules(path)) == imported


def test_the_package_does_not_import_torch() -> None:
    """`torch` is a dependency of the tests, no module of the package names it."""
    modules = sorted(Path(sbmlsim.__file__).parent.rglob("*.py"))
    assert modules
    assert [str(path) for path in modules if "torch" in _imported_modules(path)] == []


def test_the_exports() -> None:
    """The package exports what the user of a network needs, not the backends."""
    assert sorted(sbmlsim.sciml.__all__) == [
        "ALL_CONDITIONS",
        "Hybridization",
        "Network",
        "NetworkCompilationError",
        "NetworkError",
        "NetworkHybridizationError",
        "NetworkImportError",
        "NetworkInput",
        "NetworkParameters",
        "NetworkPattern",
        "PetabObjective",
        "Problem",
        "UnsupportedLayerError",
        "compile_network",
        "compiled_path",
        "element_id",
        "input_id",
        "network_fit_parameters",
        "nominal_parameters",
        "output_id",
        "parse_io_id",
        "predict",
        "unit_id",
    ]
    # the ids of the inputs and outputs are built, not typed
    assert sbmlsim.sciml.input_id("net1", 0, (1,)) == "net1__input0__1"
    assert sbmlsim.sciml.output_id("net1", 0, (0,)) == "net1__output0__0"


def test_the_errors_have_a_common_base() -> None:
    """A caller catches every error of a network with `NetworkError`."""
    assert issubclass(NetworkImportError, NetworkError)
    assert issubclass(NetworkImportError, ValueError)
    assert issubclass(UnsupportedLayerError, NetworkError)
    assert issubclass(UnsupportedLayerError, NotImplementedError)
    error = UnsupportedLayerError("net1", "layer1", "LSTM", "it is not implemented")
    assert isinstance(error, NetworkError)
