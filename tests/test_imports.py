"""What the modules of sbmlsim import: petab, torch and the engine only when needed.

petab.v2 imports its SciML extension and with it torch, which costs seconds in
every process: in every worker of the tests, of a parallel fit and in every
example. PEtab is imported when a formula is compiled or a PEtab problem is read.

A library which must not load a simulator, e.g. the PBPK library of pkpdsim,
imports the light modules (`sbmlsim.licenses`, `sbmlsim.distrib`,
`sbmlsim.domains`, `sbmlsim.result.scan`, `sbmlsim.units`,
`sbmlsim.release.settings`, `sbmlsim.release.archive`), which import no engine.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "module", ["sbmlsim", "sbmlsim.simulator", "sbmlsim.experiment", "sbmlsim.fit"]
)
def test_the_core_does_not_import_petab(module: str) -> None:
    code = (
        f"import sys, {module}; "
        "print(sorted(m for m in ('petab', 'torch', 'petab_sciml') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_native_scan_without_python_sbml_packages() -> None:
    """The runtime must work even when development extras are unavailable."""
    code = """
import sys
sys.modules.update(dict.fromkeys(("libsbml", "petab", "sbmlmath", "petab_sciml")))
import sbmlsim.credibility
import sbmlsim.fit.petab_v2
import sbmlsim.panel_sbml
import sbmlsim.webapp
from sbmlsim.model import SBMLModel
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulator import Simulator

scan = Scan(Simulation(end=10, steps=10), [Dimension("d", values={"n": [1.5, 2.0]})])
result = Simulator(n_workers=1).run(SBMLModel(source=REPRESSILATOR_SBML), scan)
assert result.ds.sizes["d"] == 2
assert result.ds.sizes["time"] == 11
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)


def test_a_run_without_uncertain_values_does_not_import_the_uncertainty() -> None:
    """The record of a scan checks its values for uncertain ones (#413).

    A scan without uncertain values can skip importing the fit modules.
    """
    code = (
        "import sys\n"
        "from sbmlsim.model import SBMLModel\n"
        "from sbmlsim.resources import REPRESSILATOR_SBML\n"
        "from sbmlsim.simulation import Dimension, Scan, Simulation\n"
        "from sbmlsim.simulator import Simulator\n"
        "scan = Scan(Simulation(end=10, steps=10, preinit_changes={'n': 2.0}),"
        " [Dimension('d', values={'n': [1.5, 2.0]})])\n"
        "result = Simulator(n_workers=1).run("
        "SBMLModel(source=REPRESSILATOR_SBML), scan)\n"
        "assert result.ds.attrs['scan']\n"
        "print(sorted(m for m in ('sbmlsim.uncertainty', 'sbmlsim.fit')"
        " if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_import_sbmlsim_does_not_import_the_run_layer() -> None:
    code = (
        "import sys, sbmlsim; "
        "print(sorted(m for m in ('sbmlsim.run', 'sbmlsim.project', 'sbmlsim.simrun',"
        " 'simrun', 'sbmlsim.release', 'sbmlsim.project_checks',"
        " 'sbmlsim.credibility', 'sbmlsim.verify') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_import_sbmlsim_does_not_import_the_service() -> None:
    """The service of the panels is the extra `web`, which an install may lack.

    `sbmlsim.serve` and its dependencies are imported by the module which
    serves, e.g. `from sbmlsim.serve.app import create_app`, and by nothing of
    the package itself.
    """
    code = (
        "import sys, sbmlsim, sbmlsim.project; "
        "print(sorted(m for m in ('sbmlsim.serve', 'sbmlsim.serve.app',"
        " 'sbmlsim.serve.runner', 'fastapi', 'starlette', 'uvicorn')"
        " if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_the_project_imports_the_panel_annotation_when_it_reads_one() -> None:
    """`sbmlsim.project` reads the panels of a model when it is asked for them.

    Importing the module of a project stays as light as it is, see
    `Project.panels_of`.
    """
    code = (
        "import sys, sbmlsim.project; "
        "print(sorted(m for m in ('sbmlsim.panel_sbml',) if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_the_run_layer_imports_no_analysis() -> None:
    """`sbmlsim.run` imports the fit, the simulator and the project when it runs."""
    code = (
        "import sys, sbmlsim.run, sbmlsim.run.cli, sbmlsim.run.profiling, "
        "sbmlsim.run.project_kinds, sbmlsim.run.credibility_kinds, "
        "sbmlsim.run.release_kinds; "
        "print(sorted(m for m in ('sbmlsim.fit', 'sbmlsim.simulator', 'sbmlsim.project',"
        " 'matplotlib', 'sbmlsim.simrun', 'simrun', 'sbmlsim.credibility',"
        " 'sbmlsim.release', 'sbmlsim.verify', 'jinja2') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize(
    "module",
    [
        "sbmlsim.licenses",
        "sbmlsim.distrib",
        "sbmlsim.domains",
        "sbmlsim.result.scan",
        "sbmlsim.units",
        "sbmlsim.release.settings",
        "sbmlsim.release.archive",
        "sbmlsim.reference",
        "sbmlsim.panel_sbml",
    ],
)
def test_a_light_module_does_not_import_the_engine(module: str) -> None:
    """A library which must not load a simulator imports these modules.

    The PBPK library of pkpdsim reads the support of a distrib formula, the
    domains its models state for their quantities and the start values of a
    scan result, defines units and writes the license texts of a model without
    loading the engine. A model package can also declare its release metadata
    and panels before it needs the engine to edit the SBML.
    """
    code = (
        f"import sys, {module}; "
        "print(sorted(m for m in ('sbmlsim_core',) if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


#: the modules of sbmlsim which import the standard library only, which the
#: settings of a release import: the form of a reference and the licenses
STANDARD_LIBRARY_ONLY = ("sbmlsim.reference", "sbmlsim.licenses")


def top_level_imports(path: Path) -> set[str]:
    """The packages a module imports, a module of `STANDARD_LIBRARY_ONLY` by name."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imported.add(
                node.module
                if node.module in STANDARD_LIBRARY_ONLY
                else node.module.split(".")[0]
            )
    return imported


@pytest.mark.parametrize("module", ["settings", "hooks"])
def test_the_settings_and_the_hook_of_a_release_import_the_standard_library(
    module: str,
) -> None:
    """A model package imports them when it defines its project."""
    path = Path(__file__).parents[1] / "src" / "sbmlsim" / "release" / f"{module}.py"
    assert top_level_imports(path) <= {
        *sys.stdlib_module_names,
        "__future__",
        *STANDARD_LIBRARY_ONLY,
    }


@pytest.mark.parametrize("module", STANDARD_LIBRARY_ONLY)
def test_the_modules_of_the_settings_of_a_release_import_the_standard_library(
    module: str,
) -> None:
    """The modules the settings of a release import import the standard library only."""
    path = (
        Path(__file__).parents[1] / "src" / Path(*module.split(".")).with_suffix(".py")
    )
    assert top_level_imports(path) <= {*sys.stdlib_module_names, "__future__"}


def test_a_release_imports_its_tools_when_it_runs() -> None:
    """Release modules load archive exporters only when a release runs."""
    code = (
        "import sys, sbmlsim.release, sbmlsim.release.settings, "
        "sbmlsim.release.hooks, sbmlsim.release.cli, sbmlsim.release.archive; "
        "print(sorted(m for m in ('jinja2', 'sbmlsim.release.workflow',"
        " 'sbmlsim.credibility', 'sbmlsim.project', 'pymetadata.omex',"
        " 'sbmlsim_core') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_verify_imports_no_simulator_until_a_command_runs() -> None:
    """`sbmlsim.verify` and its command line import no simulator until a command runs.

    The run layer imports it when the command `verify` runs, and `verify` loads
    the project, the experiments and the simulator in the commands which need
    them.
    """
    code = (
        "import sys, sbmlsim.verify.cli; "
        "print(sorted(m for m in ('sbmlsim_core', 'sbmlsim.simulator',"
        " 'sbmlsim.experiment', 'sbmlsim.fit', 'sbmlsim.project', 'matplotlib',"
        " 'sbmlsim.credibility') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_the_project_checks_import_no_analysis() -> None:
    """The checks import the experiments, the fits and the engine when they run."""
    code = (
        "import sys, sbmlsim.project_checks; "
        "print(sorted(m for m in ('sbmlsim_core', 'sbmlsim.fit', 'sbmlsim.experiment',"
        " 'sbmlsim.run') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_a_project_with_sensitivity_analyses_imports_no_runner() -> None:
    """A project lists its runners by reference, `sbmlsim` and the project import none.

    The runners of `sbmlsim.sensitivity.runner` and the table of their
    parameters, `sbmlsim.sensitivity.parameters`, are imported by the module of
    a runner, which the project resolves when an analysis runs.
    """
    code = (
        "import sys, sbmlsim, sbmlsim.project, tests.project_toy; "
        "print(sorted(m for m in ('sbmlsim.sensitivity.runner',"
        " 'sbmlsim.sensitivity.parameters', 'sbmlsim_core') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
        cwd=Path(__file__).parents[1],
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_a_project_imports_no_credibility() -> None:
    """The credibility settings of a project import the credibility when they are used."""
    code = (
        "import sys, sbmlsim.project, tests.credibility_toy; "
        "print(sorted(m for m in ('sbmlsim.credibility', 'sbmlsim.fit',"
        " 'sbmlsim.simulator') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
        cwd=Path(__file__).parents[1],
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_import_sbmlsim_does_not_import_sbmlsim_core() -> None:
    """sbmlsim-core compiles the web assets of a model, imported when they are written.

    `sbmlsim.project` writes them in `create_models` and the release reads the
    names of their files (`sbmlsim.webapp`), neither imports the compiler, the
    page or the bundle of the service.
    """
    code = (
        "import sys, sbmlsim, sbmlsim.project, sbmlsim.release.build, "
        "sbmlsim.release.docs; "
        "print(sorted(m for m in ('sbmlsim_core', 'sbmlsim.webapp.page',"
        " 'sbmlsim.webapp.compile', 'sbmlsim.serve.export') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize(
    "module",
    [
        "sbmlsim",
        "sbmlsim.plot",
        "sbmlsim.fit.report",
        "sbmlsim.sensitivity",
        "sbmlsim.comparison.diff",
        "sbmlsim.experiment",
    ],
)
def test_the_figures_import_no_plotting_library(module: str) -> None:
    """Figures are drawn by the renderer of sbmlsim-core, not by matplotlib."""
    code = (
        f"import sys, {module}; "
        "print(sorted(m for m in ('matplotlib', 'seaborn', 'plotly') "
        "if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_the_population_imports_no_bindings_and_no_compiler() -> None:
    code = (
        "import sys, sbmlsim.population, sbmlsim.panel; "
        "print(sorted(m for m in ('sbmlsim_core', 'sbmlsim.population.compiler') "
        "if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
    code = (
        "import sys, sbmlsim.population.distributions; "
        "print(sorted(m for m in ('sbmlsim_core', 'sbmlsim.population.compiler') "
        "if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def _new_modules(before: str, statement: str) -> list[str]:
    """Get the modules a statement loads after the imports `before`."""
    code = (
        f"import sys; {before}; loaded = set(sys.modules); {statement}; "
        "print(sorted(set(sys.modules) - loaded))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    return ast.literal_eval(result.stdout.strip())


def test_the_formulas_import_no_population() -> None:
    """The formulas read the reserved symbols, not the population."""
    new = _new_modules("pass", "import sbmlsim.simulator.formula")
    assert "sbmlsim.population.symbols" in new
    assert "sbmlsim.population.distributions" not in new
    assert "sbmlsim.population.compiler" not in new


@pytest.mark.parametrize("module", ["sbmlsim.population", "sbmlsim.population.symbols"])
def test_the_population_package_loads_no_pydantic_and_no_numpy(module: str) -> None:
    """The package and its symbols load their modules on first use only."""
    new = _new_modules("import sbmlsim", f"import {module}")
    assert [m for m in new if m.split(".")[0] in ("pydantic", "numpy")] == []
    assert "sbmlsim.population.distributions" not in new
    assert "sbmlsim.population.compiler" not in new
