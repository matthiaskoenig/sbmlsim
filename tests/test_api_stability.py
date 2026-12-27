"""The stable public API of sbmlsim, which `docs/api-stability.md` documents.

`STABLE_API` is the list of the documented names as data, one `parent:child`
per step of a path, as sbmlsim-compare records the names it uses: every name
must import, and the tables of the page must list exactly these names, so the
page and the list cannot drift apart. A name which leaves the list leaves the
stable API, which is a change of a minor release.
"""

import importlib
import re
from pathlib import Path
from typing import Any

import pytest

#: the page of the stable API
PAGE = Path(__file__).parents[1] / "docs" / "api-stability.md"

#: the attributes of a loaded `SBMLModel` which are stable, set by its
#: constructor and so no attributes of the class
MODEL_ATTRIBUTES = (
    "sbml",
    "hierarchical",
    "symbols",
    "uinfo",
    "selections",
    "selections_given",
    "changes",
    "parameters",
    "clamps",
    "sid",
    "name",
    "source",
    "engine",
)

#: the stable public API, `parent:child` per step of a path
STABLE_API: tuple[str, ...] = (
    # the top level
    "sbmlsim:Q",
    "sbmlsim:__version__",
    # models
    "sbmlsim.model:AbstractModel",
    "sbmlsim.model.AbstractModel:LanguageType",
    "sbmlsim.model.AbstractModel.LanguageType:SBML",
    "sbmlsim.model:SBMLModel",
    "sbmlsim.model.SBMLModel:from_abstract_model",
    "sbmlsim.model.SBMLModel:label",
    "sbmlsim.model.SBMLModel:engine_sbml",
    "sbmlsim.model.SBMLModel:sbml_ids",
    "sbmlsim.model.SBMLModel:default_selections",
    "sbmlsim.model.SBMLModel:set_selections",
    "sbmlsim.model.SBMLModel:has_selection",
    "sbmlsim.model.SBMLModel:state_ids",
    "sbmlsim.model.SBMLModel:loaded_value",
    "sbmlsim.model.SBMLModel:value",
    "sbmlsim.model.SBMLModel:Q",
    "sbmlsim.model.SBMLModel:set_integrator_settings",
    "sbmlsim.model.SBMLModel:integrator_state",
    "sbmlsim.model.SBMLModel:set_integrator_state",
    "sbmlsim.model.SBMLModel:request_settings",
    "sbmlsim.model.SBMLModel:tolerances",
    "sbmlsim.model.SBMLModel:planning_model",
    "sbmlsim.model:load_model",
    "sbmlsim.model.model_resources:Source",
    "sbmlsim.model.model_resources.Source:from_source",
    "sbmlsim.model.symbols:ModelSymbols",
    "sbmlsim.model.symbols.ModelSymbols:from_sbml",
    "sbmlsim.model.symbols:EventSymbols",
    "sbmlsim.model.symbols:TargetKind",
    "sbmlsim.model.symbols.TargetKind:COMPARTMENT",
    "sbmlsim.model.symbols.TargetKind:PARAMETER",
    "sbmlsim.model.symbols.TargetKind:SPECIES_AMOUNT",
    "sbmlsim.model.symbols.TargetKind:SPECIES_CONCENTRATION",
    "sbmlsim.model.symbols:EVENT_PREFIX",
    "sbmlsim.model.symbols:read_document",
    "sbmlsim.model.symbols:selection_math",
    "sbmlsim.model.tolerances:AbsoluteTolerance",
    "sbmlsim.model.tolerances.AbsoluteTolerance:of",
    "sbmlsim.model.tolerances:StateTolerance",
    "sbmlsim.model.tolerances:state_tolerances",
    "sbmlsim.model.model_core:runtime",
    "sbmlsim.model.model_core:OPTIMIZE",
    "sbmlsim.model.model_core:JACOBIAN",
    # simulations, scans and observables
    "sbmlsim.simulation:Simulation",
    "sbmlsim.simulation.Simulation:from_json",
    "sbmlsim.simulation:Change",
    "sbmlsim.simulation:Clamp",
    "sbmlsim.simulation:SteadyState",
    "sbmlsim.simulation:Scan",
    "sbmlsim.simulation.Scan:of",
    "sbmlsim.simulation:Dimension",
    "sbmlsim.simulation.scan:DimensionKind",
    "sbmlsim.simulation.scan.DimensionKind:VALUES",
    "sbmlsim.simulation.scan.DimensionKind:SIMULATIONS",
    "sbmlsim.simulation.scan.DimensionKind:MODELS",
    "sbmlsim.simulation.scan:RESERVED",
    "sbmlsim.simulation:Observable",
    "sbmlsim.simulation:ObservableKind",
    "sbmlsim.simulation.ObservableKind:SCALAR",
    "sbmlsim.simulation.ObservableKind:TIMECOURSE",
    "sbmlsim.simulation:Formula",
    "sbmlsim.simulation:PK",
    "sbmlsim.simulation:Custom",
    "sbmlsim.simulation.sampling:references",
    # the simulator, the planner and the plans
    "sbmlsim.simulator:PlanCache",
    "sbmlsim.simulator.PlanCache:get",
    "sbmlsim.simulator.PlanCache:count",
    "sbmlsim.simulator:Simulator",
    "sbmlsim.simulator.Simulator:simulate",
    "sbmlsim.simulator.Simulator:run",
    "sbmlsim.simulator.plans:compile_scan",
    "sbmlsim.simulator.plans:simulation_plan",
    "sbmlsim.simulator.plans:planning_model",
    "sbmlsim.simulator.plans:SBMLPlanned",
    "sbmlsim.simulator.plan:Plan",
    "sbmlsim.simulator.plan.Plan:from_dict",
    "sbmlsim.simulator.plan:PlanEvent",
    "sbmlsim.simulator.plan:Assignment",
    "sbmlsim.simulator.plan:SteadyStatePlan",
    "sbmlsim.simulator.plan:OutputMode",
    "sbmlsim.simulator.plan.OutputMode:INTEGRATOR",
    "sbmlsim.simulator.plan.OutputMode:TIMES",
    "sbmlsim.simulator.plan:TIME_RTOL",
    "sbmlsim.simulator.plan:time_tolerance",
    "sbmlsim.simulator.plan:preinit_targets",
    "sbmlsim.simulator.plan:model_units",
    "sbmlsim.simulator.formula:compile_formula",
    "sbmlsim.simulator.formula:CompiledFormula",
    "sbmlsim.simulator.formula:reduce_formula",
    "sbmlsim.simulator.formula:evaluate_reduced",
    # results
    "sbmlsim.result:ScanResult",
    "sbmlsim.result.ScanResult:from_netcdf",
    "sbmlsim.result.ScanResult:combine",
    "sbmlsim.result:TimecourseResult",
    "sbmlsim.result.scan:TIME",
    "sbmlsim.result.scan:POINT",
    "sbmlsim.result.scan:INDEX",
    "sbmlsim.result.scan:STATUS",
    "sbmlsim.result.scan:FLAGS",
    "sbmlsim.result.scan:CHANGES",
    "sbmlsim.result.scan:BLOCK",
    "sbmlsim.result.scan:MAX_ERRORS",
    "sbmlsim.result.scan:LostErrors",
    "sbmlsim.result.timecourse:grid_weights",
    "sbmlsim.result.timecourse:apply_weights",
    "sbmlsim.result.timecourse:interpolate",
    "sbmlsim.result.timecourse:without_states_before",
    # units
    "sbmlsim.units:ureg",
    "sbmlsim.units.ureg:Quantity",
    "sbmlsim.units.ureg:Unit",
    "sbmlsim.units:Quantity",
    "sbmlsim.units:UnitRegistry",
    "sbmlsim.units:UnitsInformation",
    "sbmlsim.units.UnitsInformation:from_sbml",
    "sbmlsim.units.UnitsInformation:from_sbml_doc",
    # projects
    "sbmlsim.project:Project",
    "sbmlsim.project.Project:load_model",
    "sbmlsim.project.Project:variant_path",
    "sbmlsim.project:load_project",
    # the engine, the math of SBML and uncertain values
    "sbmlsim.engine:UnsupportedModelError",
    "sbmlsim.engine:import_core",
    "sbmlsim.sbml_math:compile_math",
    "sbmlsim.sbml_math:math_formula",
    "sbmlsim.uncertainty:Uncertain",
    "sbmlsim.domains:DOMAIN",
    "sbmlsim.domains:VALUE_SET_URL",
    "sbmlsim.resources:REPRESSILATOR_SBML",
    "sbmlsim.resources:DEMO_SBML",
    "sbmlsim.resources:MIDAZOLAM_SBML",
    "sbmlsim.resources:HCTZ_SBML",
    # charts, pools and the output of scripts
    "sbmlsim.plot.chart:Chart",
    "sbmlsim.plot.chart:ChartAxis",
    "sbmlsim.parallel:pool",
    "sbmlsim.parallel:stop",
    "sbmlsim.parallel:shutdown",
    "sbmlsim.parallel:resolve_workers",
    "sbmlsim.parallel:check_workers",
    "sbmlsim.parallel:in_worker",
    "sbmlsim.parallel:worker_cache",
    "sbmlsim.parallel:POOL_THRESHOLD",
    "sbmlsim.cgroup:available_cpus",
    "sbmlsim.events:emit",
    "sbmlsim.events:recording",
    "sbmlsim.log:enable_rich_logging",
    "sbmlsim.console:console",
)


def resolve(path: str) -> Any:
    """Get the object a `parent:child` names, importing the modules on the way.

    Args:
        path: the step, e.g. `sbmlsim.simulation.Scan:of`.

    Returns:
        The object.
    """
    parent, child = path.split(":")
    parts = parent.split(".")
    obj: Any = None
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for part in parts[i:]:
            obj = getattr(obj, part)
        break
    try:
        return getattr(obj, child)
    except AttributeError:
        return importlib.import_module(f"{parent}.{child}")


def documented() -> set[str]:
    """Get the names the tables of the page list, `parent:child` each."""
    names: set[str] = set()
    for line in PAGE.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"\| `([\w.]+)` \| (.+) \|", line.strip())
        if match is None:
            continue
        parent, cells = match.groups()
        for child in re.findall(r"`([\w]+)`", cells):
            names.add(f"{parent}:{child}")
    return names


@pytest.mark.parametrize("path", STABLE_API)
def test_a_name_of_the_stable_api_imports(path: str) -> None:
    """Every name of the stable API resolves without a deprecation."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        resolve(path)


def test_the_page_lists_the_stable_api() -> None:
    """The tables of `docs/api-stability.md` are the names of `STABLE_API`."""
    assert len(set(STABLE_API)) == len(STABLE_API)
    page = documented()
    assert sorted(page - set(STABLE_API)) == []
    assert sorted(set(STABLE_API) - page) == []


def test_a_model_has_the_stable_attributes() -> None:
    """The attributes a loaded model sets are there, with the page naming them."""
    from sbmlsim.model import load_model
    from sbmlsim.resources import REPRESSILATOR_SBML

    model = load_model(REPRESSILATOR_SBML)
    text = PAGE.read_text(encoding="utf-8")
    for attribute in MODEL_ATTRIBUTES:
        assert hasattr(model, attribute), attribute
        assert f"`{attribute}`" in text, attribute
