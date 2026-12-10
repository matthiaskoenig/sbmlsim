"""The static bundle of the panels of a model, `panelbundle/6`.

The bundle carries the bodies the routes of the service answer and the recipe
of the simulation of every panel (`sbmlsim.serve.export`). The tests export
the HCTZ demo of `examples.panels.hctz`, whose page `patient` derives the
renal function from a knob without a target, delivers its x in hours and its
curves in other units than the model, and the device of two variants of
`examples.panels.hctz_variants`, whose second variant derives it otherwise.

The key test simulates the exported SBML with the recipe of the bundle alone,
as a reader of the bundle without the service does, and compares the curves
with the answer of `POST .../simulate`, see `_recipe_curves`. The demo
`examples.panels.equilibrium` is run as a page runs it, one request of the
engine core per point (`tests.serve.recipes.engine_run`): its steady state,
its shifted steps of the integrator in minutes and in hours and its curve of
points answer the service by their bits. The population panel of the toy of
`examples.panels.population` is run from the recipe of its bundle alone
(`tests.serve.recipes.run_population_recipe`), whose draws and scalars answer
the service by their bits.
"""

import atexit
import hashlib
import itertools
import json
import re
import shutil
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, override

import libsbml
import numpy as np
import pytest

import sbmlsim
from examples.panels.hctz import CRCL, HCTZ_PATIENT_PLASMA, PROJECT
from sbmlsim.model import AbstractModel
from sbmlsim.model.model_sbml import SBMLModel
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.panel import (
    Knob,
    Panel,
    PanelPopulation,
    PanelSimulation,
    PopulationPanel,
    dose_times,
    panel_from_payload,
    population_payload,
)
from sbmlsim.plot import Figure
from sbmlsim.population import LogNormal
from sbmlsim.project import SimulatorSettings
from sbmlsim.serve import cli
from sbmlsim.serve.augment import KNOB_PREFIX
from sbmlsim.serve.export import (
    BUNDLE_FILE,
    CONTRACT,
    MODELS_DIR,
    SBML_FILE,
    SELECTOR,
    Bundle,
    build_bundle,
    export_bundles,
)
from sbmlsim.serve.population import population_scores
from sbmlsim.serve.runner import ModelEntry, ModelRegistry, PanelRunner, grid_values
from sbmlsim.simulation import Change, Scan, Simulation
from sbmlsim.simulator import Simulator
from tests.serve.recipes import (
    binding_values,
    bundle_model,
    engine_run,
    point_values,
    run_population_recipe,
)

#: the reference of the HCTZ demo
HCTZ = "examples.panels.hctz:PROJECT"
#: the reference of the device of two variants
VARIANTS = "examples.panels.hctz_variants:PROJECT_VARIANTS"

#: the tolerance of a curve of the recipe against the service, relative to
#: the peak of the curve. Both integrate the same equations with the engine
#: core and the same settings, while the recipe sets a knob to `v * factor` and
#: scales a curve by its factor where the service converts with pint, and the
#: engine computes the derived targets from the MathML where the service
#: computes them with numpy. The curves are bitwise equal on the HCTZ demo; a
#: difference in the last bit of an input, e.g. a knob scaled by its factor
#: instead of converted by pint, changes the steps of CVODE and moves a curve
#: by the error of the integration at the relative tolerance 1e-10 of the
#: project, which the bound admits.
RTOL = 1e-9


def _model_registry(reference: str) -> ModelRegistry:
    """Get the registry of the model `hctz` of a reference of a project."""
    return ModelRegistry.of({"hctz": reference})


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The bundle of the HCTZ demo, written as the command line writes it."""
    out = tmp_path_factory.mktemp("bundles")
    export_bundles(ModelRegistry.of({"hctz": HCTZ}), out)
    return out / "hctz"


@pytest.fixture(scope="module")
def hctz_model() -> SBMLModel:
    """The HCTZ demo as the model of the engine core whose tolerances the bundle carries.

    A bundle carries the absolute tolerance of every state as the engine core
    computes it whatever the engine of the project, loading the model in the
    engine core where the warm model is one of another engine
    (`sbmlsim.serve.export._tolerances`).
    """
    registry = _model_registry(HCTZ)
    return PanelRunner(registry).model(registry.entry("hctz"))


@pytest.fixture(scope="module")
def bundle(exported: Path) -> dict[str, Any]:
    return json.loads((exported / BUNDLE_FILE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def exported_variants(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The bundle of the device of two variants."""
    out = tmp_path_factory.mktemp("variants")
    export_bundles(ModelRegistry.of({"hctz": VARIANTS}), out)
    return out / "hctz"


@pytest.fixture(scope="module")
def bundle_variants(exported_variants: Path) -> dict[str, Any]:
    return json.loads((exported_variants / BUNDLE_FILE).read_text(encoding="utf-8"))


def test_the_files_of_a_bundle_have_lf_line_ends(exported: Path) -> None:
    """The bundle and every SBML file of it are written with LF line ends.

    The text mode of windows writes CRLF, so an SBML exported there would have
    another sha256 than the one its recipe records. On linux and macOS this
    passes without the explicit `newline`; it pins the intent, which the jobs of
    windows check.
    """
    files = [exported / BUNDLE_FILE, *sorted((exported / MODELS_DIR).rglob(SBML_FILE))]
    assert len(files) > 1
    for path in files:
        content = path.read_bytes()
        assert b"\n" in content
        assert b"\r" not in content, path


def test_the_bundle_has_its_contract(bundle: dict[str, Any], exported: Path) -> None:
    assert bundle["contract"] == CONTRACT == "panelbundle/6"
    assert bundle["model"] == "hctz"
    assert bundle["title"] == (PROJECT.title or PROJECT.name)
    assert bundle["sbmlsim"] == sbmlsim.__version__
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", bundle["created"])
    datetime.fromisoformat(bundle["created"])
    # the default variant, the one variant of the app, which a request without
    # a variant gets
    assert bundle["variant"] == "default"
    assert list(bundle["answers"]) == ["default"]
    for answer in bundle["answers"].values():
        assert answer["app"]["contract"] == "app/1"
        assert list(answer["panels"]) == list(PROJECT.panels_of())
        assert answer["populations"] == {}
    # every model key of the variant runs on the one SBML of the variant
    assert len(bundle["models"]) > 1
    for model in bundle["models"].values():
        assert model["sbml"] == f"{MODELS_DIR}/default/{SBML_FILE}"
        assert model["compiled"] == f"{MODELS_DIR}/default"
        assert model["variant"] == "default"
    assert [path.name for path in (exported / MODELS_DIR).iterdir()] == ["default"]
    assert (exported / MODELS_DIR / "default" / SBML_FILE).is_file()


def test_the_bundle_carries_the_icons_of_the_knobs(bundle: dict[str, Any]) -> None:
    """The declarations of a bundle name the icon of a knob which names one.

    The icon is presentational, which an endpoint passes on as it reads it; a
    knob without one has no key, and the shell of an app reads it with the
    knobs its pages share.
    """
    for answer in bundle["answers"].values():
        knobs = {
            axis["id"]: axis.get("icon")
            for panel in answer["panels"].values()
            for axis in panel["declaration"]["axes"]
        }
        assert knobs["dose"] == "pill"
        assert knobs["crcl"] == "kidney"
        assert knobs["egfr"] == "kidney"
        assert knobs["interval"] == "clock"
        assert knobs["days"] is None
        assert all(
            "icon" not in axis
            for panel in answer["panels"].values()
            for axis in panel["declaration"]["axes"]
            if axis["id"] == "days"
        )
        shared = [
            one["knob"] for knobs_ in answer["app"]["shared"].values() for one in knobs_
        ]
        assert {knob["id"]: knob.get("icon") for knob in shared}["dose"] == "pill"


def test_a_panel_without_derived_targets_runs_on_its_variant(
    bundle: dict[str, Any], exported: Path, hctz_model: SBMLModel
) -> None:
    run = bundle["answers"][bundle["variant"]]["panels"]["renal_plasma"]["run"]
    assert run["model"] == "default"
    assert run["variant"] == "default"
    # the SBML of the variant with the derived targets of the page `patient`,
    # which the selector leaves at the values of the model in this run
    doc = libsbml.readSBMLFromFile(str(exported / bundle["models"]["default"]["sbml"]))
    model = doc.getModel()
    assert model.getParameter(SELECTOR).getValue() == 0.0
    assert SELECTOR not in dict(run["preinit"])
    original = libsbml.readSBMLFromString(hctz_model.sbml).getModel()
    assert model.getNumParameters() == original.getNumParameters() + 2
    assert model.getNumSpecies() == original.getNumSpecies()
    assert model.getNumReactions() == original.getNumReactions()
    assert run["knobs"] == {
        "egfr": {
            "target": "f_renal_function",
            "factor": 1.0,
            "offset": 0.0,
            "parameter": None,
            "unit": "dimensionless",
        },
        "dose": {
            "target": "PODOSE_hctz",
            "factor": 1.0,
            "offset": 0.0,
            "parameter": None,
            "unit": "mg",
        },
    }
    assert run["curves"] == {
        "[Cve_hctz]": {"selection": "[Cve_hctz]", "factor": pytest.approx(1000.0)},
        "[Cki_plasma_hctz]": {
            "selection": "[Cki_plasma_hctz]",
            "factor": pytest.approx(1000.0),
        },
    }
    assert run["units"] == {"x": "min", "[Cve_hctz]": "μM", "[Cki_plasma_hctz]": "μM"}
    assert run["preinit"] == [["BW", 75.0], ["PODOSE_hctz", 0.0]]
    assert (run["start"], run["end"], run["points"]) == (0.0, 1440.0, 50)
    assert len(run["x"]) == run["points"] + 1


def test_the_panels_of_one_derived_simulation_share_a_model(
    bundle: dict[str, Any], exported: Path
) -> None:
    """The page `patient` derives the renal function from the clearance."""
    panels = bundle["answers"][bundle["variant"]]["panels"]
    plasma = panels["patient_plasma"]["run"]
    urine = panels["patient_urine"]["run"]
    assert plasma["model"] == urine["model"]
    key = plasma["model"]
    assert re.fullmatch(r"default-[0-9a-f]{12}", key)
    parameter = f"{KNOB_PREFIX}crcl"
    assert plasma["knobs"]["crcl"] == {
        "target": None,
        "factor": None,
        "offset": None,
        "parameter": parameter,
        "unit": "ml/min",
    }
    assert plasma["units"]["x"] == "h"
    assert bundle["models"][key]["selections"] == sorted(
        {"[Cve_hctz]", "[Cki_plasma_hctz]", "Aurine_hctz"}
    )
    assert dict(plasma["preinit"])[SELECTOR] == 1.0
    doc = libsbml.readSBMLFromFile(str(exported / bundle["models"][key]["sbml"]))
    model = doc.getModel()
    knob = model.getParameter(parameter)
    assert knob.getConstant()
    assert knob.getValue() == CRCL.default
    # the formula where the selector selects the set of the page, else the
    # value of the model
    assignment = model.getInitialAssignmentBySymbol("f_renal_function")
    assert libsbml.formulaToL3String(assignment.getMath()) == (
        f"piecewise(piecewise({parameter} / 110, ({parameter} / 110) <= 1, 1), "
        f"{SELECTOR} == 1, 1)"
    )


def test_the_settings_and_tolerances_are_the_ones_of_the_engine_core(
    bundle: dict[str, Any], hctz_model: SBMLModel
) -> None:
    assert isinstance(hctz_model, SBMLModel)
    frame = hctz_model.tolerances()
    expected = dict(zip(frame["sid"], frame["absolute_tolerance"], strict=True))
    for one in bundle["models"].values():
        assert one["absolute_tolerances"] == expected
        assert one["settings"] == {
            "relative_tolerance": 1e-10,
            "absolute_tolerance": {"scalar": 1e-10},
            "maximum_num_steps": 20000,
            "maximum_time_step": 0.0,
            "initial_time_step": 0.0,
            "stiff": True,
            "linear_solver": "auto",
            "jacobian": "auto",
        }


def test_the_settings_of_a_project_are_carried(bundle: dict[str, Any]) -> None:
    project = PROJECT.replace(
        simulator=PROJECT.simulator.model_copy(
            update={
                "relative_tolerance": 1e-8,
                "absolute_tolerance": 1e-12,
                "integrator": {"maximum_num_steps": 5000, "stiff": False},
            }
        )
    )
    registry = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=project, title="t")}
    )
    content = build_bundle(registry, "hctz").content
    settings = content["models"]["default"]["settings"]
    assert settings["relative_tolerance"] == 1e-8
    assert settings["absolute_tolerance"] == {"scalar": 1e-12}
    assert settings["maximum_num_steps"] == 5000
    assert settings["stiff"] is False
    # the tolerance of every state is the one of the project, a concentration
    # species scaled by the volume of its compartment
    default = bundle["models"]["default"]["absolute_tolerances"]
    tolerances = content["models"]["default"]["absolute_tolerances"]
    assert tolerances == {
        sid: pytest.approx(value * 1e-2, rel=1e-12) for sid, value in default.items()
    }


def test_the_variants_of_an_app_are_answered(bundle_variants: dict[str, Any]) -> None:
    answers = bundle_variants["answers"]
    assert bundle_variants["variant"] == "default"
    assert list(answers) == ["default", "low_reference"]
    assert answers["low_reference"]["app"]["variant"] == "low_reference"
    assert answers["default"]["app"]["variant"] == "default"
    default = answers["default"]["panels"]["patient_plasma"]["run"]
    low = answers["low_reference"]["panels"]["patient_plasma"]["run"]
    assert low["variant"] == "low_reference"
    assert low["model"].startswith("low_reference-")
    assert default["model"].startswith("default-")
    assert low["model_sha256"] == default["model_sha256"]
    models = bundle_variants["models"]
    assert models[low["model"]]["variant"] == "low_reference"


def test_a_model_whose_request_without_a_variant_runs_another_has_no_bundle(
    tmp_path: Path,
) -> None:
    """A bundle answers a request without a variant from the default variant.

    A panel of the default variant which names another variant runs on it for
    a request without a variant, and on the default variant for a request
    which names it, so the two differ and the bundle, which answers both
    alike, is refused.
    """
    default = PROJECT.variants["default"]
    other = tmp_path / "other.xml"
    shutil.copy(default, other)
    simulation = HCTZ_PATIENT_PLASMA.simulation.model_copy(update={"variant": "other"})
    panel = HCTZ_PATIENT_PLASMA.model_copy(update={"simulation": simulation})
    project = PROJECT.replace(
        variants={"default": default, "other": other},
        panels={panel.id: panel},
        app=None,
    )
    registry = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=project, title="t")}
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "The model 'hctz' has no bundle: a request without a variant is "
            "answered otherwise than one which names its default variant "
            "'default' (the panel 'patient_plasma'), and a bundle answers both "
            "alike. A panel of the default variant which names another variant "
            "in its simulation runs on that variant only for a request without "
            "a variant: remove the variant from its simulation, declare the "
            "panel in that variant, or make that variant the default one."
        ),
    ):
        build_bundle(registry, "hctz")


def test_a_population_panel_whose_request_without_a_variant_runs_another_has_no_bundle(
    tmp_path: Path,
) -> None:
    """A population panel which names another variant is refused alike.

    It resolves its variant on a path of its own
    (`sbmlsim.serve.runner.PanelRunner.population_variant`), and the bundle
    refuses it as it refuses such a panel.
    """
    from examples.panels.population import PROJECT as TOY
    from examples.panels.population import RISK
    from examples.panels.population_model import MODEL_PATH

    other = tmp_path / "other.xml"
    shutil.copy(MODEL_PATH, other)
    simulation = RISK.simulation.model_copy(update={"variant": "other"})
    panel = RISK.model_copy(update={"simulation": simulation})
    project = TOY.replace(
        variants={"population": MODEL_PATH, "other": other},
        populations={panel.id: panel},
        app=None,
    )
    registry = ModelRegistry.of_projects({"population": project})
    with pytest.raises(
        ValueError,
        match=re.escape(
            "its default variant 'population' (the population panel 'risk'), and "
        ),
    ):
        build_bundle(registry, "population")


def test_a_bundle_parses_the_sbml_of_a_variant_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The panels of a variant share the parse of its SBML and its tolerances.

    The knob parameters of every panel with derived targets read the ids of
    the SBML of its variant, which a bundle parses once, writes the SBML of a
    variant once, with every set of its derived targets, and loads a file in
    the engine core for its tolerances once, however many panels and model
    keys of derived targets its variant has.
    """
    from sbmlsim.serve import export

    parsed: list[str] = []
    document = export._document

    def counted_document(sbml: str) -> libsbml.SBMLDocument:
        parsed.append(sbml)
        return document(sbml)

    loaded: list[int] = []
    tolerances = export._tolerances

    def counted_tolerances(model: SBMLModel) -> dict[str, float]:
        loaded.append(id(model))
        return tolerances(model)

    written: list[str] = []
    variant_sbml = export._variant_sbml

    def counted_variant_sbml(held: Any) -> str:
        written.append(held.sbml)
        return variant_sbml(held)

    monkeypatch.setattr(export, "_document", counted_document)
    monkeypatch.setattr(export, "_tolerances", counted_tolerances)
    monkeypatch.setattr(export, "_variant_sbml", counted_variant_sbml)
    content = build_bundle(ModelRegistry.of({"hctz": VARIANTS}), "hctz").content
    derived = [key for key in content["models"] if "-" in key]
    variants = {content["models"][key]["variant"] for key in content["models"]}
    runs = [
        panel["run"]
        for answer in content["answers"].values()
        for panel in answer["panels"].values()
    ]
    assert len(derived) == 2
    assert len(variants) == 2
    # more panels of derived targets than models of them
    assert sum(run["model"] in derived for run in runs) > len(derived)
    # the files of the variants have the same SBML, which is parsed once
    assert len(parsed) == len(set(parsed)) == 1
    assert len(written) == len(variants)
    assert len(loaded) == len(set(loaded)) == len(variants)


def test_a_derived_target_which_is_no_parameter_is_refused() -> None:
    panel = HCTZ_PATIENT_PLASMA.model_copy(
        update={
            "simulation": HCTZ_PATIENT_PLASMA.simulation.model_copy(
                update={"derived": {"hctz": "crcl / 110"}}
            )
        }
    )
    _refused(panel.id, panel, "'hctz' of the panel 'patient_plasma' is no parameter")


def test_a_derived_target_which_a_rule_sets_is_refused() -> None:
    panel = HCTZ_PATIENT_PLASMA.model_copy(
        update={
            "simulation": HCTZ_PATIENT_PLASMA.simulation.model_copy(
                update={"derived": {"GFR": "crcl / 110"}}
            )
        }
    )
    _refused(
        panel.id,
        panel,
        "'GFR' of the panel 'patient_plasma' is set by an assignment rule",
    )


def test_a_preinit_of_a_concentration_which_changes_its_volume_is_exported(
    tmp_path: Path,
) -> None:
    """The engine of the browser holds such a concentration across the initialization.

    sbmlsim-core converted the concentration with the volume at the moment of
    the assignment until 0.7.0, where every executor of sbmlsim holds it
    across the initialization (PEtab v2), so the export refused such a
    declaration. Since 0.7.0 the engine converts it with the size its
    compartment has once the model is initialized, as every other executor
    does (sbmlsim-core#7), and the bundle carries both values of the
    pre-initialization.
    """
    panel = _with_preinit({"[Afeces_hctz]": 1.0, "Vfeces": 2.0})
    export_bundles(_registry(panel.id, panel), tmp_path)
    content = json.loads((tmp_path / "hctz" / BUNDLE_FILE).read_text(encoding="utf-8"))
    run = content["answers"][content["variant"]]["panels"][panel.id]["run"]
    assert run["preinit"] == [
        ["BW", 75.0],
        ["PODOSE_hctz", 0.0],
        ["Vfeces", 2.0],
        ["[Afeces_hctz]", 1.0],
        # the selector of the derived targets of the panel
        [SELECTOR, 1.0],
    ]


def test_a_knob_which_sets_a_concentration_of_a_changed_volume_is_exported() -> None:
    """The pre-initialization of a point sets the target of every knob as well.

    `sbmlsim.serve.runner._scan` puts the target of a knob which is no axis of
    the grid into the pre-initialization of the simulation and the target of
    one which is into the `Dimension`, whose values `Plan.with_values` appends
    to it. The recipe of a bundle carries that target as a knob of its own,
    which the engine sets before the initialization as the service does.
    """
    panel = _with_knob(
        _with_preinit({"Vfeces": 2.0}),
        Knob(
            id="feces",
            label="feces",
            target="[Afeces_hctz]",
            unit="mmol/litre",
            min=0.0,
            max=10.0,
            default=1.0,
        ),
    )
    run = _answers(build_bundle(_registry(panel.id, panel), "hctz"))["panels"][
        panel.id
    ]["run"]
    assert run["preinit"] == [
        ["BW", 75.0],
        ["PODOSE_hctz", 0.0],
        ["Vfeces", 2.0],
        [SELECTOR, 1.0],
    ]
    assert run["knobs"]["feces"] == {
        "target": "[Afeces_hctz]",
        "factor": 1.0,
        "offset": 0.0,
        "parameter": None,
        "unit": "mmol/litre",
    }


def test_a_derived_volume_of_a_preinitialized_concentration_is_exported() -> None:
    """A derived target is a value of the pre-initialization of a point as well.

    The service computes it from the numbers of the knobs and sets it before
    the initialization; the bundle carries it as an initial assignment of its
    SBML instead, which the engine evaluates before it applies the values of
    the request, so the panel gets a model of its own.
    """
    panel = _with_derived(
        _with_preinit({"[Afeces_hctz]": 1.0}), {"Vfeces": "crcl / 110"}
    )
    run = _answers(build_bundle(_registry(panel.id, panel), "hctz"))["panels"][
        panel.id
    ]["run"]
    assert run["preinit"] == [
        ["BW", 75.0],
        ["PODOSE_hctz", 0.0],
        ["[Afeces_hctz]", 1.0],
        [SELECTOR, 1.0],
    ]
    assert run["model"].startswith("default-")


def test_a_preinit_of_a_concentration_alone_is_exported() -> None:
    """A concentration whose volume the pre-initialization leaves alone.

    The engine carries the concentrations of a compartment whose size the
    pre-initialization leaves alone across the initialization, which it did
    before 0.7.0 as well.
    """
    panel = _with_preinit({"[Afeces_hctz]": 1.0})
    run = _answers(build_bundle(_registry(panel.id, panel), "hctz"))["panels"][
        panel.id
    ]["run"]
    assert run["preinit"] == [
        ["BW", 75.0],
        ["PODOSE_hctz", 0.0],
        ["[Afeces_hctz]", 1.0],
        [SELECTOR, 1.0],
    ]


def _with_preinit(preinit: Mapping[str, float]) -> Panel:
    """The panel `patient_plasma` with more values of its pre-initialization."""
    simulation = HCTZ_PATIENT_PLASMA.simulation
    return HCTZ_PATIENT_PLASMA.model_copy(
        update={
            "simulation": simulation.model_copy(
                update={"preinit": {**simulation.preinit, **preinit}}
            )
        }
    )


def _with_knob(panel: Panel, knob: Knob) -> Panel:
    """The panel with one more knob, after the ones it declares."""
    return panel.model_copy(update={"knobs": (*panel.knobs, knob)})


def _with_derived(panel: Panel, derived: Mapping[str, str]) -> Panel:
    """The panel with more derived targets of its simulation."""
    simulation = panel.simulation
    return panel.model_copy(
        update={
            "simulation": simulation.model_copy(
                update={"derived": {**simulation.derived, **derived}}
            )
        }
    )


def _answers(bundle: Bundle) -> dict[str, Any]:
    """Get the answers of a request without a variant, the ones of the default variant."""
    answers: dict[str, Any] = bundle.content["answers"][bundle.content["variant"]]
    return answers


def _registry(panel_id: str, panel: Any) -> ModelRegistry:
    project = PROJECT.replace(panels={panel_id: panel}, app=None)
    return ModelRegistry({"hctz": ModelEntry(id="hctz", project=project, title="t")})


def _refused(panel_id: str, panel: Any, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        build_bundle(_registry(panel_id, panel), "hctz")


def test_a_parameter_of_a_knob_does_not_clash_with_the_model(
    tmp_path: Path, hctz_model: SBMLModel
) -> None:
    sbml = tmp_path / "model.xml"
    doc = libsbml.readSBMLFromString(hctz_model.sbml)
    taken = doc.getModel().createParameter()
    taken.setId(f"{KNOB_PREFIX}crcl")
    taken.setValue(1.0)
    taken.setConstant(True)
    sbml.write_text(libsbml.writeSBMLToString(doc), encoding="utf-8")
    project = PROJECT.replace(
        variants={"default": sbml},
        panels={"patient_plasma": HCTZ_PATIENT_PLASMA},
        app=None,
    )
    registry = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=project, title="t")}
    )
    run = _answers(build_bundle(registry, "hctz"))["panels"]["patient_plasma"]["run"]
    assert run["knobs"]["crcl"]["parameter"] == f"{KNOB_PREFIX}crcl_2"


def test_the_command_line_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "bundles"
    assert cli.main(["--model", f"hctz={HCTZ}", "--export", str(out)]) == cli.EXIT_OK
    assert capsys.readouterr().out == f"{out / 'hctz'}\n"
    assert (out / "hctz" / BUNDLE_FILE).is_file()


def test_the_command_line_refuses_a_model_which_is_no_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["--model", "hctz=sbmlsim:Q", "--export", str(tmp_path)])
    assert code == cli.EXIT_CONFIGURATION
    assert "not exported" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


def _client(reference: str, model_id: str = "hctz") -> Any:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app

    return TestClient(create_app(ModelRegistry.of({model_id: reference})))


@pytest.mark.parametrize("reference", [HCTZ, VARIANTS])
def test_the_bodies_are_the_ones_the_service_answers(
    reference: str,
    bundle: dict[str, Any],
    bundle_variants: dict[str, Any],
) -> None:
    content = bundle if reference == HCTZ else bundle_variants
    with _client(reference) as client:
        for query, answer in content["answers"].items():
            params = {"variant": query} if query else {}
            app = client.get("/api/models/hctz/app", params=params)
            assert app.status_code == 200
            assert app.json() == answer["app"]
            for panel_id, panel in answer["panels"].items():
                path = f"/api/models/hctz/panels/{panel_id}"
                assert client.get(path, params=params).json() == panel["declaration"]
                assert client.get(f"{path}/data", params=params).json() == panel["data"]


#: the requests of the simulations the recipe reproduces: a grid over a range
#: knob of the derived renal function, a point of it in each variant, a grid
#: over two choice knobs of a panel without derived targets and the doses of a
#: dosing protocol
REQUESTS = [
    (HCTZ, "", "patient_plasma", {"dose": 12.5}, {"crcl": 3}),
    (HCTZ, "", "patient_urine", {"crcl": 45.0, "dose": 50.0}, {}),
    (HCTZ, "default", "renal_plasma", {}, {"egfr": 3, "dose": 4}),
    (VARIANTS, "low_reference", "patient_plasma", {"crcl": 75.0}, {}),
    # a dosing protocol: a point twice daily and a grid over its interval
    (HCTZ, "", "dosing_plasma", {"interval": 12.0, "days": 2.0}, {}),
    (HCTZ, "", "dosing_urine", {"dose": 50.0}, {"interval": 4}),
    # the values of a scan of a page, a grid of values: the stops of the
    # clearance in the order of the scan and a subset of the choices of a knob
    (HCTZ, "", "patient_plasma", {"dose": 25.0}, {"crcl": [110.0, 45.0, 10.0]}),
    (HCTZ, "default", "renal_urine", {}, {"egfr": [1.0, 0.4]}),
]


@pytest.mark.parametrize(("reference", "query", "panel_id", "values", "grid"), REQUESTS)
def test_the_recipe_reproduces_the_simulation_of_the_service(
    reference: str,
    query: str,
    panel_id: str,
    values: dict[str, float],
    grid: dict[str, Any],
    exported: Path,
    exported_variants: Path,
) -> None:
    directory = exported if reference == HCTZ else exported_variants
    content = json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))
    request: dict[str, Any] = {"values": values, "grid": grid}
    if query:
        request["variant"] = query
    # the recipe is simulated with the engine core below, as the service
    # simulates it
    with _client(reference) as client:
        response = client.post(
            f"/api/models/hctz/panels/{panel_id}/simulate", json=request
        )
    assert response.status_code == 200
    expected = response.json()
    run = content["answers"][query or content["variant"]]["panels"][panel_id]["run"]
    assert run["x"] == expected["x"]
    assert run["units"] == expected["units"]
    assert run["variant"] == expected["provenance"]["variant"]
    assert run["model_sha256"] == expected["provenance"]["model_sha256"]
    for dim in expected["dims"]:
        assert dim["unit"] == run["knobs"][dim["id"]]["unit"]
    curves = _recipe_curves(directory, content, query, panel_id, values, grid)
    assert expected["status"]["failed"] == []
    for curve_id, rows in curves.items():
        served = np.asarray(expected["curves"][curve_id], dtype=float)
        assert rows.shape == served.shape
        peak = np.max(np.abs(served))
        np.testing.assert_allclose(rows, served, rtol=RTOL, atol=RTOL * peak)


def _recipe_curves(
    directory: Path,
    content: Mapping[str, Any],
    query: str,
    panel_id: str,
    values: Mapping[str, float],
    grid: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Simulate a request with the recipe of the bundle alone.

    The points of a grid are the product of the values of its knobs in C
    order, `Knob.values(n)` of a count and the values of a grid of values, every other knob takes its value or its default; a knob sets its
    target to `v * factor + offset` and its parameter to `v`, over the `preinit` of the
    run; the exported SBML runs with the settings and the tolerance of every
    state of its model, on the output times of the run, and a curve is its
    selection times its factor.
    """
    answer = content["answers"][query or content["variant"]]["panels"][panel_id]
    run = answer["run"]
    model_of = content["models"][run["model"]]
    panel = panel_from_payload(answer["declaration"])
    gridded = [knob for knob in panel.knobs if knob.id in grid]
    points = list(itertools.product(*(grid_values(k, grid[k.id]) for k in gridded)))
    settings = model_of["settings"]
    scalar = settings["absolute_tolerance"]["scalar"]
    simulator = Simulator(
        n_workers=1,
        relative_tolerance=settings["relative_tolerance"],
        absolute_tolerance=AbsoluteTolerance(
            amount=scalar,
            concentration=scalar,
            other=scalar,
            ids=model_of["absolute_tolerances"],
        ),
        maximum_num_steps=settings["maximum_num_steps"],
        maximum_time_step=settings["maximum_time_step"],
        initial_time_step=settings["initial_time_step"],
        stiff=settings["stiff"],
    )
    model = simulator.load(directory / model_of["sbml"])
    assert isinstance(model, SBMLModel)
    frame = model.tolerances()
    assert (
        dict(zip(frame["sid"], frame["absolute_tolerance"], strict=True))
        == (model_of["absolute_tolerances"])
    )
    times = np.linspace(run["start"], run["end"], run["points"] + 1)
    rows: dict[str, list[np.ndarray]] = {curve: [] for curve in run["curves"]}
    for point in points:
        state = {
            knob.id: float(values.get(knob.id, knob.default)) for knob in panel.knobs
        }
        state.update({k.id: v for k, v in zip(gridded, point, strict=True)})
        preinit: dict[str, float] = dict(run["preinit"])
        for knob_id, value in state.items():
            recipe = run["knobs"][knob_id]
            if recipe["target"] is not None:
                preinit[recipe["target"]] = value * recipe["factor"] + recipe["offset"]
            if recipe["parameter"] is not None:
                preinit[recipe["parameter"]] = value
        changes = []
        for dosing in run["dosing"]:
            dose = state[dosing["dose"]] * run["knobs"][dosing["dose"]]["factor"]
            interval = state[dosing["interval"]] * dosing["interval_factor"]
            duration = (
                None
                if dosing["duration"] is None
                else state[dosing["duration"]] * dosing["duration_factor"]
            )
            doses = dose_times(interval, duration, run["end"])
            if doses:
                target = dosing["target"]
                changes.append(
                    Change(times=doses, values={target: f"{target} + {dose!r}"})
                )
        simulation = Simulation(
            end=run["end"],
            preinit_changes=dict(sorted(preinit.items())),
            changes=changes,
            times=times.tolist(),
        )
        result = simulator.run(
            model,
            Scan(simulation),
            time=times,
            keep=model_of["selections"],
            progress=False,
        )
        for curve_id, curve in run["curves"].items():
            column = np.asarray(result.ds[curve["selection"]].values, dtype=float)
            rows[curve_id].append(column.reshape(-1) * curve["factor"])
    return {curve: np.vstack(one) for curve, one in rows.items()}


def test_a_panel_simulation_of_the_bundle_is_the_declared_one() -> None:
    """The run carries the end and points of the declared simulation."""
    simulation: PanelSimulation = HCTZ_PATIENT_PLASMA.simulation
    registry = ModelRegistry.of({"hctz": HCTZ})
    run = _answers(build_bundle(registry, "hctz"))["panels"]["patient_plasma"]["run"]
    assert run["end"] == simulation.end
    assert run["points"] == simulation.points
    assert run["x"][-1] == pytest.approx(simulation.end / 60.0)


def test_a_model_id_which_is_no_directory_is_refused(tmp_path: Path) -> None:
    registry = ModelRegistry({"a/b": ModelEntry(id="a/b", project=PROJECT, title="t")})
    with pytest.raises(ValueError, match=re.escape("'a/b' is no name of a directory")):
        export_bundles(registry, tmp_path)


#: the reference of the demo of a steady state, a shift and a curve of points
EQUILIBRIUM = "examples.panels.equilibrium:PROJECT"
#: the routes of the demo
EQUILIBRIUM_ROUTE = "/api/models/equilibrium"


def _equilibrium_registry(project: Any = None) -> ModelRegistry:
    """Get the registry of the demo of a steady state, or of a project of it."""
    if project is None:
        return ModelRegistry.of({"equilibrium": EQUILIBRIUM})
    return ModelRegistry.of_projects({"equilibrium": project})


def _export(registry: ModelRegistry, out: Path) -> tuple[Path, dict[str, Any]]:
    """Export the bundle of the model `equilibrium` and read it back."""
    export_bundles(registry, out)
    directory = out / "equilibrium"
    return directory, json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def equilibrium_exported(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, Any]]:
    """The bundle of the demo of a steady state, a shift and a curve of points."""
    return _export(_equilibrium_registry(), tmp_path_factory.mktemp("equilibrium"))


@pytest.fixture(scope="module")
def equilibrium_dir(equilibrium_exported: tuple[Path, dict[str, Any]]) -> Path:
    """The directory of the bundle of the demo."""
    return equilibrium_exported[0]


@pytest.fixture(scope="module")
def equilibrium(equilibrium_exported: tuple[Path, dict[str, Any]]) -> dict[str, Any]:
    """The content of the bundle of the demo."""
    return equilibrium_exported[1]


def _equilibrium_client(registry: ModelRegistry) -> Any:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app

    return TestClient(create_app(registry))


def test_the_recipe_carries_the_steady_state_and_the_shift(
    equilibrium: dict[str, Any], bundle: dict[str, Any]
) -> None:
    from examples.panels.equilibrium import STEADY_STATE, TIME_SHIFT

    steady = {
        "absolute_tolerance": STEADY_STATE.absolute_tolerance,
        "relative_tolerance": STEADY_STATE.relative_tolerance,
        "max_time": STEADY_STATE.max_time,
    }
    answer = equilibrium["answers"][equilibrium["variant"]]
    run = answer["panels"]["equilibrium"]["run"]
    assert run["steady_state"] == steady
    assert run["x_shift"] == TIME_SHIFT
    # the steps of the integrator, whose x a reader shifts and converts
    assert run["output"] == "steps"
    assert run["x"] is None
    for figure_id, figure in answer["figures"].items():
        for key, one in figure["runs"].items():
            assert one["steady_state"] == steady, (figure_id, key)
            # the scan of the renal function is not shifted
            shift = 0.0 if figure_id == "renal" else TIME_SHIFT
            assert one["x_shift"] == shift, (figure_id, key)
    # a panel without either carries neither
    for panel in bundle["answers"][bundle["variant"]]["panels"].values():
        assert panel["run"]["steady_state"] is None
        assert panel["run"]["x_shift"] == 0.0


@pytest.mark.parametrize("f_renal", [1.0, 0.5, 0.0])
def test_the_recipe_reproduces_the_service_with_a_steady_state(
    f_renal: float, equilibrium: dict[str, Any], equilibrium_dir: Path
) -> None:
    """Every point equilibrates in its condition, in the service and in the recipe.

    Without a renal function the marker has no steady state: a failed point in
    both.
    """
    registry = _equilibrium_registry()
    with _equilibrium_client(registry) as client:
        served = client.post(
            f"{EQUILIBRIUM_ROUTE}/panels/equilibrium/simulate",
            json={"values": {"f_renal": f_renal}},
        ).json()
    run = equilibrium["answers"][equilibrium["variant"]]["panels"]["equilibrium"]["run"]
    model = bundle_model(equilibrium_dir, equilibrium, run)
    recipe = engine_run(model, run, {"f_renal": f_renal})
    if f_renal == 0.0:
        assert served["status"]["failed"] == [0]
        assert recipe is None
        return
    assert served["status"]["failed"] == []
    assert recipe is not None
    assert _bits(recipe.x) == _bits(served["x"])
    for curve, rows in recipe.curves.items():
        assert _bits(rows) == _bits(served["curves"][curve][0]), curve


@pytest.mark.parametrize("changed", [True, False])
def test_the_recipe_of_a_shifted_grid_reproduces_the_service(
    changed: bool, tmp_path: Path
) -> None:
    """The x of a grid of a bundle carries the shift, as the service delivers it.

    A grid with the change of the dose is an exact output, the grid with the
    time of the change twice; a grid without changes is interpolated onto the
    grid in the shifted time of its result.
    """
    from examples.panels.equilibrium import EQUILIBRIUM_PANEL, PROJECT, TIME_SHIFT

    simulation = EQUILIBRIUM_PANEL.simulation.model_copy(
        update={"output": "grid", "points": 72, "x_unit": "hr"}
    )
    if not changed:
        simulation = simulation.model_copy(update={"changes": ()})
    grid = EQUILIBRIUM_PANEL.model_copy(update={"simulation": simulation})
    registry = _equilibrium_registry(PROJECT.replace(panels={grid.id: grid}, app=None))
    directory, content = _export(registry, tmp_path)
    run = content["answers"][content["variant"]]["panels"]["equilibrium"]["run"]
    assert run["x"][0] == TIME_SHIFT / 60.0
    assert len(run["x"]) == 73 + (1 if changed else 0)
    with _equilibrium_client(registry) as client:
        served = client.post(
            f"{EQUILIBRIUM_ROUTE}/panels/equilibrium/simulate",
            json={"values": {"f_renal": 0.5}},
        ).json()
    assert _bits(run["x"]) == _bits(served["x"])
    recipe = engine_run(bundle_model(directory, content, run), run, {"f_renal": 0.5})
    assert recipe is not None
    for curve, rows in recipe.curves.items():
        assert _bits(rows) == _bits(served["curves"][curve][0]), curve


def _live(registry: ModelRegistry, figure_id: str, values: Mapping[str, float]) -> Any:
    """Get the answer of the service to a simulation of a live figure of the demo."""
    with _equilibrium_client(registry) as client:
        response = client.post(
            f"{EQUILIBRIUM_ROUTE}/figures/{figure_id}/simulate",
            json={"values": dict(values)},
        )
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize("f_renal", [1.0, 0.5])
def test_the_recipe_of_shifted_steps_in_hours_reproduces_the_service(
    f_renal: float, equilibrium: dict[str, Any], equilibrium_dir: Path
) -> None:
    """The steps of the integrator of a model of minutes over shifted hours.

    A reader adds the shift to the time of the engine in minutes and then
    multiplies by the factor into hours, as the service shifts the result and
    converts its x, so the x is the one served by its bits.
    """
    registry = _equilibrium_registry()
    served = _live(registry, "timecourse_hours", {"f_renal": f_renal})
    figure = equilibrium["answers"][equilibrium["variant"]]["figures"][
        "timecourse_hours"
    ]
    for binding in figure["declaration"]["bindings"]:
        run = figure["runs"][binding["simulation"]]
        assert run["x"] is None
        assert run["x_factor"] == 1 / 60
        element = served["elements"][binding["element"]]
        model = bundle_model(equilibrium_dir, equilibrium, run)
        recipe = engine_run(model, run, {"f_renal": f_renal})
        assert recipe is not None
        assert _bits(recipe.x) == _bits(element["x"])
        assert recipe.x[0] == run["x_shift"] / 60
        formula = figure["bindings"][binding["element"]]["y"]
        values = binding_values(formula, recipe.curves, {}, len(recipe.x))
        assert _bits(values) == _bits(element["y"])


def test_the_recipe_of_a_curve_of_points_reproduces_the_service(
    equilibrium: dict[str, Any], equilibrium_dir: Path
) -> None:
    """A point per simulation of the scan, read at the row of its time."""
    registry = _equilibrium_registry()
    served = _live(registry, "renal", {})
    figure = equilibrium["answers"][equilibrium["variant"]]["figures"]["renal"]
    bindings = figure["declaration"]["bindings"]
    assert bindings
    for binding in bindings:
        assert binding["simulation"] is None
        assert binding["at"] is not None
        runs = {
            key: engine_run(
                bundle_model(equilibrium_dir, equilibrium, figure["runs"][key]),
                figure["runs"][key],
                {},
            )
            for key in binding["points"]
        }
        x, y = point_values(binding, runs, figure["bindings"][binding["element"]], {})
        element = served["elements"][binding["element"]]
        assert element["points"] == binding["points"]
        assert None not in x and None not in y
        assert _bits(x) == _bits(element["x"])
        assert _bits(y) == _bits(element["y"])


def test_a_curve_of_points_of_two_variants_is_no_bundle(tmp_path: Path) -> None:
    """The formulas of a binding of points read the selections of one model."""
    from examples.panels.equilibrium import MODEL_PATH, PROJECT

    other = tmp_path / "other.xml"
    other.write_bytes(MODEL_PATH.read_bytes())
    registry = _equilibrium_registry(
        PROJECT.replace(variants={"toy": MODEL_PATH, "other": other}, app=None)
    )
    entry = registry.entry("equilibrium")
    figure = entry.live("renal", None)
    (binding, *_) = figure.bindings
    first, second, *_ = binding.points
    simulations = dict(figure.simulations)
    simulations[second] = simulations[second].model_copy(update={"variant": "other"})
    simulations[first] = simulations[first].model_copy(update={"variant": "toy"})
    mixed = figure.model_copy(update={"simulations": simulations})
    from sbmlsim.serve.export import _bindings

    with pytest.raises(ValueError, match="live figure 'renal' is no bundle"):
        _bindings(PanelRunner(registry), entry, mixed)


#: a directory of the models of the demo with its time in hours, removed with the process
_HOURS = Path(tempfile.mkdtemp(prefix="sbmlsim-hours-"))
atexit.register(shutil.rmtree, _HOURS, ignore_errors=True)


def _hours_model(unit_id: str) -> Path:
    """Write the model of the demo with its time in hours, the unit of the id `unit_id`."""
    from examples.panels.equilibrium import SBML

    hours = (
        f'<unitDefinition id="{unit_id}"><listOfUnits><unit kind="second" '
        f'exponent="1" scale="0" multiplier="3600"/></listOfUnits></unitDefinition>'
    )
    text = SBML.replace('timeUnits="min"', f'timeUnits="{unit_id}"').replace(
        '<unitDefinition id="min">', f'{hours}<unitDefinition id="min">'
    )
    path = _HOURS / f"{unit_id}.xml"
    path.write_text(text, encoding="utf-8")
    return path


def _spelled_experiment(path: Path, axis: str) -> type:
    """Get the experiment of the demo on a model of hours with its time axis in `axis`."""
    from examples.panels.equilibrium import Equilibrium

    class Spelled(Equilibrium):
        """The experiment of the demo on a model of hours, its time axis in a spelling."""

        @override
        def models(self) -> dict[str, AbstractModel | Path]:
            return {"toy": AbstractModel(source=path)}

        @override
        def figures(self) -> dict[str, Figure]:
            return {"timecourse": self._timecourse("timecourse", axis)}

    return Spelled


@pytest.mark.parametrize(
    ("unit_id", "axis"), [("hr", "h"), ("h", "hour"), ("hour", "hr")]
)
def test_the_x_unit_of_a_live_figure_is_one_text_whatever_its_spelling(
    unit_id: str, axis: str
) -> None:
    """The x of a live figure over the time of the model names its unit in one text.

    The time unit of the model and the unit of the time axis of the figure are
    the same unit spelled otherwise. Every text of a unit passes through
    `sbmlsim.serve.runner.shown_unit`, the short form of pint, as the axes of
    the figures name it (`sbmlsim.plot.resolve`), so the unit of the x of the
    run of the bundle, the unit of the x of the element the service answers
    and the unit of the axis of the spec are one text, which a page compares.
    """
    from examples.panels.equilibrium import FIGURES, PROJECT

    path = _hours_model(unit_id)
    experiment = _spelled_experiment(path, axis)
    figure = FIGURES["timecourse"].model_copy(update={"experiment": "Spelled"})
    project = PROJECT.replace(
        variants={"toy": path},
        experiments=[experiment],
        panels={},
        live_figures={figure.id: figure},
        app=None,
    )
    registry = _equilibrium_registry(project)
    answer = _answers(build_bundle(registry, "equilibrium"))
    bundled = answer["figures"]["timecourse"]
    served = _live(registry, "timecourse", {"f_renal": 1.0})
    spec = bundled["declaration"]["spec"]
    for binding in bundled["declaration"]["bindings"]:
        run = bundled["runs"][binding["simulation"]]
        element = served["elements"][binding["element"]]
        (plot,) = (
            one
            for one in spec["plots"]
            if binding["element"] in {e["id"] for e in one["elements"]}
        )
        assert run["units"]["x"] == element["x_unit"] == plot["x"]["unit"] == "h"
        # the time of the model is delivered as it is
        assert run["x_factor"] == 1.0


def _bits(values: Any) -> list[str]:
    """Get the bits of the doubles of a curve, `None` for a point of none."""
    return [
        "None" if value is None else np.float64(value).tobytes().hex()
        for value in values
    ]


def test_every_exported_sbml_reads_without_errors(
    exported: Path, exported_variants: Path, population_exported: Path
) -> None:
    """The SBML of a bundle declares the encoding of its text, which SBML requires.

    The SBML of a variant with derived targets and the population SBML are
    written with the DOM of the standard library (`sbmlsim.serve.augment`).
    """
    for directory in (exported, exported_variants, population_exported):
        files = sorted((directory / MODELS_DIR).glob(f"*/{SBML_FILE}"))
        assert files
        for path in files:
            text = path.read_text(encoding="utf-8")
            assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>')
            doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(text)
            errors = [
                doc.getError(k).getMessage()
                for k in range(doc.getNumErrors())
                if doc.getError(k).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
            ]
            assert errors == [], path


#: the reference of the population toy
POPULATION = "examples.panels.population:PROJECT"
#: the route of the population toy
POPULATION_ROUTE = "/api/models/population/populations/risk/simulate"


@pytest.fixture(scope="module")
def population_exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The bundle of the population toy, written as the command line writes it."""
    out = tmp_path_factory.mktemp("population")
    export_bundles(ModelRegistry.of({"population": POPULATION}), out)
    return out / "population"


@pytest.fixture(scope="module")
def population_bundle(population_exported: Path) -> dict[str, Any]:
    return json.loads((population_exported / BUNDLE_FILE).read_text(encoding="utf-8"))


def test_the_bundle_carries_the_recipe_of_a_population(
    population_bundle: dict[str, Any], population_exported: Path
) -> None:
    from examples.panels.population import RISK

    assert population_bundle["contract"] == "panelbundle/6"
    assert population_bundle["variant"] == "population"
    assert list(population_bundle["answers"]) == ["population"]
    for answer in population_bundle["answers"].values():
        assert answer["panels"] == {}
        assert list(answer["populations"]) == ["risk"]
        bundled = answer["populations"]["risk"]
        assert bundled["declaration"] == population_payload(RISK)
    run = population_bundle["answers"][population_bundle["variant"]]["populations"][
        "risk"
    ]["run"]
    key = run["model"]
    assert re.fullmatch(r"population-[0-9a-f]{12}", key)
    # the population SBML has its own directory, named by its model key
    model = population_bundle["models"][key]
    assert model["sbml"] == f"{MODELS_DIR}/{key}/{SBML_FILE}"
    assert model["compiled"] == f"{MODELS_DIR}/{key}"
    assert model["variant"] == "population"
    sbml = (population_exported / model["sbml"]).read_bytes()
    assert run["model_sha256"] == hashlib.sha256(sbml).hexdigest()
    assert key.endswith(run["model_sha256"][:12])
    assert list(population_bundle["models"]) == [key]
    assert [path.name for path in (population_exported / MODELS_DIR).iterdir()] == [key]
    # the curves are the selections of the scalars and the draws, in the
    # units of the model
    draws = {name: f"panel_draw__{name}" for name in RISK.population.names}
    assert list(run["curves"]) == [*RISK.selections(), *draws.values()]
    assert {curve["factor"] for curve in run["curves"].values()} == {1.0}
    assert model["selections"] == sorted(run["curves"])
    assert run["draws"] == draws
    assert run["known"] == {"liver_volume": "panel_known__liver_volume"}
    assert run["scan"] == {"knob": "resection", "values": [0.1, 0.5, 0.9]}
    knobs = run["knobs"]
    assert {k: v["parameter"] for k, v in knobs.items()} == {
        "bw": f"{KNOB_PREFIX}bw",
        "age": f"{KNOB_PREFIX}age",
        "liver_volume": f"{KNOB_PREFIX}liver_volume",
        "resection": None,
    }
    assert knobs["resection"]["target"] == "resection_rate"
    assert knobs["age"]["target"] is None
    assert run["output"] == "times"
    assert run["times"] == list(RISK.simulation.times)
    # the trees, factors and units of the scalars in their order
    trees = json.loads(json.dumps([tree for _, tree in RISK.scalar_trees()]))
    assert [one["id"] for one in run["scalars"]] == ["R15", "pdr", "p", "cmax"]
    assert [one["tree"] for one in run["scalars"]] == trees
    cmax = run["scalars"][3]
    assert cmax["unit"] == "ng/ml"
    # mg/l into ng/ml
    assert cmax["factor"] == pytest.approx(1000.0, rel=1e-15)
    assert [one["factor"] for one in run["scalars"][:3]] == [1.0, 1.0, 1.0]


def test_the_scores_of_the_bundle_are_the_service_scores(
    population_bundle: dict[str, Any],
) -> None:
    from examples.panels.population import RISK

    run = population_bundle["answers"][population_bundle["variant"]]["populations"][
        "risk"
    ]["run"]
    scores = population_scores(RISK)
    assert scores.shape == (16, 5)
    assert run["scores"]["parameters"] == [f"panel_score__{k}" for k in range(5)]
    assert _bits(itertools.chain(*run["scores"]["values"])) == _bits(scores.ravel())


#: the requests of a population the recipe reproduces: the three values of
#: the scan at the defaults, the liver volume known and the heaviest patient
POPULATION_REQUESTS = [
    ({}, 0.1),
    ({}, 0.5),
    ({}, 0.9),
    ({"liver_volume": 2000.0}, 0.5),
    ({"liver_volume": None, "bw": 140.0}, 0.5),
]


@pytest.mark.parametrize(("values", "scan"), POPULATION_REQUESTS)
def test_the_recipe_reproduces_the_population_of_the_service(
    values: dict[str, float | None],
    scan: float,
    population_bundle: dict[str, Any],
    population_exported: Path,
) -> None:
    """Every draw and scalar of the recipe is the one of the service, by its bits.

    The draws, the targets and the integration run on the same population
    SBML and the scalars are evaluated by the reference evaluator of both, so
    they are bitwise equal here; the evaluator of a page reaches the
    functions of a scalar within their units in the last place.
    """
    with _client(POPULATION, "population") as client:
        response = client.post(POPULATION_ROUTE, json={"values": values, "scan": scan})
    assert response.status_code == 200
    expected = response.json()
    run = population_bundle["answers"][population_bundle["variant"]]["populations"][
        "risk"
    ]["run"]
    assert run["model_sha256"] == expected["provenance"]["model_sha256"]
    assert run["variant"] == expected["provenance"]["variant"]
    recipe = run_population_recipe(
        population_bundle, population_exported, "risk", values, scan
    )
    assert recipe["failed"] == expected["status"]["failed"]
    assert recipe["units"] == expected["units"]
    assert list(recipe["draws"]) == list(expected["draws"])
    for name, drawn in recipe["draws"].items():
        assert _bits(drawn) == _bits(expected["draws"][name]), name
    assert list(recipe["scalars"]) == list(expected["scalars"])
    for scalar_id, numbers in recipe["scalars"].items():
        assert _bits(numbers) == _bits(expected["scalars"][scalar_id]), scalar_id
    # the patients differ, so the comparison is no comparison of constants
    assert len(set(recipe["scalars"]["R15"])) == 16


#: the reference of the population toy with a population of changes
REDOSE = "tests.serve.population_toy:PROJECT"
#: the route of the population of changes
REDOSE_ROUTE = "/api/models/population/populations/redose/simulate"


@pytest.fixture(scope="module")
def redose_exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The bundle of the population toy with the population of changes."""
    out = tmp_path_factory.mktemp("redose")
    export_bundles(ModelRegistry.of({"population": REDOSE}), out)
    return out / "population"


@pytest.mark.parametrize(
    ("values", "scan"),
    [({}, 0.2), ({"redose": 0.0}, 0.8), ({"bw": 140.0}, 0.8)],
)
def test_the_recipe_reproduces_a_population_with_changes(
    values: dict[str, float | None], scan: float, redose_exported: Path
) -> None:
    """The rows of the changes of a population are the ones of the service, by their bits.

    The bolus at 5 min belongs to the state of `redose` 1 and the change of
    `kup` at 10 min to every state, so a run outputs both times twice and a
    run of `redose` 0 has the row of 5 min twice; `at(C, 5)` reads the row
    after the bolus.
    """
    bundle = json.loads((redose_exported / BUNDLE_FILE).read_text(encoding="utf-8"))
    with _client(REDOSE, "population") as client:
        response = client.post(REDOSE_ROUTE, json={"values": values, "scan": scan})
    assert response.status_code == 200
    expected = response.json()
    recipe = run_population_recipe(bundle, redose_exported, "redose", values, scan)
    assert recipe["failed"] == expected["status"]["failed"] == []
    assert recipe["units"] == expected["units"]
    for name, drawn in recipe["draws"].items():
        assert _bits(drawn) == _bits(expected["draws"][name]), name
    assert list(recipe["scalars"]) == list(expected["scalars"])
    for scalar_id, numbers in recipe["scalars"].items():
        assert _bits(numbers) == _bits(expected["scalars"][scalar_id]), scalar_id
    # the two rows of 5 min: the state before the bolus and after it, which
    # is the one before plus 5 (the form `5 + 1*C` of the engine) of the
    # state redose 1 and the same row of redose 0, whose run has no change
    # there; at(C, 5) reads the row after it and not the one before
    times = recipe["rows"]["times"]
    rows = np.flatnonzero(times == 5.0)
    assert rows.size == 2 and rows[1] == rows[0] + 1
    curve = recipe["rows"]["curves"]["C"]
    before, after = curve[:, rows[0]], curve[:, rows[1]]
    c5 = np.asarray(expected["scalars"]["c5"], dtype=float)
    assert _bits(c5) == _bits(after)
    if values.get("redose", 1.0):
        assert _bits(after) == _bits(5.0 + 1.0 * before)
        assert not np.any(c5 == before)
    else:
        assert _bits(after) == _bits(before)


def test_a_population_model_has_its_own_tolerances(tmp_path: Path) -> None:
    """The absolute tolerances of a population model are the ones of its warm model.

    With tolerances relative to the initial value of a state, the population
    SBML, whose drawn plasma volume at the scores 0 differs from the one of
    the variant, gives the concentration of the dye another tolerance.
    """
    from examples.panels.population import PROJECT as TOY
    from examples.panels.population import RISK

    draws = tuple(
        LogNormal(name="PVKG", s=0.1, scale=60.0)
        if getattr(one, "name", None) == "PVKG"
        else one
        for one in RISK.population.draws
    )
    population = PanelPopulation.model_validate(
        {**dict(RISK.population), "draws": draws}
    )
    panel = PopulationPanel.model_validate({**dict(RISK), "population": population})
    project = TOY.replace(
        simulator=SimulatorSettings(
            absolute_tolerance=AbsoluteTolerance(relative=1e-8)
        ),
        populations={panel.id: panel},
    )
    registry = ModelRegistry.of_projects({"population": project})
    runner = PanelRunner(registry)
    entry = registry.entry("population")
    content = build_bundle(registry, "population", runner=runner).content
    run = content["answers"][content["variant"]]["populations"]["risk"]["run"]
    bundled = content["models"][run["model"]]["absolute_tolerances"]
    population_model = runner.population_model(entry, panel)[1]
    frame = population_model.tolerances()
    assert bundled == dict(zip(frame["sid"], frame["absolute_tolerance"], strict=True))
    variant = runner.model(entry).tolerances()
    of_variant = dict(zip(variant["sid"], variant["absolute_tolerance"], strict=True))
    assert set(bundled) == set(of_variant)
    assert bundled["C"] != of_variant["C"]
