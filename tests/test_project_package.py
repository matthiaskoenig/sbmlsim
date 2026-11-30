"""The project of a model package: references, variants, factory and settings.

The tests run the project of the toy package `tests.project_toy`.
"""

import ast
import dataclasses
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from sbmlsim.experiment import ExperimentRunError, SimulationExperiment
from sbmlsim.fit.result import fit_subset
from sbmlsim.model.model_roadrunner import JitOptimization
from sbmlsim.project import (
    ADOPTED_FILE,
    CheckSettings,
    FigureOutputs,
    Project,
    ProjectAction,
    SimulatorSettings,
    _same_output,
    check_reference,
    resolve,
    same_antimony,
    same_app,
    same_sbml,
    write_adopted,
)
from tests.project_toy import PROJECT, PROJECT_ROADRUNNER, TOY_PATH

REPOSITORY = Path(__file__).parents[1]

#: a fit id of the subset of the toy fit
FIT = "DECAY_20261106_120000__abcde"


#: the modules which importing a project must not import
HEAVY = ("roadrunner", "sbmlsim.experiment", "sbmlsim.fit", "sbmlsim.simulator")


def imported(module: str, prefix: str) -> list[str]:
    """Get the modules of the prefixes an import imports, in a fresh process."""
    code = (
        f"import sys, {module}; "
        f"print(sorted(m for m in sys.modules if m.startswith({prefix!r})))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
        cwd=REPOSITORY,
    )
    assert result.returncode == 0, result.stderr
    return ast.literal_eval(result.stdout.strip())


def heavy(module: str) -> list[str]:
    """Get the heavy modules an import imports, see `HEAVY`."""
    return [m for m in imported(module, "") if m in HEAVY]


def test_importing_a_project_imports_none_of_its_references() -> None:
    assert imported("tests.project_toy", "tests.project_toy.") == []
    assert heavy("tests.project_toy") == []


def test_the_project_module_is_light() -> None:
    assert heavy("sbmlsim.project") == []


# ----------------------------------------------------------------------------
# references
# ----------------------------------------------------------------------------
def test_resolve_an_absolute_reference() -> None:
    assert resolve("tests.project_toy:TOY_PATH") == TOY_PATH


def test_resolve_a_relative_reference() -> None:
    groups = resolve(".experiments:EXPERIMENTS", "tests.project_toy")
    assert set(groups) == {"studies", "variants"}


def test_resolve_a_dotted_attribute() -> None:
    assert resolve("tests.project_toy:PROJECT.name") == "toy"


@pytest.mark.parametrize(
    "reference",
    ["experiments.EXPERIMENTS", ":EXPERIMENTS", ".experiments:", "a:b-c", "a b:c"],
)
def test_a_malformed_reference_is_refused(reference: str) -> None:
    with pytest.raises(ValueError, match="module:attribute"):
        check_reference(reference)
    with pytest.raises(ValidationError, match="module:attribute"):
        PROJECT.replace(experiments=reference)


def test_a_relative_reference_needs_a_package() -> None:
    with pytest.raises(ValueError, match="needs a package"):
        resolve(".experiments:EXPERIMENTS")
    with pytest.raises(ValidationError, match="needs the package"):
        PROJECT.replace(package=None)


def test_a_missing_attribute_names_the_reference() -> None:
    project = PROJECT.replace(credibility=".credibility:MISSING")
    with pytest.raises(AttributeError, match=r"\.credibility:MISSING"):
        project.load_credibility()


def test_a_reference_is_resolved_once_and_is_no_part_of_the_value() -> None:
    project = PROJECT.replace()
    assert project == PROJECT
    first = project.load_credibility()
    assert first == {"context": "the decay of A"}
    assert project.load_credibility() is first
    assert project == PROJECT.replace()
    # a copy of pydantic shares the resolved references, which are keyed by
    # the reference
    copy = project.model_copy(update={"credibility": ".experiments:EXPERIMENTS"})
    assert copy.load_credibility() is resolve(
        ".experiments:EXPERIMENTS", "tests.project_toy"
    )
    assert project.load_credibility() is first


def test_replace_validates_the_changes() -> None:
    project = PROJECT.replace(name="other", fits_dir=Path("records"))
    assert project.name == "other"
    assert project.fits_dir == TOY_PATH / "records"
    assert project.variants == PROJECT.variants
    with pytest.raises(ValidationError, match="module:attribute"):
        PROJECT.replace(experiments="no reference")
    # the paths are stored relative to the root, a new root does not move them
    moved = PROJECT.replace(root=Path("/elsewhere"), factory=None)
    assert moved.variants == PROJECT.variants


def test_a_pickled_project_drops_its_resolved_references() -> None:
    project = PROJECT.replace()
    project.load_experiments()
    restored = pickle.loads(pickle.dumps(project))
    assert restored == project
    assert dict(restored._resolved) == {}
    assert restored.experiment_classes() == project.experiment_classes()


def test_objects_instead_of_references() -> None:
    from tests.project_toy.credibility import CREDIBILITY
    from tests.project_toy.experiments import EXPERIMENTS
    from tests.project_toy.factory import create_toy_models
    from tests.project_toy.fitting import FIT_DEFINITIONS

    project = PROJECT.replace(
        experiments=EXPERIMENTS,
        fits=FIT_DEFINITIONS,
        factory=create_toy_models,
        credibility=CREDIBILITY,
    )
    assert project.load_credibility() is CREDIBILITY
    assert project.load_factory() is create_toy_models
    assert project.load_fit_definitions() == PROJECT.load_fit_definitions()
    assert project.load_experiments() == PROJECT.load_experiments()


# ----------------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------------
def test_the_groups_of_the_experiments() -> None:
    from tests.project_toy.experiments import ToyDecay, ToyDecayHalf, ToyDecaySlow

    groups = PROJECT.load_experiments()
    assert groups == {
        "studies": [ToyDecay],
        "variants": [ToyDecaySlow, ToyDecayHalf],
        "all": [ToyDecay, ToyDecaySlow, ToyDecayHalf],
    }
    assert PROJECT.experiment_classes() == [ToyDecay, ToyDecaySlow, ToyDecayHalf]
    assert PROJECT.experiment_classes(["variants"]) == [ToyDecaySlow, ToyDecayHalf]
    assert PROJECT.experiment_classes(["ToyDecayHalf", "all"]) == [
        ToyDecayHalf,
        ToyDecay,
        ToyDecaySlow,
    ]
    with pytest.raises(KeyError, match="studies"):
        PROJECT.experiment_classes(["other"])


def test_experiments_as_classes_or_a_callable() -> None:
    from tests.project_toy.experiments import ToyDecay, ToyDecaySlow

    def experiments() -> list[type[SimulationExperiment]]:
        return [ToyDecay, ToyDecaySlow]

    for value in [experiments, [ToyDecay, ToyDecaySlow]]:
        project = PROJECT.replace(experiments=value)
        assert project.load_experiments() == {"all": [ToyDecay, ToyDecaySlow]}


def test_two_experiments_of_one_name_are_refused() -> None:
    from tests.project_toy.experiments import ToyDecay

    other = type("ToyDecay", (SimulationExperiment,), {})
    project = PROJECT.replace(experiments={"a": [ToyDecay], "b": [other]})
    with pytest.raises(ValueError, match="two classes named 'ToyDecay'") as info:
        project.experiment_classes(["ToyDecay"])
    assert "tests.project_toy.experiments.ToyDecay" in str(info.value)
    assert f"{__name__}.ToyDecay" in str(info.value)


def test_experiments_which_are_no_experiments() -> None:
    project = PROJECT.replace(experiments=".credibility:CREDIBILITY")
    with pytest.raises(TypeError, match="no SimulationExperiment"):
        project.load_experiments()
    project = PROJECT.replace(experiments=None)
    with pytest.raises(ValueError, match="no simulation experiments"):
        project.load_experiments()


# ----------------------------------------------------------------------------
# variants
# ----------------------------------------------------------------------------
def test_the_variants_are_relative_to_the_root() -> None:
    assert PROJECT.variants == {
        "default": TOY_PATH / "models" / "toy.xml",
        "slow": TOY_PATH / "models" / "toy_slow.xml",
    }
    assert PROJECT.variant_path() == TOY_PATH / "models" / "toy.xml"
    assert PROJECT.variant_path("slow") == TOY_PATH / "models" / "toy_slow.xml"
    with pytest.raises(KeyError, match="slow"):
        PROJECT.variant_path("female")
    with pytest.raises(ValueError, match="no model variants"):
        PROJECT.replace(variants={}).variant_path()


def test_the_model_path_is_the_default_variant() -> None:
    assert PROJECT.model_path == TOY_PATH / "models" / "toy.xml"
    assert str(PROJECT.model_path) == str(TOY_PATH / "models" / "toy.xml")
    with pytest.raises(ValueError, match="no model variants"):
        _ = PROJECT.replace(variants={}).model_path


def test_every_variant_is_a_file_of_its_own() -> None:
    with pytest.raises(ValidationError, match="file of its own"):
        PROJECT.replace(variants={"a": Path("toy.xml"), "b": TOY_PATH / "toy.xml"})


def test_load_model_in_the_engine_core_with_the_settings_of_the_project() -> None:
    from sbmlsim.model.model_core import CoreSBMLModel

    project = PROJECT.replace(simulator=SimulatorSettings(relative_tolerance=1e-8))
    model = project.load_model("slow")
    assert isinstance(model, CoreSBMLModel)
    assert model.loaded_value("k") == 0.1
    assert model.request_settings()["relative_tolerance"] == 1e-8
    assert PROJECT.load_model().loaded_value("k") == 0.2
    with pytest.raises(KeyError):
        PROJECT.load_model("nothing")


def test_load_roadrunner_is_deprecated_at_the_level_of_the_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sbmlsim.model.model_roadrunner as model_roadrunner

    calls: list[tuple[object, object]] = []
    load = model_roadrunner.load_roadrunner

    def recording(source: Any, optimization: Any = None) -> Any:
        calls.append((source, optimization))
        return load(source, optimization)

    monkeypatch.setattr(model_roadrunner, "load_roadrunner", recording)
    project = PROJECT.replace(simulator=SimulatorSettings(jit_optimization="O0"))
    with pytest.warns(DeprecationWarning, match="Project.load_model"):
        r = project.load_roadrunner("slow")
    assert calls == [(PROJECT.variant_path("slow"), JitOptimization.O0)]
    assert r.getValue("k") == pytest.approx(0.1)


# ----------------------------------------------------------------------------
# factory and credibility
# ----------------------------------------------------------------------------
def test_the_factory_directory_is_the_one_of_the_first_variant() -> None:
    assert PROJECT.factory_dir == TOY_PATH / "models"
    assert PROJECT.factory_paths() == [
        TOY_PATH / "models" / "toy.xml",
        TOY_PATH / "models" / "toy_slow.xml",
    ]
    project = PROJECT.replace(factory_dir=Path("build"))
    assert project.factory_dir == TOY_PATH / "build"


def test_the_factory_builds_in_place(tmp_path: Path) -> None:
    project = PROJECT.replace(
        root=tmp_path,
        variants={
            "default": Path("models/toy.xml"),
            "slow": Path("models/toy_slow.xml"),
        },
        factory_dir=None,
    )
    assert project.factory_dir == tmp_path / "models"
    assert project.create_models() == tmp_path / "models"
    for built, path in zip(
        project.factory_paths(), PROJECT.factory_paths(), strict=True
    ):
        assert built.read_bytes() == path.read_bytes()


def test_a_rebuild_has_the_layout_of_the_package(tmp_path: Path) -> None:
    factory_dir = PROJECT.factory_dir
    assert factory_dir is not None
    out = tmp_path / "rebuild"
    built = PROJECT.create_models(out)
    assert built == out / factory_dir.relative_to(PROJECT.root) == out / "models"
    rebuilt = PROJECT.factory_paths(out)
    assert rebuilt == [out / o for o in PROJECT.factory_outputs]
    for new, old in zip(rebuilt, PROJECT.factory_paths(), strict=True):
        assert new.read_bytes() == old.read_bytes()
    assert PROJECT.changed_outputs(out) == []


def test_the_changed_outputs_of_a_rebuild(tmp_path: Path) -> None:
    out = tmp_path / "rebuild"
    PROJECT.create_models(out)
    toy, slow = PROJECT.factory_paths(out)
    # a date of the model history is no change
    text = toy.read_text(encoding="utf-8")
    dated = text.replace(
        "</model>", "</model>\n<!-- <dcterms:created>2026</dcterms:created> -->"
    )
    toy.write_text(dated, encoding="utf-8")
    assert same_sbml(text, dated)
    assert PROJECT.changed_outputs(out) == []
    slow.write_text(
        slow.read_text(encoding="utf-8").replace("0.1", "0.3"), encoding="utf-8"
    )
    assert PROJECT.changed_outputs(out) == [Path("models/toy_slow.xml")]
    toy.unlink()
    assert PROJECT.changed_outputs(out) == [
        Path("models/toy.xml"),
        Path("models/toy_slow.xml"),
    ]


ANTIMONY = """model toy
  k = {k}
  model created "{date}"
  model modified "{date}"
end
"""


def test_a_rebuild_ignores_the_dates_of_the_antimony(tmp_path: Path) -> None:
    """A factory writes the dates of its run into the antimony of a model."""
    k = {"value": 0.2}

    def factory(directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "toy.ant").write_text(
            ANTIMONY.format(k=k["value"], date="2026-11-06T20:00:00Z"),
            encoding="utf-8",
        )

    root = tmp_path / "package"
    (root / "models").mkdir(parents=True)
    (root / "models" / "toy.ant").write_text(
        ANTIMONY.format(k=0.2, date="2026-10-17T19:35:15Z"), encoding="utf-8"
    )
    assert same_antimony(
        ANTIMONY.format(k=0.2, date="a"), ANTIMONY.format(k=0.2, date="b")
    )
    for outputs in ([Path("models/toy.ant")], []):
        project = Project(
            name="toy",
            root=root,
            factory=factory,
            factory_dir=Path("models"),
            factory_outputs=outputs,
        )
        k["value"] = 0.2
        out = tmp_path / f"same{len(outputs)}"
        project.create_models(out)
        assert project.compared_outputs(out) == [Path("models/toy.ant")]
        assert project.changed_outputs(out) == []
        k["value"] = 0.3
        out = tmp_path / f"changed{len(outputs)}"
        project.create_models(out)
        assert project.changed_outputs(out) == [Path("models/toy.ant")]


def _leftover_factory(directory: Path) -> None:
    """Write a model, an archive and a note, each with the content of this run."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "toy.ant").write_text(
        ANTIMONY.format(k=0.2, date="2026-11-29T10:00:00Z"), encoding="utf-8"
    )
    (directory / "toy.omex").write_bytes(b"archive of the rebuild")
    (directory / "notes.txt").write_text("notes of the rebuild", encoding="utf-8")


def _leftover_package(root: Path) -> Project:
    """A package with its model and an archive and a note of an earlier run."""
    (root / "models").mkdir(parents=True)
    (root / "models" / "toy.ant").write_text(
        ANTIMONY.format(k=0.2, date="2026-10-17T19:35:15Z"), encoding="utf-8"
    )
    (root / "models" / "toy.omex").write_bytes(b"archive of an earlier run")
    (root / "models" / "notes.txt").write_text(
        "notes of an earlier run", encoding="utf-8"
    )
    (root / ".gitignore").write_text("*.omex\n", encoding="utf-8")
    return Project(
        name="toy", root=root, factory=_leftover_factory, factory_dir=Path("models")
    )


def _git(root: Path, *arguments: str) -> None:
    """Run git in a directory, not in a repository the environment names."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(
        ["git", "-C", str(root), *arguments], check=True, capture_output=True, env=env
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_rebuild_compares_only_the_tracked_files(tmp_path: Path) -> None:
    """An ignored or untracked leftover of an earlier run is no output of the package.

    The archive of a factory is ignored by git and its leftover of an earlier
    run differs from the one of every rebuild, as does a file a sparse checkout
    leaves out.
    """
    root = tmp_path / "package"
    project = _leftover_package(root)
    _git(root, "init", "-q")
    _git(root, "add", ".gitignore", "models/toy.ant", "models/notes.txt")
    # a file a sparse checkout leaves out of the work tree is not compared
    _git(root, "update-index", "--skip-worktree", "models/notes.txt")
    out = tmp_path / "rebuild"
    project.create_models(out)
    assert project.compared_outputs(out) == [Path("models/toy.ant")]
    assert project.changed_outputs(out) == []
    # a tracked output the package lost differs
    (root / "models" / "toy.ant").unlink()
    assert project.compared_outputs(out) == [Path("models/toy.ant")]
    assert project.changed_outputs(out) == [Path("models/toy.ant")]


def test_a_rebuild_outside_of_git_compares_the_files_of_the_package(
    tmp_path: Path,
) -> None:
    """A package outside of a checkout (installed, exported) tracks what it has."""
    project = _leftover_package(tmp_path / "package")
    out = tmp_path / "rebuild"
    project.create_models(out)
    assert project.compared_outputs(out) == [
        Path("models/notes.txt"),
        Path("models/toy.ant"),
        Path("models/toy.omex"),
    ]
    assert project.changed_outputs(out) == [
        Path("models/notes.txt"),
        Path("models/toy.omex"),
    ]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_rebuild_names_the_tracked_files_the_factory_did_not_write(
    tmp_path: Path,
) -> None:
    """A tracked file the factory no longer writes is named, an ignored one is not."""
    root = tmp_path / "package"
    project = _leftover_package(root)
    (root / "models" / "old.ant").write_text(
        "model of an earlier code\n", encoding="utf-8"
    )
    (root / "models" / "untracked.txt").write_text("never added\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", ".gitignore", "models/toy.ant", "models/old.ant")
    out = tmp_path / "rebuild"
    project.create_models(out)
    assert project.unwritten_outputs(out) == [Path("models/old.ant")]
    # declared outputs name what is compared, a missing one differs instead
    declared = project.replace(factory_outputs=[Path("models/toy.ant")])
    assert declared.unwritten_outputs(out) == []


def test_a_rebuild_outside_of_git_names_the_files_the_factory_did_not_write(
    tmp_path: Path,
) -> None:
    """A package outside of a checkout names every file it has which was not written."""
    root = tmp_path / "package"
    project = _leftover_package(root)
    out = tmp_path / "rebuild"
    project.create_models(out)
    assert project.unwritten_outputs(out) == []
    (root / "models" / "old.ant").write_text(
        "model of an earlier code\n", encoding="utf-8"
    )
    assert project.unwritten_outputs(out) == [Path("models/old.ant")]


def test_the_factory_directory_is_inside_the_root(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="outside of the root"):
        PROJECT.replace(factory_dir=tmp_path)
    project = PROJECT.replace(variants={}, factory_dir=None)
    assert project.factory_dir is None
    with pytest.raises(ValueError, match="factory_dir"):
        project.create_models()


@pytest.mark.parametrize("output", [TOY_PATH / "toy.xml", Path("../toy.xml")])
def test_the_outputs_of_the_factory_are_inside_the_root(output: Path) -> None:
    with pytest.raises(ValidationError, match="relative to the root"):
        PROJECT.replace(factory_outputs=[output])


def test_a_factory_which_is_missing_or_no_function() -> None:
    with pytest.raises(ValueError, match="no factory"):
        PROJECT.replace(factory=None).load_factory()
    with pytest.raises(TypeError, match="not a function"):
        PROJECT.replace(factory="tests.project_toy:TOY_PATH").load_factory()


def test_the_actions_of_a_project() -> None:
    from tests.project_toy.actions import nothing, write_rates

    assert PROJECT.action("nothing") == ProjectAction(function=".actions:nothing")
    assert PROJECT.load_action("rates") is write_rates
    assert PROJECT.load_action("nothing") is nothing
    project = PROJECT.replace(actions={"direct": write_rates})
    assert project.action("direct").function is write_rates
    with pytest.raises(KeyError, match=r"no action 'other'.*\['direct'\]"):
        project.action("other")
    with pytest.raises(TypeError, match="not a function"):
        PROJECT.replace(actions={"x": "tests.project_toy:TOY_PATH"}).load_action("x")


@pytest.mark.parametrize(
    ("actions", "message"),
    [
        ({" ": ".actions:nothing"}, "needs a name"),
        ({"x": "no reference"}, "module:attribute"),
        ({"x": {"function": ".actions:nothing", "other": 1}}, "Extra inputs"),
    ],
)
def test_invalid_actions(actions: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        PROJECT.replace(actions=actions)


def test_a_relative_action_needs_a_package() -> None:
    with pytest.raises(ValidationError, match="needs the package"):
        Project(name="x", root=TOY_PATH, actions={"x": ".actions:nothing"})


def test_a_project_without_credibility() -> None:
    with pytest.raises(ValueError, match="no credibility"):
        PROJECT.replace(credibility=None).load_credibility()


# ----------------------------------------------------------------------------
# settings
# ----------------------------------------------------------------------------
def test_the_simulator_has_the_tolerances() -> None:
    settings = SimulatorSettings(
        absolute_tolerance=1e-8,
        relative_tolerance=1e-7,
        jit_optimization="O1",
        integrator={"variable_step_size": False},
    )
    assert settings.jit_optimization is JitOptimization.O1
    simulator = settings.simulator(n_workers=2)
    assert simulator.n_workers == 2
    assert simulator.integrator_settings["absolute_tolerance"] == 1e-8
    assert simulator.integrator_settings["relative_tolerance"] == 1e-7
    assert simulator.integrator_settings["variable_step_size"] is False
    assert SimulatorSettings().simulator(1).integrator_settings[
        "relative_tolerance"
    ] == (1e-10)


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"jit_optimization": "O9"}, "jit_optimization"),
        (
            {"absolute_tolerance": 1e-8, "integrator": {"absolute_tolerance": 1e-9}},
            "twice",
        ),
        ({"integrator": {"jit_optimization": "O0"}}, "no settings of the integrator"),
        ({"integrator": {"n_workers": 2}}, "no settings of the integrator"),
    ],
)
def test_the_simulator_settings_refuse(fields: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        SimulatorSettings(**fields)


def test_the_figure_outputs() -> None:
    assert FigureOutputs().formats == ("svg",)
    assert FigureOutputs(formats=["SVG", "Png"]).formats == ("svg", "png")
    with pytest.raises(TypeError, match="not 'svg'"):
        FigureOutputs(formats="svg")
    with pytest.raises(ValidationError, match="figure format"):
        FigureOutputs(formats=())
    with pytest.raises(ValidationError, match="html is gone"):
        FigureOutputs(formats=("svg", "html"))
    with pytest.raises(ValidationError, match="no field 'rc'"):
        FigureOutputs(savefig_dpi=17, rc={"font.size": 9})
    assert FigureOutputs(savefig_dpi=17).savefig_dpi == 17
    assert PROJECT.figures.formats == ("svg", "png")


def test_the_checks() -> None:
    reasons = {"ToyUnregistered": "a test"}
    checks = CheckSettings(not_registered=reasons, battery={"steady_state": "slow"})
    reasons["other"] = "changed"
    assert dict(checks.not_registered) == {"ToyUnregistered": "a test"}
    assert CheckSettings() == CheckSettings(not_registered={})
    assert PROJECT.checks.not_registered == {"ToyUnregistered": "a test"}
    refused: list[dict[str, Any]] = [
        {"one_at_a_time": " "},
        {"battery": {"steady_state": ""}},
    ]
    for fields in refused:
        with pytest.raises(ValidationError, match="reason"):
            CheckSettings(**fields)


def test_a_project_without_a_release() -> None:
    assert Project(name="p", root=TOY_PATH).release is None


# ----------------------------------------------------------------------------
# fits
# ----------------------------------------------------------------------------
def test_the_fits_get_the_level_of_the_project() -> None:
    from tests.project_toy.fitting import FIT_DEFINITIONS

    without = PROJECT.replace(simulator=SimulatorSettings())
    assert without.fit("DECAY") is FIT_DEFINITIONS["DECAY"]
    project = PROJECT.replace(simulator=SimulatorSettings(jit_optimization="O0"))
    definition = project.fit("DECAY")
    assert definition.jit_optimization is JitOptimization.O0
    assert definition.parameters is FIT_DEFINITIONS["DECAY"].parameters
    assert definition.problem("p").jit_optimization is JitOptimization.O0
    own = dataclasses.replace(FIT_DEFINITIONS["DECAY"], jit_optimization="O3")
    leveled = project.replace(fits={"DECAY": own})
    assert leveled.fit("DECAY").jit_optimization is JitOptimization.O3


def test_a_fit_definition_checks_its_level() -> None:
    from tests.project_toy.fitting import FIT_DEFINITIONS

    definition = FIT_DEFINITIONS["DECAY"]
    assert definition.jit_optimization is None
    with pytest.raises(ValueError, match="optimization level"):
        dataclasses.replace(definition, jit_optimization="O9")


def test_fits_which_are_no_fit_definitions() -> None:
    project = PROJECT.replace(fits=".credibility:CREDIBILITY")
    with pytest.raises(TypeError, match="no fit definitions"):
        project.load_fit_definitions()


def test_the_adopted_fits_are_in_the_fits_dir(tmp_path: Path) -> None:
    assert PROJECT.fits_dir == TOY_PATH / "fits"
    assert PROJECT.adopted_file == TOY_PATH / "fits" / ADOPTED_FILE
    project = PROJECT.replace(fits_dir=tmp_path)
    assert project.adopted_fits() == {}
    write_adopted(tmp_path / ADOPTED_FILE, {"DECAY": FIT})
    assert project.adopted_fits() == {"DECAY": FIT}
    other = project.replace(adopted=Path("adopted.json"))
    assert other.adopted_file == TOY_PATH / "adopted.json"
    assert project.replace(fits_dir=None).adopted_file is None


def test_the_record_of_an_adopted_fit(tmp_path: Path) -> None:
    project = PROJECT.replace(fits_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="parameters"):
        project.adopted_record(FIT)
    (tmp_path / FIT).mkdir()
    (tmp_path / FIT / "parameters.json").write_text("{}", encoding="utf-8")
    assert project.adopted_record(FIT) == tmp_path / FIT
    with pytest.raises(ValueError, match="no fit subset"):
        project.adopted_record("PK_20261106_120000__abcde")
    with pytest.raises(ValueError, match="not the id of a fit"):
        project.adopted_record("../DECAY_20261106_120000__abcde")
    with pytest.raises(ValueError, match="fits_dir"):
        project.replace(fits_dir=None).adopted_record(FIT)


def test_the_subset_of_a_fit_id() -> None:
    assert fit_subset(FIT) == "DECAY"
    assert fit_subset("PK_X_20261106_120000__abcde") == "PK_X"
    for bad in ["DECAY", "DECAY_2026_120000__abcde", "a/b_20261106_120000__abcde"]:
        with pytest.raises(ValueError, match="not the id of a fit"):
            fit_subset(bad)


# ----------------------------------------------------------------------------
# runs
# ----------------------------------------------------------------------------
def test_the_analyses_of_the_toy() -> None:
    pairs = [(a["kind"], a["name"]) for a in PROJECT.analyses()]
    assert pairs == [
        ("simulate", "all"),
        *[
            (kind, "DECAY")
            for kind in ["fit", "identifiability", "fisher", "report", "petab"]
        ],
        ("scan", "decay"),
        ("sensitivity", "decay"),
        ("action", "rates"),
        ("action", "nothing"),
        ("factory", "models"),
    ]
    descriptions = {a["name"]: a["description"] for a in PROJECT.analyses()}
    assert descriptions["rates"] == "the table of the rates of the variants"
    assert descriptions["nothing"] == "the action 'nothing'"


def test_the_analyses_with_the_experiments() -> None:
    entries = PROJECT.analyses(experiments=True)
    simulate = {a["name"]: a["description"] for a in entries if a["kind"] == "simulate"}
    assert list(simulate) == [
        "all",
        "studies",
        "variants",
        "ToyDecay",
        "ToyDecaySlow",
        "ToyDecayHalf",
    ]
    assert (
        simulate["variants"] == "the group of experiments: ToyDecaySlow, ToyDecayHalf"
    )
    assert simulate["ToyDecaySlow"] == "The decay of the slow variant of the model."


def test_run_experiments_writes_into_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    results = PROJECT.run_experiments(
        ["studies"], "results", n_workers=1, progress=False
    )
    assert [r.experiment.sid for r in results] == ["ToyDecay"]
    assert not any(r.failed for r in results)
    figures = {p.name for p in (tmp_path / "results").rglob("*_fig_decay.*")}
    assert figures == {
        "ToyDecay_fig_decay.svg",
        "ToyDecay_fig_decay.png",
        "ToyDecay_fig_decay.json",
    }
    # the static images have the resolution of the project, 30 dpi, and not
    # the 72 dpi of the figure settings
    png = tmp_path / "results" / "ToyDecay" / "ToyDecay_fig_decay.png"
    with Image.open(png) as image:
        assert image.size[0] < 7 * 40
    assert not (TOY_PATH / "results").exists()


def test_run_experiments_with_classes_and_formats(tmp_path: Path) -> None:
    from tests.project_toy.experiments import ToyDecaySlow

    results = PROJECT.run_experiments(
        ToyDecaySlow, tmp_path, n_workers=1, progress=False, figure_formats=["SVG"]
    )
    assert [r.experiment.sid for r in results] == ["ToyDecaySlow"]
    assert {p.suffix for p in tmp_path.rglob("*_fig_decay.*")} == {".svg", ".json"}
    with pytest.raises(TypeError, match="names of groups"):
        PROJECT.run_experiments(["ToyDecay", ToyDecaySlow], tmp_path)  # ty: ignore[invalid-argument-type]


def test_run_experiments_raises_after_the_report(tmp_path: Path) -> None:
    from tests.project_toy.experiments import ToyDecay

    class ToyBroken(ToyDecay):
        variant = "missing"

    with pytest.raises(ExperimentRunError):
        PROJECT.run_experiments([ToyBroken], tmp_path, n_workers=1, progress=False)
    assert (tmp_path / "index.html").exists()


def test_the_figure_outputs_reach_the_workers_of_a_pool(tmp_path: Path) -> None:
    results = PROJECT.run_experiments(None, tmp_path, n_workers=2, progress=False)
    assert len(results) == 3
    pngs = sorted(tmp_path.rglob("*_fig_decay.png"))
    assert len(pngs) == 3
    for png in pngs:
        with Image.open(png) as image:
            assert image.size[0] < 7 * 40, png


def test_the_experiments_run_in_a_pool_with_serial_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`n_workers=None, scan_workers=1`: a pool of experiments, a serial simulator."""
    from sbmlsim import cgroup
    from sbmlsim.experiment import runner

    seen: list[tuple[int | None, runner._Spread]] = []
    workers = runner.ExperimentRunner._workers

    def recording(
        self: runner.ExperimentRunner, n_workers: int | None, *args: Any
    ) -> runner._Spread:
        chosen = workers(self, n_workers, *args)
        assert self.simulator is not None
        seen.append((self.simulator.n_workers, chosen))
        return chosen

    # a worker per experiment of two CPUs
    monkeypatch.setattr(runner, "EXPERIMENTS_PER_WORKER", 1)
    monkeypatch.setattr(cgroup, "available_cpus", lambda: 2)
    monkeypatch.setattr(runner.ExperimentRunner, "_workers", recording)
    results = PROJECT.run_experiments(
        None, tmp_path, n_workers=None, scan_workers=1, progress=False
    )
    assert len(results) == 3
    assert not any(result.failed for result in results)
    assert seen == [(1, runner._Spread(2))]


def test_the_scans_take_the_workers_of_the_run_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sbmlsim import cgroup
    from sbmlsim.engine import Engine
    from sbmlsim.experiment import runner

    given: dict[str, Any] = {}

    def run_experiments(experiments: list[Any], **kwargs: Any) -> list[Any]:
        given.update(kwargs)
        return []

    monkeypatch.setattr(runner, "run_experiments", run_experiments)
    PROJECT.run_experiments(None, tmp_path, n_workers=3)
    # the engine core runs a scan on threads: every CPU, which a process of
    # the run shares with the busy others
    threads = PROJECT.simulator.engine is Engine.CORE
    assert (given["n_workers"], given["simulator"].n_workers) == (
        3,
        cgroup.available_cpus() if threads else 3,
    )
    PROJECT.run_experiments(None, tmp_path, n_workers=None, scan_workers=1)
    assert (given["n_workers"], given["simulator"].n_workers) == (None, 1)


def test_run_experiments_compiles_at_the_level_of_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sbmlsim.experiment import runner

    levels: list[JitOptimization | None] = []

    class Recording(runner.ExperimentRunner):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            levels.append(self.jit_optimization)
            levels.extend(
                getattr(model, "jit_optimization", None)
                for model in self.models.values()
            )

    monkeypatch.setattr(runner, "ExperimentRunner", Recording)
    # the level is a setting of roadrunner, so the project of the test is the
    # one of that engine and not the default engine of the package (#607)
    PROJECT_ROADRUNNER.run_experiments(
        ["studies"], tmp_path, n_workers=1, progress=False
    )
    assert levels == [JitOptimization.O0, JitOptimization.O0]


def test_a_scan_compiles_at_the_level_of_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sbmlsim import run
    from sbmlsim.model import model_sbml
    from sbmlsim.result import ScanResult

    loaded: list[Any] = []
    load_model = model_sbml.load_model

    def recording(*args: Any, **kwargs: Any) -> Any:
        model = load_model(*args, **kwargs)
        level = getattr(model, "jit_optimization", None)
        loaded.append((kwargs.get("jit_optimization"), level))
        return model

    monkeypatch.setattr(model_sbml, "load_model", recording)
    # the level is a setting of roadrunner, see above
    spec = {"project": "tests.project_toy:PROJECT_ROADRUNNER", "analysis": "decay"}
    run.execute("scan", spec, tmp_path / "out", workers=1)
    assert loaded == [(JitOptimization.O0, JitOptimization.O0)]
    result = ScanResult.from_netcdf(tmp_path / "out" / "result.nc")
    assert result.dims == ("rate",)


def test_the_simulate_kind_runs_a_subclass_which_overrides_run_experiments(
    tmp_path: Path,
) -> None:
    from sbmlsim import run

    summary = run.execute(
        "simulate",
        {"project": "tests.project_toy.legacy:LEGACY", "experiments": ["ToyDecay"]},
        tmp_path / "out",
    )
    assert summary == {"experiments": 1, "failed": 0}


def test_a_rebuild_ignores_the_sha256_of_the_sbml_in_the_app(tmp_path: Path) -> None:
    """The dates of the model history change the sha256 an app names, nothing else."""
    page = '<script>{"run":{"model_sha256":"%s","x":[0,1]}}</script>'
    one, other = "a" * 64, "b" * 64
    assert same_app(page % one, page % other)
    assert not same_app(page % one, (page % other).replace("[0,1]", "[0,2]"))
    root = tmp_path / "package"
    (root / "models").mkdir(parents=True)
    (root / "models" / "toy_app.html").write_text(page % one, encoding="utf-8")
    rebuild = tmp_path / "out" / "models"
    rebuild.mkdir(parents=True)
    (rebuild / "toy_app.html").write_text(page % other, encoding="utf-8")
    assert _same_output(rebuild / "toy_app.html", root / "models" / "toy_app.html")
    # another file of the same content is compared by its bytes
    (rebuild / "toy.html").write_text(page % other, encoding="utf-8")
    (root / "models" / "toy.html").write_text(page % one, encoding="utf-8")
    assert not _same_output(rebuild / "toy.html", root / "models" / "toy.html")
