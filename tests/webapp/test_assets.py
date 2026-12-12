"""The web assets a project writes with its factory, and the app of one SBML file."""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self, override

import libsbml
import pytest
from pydantic import model_validator

from sbmlsim.fit.error_model import ErrorGroup
from sbmlsim.fit.objects import FitParameter, NoiseFitParameter
from sbmlsim.fit.records import AdoptedRecords
from sbmlsim.licenses import License
from sbmlsim.panel import (
    MAX_CURVES,
    App,
    AppPage,
    Knob,
    Panel,
    PanelCurve,
    PanelPopulation,
    PanelScalar,
    PanelScanAxis,
    PanelSimulation,
    PanelUncertainty,
    PopulationPanel,
    ScalarBoxPlot,
)
from sbmlsim.population import LogNormal
from sbmlsim.project import ADOPTED_FILE, Project, write_adopted
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.webapp.__main__ import main
from sbmlsim.webapp.assets import (
    DEFAULT_PANEL,
    _rooted,
    app_project,
    default_panel,
)
from sbmlsim.webapp.page import build_app

pytest.importorskip("sbmlsim_core")

from tests.project_toy import PROJECT as TOY
from tests.project_toy.records import toy_model_file


def _bundle(path: Path) -> dict[str, Any]:
    """Get the bundle an app embeds."""
    text = path.read_text(encoding="utf-8")
    start = text.index('id="sbmlsim-bundle">') + len('id="sbmlsim-bundle">')
    return json.loads(text[start : text.index("</script>", start)])


def _bundle_panels(path: Path) -> list[str]:
    bundle = _bundle(path)
    return list(bundle["answers"][bundle["variant"]]["panels"])


def test_the_default_panel_shows_the_species_of_a_model() -> None:
    panel = default_panel(REPRESSILATOR_SBML)
    assert panel.id == DEFAULT_PANEL
    assert 0 < len(panel.curves) <= MAX_CURVES
    doc = libsbml.readSBMLFromFile(str(REPRESSILATOR_SBML))
    expected = []
    for species in doc.getModel().getListOfSpecies():
        sid = species.getId()
        expected.append(sid if species.getHasOnlySubstanceUnits() else f"[{sid}]")
    assert [curve.id for curve in panel.curves] == expected[:MAX_CURVES]


def test_a_model_without_panels_gets_an_app_of_its_species(tmp_path: Path) -> None:
    project = app_project(REPRESSILATOR_SBML)
    assert list(project.load_panels()) == [DEFAULT_PANEL]
    assert list(build_app(project).sbml) == ["model"]


def test_the_command_line_writes_the_app_of_an_sbml_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sbml = tmp_path / "model.xml"
    shutil.copy(REPRESSILATOR_SBML, sbml)
    assert main([str(sbml), "-o", str(tmp_path / "out")]) == 0
    app = tmp_path / "out" / "model_app.html"
    assert capsys.readouterr().out.strip() == str(app)
    assert _bundle_panels(app) == [DEFAULT_PANEL]
    assert (
        '<sbmlsim-panel endpoint="local:model" model="model" panel="species" auto>'
        in (app.read_text(encoding="utf-8"))
    )


def test_the_command_line_refuses_a_file_which_is_no_model(tmp_path: Path) -> None:
    empty = tmp_path / "empty.xml"
    empty.write_text("<sbml/>", encoding="utf-8")
    assert main([str(empty)]) == 4


@pytest.fixture
def toy(tmp_path: Path):
    """The toy project in a copy of its package, so its factory writes into the copy."""
    assert TOY.factory_dir is not None
    root = tmp_path / "project_toy"
    shutil.copytree(TOY.root, root)
    variants = {
        name: root / path.relative_to(TOY.root) for name, path in TOY.variants.items()
    }
    return TOY.replace(
        root=root,
        variants=variants,
        factory_dir=root / TOY.factory_dir.relative_to(TOY.root),
    )


def test_the_factory_writes_the_compiled_variants_and_the_app(toy) -> None:
    directory = toy.create_models()
    for path in toy.variants.values():
        compiled = directory / "wasm" / path.stem
        assert (compiled / "model.wasm").read_bytes()[:4] == b"\0asm"
        assert (
            json.loads((compiled / "model.json").read_text(encoding="utf-8"))[
                "contract"
            ]
            == "model/2"
        )
    assert (directory / f"{toy.name}_app.html").exists()


def test_a_rebuild_writes_the_assets_of_the_models_it_built(
    toy, tmp_path: Path
) -> None:
    first = toy.create_models(tmp_path / "first")
    second = toy.create_models(tmp_path / "second")
    names = sorted(
        p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file()
    )
    assert names == sorted(
        p.relative_to(second).as_posix() for p in second.rglob("*") if p.is_file()
    )
    assert f"{toy.name}_app.html" in names
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    # the package is not written by a rebuild
    assert not (toy.factory_dir / f"{toy.name}_app.html").exists()


def test_a_project_without_the_web_app_writes_no_assets(toy) -> None:
    directory = toy.replace(web_app=False).create_models()
    assert not (directory / "wasm").exists()
    assert not (directory / f"{toy.name}_app.html").exists()


RULES = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="rules" name="rules only">
    <listOfParameters>
      <parameter id="a" name="the assigned" value="0" constant="false"/>
      <parameter id="x" name="the integrated" value="1" constant="false"/>
      <parameter id="k" value="0.1" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <assignmentRule variable="a">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><cn>2</cn><ci>x</ci></apply>
        </math>
      </assignmentRule>
      <rateRule variable="x">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><apply><minus/><ci>k</ci></apply><ci>x</ci></apply>
        </math>
      </rateRule>
    </listOfRules>
  </model>
</sbml>
"""


def test_a_model_without_species_shows_the_variables_of_its_rules(
    tmp_path: Path,
) -> None:
    sbml = tmp_path / "rules.xml"
    sbml.write_text(RULES, encoding="utf-8")
    panel = default_panel(sbml)
    assert [(curve.id, curve.label) for curve in panel.curves] == [
        ("x", "the integrated"),
        ("a", "the assigned"),
    ]
    assert panel.title == "rules only"


def test_a_model_without_species_and_rules_has_no_default_panel(
    tmp_path: Path,
) -> None:
    sbml = tmp_path / "constant.xml"
    sbml.write_text(
        RULES.split("<listOfRules>")[0] + "  </model>\n</sbml>\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="neither species nor rules"):
        default_panel(sbml)


def test_a_framework_gives_the_default_panels_of_its_models(tmp_path: Path) -> None:
    from sbmlsim.panel import Panel, PanelCurve, PanelSimulation
    from sbmlsim.project import Project
    from sbmlsim.webapp.assets import _with_default_panels

    class Framework(Project):
        def default_panels(self, sbml: Path) -> dict[str, Panel]:
            return {
                "framework": Panel(
                    id="framework",
                    title=sbml.stem,
                    curves=(PanelCurve(id="PX", label="X"),),
                    simulation=PanelSimulation(end=10),
                )
            }

    sbml = tmp_path / "model.xml"
    shutil.copy(REPRESSILATOR_SBML, sbml)
    project = Framework(name="model", root=tmp_path, variants={"model": sbml})
    shown = _with_default_panels(project, project)
    assert list(shown.load_panels()) == ["framework"]
    assert shown.load_panels()["framework"].title == "model"


def test_a_framework_gives_the_default_app_of_its_models(tmp_path: Path) -> None:
    from sbmlsim.panel import App, AppPage, Panel, PanelCurve, PanelSimulation
    from sbmlsim.project import Project
    from sbmlsim.webapp.assets import _with_default_panels

    class Framework(Project):
        def default_app(self, sbml: Path) -> tuple[dict[str, Panel], App | None]:
            panel = Panel(
                id="readout",
                title="readout",
                curves=(PanelCurve(id="PX", label="X"),),
                simulation=PanelSimulation(end=10),
            )
            page = AppPage(id="main", title="Main", panels=("readout",), size="small")
            return {"readout": panel}, App(title="Framework", pages=(page,))

    sbml = tmp_path / "model.xml"
    shutil.copy(REPRESSILATOR_SBML, sbml)
    project = Framework(name="model", root=tmp_path, variants={"model": sbml})
    shown = _with_default_panels(project, project)
    app = shown.load_app()
    assert app is not None
    assert app.pages[0].size == "small"
    assert list(shown.load_panels()) == ["readout"]


def test_a_framework_gives_the_panels_of_a_variant(tmp_path: Path) -> None:
    from sbmlsim.panel import App, AppPage, Panel, PanelCurve, PanelSimulation
    from sbmlsim.project import Project
    from sbmlsim.webapp.assets import _with_default_panels

    def panel(title: str) -> Panel:
        return Panel(
            id="readout",
            title=title,
            curves=(PanelCurve(id="PX", label="X"),),
            simulation=PanelSimulation(end=10),
        )

    class Framework(Project):
        def default_app(self, sbml: Path) -> tuple[dict[str, Panel], App | None]:
            page = AppPage(id="main", title="Main", panels=("readout",))
            return {"readout": panel("male")}, App(title="Framework", pages=(page,))

        def default_variant_panels(
            self, panels: Mapping[str, Panel], variants: Mapping[str, Path]
        ) -> dict[str, dict[str, Panel]]:
            assert list(variants) == ["male", "female"]
            return {"female": {"readout": panel("female")}}

    male, female = tmp_path / "male.xml", tmp_path / "female.xml"
    shutil.copy(REPRESSILATOR_SBML, male)
    shutil.copy(REPRESSILATOR_SBML, female)
    project = Framework(
        name="model", root=tmp_path, variants={"male": male, "female": female}
    )
    shown = _with_default_panels(project, project)
    assert shown.load_panels()["readout"].title == "male"
    assert shown.load_variant_panels()["female"]["readout"].title == "female"
    assert shown.panels_of("female")["readout"].title == "female"


def _copy_repressilator(directory: Path) -> None:
    """The factory of the projects of the data license, the repressilator."""
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPRESSILATOR_SBML, directory / "model.xml")


def _licensed(
    cls: type[Project], tmp_path: Path, data_license: License | None
) -> Project:
    """A project of the class whose release states a data license."""
    import dataclasses

    assert TOY.release is not None
    models = tmp_path / "models"
    _copy_repressilator(models)
    return cls(
        name="model",
        root=tmp_path,
        variants={"model": models / "model.xml"},
        factory=_copy_repressilator,
        factory_dir=models,
        release=dataclasses.replace(TOY.release, data_license=data_license),
    )


def _readout(sbml: Path) -> dict:
    from sbmlsim.panel import Panel, PanelCurve, PanelSimulation

    panel = Panel(
        id="readout",
        title="readout",
        curves=(PanelCurve(id="PX", label="X"),),
        simulation=PanelSimulation(end=10),
    )
    return {"readout": panel}


def test_the_factory_refuses_a_default_app_without_the_data_license(
    tmp_path: Path,
) -> None:
    """The app of `default_app` names the license of the data of the release."""
    from sbmlsim.panel import App, AppPage

    class Framework(Project):
        def default_app(self, sbml: Path) -> tuple[dict[str, Panel], App | None]:
            page = AppPage(id="main", title="Main", panels=("readout",))
            app = App(title="Framework", pages=(page,), licenses=("CC BY-SA 4.0",))
            return _readout(sbml), app

    project = _licensed(Framework, tmp_path, License.CC_BY_4_0)
    with pytest.raises(ValueError, match=r"'Data: CC BY 4\.0' to `licenses`"):
        project.create_models()
    assert not (tmp_path / "models" / "model_app.html").exists()
    # a release without a data license takes the app
    _licensed(Framework, tmp_path / "none", None).create_models()


def test_the_factory_takes_a_default_app_of_the_licenses_of_the_release(
    tmp_path: Path,
) -> None:
    """An app of `default_app_licenses` and the default without an app."""
    from sbmlsim.panel import App, AppPage

    class Framework(Project):
        def default_app(self, sbml: Path) -> tuple[dict[str, Panel], App | None]:
            page = AppPage(id="main", title="Main", panels=("readout",))
            app = App(
                title="Framework", pages=(page,), licenses=self.default_app_licenses()
            )
            return _readout(sbml), app

    framework = _licensed(Framework, tmp_path / "framework", License.CC_BY_4_0)
    assert framework.default_app_licenses() == (
        "Source Code: MIT",
        "Documentation: CC BY-SA 4.0",
        "Models: CC BY-SA 4.0",
        "Data: CC BY 4.0",
    )
    directory = framework.create_models()
    assert (directory / "model_app.html").is_file()
    # the default of sbmlsim, panels without an app
    project = _licensed(Project, tmp_path / "default", License.CC_BY_4_0)
    directory = project.create_models()
    assert (directory / "model_app.html").is_file()
    assert Project(name="x", root=tmp_path).default_app_licenses() == ()


#: the adopted fit of the decay of the toy whose error model estimated the
#: log noise of the observations of A
NOISE_FIT = "DECAY_20261212_120000__noise"
#: the fitted SD of the logarithm of the observations of A
NOISE_S = 0.25


def _write_noise_fit(fits_dir: Path) -> None:
    """Write the record of an adopted fit of the likelihood with an error model.

    The record has what an adopted fit of `run_optimization` with the log
    error model of the observations of A gives (the parameters, the problem
    with its error group and the profiles), and the file of the adopted fits
    names it.
    """
    record = fits_dir / NOISE_FIT
    record.mkdir(parents=True)
    values = {"k": 0.2, "sigma_s__A": NOISE_S}
    parameters = [
        FitParameter(
            pid="k", start_value=0.5, lower_bound=0.01, upper_bound=1.0, unit="1/min"
        ),
        NoiseFitParameter(
            group="A",
            role="s",
            start_value=0.1,
            lower_bound=0.01,
            upper_bound=1.0,
            unit="dimensionless",
        ),
    ]
    group = ErrorGroup(
        group="A", name="A", kind="log", observables=(("ToyDecay", "[A]"),)
    )
    files = {
        "parameters.json": {
            "sets": [
                {
                    "values": values,
                    "units": {"k": "1/min", "sigma_s__A": "dimensionless"},
                    "cost": 1.0,
                }
            ]
        },
        "optimization_result.json": {
            "parameters": [p.to_dict() for p in parameters],
            "settings": {"parameter_scale": "LOG10"},
            "error_groups": [group.to_dict()],
        },
        "identifiability.json": {
            "profiles": {
                "k": {
                    "ci_lower": 0.15,
                    "ci_upper": 0.25,
                    "identifiability": "identifiable",
                },
                "sigma_s__A": {
                    "ci_lower": 0.2,
                    "ci_upper": 0.3,
                    "identifiability": "identifiable",
                },
            },
            "settings": {"alpha": 0.95, "degrees_of_freedom": 1},
        },
    }
    for name, content in files.items():
        (record / name).write_text(json.dumps(content), encoding="utf-8")
    write_adopted(fits_dir / ADOPTED_FILE, {"DECAY": NOISE_FIT})


#: the panel of the decay of A with a band of the draws of the fitted rate
NOISE_PANEL = Panel(
    id="decay",
    title="Decay of A",
    curves=(PanelCurve(id="[A]", label="A"),),
    simulation=PanelSimulation(
        end=10.0, uncertainty=PanelUncertainty(draws=2, max_draws=4, seed=0)
    ),
)
#: a population of the toy, whose volume is drawn
POPULATION = PopulationPanel(
    id="patients",
    title="Patients of a drawn volume",
    knobs=(Knob(id="rate", label="rate", target="k", min=0.1, max=0.4, default=0.2),),
    simulation=PanelSimulation(end=10.0, output="times", times=(0.0, 1.0, 5.0)),
    population=PanelPopulation(
        n=4,
        seed=3,
        draws=(LogNormal(name="V", s=0.2, scale=1.0),),
        targets={"Vc": "V"},
    ),
    scan=PanelScanAxis(knob="rate", values=(0.1, 0.4)),
    scalars=(PanelScalar(id="a1", formula="at([A], 1)", label="A at 1"),),
    plots=(ScalarBoxPlot(scalar="a1"),),
)


@pytest.fixture
def noisy_toy(toy) -> Project:
    """The toy package whose adopted fit estimated the noise of A, with panels of it.

    Its factory writes the rate of the adopted fit with its uncertainty into
    the model, as the factory of a model package takes it from the records
    of the package, and its panel draws the band of the rate, whose
    prediction band is the one of the fitted noise of A.
    """
    fits_dir = toy.root / "fits"
    _write_noise_fit(fits_dir)

    def factory(directory: Path) -> list[Path]:
        records = AdoptedRecords(fits_dir, [NOISE_FIT])
        return [toy_model_file(directory / "toy.xml", records)]

    return toy.replace(
        variants={"default": toy.root / "models" / "toy.xml"},
        factory=factory,
        factory_outputs=(),
        fits_dir=fits_dir,
        panels={NOISE_PANEL.id: NOISE_PANEL},
        populations={POPULATION.id: POPULATION},
    )


def test_a_rebuild_writes_the_app_of_the_build_in_place(
    noisy_toy: Project, tmp_path: Path
) -> None:
    """The app of a rebuild has the fitted noise and the populations of the package.

    The adopted fits and the data under the panels stay in the package, so a
    rebuild into another root writes the app the build in place writes.
    """
    built = noisy_toy.create_models()
    out = tmp_path / "rebuild"
    rebuilt = noisy_toy.create_models(out)
    assert rebuilt != built
    app = f"{noisy_toy.name}_app.html"
    for directory in (built, rebuilt):
        bundle = _bundle(directory / app)
        answers = bundle["answers"][bundle["variant"]]
        assert POPULATION.id in answers["populations"], directory
        noise = answers["panels"][NOISE_PANEL.id]["run"]["uncertainty"]["noise"]
        assert list(noise) == ["[A]"], directory
        assert (noise["[A]"]["kind"], noise["[A]"]["s"]) == ("log", NOISE_S)
    # the check of a package that its tracked app is what the factory writes
    assert noisy_toy.changed_outputs(out) == []


class AdoptingProject(Project):
    """A project of a framework which keeps its adopted fits in a field of its own.

    As the model of pkpdsim does: the adopted fits are the ids of
    `adopted_ids` (`adopted_fits`), with no file of the adopted fits, and the
    archive of its release is a path inside of its root, which it checks.
    """

    adopted_ids: tuple[str, ...] = ()
    archive_path: Path | None = None

    @override
    def adopted_fits(self) -> dict[str, str]:
        """Get the adopted fits by their subset, the prefix of their id."""
        return {fit_id.split("_")[0]: fit_id for fit_id in self.adopted_ids}

    @model_validator(mode="after")
    def _check_archive(self) -> Self:
        """Check that the archive lies inside of the root."""
        if self.archive_path is not None and not self.archive_path.is_relative_to(
            self.root
        ):
            raise ValueError(f"The archive {self.archive_path} is outside the root.")
        return self


def test_a_rebuild_keeps_the_class_of_the_project(
    noisy_toy: Project, tmp_path: Path
) -> None:
    """The app of a rebuild of a subclass has the adopted fits of its own field.

    The project of a rebuild keeps the class of the project, so the fields of
    a subclass and the methods it overrides, e.g. the adopted fits of a field
    instead of the file of the adopted fits, give the app of a rebuild the
    fitted noise the build in place has, and a path the subclass binds to its
    root stays the one of the package.
    """
    assert noisy_toy.fits_dir is not None
    (noisy_toy.fits_dir / ADOPTED_FILE).unlink()
    archive = noisy_toy.root / "archive.omex"
    project = AdoptingProject(
        **dict(noisy_toy), adopted_ids=(NOISE_FIT,), archive_path=archive
    )
    assert project.adopted_fits() == {"DECAY": NOISE_FIT}
    out = tmp_path / "rebuild"
    assert project.factory_dir is not None
    rooted = _rooted(project, out / project.factory_dir.relative_to(project.root))
    assert type(rooted) is AdoptingProject
    assert (rooted.adopted_fits(), rooted.archive_path) == (
        {"DECAY": NOISE_FIT},
        archive,
    )
    built = project.create_models()
    rebuilt = project.create_models(out)
    app = f"{project.name}_app.html"
    for directory in (built, rebuilt):
        bundle = _bundle(directory / app)
        answers = bundle["answers"][bundle["variant"]]
        noise = answers["panels"][NOISE_PANEL.id]["run"]["uncertainty"]["noise"]
        assert list(noise) == ["[A]"], directory
        assert (noise["[A]"]["kind"], noise["[A]"]["s"]) == ("log", NOISE_S)
    assert project.changed_outputs(out) == []


class DefaultAppProject(AdoptingProject):
    """A framework which gives the default app of its models (pkpdsim)."""

    @override
    def default_app(self, sbml: Path) -> tuple[dict[str, Panel], App | None]:
        """Get one panel of the species of the model on one page."""
        panel = Panel(
            id="readout",
            title=sbml.stem,
            curves=(PanelCurve(id="PX", label="X"),),
            simulation=PanelSimulation(end=10),
        )
        page = AppPage(id="main", title="Main", panels=("readout",))
        return {"readout": panel}, App(title="Framework", pages=(page,))


def test_the_default_app_of_a_rebuild_keeps_the_paths_of_the_package(
    tmp_path: Path,
) -> None:
    """The default app of a rebuild into another root is not validated again.

    A release rebuilds the models of a package into the results of its build
    (`Project.create_models(out)`). The project of the rebuild has another
    root and keeps the other paths of the package, e.g. the archive of a
    release which a subclass checks to lie inside of its root, so giving it
    the default app must not validate it again.
    """
    from sbmlsim.webapp.assets import _with_default_panels

    package = tmp_path / "package"
    factory_dir = package / "models"
    factory_dir.mkdir(parents=True)
    sbml = factory_dir / "model.xml"
    shutil.copy(REPRESSILATOR_SBML, sbml)
    archive = package / "archive.omex"
    project = DefaultAppProject(
        name="model",
        root=package,
        factory_dir=factory_dir,
        variants={"model": sbml},
        archive_path=archive,
    )
    out = tmp_path / "rebuild" / "models"
    out.mkdir(parents=True)
    shutil.copy(REPRESSILATOR_SBML, out / "model.xml")
    shown = _with_default_panels(project, _rooted(project, out))
    assert type(shown) is DefaultAppProject
    assert shown.root == (tmp_path / "rebuild").resolve()
    assert shown.archive_path == archive
    assert list(shown.load_panels()) == ["readout"]
    app = shown.load_app()
    assert app is not None
    assert app.title == "Framework"
