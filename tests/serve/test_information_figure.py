"""The static figure of the information view of an app (`App.information_figure`).

A project names an SVG file below its root, typically written by its factory,
which the app carries as a data URL of the SVG: a page shows it as an image,
in which a browser runs no script and loads nothing, so the drawing needs no
sanitizer. A file which is missing, which is no SVG, which is too large or
which leaves the root of the project is refused when the service starts and
when the bundle is exported.
"""

import base64
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from examples.hctz_fitting import MODEL_PATH as HCTZ_SBML
from examples.panels.hctz import PROJECT
from sbmlsim.panel import (
    MAX_INFORMATION_FIGURE_BYTES,
    App,
    app_from_payload,
    app_payload,
)
from sbmlsim.project import Project
from sbmlsim.serve.export import build_bundle
from sbmlsim.serve.runner import ModelEntry, ModelRegistry

#: the drawing of the information view
SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20">'
    '<rect width="40" height="20" fill="#336699"/></svg>'
)
#: the path of the drawing below the root of the project
PATH = "models/overview.svg"


def _app() -> App:
    app = PROJECT.load_app()
    assert app is not None
    return app


def _project(root: Path, path: str = PATH, svg: str | None = SVG) -> Project:
    if svg is not None:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(svg, encoding="utf-8")
    app = _app().model_copy(update={"information_figure": path})
    return PROJECT.replace(root=root, app=App.model_validate(app.model_dump()))


def _url(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def test_the_declaration_carries_the_path() -> None:
    app = App.model_validate({**_app().model_dump(), "information_figure": PATH})
    payload = app_payload(app)
    assert payload["information_figure"] == PATH
    assert app_from_payload(payload) == app
    assert app_payload(_app())["information_figure"] is None


@pytest.mark.parametrize(
    "path", ["", " ", "/abs/overview.svg", "../overview.svg", "a/../../b.svg", "x.png"]
)
def test_a_path_which_is_no_svg_below_the_root_is_refused(path: str) -> None:
    with pytest.raises(ValidationError, match="information figure"):
        App.model_validate({**_app().model_dump(), "information_figure": path})


def test_the_app_carries_the_drawing_as_a_data_url(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app

    registry = ModelRegistry.of_projects({"hctz": _project(tmp_path)})
    with TestClient(create_app(registry)) as client:
        body = client.get("/api/models/hctz/app").json()
    assert body["contract"] == "app/1"
    assert body["information_figure"] == _url(SVG)
    # an app without one carries none
    with TestClient(create_app(ModelRegistry.of_projects({"hctz": PROJECT}))) as client:
        assert client.get("/api/models/hctz/app").json()["information_figure"] is None


def test_the_bundle_and_the_web_app_carry_the_drawing(tmp_path: Path) -> None:
    project = _project(tmp_path)
    content = build_bundle(ModelRegistry.of_projects({"hctz": project}), "hctz").content
    for answer in content["answers"].values():
        assert answer["app"]["information_figure"] == _url(SVG)
    pytest.importorskip("sbmlsim_core")
    from sbmlsim.webapp.page import write_app

    page = write_app(project, tmp_path / "app").read_text(encoding="utf-8")
    start = page.index('id="sbmlsim-bundle">') + len('id="sbmlsim-bundle">')
    embedded = json.loads(page[start : page.index("</script>", start)])
    (answer,) = embedded["answers"].values()
    assert answer["app"]["information_figure"] == _url(SVG)


@pytest.mark.parametrize(
    ("svg", "message"),
    [
        (None, "is no file"),
        ("<html><body/></html>", "is no SVG"),
        ("<svg", "is no SVG"),
        (
            SVG.replace("</svg>", " " * MAX_INFORMATION_FIGURE_BYTES + "</svg>"),
            "bytes",
        ),
    ],
)
def test_a_drawing_which_cannot_be_carried_refuses_the_startup_and_the_export(
    tmp_path: Path, svg: str | None, message: str
) -> None:
    project = _project(tmp_path, svg=svg)
    pattern = rf"information figure '{PATH}' of the app of the model 'hctz'.*{message}"
    with pytest.raises(ValueError, match=pattern):
        ModelRegistry.of_projects({"hctz": project})
    unchecked = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=project, title="t")}
    )
    with pytest.raises(ValueError, match=pattern):
        build_bundle(unchecked, "hctz")


def test_a_link_which_leaves_the_root_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside.svg"
    outside.write_text(SVG, encoding="utf-8")
    root = tmp_path / "root"
    (root / "models").mkdir(parents=True)
    (root / PATH).symlink_to(outside)
    with pytest.raises(ValueError, match="leaves the root of the project"):
        ModelRegistry.of_projects({"hctz": _project(root, svg=None)})


def _embedded_figure(app: Path) -> str:
    page = app.read_text(encoding="utf-8")
    start = page.index('id="sbmlsim-bundle">') + len('id="sbmlsim-bundle">')
    embedded = json.loads(page[start : page.index("</script>", start)])
    (answer,) = embedded["answers"].values()
    figure: str = answer["app"]["information_figure"]
    return figure


#: the drawing a factory writes, which differs from the one of the package
WRITTEN = SVG.replace("#336699", "#993366")


@pytest.mark.parametrize(
    ("path", "written", "expected"),
    [
        # a drawing the package tracks and the factory does not write
        ("figures/overview.svg", False, SVG),
        # a drawing the factory writes into its directory, read from the rebuild
        (PATH, True, WRITTEN),
    ],
)
def test_the_web_app_of_a_rebuild_reads_the_figure_as_the_variants(
    tmp_path: Path, path: str, written: bool, expected: str
) -> None:
    """A figure in the directory of the factory is the one of the rebuild.

    Any other figure is the one of the package, the rule of the variants of a
    rebuild (`sbmlsim.webapp.assets._rebuilt`).
    """
    pytest.importorskip("sbmlsim_core")
    package = tmp_path / "package"
    models = package / "models"
    models.mkdir(parents=True)
    sbml = models / "hctz.xml"
    sbml.write_bytes(HCTZ_SBML.read_bytes())

    def factory(directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "hctz.xml").write_bytes(HCTZ_SBML.read_bytes())
        if written:
            (directory / "overview.svg").write_text(WRITTEN, encoding="utf-8")

    project = _project(package, path=path).replace(
        variants={"default": sbml}, factory=factory, factory_dir=models
    )
    out = tmp_path / "rebuild"
    directory = project.create_models(out)
    assert directory == out / "models"
    assert _embedded_figure(directory / "hctz_app.html") == _url(expected)


def test_the_checks_of_a_model_read_the_information_figure(tmp_path: Path) -> None:
    """A missing or oversized figure fails `check_model`, not only the startup."""
    from sbmlsim.project_checks import _information_figure_problems

    assert _information_figure_problems(_project(tmp_path)) == []
    (missing,) = _information_figure_problems(
        _project(tmp_path, svg=None, path="x.svg")
    )
    assert "'x.svg'" in missing
    assert "run the factory first" in missing
    (other,) = _information_figure_problems(
        _project(tmp_path, path="models/plain.svg", svg="<html/>")
    )
    assert "'models/plain.svg'" in other
