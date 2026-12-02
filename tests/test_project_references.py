"""The app and the panels of a project as references, resolved where they are used.

A model package may build its app and its panels from a file its factory
writes, which a reference reads where the service, the export, the factory or
a check uses it (`Project.load_app`, `Project.load_panels`, ...), so importing
the package reads nothing: a module which fails at import does not make the
project unimportable, and the analyses of the project are listed without it.
"""

import importlib
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from examples.panels.hctz import PROJECT as HCTZ
from sbmlsim.project import Project
from sbmlsim.project_checks import check_model
from sbmlsim.run import list_analyses
from sbmlsim.serve.runner import ModelRegistry

#: the reference fields of the panels and the app, by their loader
FIELDS = {
    "app": "load_app",
    "panels": "load_panels",
    "variant_panels": "load_variant_panels",
    "maps": "load_maps",
    "live_figures": "load_live_figures",
}


@pytest.fixture
def modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Modules of declarations: one which fails at import and one which works."""
    (tmp_path / "refs_broken.py").write_text(
        'raise RuntimeError("the sidecar of the factory is gone")\n', encoding="utf-8"
    )
    (tmp_path / "refs_good.py").write_text(
        textwrap.dedent(
            """
            from examples.panels.hctz import PROJECT

            APP = PROJECT.load_app()
            PANELS = PROJECT.load_panels()
            NO_PANELS = {}
            NO_VARIANTS = {}
            WRONG = {"renal": PANELS["renal_plasma"]}
            NO_APP = 42
            UNKNOWN_VARIANT = {"nope": {}}
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "refs_project.py").write_text(
        textwrap.dedent(
            f"""
            from pathlib import Path

            from sbmlsim.project import Project

            PROJECT = Project(
                name="refs",
                root=Path({str(tmp_path)!r}),
                variants={{"default": Path({str(HCTZ.model_path)!r})}},
                app="refs_broken:APP",
                panels="refs_broken:PANELS",
                variant_panels="refs_broken:NO_VARIANTS",
                maps="refs_broken:MAPS",
                live_figures="refs_broken:FIGURES",
            )
            """
        ),
        encoding="utf-8",
    )
    yield tmp_path
    for name in ("refs_broken", "refs_good", "refs_project"):
        sys.modules.pop(name, None)


def _project(**references: Any) -> Project:
    return Project(
        name="refs",
        root=HCTZ.root,
        variants=dict(HCTZ.variants),
        **references,
    )


def test_a_project_of_references_which_fail_is_importable(modules: Path) -> None:
    PROJECT: Project = importlib.import_module("refs_project").PROJECT

    assert PROJECT.app == "refs_broken:APP"
    assert "refs_broken" not in sys.modules
    # the analyses of the project are listed without the declarations
    assert PROJECT.analyses() == list_analyses("refs_project:PROJECT")
    assert "refs_broken" not in sys.modules
    # a use resolves them, and the error of the module is the one of the use
    for loader in FIELDS.values():
        with pytest.raises(RuntimeError, match="sidecar of the factory is gone"):
            getattr(PROJECT, loader)()


def test_the_service_resolves_the_app_and_the_panels(modules: Path) -> None:
    project = _project(
        app="refs_good:APP",
        panels="refs_good:PANELS",
        variant_panels="refs_good:NO_VARIANTS",
        maps="refs_good:NO_PANELS",
        live_figures="refs_good:NO_PANELS",
    )
    assert project.load_app() == HCTZ.load_app()
    assert project.panels_of() == HCTZ.panels_of()
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app

    referenced = create_app(ModelRegistry.of_projects({"hctz": project}))
    declared = create_app(ModelRegistry.of_projects({"hctz": HCTZ}))
    with TestClient(referenced) as one, TestClient(declared) as two:
        for route in ("/api/models/hctz/app", "/api/models/hctz/panels"):
            assert one.get(route).json() == two.get(route).json()


def test_a_reference_is_resolved_once(modules: Path) -> None:
    project = _project(app="refs_good:APP", panels="refs_good:PANELS")
    assert project.load_app() is project.load_app()
    assert project.load_panels() is project.load_panels()


@pytest.mark.parametrize(
    ("field", "reference", "message"),
    [
        ("app", "refs_good:NO_APP", "app of the project 'refs' are no declaration"),
        ("panels", "refs_good:APP", "panels of the project 'refs' are no declaration"),
        ("panels", "refs_good:WRONG", "'renal' is the panel 'renal_plasma'"),
        (
            "variant_panels",
            "refs_good:UNKNOWN_VARIANT",
            "variants \\['nope'\\], which it does not have",
        ),
    ],
)
def test_a_reference_to_no_declaration_is_refused_where_it_is_used(
    modules: Path, field: str, reference: str, message: str
) -> None:
    project = _project(**{field: reference})
    with pytest.raises(ValueError, match=message):
        getattr(project, FIELDS[field])()


def test_a_relative_reference_needs_the_package() -> None:
    with pytest.raises(ValueError, match="needs the package"):
        _project(app=".app:APP")


def test_the_checks_of_a_model_resolve_the_declarations(modules: Path) -> None:
    PROJECT: Project = importlib.import_module("refs_project").PROJECT

    with pytest.raises(AssertionError) as raised:
        check_model(PROJECT)
    for field in FIELDS:
        assert f"{field} 'refs_broken:" in str(raised.value)
