"""Tests of an explorer page: its controls, its scans and a drawing which follows its knobs."""

from pathlib import Path

import pytest

from examples.panels.explorer import PROJECT, SETUP_SVG
from sbmlsim.panel import AppFigure, AppPage, PageScan
from sbmlsim.panel_drawing import drawing_bindings
from sbmlsim.project import Project
from sbmlsim.serve.runner import ModelRegistry

pytest.importorskip("fastapi")


def _registered(project: Project) -> ModelRegistry:
    """Register a project with the checks of a service, see `ModelRegistry.of`."""
    return ModelRegistry.of_projects({"explorer": project})


def _with_figure(svg: str) -> Project:
    """Get the project of the explorer whose figure draws another drawing."""
    app = PROJECT.load_app()
    assert app is not None and app.figure is not None
    figure = app.figure.model_copy(update={"svg": svg})
    return PROJECT.replace(app=app.model_copy(update={"figure": figure}))


def test_the_explorer_scans_a_range_knob_and_a_choice_knob_of_protocols() -> None:
    """The scans of the explorer are the three flows and the three protocols."""
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app

    registry = _registered(PROJECT)
    with TestClient(create_app(registry)) as client:
        response = client.get("/api/models/explorer/app").json()
    entry = registry.entry("explorer")
    pages = {page["id"]: page for page in response["pages"]}
    explorer = pages["explorer"]
    assert explorer["controls"] == "both"
    assert explorer["figure"] is True
    assert explorer["scan"] == [
        {"knob": "flow", "values": [0.5, 1.0, 2.0], "on": False},
        {"knob": "medium", "values": [0.0, 1.0, 2.0], "on": False},
    ]
    # the knobs the regions open are knobs the shell of the page owns
    assert {one.knob.id for one in entry.shared()["explorer"]} == {
        "flow",
        "medium",
        "fraction",
    }


def test_the_drawing_of_the_explorer_follows_its_knobs() -> None:
    """The demo binds a rotation, a ramp, a level, a map and a show to the knobs."""
    effects = {(one.element, one.effect) for one in drawing_bindings(SETUP_SVG)}
    assert effects == {
        ("reservoir-level", "data-bind-level"),
        ("reservoir-outline", "data-bind-map-stroke"),
        ("medium-mark", "data-bind-show"),
        ("pump-impeller", "data-bind-speed"),
        ("tube", "data-bind-stroke"),
    }


@pytest.mark.parametrize(
    ("element", "match"),
    [
        (
            '<path id="outflow" data-bind="o2_in" data-bind-stroke="0:red;1:blue"/>',
            r"binds the element 'outflow' to the knob 'o2_in', which is no knob of the "
            r"page 'explorer' of the app of the model 'explorer' in its variant "
            r"'lobule'",
        ),
        (
            '<path id="mark" data-bind="medium" data-bind-show="3"/>',
            r"'mark' with data-bind-show to the values \[3.0\] of the knob 'medium'",
        ),
    ],
)
def test_a_binding_of_a_knob_the_page_does_not_own_refuses_the_startup(
    element: str, match: str
) -> None:
    """The startup of the service names the element, the knob and the page."""
    svg = SETUP_SVG.replace("</svg>", f"{element}</svg>")
    with pytest.raises(ValueError, match=match):
        _registered(_with_figure(svg))


def test_an_unknown_binding_refuses_the_declaration_of_the_figure() -> None:
    """An attribute which is no binding is refused where the figure is declared."""
    svg = SETUP_SVG.replace(
        'data-bind-speed="1:2"', 'data-bind-spin="1:2" data-bind-speed="1:2"'
    )
    with pytest.raises(
        ValueError,
        match=r"binds the element 'pump-impeller' with \['data-bind-spin'\], which is "
        r"no binding of a drawing",
    ):
        AppFigure(svg=svg, title="t", panels={})


def test_an_information_figure_which_follows_a_knob_refuses_the_startup(
    tmp_path: Path,
) -> None:
    """The information figure is an image, which follows no knob."""
    (tmp_path / "overview.svg").write_text(SETUP_SVG, encoding="utf-8")
    app = PROJECT.load_app()
    assert app is not None
    project = PROJECT.replace(
        root=tmp_path,
        app=app.model_copy(update={"information_figure": "overview.svg"}),
    )
    with pytest.raises(ValueError, match="the information figure is an image"):
        _registered(project)


def test_a_page_places_the_controls_of_the_regions_of_its_figure_only() -> None:
    """`controls` other than `both` is a page of the figure."""
    for controls in ("figure", "knobs"):
        page = AppPage(
            id="p",
            title="P",
            panels=("medium_map",),
            figure=True,
            controls=controls,
            scan=(PageScan(knob="flow", values=(0.5, 1.0)),),
        )
        assert page.controls == controls
        with pytest.raises(ValueError, match="sets `controls` to"):
            AppPage(id="p", title="P", panels=("medium_map",), controls=controls)
    assert AppPage(id="p", title="P", panels=("medium_map",)).controls == "both"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            ('data-bind-speed="1:2"', 'data-bind-spin="1:2" data-bind-speed="1:2"'),
            "binds the element 'pump-impeller' with ['data-bind-spin'], which is no "
            "binding of a drawing",
        ),
        (
            ('data-bind="flow" data-bind-speed', 'data-bind="o2_in" data-bind-speed'),
            "binds the element 'pump-impeller' to the knob 'o2_in', which is no knob "
            "of the page 'explorer'",
        ),
    ],
)
def test_the_service_refuses_to_start_on_a_drawing_it_cannot_apply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: tuple[str, str],
    match: str,
) -> None:
    """`python -m sbmlsim.serve` exits with 4, naming the element and the reason."""
    from sbmlsim.serve import cli

    old, new = change
    assert old in SETUP_SVG
    (tmp_path / "bad_explorer.py").write_text(
        "from examples.panels.explorer import PROJECT, SETUP_SVG\n"
        "app = PROJECT.load_app()\n"
        f"svg = SETUP_SVG.replace({old!r}, {new!r})\n"
        "figure = type(app.figure).model_validate({**app.figure.model_dump(), 'svg': svg})\n"
        "PROJECT = PROJECT.replace(app=app.model_copy(update={'figure': figure}))\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    code = cli.main(
        ["--model", "bad=bad_explorer:PROJECT", "--export", str(tmp_path / "out")]
    )
    assert code == cli.EXIT_CONFIGURATION
    assert match in capsys.readouterr().err
