"""The web app of a model as one HTML file."""

import base64
import hashlib
import json
import re
from html.parser import HTMLParser
from importlib import resources
from pathlib import Path

import jinja2
import pytest

import sbmlsim
from sbmlsim.serve.export import build_bundle
from sbmlsim.serve.runner import ModelRegistry
from sbmlsim.webapp.page import (
    app_file,
    build_app,
    compile_bundle,
    web_components,
    write_app,
)

sbmlsim_core = pytest.importorskip("sbmlsim_core")

from examples.panels.hctz import PROJECT  # noqa: E402


class _Scripts(HTMLParser):
    """The scripts of a page with their attributes, and every URL it loads."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[tuple[dict[str, str | None], str]] = []
        self.loads: list[str] = []
        self._open: dict[str, str | None] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        for name in ("src", "href"):
            if tag in ("script", "link", "img", "iframe") and values.get(name):
                self.loads.append(str(values[name]))
        if tag == "script":
            self._open = values
            self.scripts.append((values, ""))

    def handle_data(self, data: str) -> None:
        if self._open is not None:
            attrs, text = self.scripts[-1]
            self.scripts[-1] = (attrs, text + data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._open = None


@pytest.fixture(scope="module")
def app(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_app(PROJECT, tmp_path_factory.mktemp("app"))


@pytest.fixture(scope="module")
def scripts(app: Path) -> _Scripts:
    parser = _Scripts()
    parser.feed(app.read_text(encoding="utf-8"))
    return parser


def _script(scripts: _Scripts, element_id: str) -> str:
    return next(
        text for attrs, text in scripts.scripts if attrs.get("id") == element_id
    )


def test_the_app_is_one_file_named_after_the_project(app: Path) -> None:
    assert app == app_file(PROJECT, app.parent)
    assert app.name == "hctz_app.html"
    assert [path.name for path in app.parent.iterdir()] == ["hctz_app.html"]


def test_the_page_loads_nothing(scripts: _Scripts) -> None:
    assert [url for url in scripts.loads if not url.startswith("data:")] == []


def test_the_page_embeds_the_bundle_of_the_service_without_a_time(
    scripts: _Scripts,
) -> None:
    registry = ModelRegistry.of_projects({"hctz": PROJECT})
    expected = build_bundle(registry, "hctz", stamped=False).content
    embedded = json.loads(_script(scripts, "sbmlsim-bundle"))
    # the bundle as it is: the answers of the default variant once, which the
    # endpoint answers a request without a variant from
    assert embedded == expected
    assert embedded["variant"] == "default"
    assert list(embedded["answers"]) == ["default"]
    assert "created" not in expected
    (page,) = [
        text
        for _, text in scripts.scripts
        if "sbmlsimCore.createInlineEndpoint(" in text
    ]
    assert "bundle.answers" not in page
    # the endpoint reads the text of the bundle, which keeps the digits of a
    # seed past 2^53, which `JSON.parse` of the page would round to a double
    assert 'bundle: text("sbmlsim-bundle")' in page
    assert 'JSON.parse(text("sbmlsim-bundle"))' not in page


def test_the_page_embeds_every_model_of_the_bundle_compiled(scripts: _Scripts) -> None:
    bundle = json.loads(_script(scripts, "sbmlsim-bundle"))
    files = json.loads(_script(scripts, "sbmlsim-files"))
    assert len(bundle["models"]) > 1  # the page `patient` has derived targets
    # every model key of the variant runs on its one compiled model
    folders = {model["compiled"] for model in bundle["models"].values()}
    assert folders == {"models/default"}
    assert sorted(files) == ["models/default/model.json", "models/default/model.wasm"]
    for folder in folders:
        wasm = base64.b64decode(files[f"{folder}/model.wasm"])
        description = json.loads(base64.b64decode(files[f"{folder}/model.json"]))
        assert wasm[:4] == b"\0asm"
        assert description["contract"] == "model/2"


def test_the_page_embeds_the_runtime_and_the_scripts(scripts: _Scripts) -> None:
    runtime = sbmlsim_core.runtime_wasm()
    assert base64.b64decode(_script(scripts, "sbmlsim-engine")) == runtime["engine"]
    assert base64.b64decode(_script(scripts, "sbmlsim-mathlib")) == runtime["mathlib"]
    texts = [text for attrs, text in scripts.scripts if not attrs]
    assert "var sbmlsimCore" in texts[1]
    assert "registerEndpoint" in texts[2]
    assert '"local:hctz"' in texts[2]


def test_an_app_of_panels_alone_carries_no_renderer(scripts: _Scripts) -> None:
    """The renderer of figures is embedded only for maps and live figures.

    An app of panels alone is the page it was before: no bytes of `plot.wasm`
    and no registration of the renderer.
    """
    assert all(attrs.get("id") != "sbmlsim-plot" for attrs, _ in scripts.scripts)
    assert not any("registerRenderer" in text for _, text in scripts.scripts[2:])


def test_an_app_of_maps_and_live_figures_registers_the_renderer(
    tmp_path: Path,
) -> None:
    from examples.panels.lobule import PROJECT as LOBULE

    page = _Scripts()
    page.feed(write_app(LOBULE, tmp_path).read_text(encoding="utf-8"))
    plot = _script(page, "sbmlsim-plot")
    assert base64.b64decode(plot) == sbmlsim_core.plot_wasm()
    register = [text for attrs, text in page.scripts if not attrs][2]
    assert "registerEndpoint" in register
    assert "sbmlsimWeb.registerRenderer(" in register
    assert "sbmlsimCore.loadPlot(" in register
    assert "attachFigure: sbmlsimCore.attachFigure" in register


def test_the_app_of_a_population_compiles_its_models(tmp_path: Path) -> None:
    """The population SBML of a population panel is compiled in its own directory.

    The boxes and histograms of a population are drawn by the renderer of
    sbmlsim-core, which the page embeds.
    """
    from examples.panels.population import PROJECT as POPULATION

    page = _Scripts()
    page.feed(write_app(POPULATION, tmp_path).read_text(encoding="utf-8"))
    bundle = json.loads(_script(page, "sbmlsim-bundle"))
    files = json.loads(_script(page, "sbmlsim-files"))
    run = bundle["answers"]["population"]["populations"]["risk"]["run"]
    key = run["model"]
    assert bundle["models"][key]["compiled"] == f"models/{key}"
    assert sorted(files) == [f"models/{key}/model.json", f"models/{key}/model.wasm"]
    assert base64.b64decode(files[f"models/{key}/model.wasm"])[:4] == b"\0asm"
    description = json.loads(base64.b64decode(files[f"models/{key}/model.json"]))
    assert description["contract"] == "model/2"
    # the parameters of the population are parameters of its compiled model
    names = json.dumps(description)
    for parameter in (*run["scores"]["parameters"], *run["known"].values()):
        assert f'"{parameter}"' in names
    assert base64.b64decode(_script(page, "sbmlsim-plot")) == sbmlsim_core.plot_wasm()


def test_the_app_of_a_population_registers_the_summaries(tmp_path: Path) -> None:
    """A population is drawn with the box and the histogram of sbmlsim-core.

    sbmlsim-web draws no population with a renderer registered without them.
    """
    from examples.panels.population import PROJECT as POPULATION

    page = _Scripts()
    page.feed(write_app(POPULATION, tmp_path).read_text(encoding="utf-8"))
    registers = [
        text
        for attrs, text in page.scripts
        if not attrs and "sbmlsimWeb.registerRenderer(" in text
    ]
    assert len(registers) == 1
    register = registers[0]
    assert "attachFigure: sbmlsimCore.attachFigure" in register
    assert "boxStats: sbmlsimCore.boxStats" in register
    assert "histogram: sbmlsimCore.histogram" in register


def test_a_page_without_an_app_shows_every_population_panel(tmp_path: Path) -> None:
    """A page without an app shows a `<sbmlsim-population>` per population panel.

    As it shows a `<sbmlsim-panel>` per panel.
    """
    from examples.panels.population import PROJECT as POPULATION

    text = write_app(POPULATION.replace(app=None), tmp_path).read_text(encoding="utf-8")
    elements = re.findall(r"<sbmlsim-population [^>]*>", text)
    assert elements == [
        '<sbmlsim-population endpoint="local:population" model="population" '
        'panel="risk" auto>'
    ]
    assert "<sbmlsim-app" not in text
    assert "boxStats: sbmlsimCore.boxStats" in text


def test_the_page_names_the_versions_and_carries_the_licenses(app: Path) -> None:
    text = app.read_text(encoding="utf-8")
    assert f"sbmlsim</a> {sbmlsim.__version__}" in text
    assert f"sbmlsim-core</a> {sbmlsim_core.__version__}" in text
    assert f"sbmlsim-web</a> {web_components()['version']}" in text
    assert "SUNDIALS" in text
    assert "<title>Hydrochlorothiazide</title>" in text
    assert '<sbmlsim-app endpoint="local:hctz" model="hctz" address>' in text


def test_an_app_opens_on_the_page_its_address_names(app: Path) -> None:
    """`<name>_app.html?page=<id>` opens the app on that page, which sbmlsim-web keeps there."""
    text = app.read_text(encoding="utf-8")
    assert text.count(" address>") == 1
    assert (
        text.index("<sbmlsim-app ")
        < text.index(" address>")
        < text.index("</sbmlsim-app>")
    )
    # the vendored sbmlsim-web reads the page of the query and rewrites the address in place
    folder = resources.files("sbmlsim.resources").joinpath("web/sbmlsim-web")
    script = folder.joinpath("sbmlsim-web.iife.js").read_text(encoding="utf-8")
    assert "replaceState" in script


def test_the_licenses_of_an_app_are_in_its_information(app: Path) -> None:
    text = app.read_text(encoding="utf-8")
    # the information view of the app takes them in its slot, so they are read next to the
    # licenses of the model and not in a footer of their own
    assert '<div slot="licenses" class="licenses">' in text
    assert text.index('<div slot="licenses"') < text.index("</sbmlsim-app>")
    assert "<footer>" not in text
    # and they are the plain text of a NOTICE file: no markdown is left of the document
    notices = text.split('<div slot="licenses"')[1].split("</div>")[0]
    assert "Third-party notices\n===================" in notices
    assert "```" not in notices
    assert "|---" not in notices
    # the notices of sbmlsim-web name the source and the license of every icon of a knob
    assert (
        "Third-party notices\n==================="
        in notices.split("sbmlsim-web, the icons")[1]
    )
    assert "Lucide" in notices
    assert "ISC License" in notices


def test_the_footer_of_an_app_is_in_its_column(app: Path) -> None:
    text = app.read_text(encoding="utf-8")
    # the app draws what the page slots into `footer` as the last item of its own column, so
    # the footer of the page has the width and the left edge of the app on every page of it
    assert text.count('<footer slot="footer">') == 1
    start = text.index('<footer slot="footer">')
    assert text.index("<sbmlsim-app ") < start < text.index("</sbmlsim-app>")
    footer = text[start : text.index("</footer>", start)]
    assert "Every simulation runs in this browser" in footer
    assert "not fit for any clinical application" in footer
    # the footer of the lab, which sbmlsim-web draws below it, opens its disclaimer with these
    # words, so the slotted footer does not repeat them; its line names sbmlsim-core
    assert "A research tool, provided as is" not in footer
    assert (
        '<a slot="footer-libraries" href="https://matthiaskoenig.github.io/sbmlsim-core/">'
        in text
    )
    # the page styles only the footer of a page of panels, which is its own; the slotted one
    # takes the typography of the app
    assert "main > footer {" in text


def test_the_licenses_take_the_type_of_where_they_are_shown() -> None:
    # the information view of the app sets its secondary text on the block of its slot, and the
    # footer of a page of panels its own: a size or colour of the block itself would set the
    # notices apart from the note of the versions above them in the app
    page = _template().render(has_app=True, third_party="# Notices")
    rule = page.split(".licenses {")[1].split("}")[0]
    assert "font-size" not in rule
    assert "color" not in rule
    footer = page.split("main > footer {")[1].split("}")[0]
    assert "font-size: 0.85rem" in footer
    assert "color: var(--page-muted)" in footer


def test_the_licenses_of_a_page_of_panels_are_in_its_footer() -> None:
    page = _template().render(has_app=False, panels=["p"], third_party="# Notices")
    footer = page.split("<footer>")[1]
    assert '<div class="licenses">' in footer
    assert "Notices" in footer
    assert "A research tool, provided as is" in footer
    assert "slot=" not in page


def test_the_page_of_an_app_is_as_wide_as_the_screen(app: Path) -> None:
    # the app draws the figure of its model beside its panels, which needs the room
    assert '<main class="app">' in app.read_text(encoding="utf-8")


def _template() -> jinja2.Template:
    """The template of the page, rendered with whatever a test gives it."""
    environment = jinja2.Environment(
        loader=jinja2.PackageLoader("sbmlsim", "resources/templates"),
        autoescape=jinja2.select_autoescape(["html"]),
        undefined=jinja2.ChainableUndefined,
    )
    return environment.get_template("webapp.html")


def test_the_page_of_panels_keeps_the_reading_width() -> None:
    page = _template().render(has_app=False, panels=["p"], third_party=[])
    assert "<main>" in page
    assert 'class="app"' not in page


def test_the_app_is_the_same_for_the_same_model(app: Path, tmp_path: Path) -> None:
    assert write_app(PROJECT, tmp_path).read_bytes() == app.read_bytes()


def test_no_script_ends_inside_an_embedded_script(scripts: _Scripts) -> None:
    # every script element is one of the template: the embedded ones did not end early
    assert len(scripts.scripts) == 7


def test_the_compiled_models_are_the_ones_of_the_bundle() -> None:
    bundle = build_app(PROJECT)
    compiled = compile_bundle(bundle)
    assert sorted(compiled) == sorted(bundle.sbml)


def test_the_vendored_components_are_the_ones_of_their_record() -> None:
    folder = resources.files("sbmlsim.resources").joinpath("web/sbmlsim-web")
    record = json.loads(folder.joinpath("VERSION.json").read_text(encoding="utf-8"))
    assert record["package"] == "sbmlsim-web"
    for name, digest in record["files"].items():
        assert hashlib.sha256(folder.joinpath(name).read_bytes()).hexdigest() == digest
    script = Path(__file__).parents[2] / "scripts" / "web_assets.py"
    assert re.search(
        rf'^VERSION = "{re.escape(record["version"])}"$',
        script.read_text(encoding="utf-8"),
        re.MULTILINE,
    )


def _dated_variant(tmp_path: Path, name: str, date: str, value: str = "75.0") -> Path:
    """Write the SBML of the population toy with a model history of a date."""
    from examples.panels.population_model import MODEL_PATH

    history = (
        '<annotation>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:dcterms="http://purl.org/dc/terms/">\n'
        '<rdf:Description rdf:about="#population">\n'
        f'<dcterms:created rdf:parseType="Resource">\n<dcterms:W3CDTF>{date}</dcterms:W3CDTF>\n'
        "</dcterms:created>\n"
        f'<dcterms:modified rdf:parseType="Resource">\n<dcterms:W3CDTF>{date}</dcterms:W3CDTF>\n'
        "</dcterms:modified>\n</rdf:Description>\n</rdf:RDF>\n</annotation>"
    )
    text = Path(MODEL_PATH).read_text(encoding="utf-8")
    text = text.replace('timeUnits="min">', f'timeUnits="min">{history}', 1)
    text = text.replace('value="75.0"', f'value="{value}"', 1)
    path = tmp_path / f"{name}.xml"
    path.write_text(text, encoding="utf-8")
    return path


def _population_app(tmp_path: Path, name: str, date: str, value: str = "75.0") -> str:
    """Write the app of the population toy on an SBML of a date and read it."""
    from examples.panels.population import PROJECT as POPULATION

    sbml = _dated_variant(tmp_path, name, date, value)
    project = POPULATION.replace(variants={"population": sbml})
    out = tmp_path / name
    out.mkdir()
    return write_app(project, out).read_text(encoding="utf-8")


def test_the_key_of_a_population_ignores_the_dates_of_its_history(
    tmp_path: Path,
) -> None:
    """A rebuild which only dates the model history keeps the key and the app."""
    from sbmlsim.project import same_app

    first = _population_app(tmp_path, "first", "2026-12-01T10:00:00Z")
    second = _population_app(tmp_path, "second", "2026-12-02T11:30:00Z")
    keys = [re.findall(r"population-[0-9a-f]{12}", t) for t in (first, second)]
    assert keys[0] and set(keys[0]) == set(keys[1])
    assert same_app(first, second)
    # a change of the content is a new key
    changed = _population_app(tmp_path, "changed", "2026-12-01T10:00:00Z", "80.0")
    assert set(re.findall(r"population-[0-9a-f]{12}", changed)) != set(keys[0])
