"""Test the reports of the simulation experiments.

The HTML report shares its design with the report of a fit, see
`sbmlsim.report.templates`; the markdown report is read in the preview of an
editor and the LaTeX report includes the figures in a document.
"""

import html as html_module
import json
import re
import shutil
import sys
import webbrowser
from html.parser import HTMLParser
from pathlib import Path

import pytest

from examples.hctz_fitting import DATA_PATH, HCTZ_PATH
from examples.hctz_fitting.experiments.studies import Beermann1976
from sbmlsim.experiment import ExperimentRunner, SimulationExperiment
from sbmlsim.report.experiment_report import ExperimentReport, ReportResults
from sbmlsim.report.figures import FIGURE_SCRIPT, page_spec
from sbmlsim.report.templates import favicon_uri
from sbmlsim.simulator import Simulator

VOID_TAGS = {"img", "br", "hr", "meta", "link", "input", "source", "col"}

#: the figures of Beermann1976
FIGURES = ["Tab1A", "Fig2", "Fig3"]


@pytest.fixture(scope="module")
def report_and_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[ExperimentReport, Path]:
    """Run a simulation experiment and write its reports, once for the module.

    The figures are written as static images and as interactive pages, the
    report is written as HTML, markdown and LaTeX.
    """
    output_path = tmp_path_factory.mktemp("experiment_report")
    runner = ExperimentRunner(
        experiment_classes=[Beermann1976],
        data_path=DATA_PATH,
        base_path=HCTZ_PATH,
        simulator=Simulator(),
        on_error="raise",
    )
    results = runner.run_experiments(
        output_path=output_path,
        show_figures=False,
        save_results=False,
        figure_formats=["svg", "png"],
        reduced_selections=True,
    )
    report_results = ReportResults()
    for result in results:
        report_results.add_experiment_result(exp_result=result)
    report = ExperimentReport(report_results)
    for report_type in ExperimentReport.ReportType:
        report.create_report(output_path, report_type=report_type)
    return report, output_path


@pytest.fixture(scope="module")
def report_dir(report_and_dir: tuple[ExperimentReport, Path]) -> Path:
    """Get the directory of the reports."""
    return report_and_dir[1]


def test_the_report_ends_the_output_with_a_link(
    report_and_dir: tuple[ExperimentReport, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The report is a section with a link to its index, which can be opened."""
    report, output_path = report_and_dir
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url, new=0: opened.append(url))

    report_path = report.create_report(output_path)
    lines = capsys.readouterr().out.splitlines()
    assert any("Report" in line for line in lines)
    uri = report_path.resolve().as_uri()
    experiments = next(line for line in lines if line.startswith("experiments"))
    link = next(line for line in lines if line.startswith("report"))
    assert experiments.split() == ["experiments", "1"]
    assert link.split() == ["report", uri]
    # the link is aligned with the values of the section
    assert link.index(uri) == experiments.index("1")
    assert not opened

    report.create_report(output_path, show_report=True)
    assert opened == [uri]


def _references(path: Path) -> list[str]:
    """Get the local files a page of the report refers to.

    The references of a page are its `src` and `href` attributes and, in
    markdown, the targets of its links and images; anchors and urls are not
    files.
    """
    text = path.read_text(encoding="utf-8")
    references = re.findall(r'(?:src|href)="([^"]+)"', text)
    if path.suffix == ".md":
        references += re.findall(r"\]\(([^)\s]+)\)", text)
    return [
        html_module.unescape(ref)
        for ref in references
        if not ref.startswith("#") and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", ref)
    ]


def _unresolved(path: Path) -> list[str]:
    """Get the references of a page which are no file next to it."""
    return [
        ref
        for ref in _references(path)
        if ref.startswith("/") or not (path.parent / ref).exists()
    ]


def _html(path: Path) -> str:
    """Read a page of the report."""
    return path.read_text(encoding="utf-8")


def _assert_balanced(html: str) -> None:
    """Check that the tags of a page are balanced."""
    stack: list[str] = []
    errors: list[str] = []

    class Checker(HTMLParser):
        def handle_starttag(self, tag: str, attrs: object) -> None:
            if tag not in VOID_TAGS:
                stack.append(tag)

        def handle_endtag(self, tag: str) -> None:
            if tag in VOID_TAGS:
                return
            if not stack or stack[-1] != tag:
                errors.append(tag)
            else:
                stack.pop()

    Checker(convert_charrefs=True).feed(html)
    assert errors == []
    assert stack == []


def test_report_pages_exist(report_dir: Path) -> None:
    """The report has an index and a page per experiment."""
    assert (report_dir / "index.html").exists()
    assert (report_dir / "Beermann1976" / "Beermann1976.html").exists()


def test_experiment_page_sections(report_dir: Path) -> None:
    """The page of an experiment has its three sections."""
    html = _html(report_dir / "Beermann1976" / "Beermann1976.html")
    assert re.findall(r'<section id="([a-z]+)"', html) == [
        "overview",
        "figures",
        "code",
    ]
    # the shared chrome of the reports
    for token in ['id="search"', 'id="lightbox"', 'data-filter="card"', "--accent"]:
        assert token in html, token


def test_index_page(report_dir: Path) -> None:
    """The index lists the experiments with their figures."""
    html = _html(report_dir / "index.html")
    assert re.findall(r'<section id="([a-z]+)"', html) == ["experiments"]
    assert "Beermann1976" in html
    assert 'href="Beermann1976/Beermann1976.html"' in html
    assert 'id="search"' in html


@pytest.mark.parametrize("page", ["index.html", "Beermann1976/Beermann1976.html"])
def test_pages_are_offline_and_well_formed(report_dir: Path, page: str) -> None:
    """Every page is balanced, resolves its links and needs no network."""
    path = report_dir / page
    html = _html(path)

    _assert_balanced(html)
    # the namespace of an inline svg is a name and no request
    offline = html.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in offline
    assert "https://" not in offline

    assert _references(path)
    assert _unresolved(path) == []


@pytest.mark.parametrize("page", ["index.html", "Beermann1976/Beermann1976.html"])
def test_pages_carry_the_favicon_of_sbmlsim(report_dir: Path, page: str) -> None:
    """The icon is in the page, so the browser asks no server for `/favicon.ico`."""
    html = _html(report_dir / page)
    assert f'<link rel="icon" type="image/svg+xml" href="{favicon_uri()}">' in html


def test_code_is_escaped(report_dir: Path) -> None:
    """The source of the experiment is escaped, it is not markup."""
    page = _html(report_dir / "Beermann1976" / "Beermann1976.html")
    code = re.search(r'<pre class="code"><code>(.*?)</code></pre>', page, re.S)
    assert code is not None

    # the report reads the source of the experiment, wherever it lives
    module = sys.modules[Beermann1976.__module__]
    assert module.__file__ is not None
    source = Path(module.__file__)
    assert html_module.unescape(code.group(1)) == source.read_text(encoding="utf-8")


def test_index_shows_every_figure(report_dir: Path) -> None:
    """The index shows the static image of every figure of an experiment."""
    images = re.findall(r'<img[^>]*src="([^"]+)"', _html(report_dir / "index.html"))
    assert images == [f"Beermann1976/Beermann1976_{fig}.svg" for fig in FIGURES]


@pytest.mark.parametrize("page", ["index.md", "Beermann1976/Beermann1976.md"])
def test_markdown_pages_resolve_their_references(report_dir: Path, page: str) -> None:
    """The images and links of the markdown report are relative to the page.

    A path which starts with `/` is relative to the root of the file system or
    of the workspace of an editor, the preview of VS Code does not show it.
    """
    path = report_dir / page
    assert _references(path)
    assert _unresolved(path) == []


@pytest.mark.parametrize("page", ["index.md", "Beermann1976/Beermann1976.md"])
def test_markdown_pages_show_every_figure(report_dir: Path, page: str) -> None:
    """Every figure is an image of the index and of the page of the experiment."""
    text = (report_dir / page).read_text(encoding="utf-8")
    images = [
        Path(target).name for target in re.findall(r"!\[[^]]*\]\(([^)]+)\)", text)
    ]
    assert images == [f"Beermann1976_{fig}.svg" for fig in FIGURES]


def test_markdown_experiment_page(report_dir: Path) -> None:
    """The page of an experiment lists its models, datasets, figures and code."""
    text = (report_dir / "Beermann1976" / "Beermann1976.md").read_text(encoding="utf-8")
    assert re.findall(r"^## (.+)$", text, re.M) == [
        "Models",
        "Datasets",
        "Figures",
        "Code",
    ]
    assert "![Fig3](Beermann1976_Fig3.svg)" in text
    module = sys.modules[Beermann1976.__module__]
    assert module.__file__ is not None
    assert Path(module.__file__).read_text(encoding="utf-8") in text


def test_latex_report_includes_every_figure(report_dir: Path) -> None:
    """The LaTeX report includes the copied images of the figures."""
    tex = report_dir / "index.tex"
    graphics = re.findall(
        r"\\includegraphics\[[^]]*\]\{([^}]+)\}", tex.read_text(encoding="utf-8")
    )
    assert graphics == [f"index_figures/Beermann1976_{fig}.png" for fig in FIGURES]
    assert [g for g in graphics if not (report_dir / g).exists()] == []


def test_a_link_of_a_report_is_a_url_path_on_every_platform() -> None:
    """A link of a path of Windows has slashes, an absolute one is a file URL."""
    from pathlib import PurePosixPath, PureWindowsPath

    from sbmlsim.report.experiment_report import _link

    assert _link(PureWindowsPath("datasets") / "Exp_ds.tsv") == "datasets/Exp_ds.tsv"
    assert _link(PureWindowsPath("..") / "models" / "m.xml") == "../models/m.xml"
    assert _link(PureWindowsPath("C:/models/m.xml")) == "file:///C:/models/m.xml"
    assert _link(Path("datasets") / "Exp_ds.tsv") == "datasets/Exp_ds.tsv"
    assert _link(PurePosixPath("/home/a b/m.xml")) == "file:///home/a%20b/m.xml"


#: an experiment which is no part of a file, e.g. of a notebook or of `python -c`
SOURCELESS_EXPERIMENT = """
from sbmlsim.data import Data
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.model import AbstractModel
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.simulation import Simulation
from sbmlsim.task import Task


class Sourceless(SimulationExperiment):
    def models(self):
        return {
            "m": AbstractModel(source=REPRESSILATOR_SBML),
            "inline": AbstractModel(source=REPRESSILATOR_SBML.read_text(encoding="utf-8")),
        }

    def simulations(self):
        return {"sim": Simulation(end=20, steps=20)}

    def tasks(self):
        return {"task": Task(model="m", simulation="sim")}

    def data(self):
        return {"X": Data(index="[X]", task="task")}

    def figures(self):
        return {}
"""


def test_an_experiment_without_a_source_file_has_a_report(tmp_path: Path) -> None:
    """An experiment defined at runtime has a report without its code.

    The class of an experiment of a notebook, of `python -c` or of `exec`
    belongs to a module without a file, e.g. `builtins`; its report has no
    link to the code and no code section, and a model of inline SBML has no
    link to a file.
    """
    namespace: dict[str, object] = {}
    exec(SOURCELESS_EXPERIMENT, namespace)
    experiment_class = namespace["Sourceless"]
    assert isinstance(experiment_class, type)
    assert issubclass(experiment_class, SimulationExperiment)
    assert not hasattr(sys.modules[experiment_class.__module__], "__file__")

    runner = ExperimentRunner(experiment_class, simulator=Simulator(), on_error="raise")
    results = runner.run_experiments(output_path=tmp_path, save_results=False)
    report = ExperimentReport(results)
    for report_type in ExperimentReport.ReportType:
        report.create_report(tmp_path, report_type=report_type)

    page = tmp_path / "Sourceless" / "Sourceless.html"
    html = _html(page)
    assert re.findall(r'<section id="([a-z]+)"', html) == ["overview", "figures"]
    assert 'href="#code"' not in html
    assert "inline SBML" in html
    _assert_balanced(html)
    assert _unresolved(page) == []

    text = (tmp_path / "Sourceless" / "Sourceless.md").read_text(encoding="utf-8")
    assert re.findall(r"^## (.+)$", text, re.M) == ["Models", "Datasets", "Figures"]
    assert "* **inline**: inline SBML" in text
    assert (tmp_path / "index.tex").exists()


def test_experiment_page_shows_the_svg_with_its_spec(report_dir: Path) -> None:
    """Every figure is its SVG file with the script of its spec beside it.

    The script carries the spec with the digits the figure shows, see
    `page_spec`; neither it nor the SVG is a copy inside the page.
    """
    folder = report_dir / "Beermann1976"
    html = _html(folder / "Beermann1976.html")
    assert "<svg" not in html
    for fig in FIGURES:
        name = f"Beermann1976_{fig}"
        block = re.search(
            rf'<figure data-figure="{fig}" '
            rf'data-figure-spec-src="{name}\.spec\.js">(.*?)</figure>',
            html,
            re.DOTALL,
        )
        assert block, fig
        assert f'<img loading="lazy" src="{name}.svg" alt="{fig}" width=' in (
            block.group(1)
        )
        assert "<script" not in block.group(1)
        text = (folder / f"{name}.spec.js").read_text(encoding="utf-8")
        spec = re.fullmatch(
            r"sbmlsimCore\.figureSpec\(document\.currentScript,(.*)\);\n",
            text,
            re.DOTALL,
        )
        assert spec, fig
        on_disk = (folder / f"{name}.json").read_text(encoding="utf-8")
        assert "\n" not in spec.group(1)
        assert json.loads(spec.group(1)) == page_spec(json.loads(on_disk))
    assert "<iframe" not in html


def test_the_figures_of_the_pages_are_interactive(
    report_and_dir: tuple[ExperimentReport, Path], tmp_path: Path
) -> None:
    """The report writes the script of its figures once, which every page includes.

    The pages of the experiments and the index include `figures.js` of the
    report directory, which loads the spec of a figure when it comes near the
    viewport and makes it interactive.
    """
    pytest.importorskip("sbmlsim_core")
    report, output_path = report_and_dir
    script = output_path / FIGURE_SCRIPT
    assert script.is_file()
    assert "hydrateFigures" in script.read_text(encoding="utf-8")
    html = _html(output_path / "Beermann1976" / "Beermann1976.html")
    assert html.count('<script src="../figures.js" defer></script>') == 1
    index = _html(output_path / "index.html")
    assert index.count('<script src="figures.js" defer></script>') == 1
    assert not (output_path / "Beermann1976" / FIGURE_SCRIPT).exists()

    # written once: a second report into the directory keeps the file
    before = script.stat().st_mtime_ns
    report.create_report(output_path)
    assert script.stat().st_mtime_ns == before

    # a report of no figure of the renderer writes none
    shutil.copytree(output_path / "Beermann1976", tmp_path / "Beermann1976")
    report.create_report(tmp_path, report_type=ExperimentReport.ReportType.MARKDOWN)
    assert not (tmp_path / FIGURE_SCRIPT).exists()


def test_report_reads_each_spec_once(
    report_and_dir: tuple[ExperimentReport, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The index and individual pages use one preparation of each figure."""
    from unittest.mock import patch

    from sbmlsim.report import experiment_report

    report, output = report_and_dir
    folder = tmp_path / "Beermann1976"
    shutil.copytree(output / folder.name, folder)
    specs = [folder / f"Beermann1976_{key}.json" for key in FIGURES]
    reads: list[Path] = []
    read = Path.read_text

    def counted(path: Path, *args, **kwargs) -> str:
        if path in specs:
            reads.append(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted)
    with patch.object(
        experiment_report,
        "write_figure_script",
        wraps=experiment_report.write_figure_script,
    ) as write:
        report.create_report(tmp_path)
    assert sorted(reads) == sorted(specs)
    write.assert_called_once_with(tmp_path)
    assert all(
        "spec_src" not in entry
        for entry in report.data_dict[folder.name]["figures"].values()
    )


def test_a_label_with_a_script_tag_stays_in_its_script(
    report_and_dir: tuple[ExperimentReport, Path], tmp_path: Path
) -> None:
    """A label with a closing script tag is in the script beside the page."""
    report, output_path = report_and_dir
    folder = tmp_path / "Beermann1976"
    shutil.copytree(output_path / "Beermann1976", folder)
    spec_file = folder / "Beermann1976_Fig2.json"
    spec = json.loads(spec_file.read_text(encoding="utf-8"))
    spec["evil"] = "</script><b>x</b> <!-- y"
    spec_file.write_text(json.dumps(spec), encoding="utf-8")
    report.create_report(tmp_path)
    html = _html(tmp_path / "Beermann1976" / "Beermann1976.html")
    assert "evil" not in html
    text = (folder / "Beermann1976_Fig2.spec.js").read_text(encoding="utf-8")
    assert (
        json.loads(text[text.index(",") + 1 : text.rindex(");")])["evil"]
        == (spec["evil"])
    )
    _assert_balanced(html)


def test_index_thumbnails(report_dir: Path) -> None:
    """The index keeps lazy thumbnails of the svg files, with their specs beside it.

    A lazy image reserves its size, so the page does not jump as it loads.
    """
    html = _html(report_dir / "index.html")
    assert "<svg" not in html
    for fig in FIGURES:
        name = f"Beermann1976/Beermann1976_{fig}"
        assert re.search(
            rf'<img loading="lazy" src="{name}\.svg" alt="{fig}" width="\d+" height="\d+">',
            html,
        ), fig
        assert f'data-figure-spec-src="{name}.spec.js"' in html


def test_latex_report_uses_png(report_dir: Path) -> None:
    """The LaTeX report copies the png files and never the svg."""
    tex = (report_dir / "index.tex").read_text(encoding="utf-8")
    assert ".png}" in tex
    assert ".svg" not in tex


HOOK_EXPERIMENT = """
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.model import AbstractModel
from sbmlsim.plot import Chart
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.simulation import Simulation
from sbmlsim.task import Task


class Hooked(SimulationExperiment):
    def models(self):
        return {"m": AbstractModel(source=REPRESSILATOR_SBML)}

    def simulations(self):
        return {"sim": Simulation(end=20, steps=20)}

    def tasks(self):
        return {"task": Task(model="m", simulation="sim")}

    def charts(self):
        chart = Chart(title="custom")
        chart.plot().curve([0.0, 1.0], [0.0, 1.0], label="line")
        return {"custom": chart}
"""


def _hooked_page(tmp_path: Path, formats: list[str]) -> str:
    """Run an experiment with a figure of the hook and read its page."""
    namespace: dict[str, object] = {}
    exec(HOOK_EXPERIMENT, namespace)
    experiment_class = namespace["Hooked"]
    assert isinstance(experiment_class, type)
    assert issubclass(experiment_class, SimulationExperiment)
    runner = ExperimentRunner(experiment_class, simulator=Simulator(), on_error="raise")
    results = runner.run_experiments(
        output_path=tmp_path, save_results=False, figure_formats=formats
    )
    ExperimentReport(results).create_report(
        tmp_path, report_type=ExperimentReport.ReportType.HTML
    )
    return _html(tmp_path / "Hooked" / "Hooked.html")


def test_a_png_only_figure_is_an_image(tmp_path: Path) -> None:
    """A figure written as PNG only has no SVG to inline and shows the PNG."""
    html = _hooked_page(tmp_path, ["png"])
    block = re.search(r"<figure>(.*?)</figure>", html, re.DOTALL)
    assert block
    assert re.search(r'<img [^>]*src="Hooked_custom\.png"', block.group(1))
    assert "data-figure" not in html
    assert "<svg" not in block.group(1)
    assert "svg</a>" not in html


def test_a_chart_of_the_hook_is_shown_with_its_spec(tmp_path: Path) -> None:
    """A chart of the hook is shown as the other figures, its SVG with its spec."""
    html = _hooked_page(tmp_path, ["svg", "png"])
    assert 'data-figure-spec-src="Hooked_custom.spec.js"' in html
    assert 'href="Hooked_custom.png"' in html


def test_the_figures_have_their_legends(report_dir: Path) -> None:
    """The experiment page and the index show the legend of every figure."""
    html = _html(report_dir / "Beermann1976" / "Beermann1976.html")
    index = _html(report_dir / "index.html")
    data = json.loads(
        (report_dir / "Beermann1976" / "Beermann1976.json").read_text(encoding="utf-8")
    )
    for fig in FIGURES:
        legend = data["figures"][fig]["caption"]
        assert legend.endswith(".")
        assert f"<figcaption>{legend}</figcaption>" in html
        assert f'<span class="mono">{fig}</span>: {legend}</figcaption>' in index
