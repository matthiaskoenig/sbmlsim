"""Test the figures of the reports: saved with their spec, shown with it."""

import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim.plot import Chart, ChartAxis
from sbmlsim.report import figures
from sbmlsim.report.figures import (
    FIGURE_SCRIPT,
    MAX_PNG_PIXELS,
    SPEC_SCRIPT_SUFFIX,
    page_figure,
    page_spec,
    png_resolution,
    save_figure,
    spec_script_path,
    write_figure_script,
)


def _spec_text(path: Path) -> str:
    """Get the JSON of the spec in the script of a figure beside it."""
    text = spec_script_path(path).read_text(encoding="utf-8")
    assert text.startswith("sbmlsimCore.figureSpec(document.currentScript,")
    inner = text.removeprefix("sbmlsimCore.figureSpec(document.currentScript,")
    return inner.rstrip("\n").removesuffix(");")


def _spec_of(path: Path) -> dict[str, Any]:
    """Get the spec of the script of a figure beside it."""
    return json.loads(_spec_text(path))


def _chart() -> Chart:
    chart = Chart(title="a </script> title")
    chart.plot().curve([0.0, 1.0], [1.0, 2.0], label="curve")
    return chart


def test_a_figure_is_saved_with_its_spec(tmp_path: Path) -> None:
    pytest.importorskip("sbmlsim_core")
    written = save_figure(_chart(), tmp_path / "f.svg")
    assert written == [tmp_path / "f.svg", tmp_path / "f.json"]
    spec = json.loads((tmp_path / "f.json").read_text(encoding="utf-8"))
    assert spec["contract"] == "figure/1"
    assert not (tmp_path / "f.png").exists()


def test_a_png_copy_with_a_resolution(tmp_path: Path) -> None:
    pytest.importorskip("sbmlsim_core")
    written = save_figure(_chart(), tmp_path / "f.svg", png_dpi=100.0)
    assert written[-1] == tmp_path / "f.png"
    png = save_figure(_chart(), tmp_path / "g.png", png_dpi=100.0)
    assert png == [tmp_path / "g.png", tmp_path / "g.json"]


def _png_size(path: Path) -> tuple[int, int]:
    """Get the width and the height of a PNG from its header."""
    header = path.read_bytes()[:24]
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def test_the_png_of_a_figure_too_large_for_its_resolution_is_drawn_smaller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A PNG beyond the pixels of an image takes a lower resolution (#944).

    The renderer refuses an image of more than 64 Mpx; the figure is drawn at
    the largest resolution within it, with a warning, its SVG and spec whole.
    The limit is lowered here, a PNG of 64 Mpx takes seconds.
    """
    pytest.importorskip("sbmlsim_core")
    assert MAX_PNG_PIXELS == 64 * 1024 * 1024
    chart = _chart()
    # the size of the chart is 640 by 480 px at 72 dpi
    assert png_resolution(chart, 300.0) == 300.0
    monkeypatch.setattr(figures, "MAX_PNG_PIXELS", 1_000_000)
    dpi = png_resolution(chart, 300.0, name="f.png")
    assert dpi == int(dpi) and 100.0 < dpi < 300.0
    assert "'f.png' is drawn at" in caplog.text

    written = save_figure(chart, tmp_path / "f.svg", png_dpi=300.0)
    assert written[-1] == tmp_path / "f.png"
    width, height = _png_size(tmp_path / "f.png")
    assert width * height <= 1_000_000
    # one dpi more would exceed the limit, the PNG is as large as it can be
    assert (
        math.ceil(width * (dpi + 1) / dpi) * math.ceil(height * (dpi + 1) / dpi)
        > 1_000_000
    )
    assert (tmp_path / "f.svg").read_text(encoding="utf-8").startswith("<svg")
    save_figure(chart, tmp_path / "g.png", png_dpi=300.0)
    assert _png_size(tmp_path / "g.png") == (width, height)


def test_another_format_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="svg or png"):
        save_figure(_chart(), tmp_path / "f.pdf")


def test_a_figure_of_a_page_is_its_spec_beside_it(tmp_path: Path) -> None:
    """A page loads the spec of an SVG, both are files beside it."""
    pytest.importorskip("sbmlsim_core")
    save_figure(_chart(), tmp_path / "f.svg", png_dpi=72.0)
    fields = page_figure(tmp_path / "f.svg")
    assert sorted(fields) == ["height", "spec_src", "width"]
    assert (fields["width"], fields["height"]) == (504, 360)
    assert fields["spec_src"] == f"f{SPEC_SCRIPT_SUFFIX}"
    assert _spec_of(tmp_path / "f.svg")["title"] == "a </script> title"
    # the figure of a page in another directory names the one of the figure
    assert page_figure(tmp_path / "f.svg", "exp/")["spec_src"] == (
        f"exp/f{SPEC_SCRIPT_SUFFIX}"
    )
    # a PNG and a figure without its spec are shown as images
    assert page_figure(tmp_path / "f.png") == {}
    (tmp_path / "f.json").unlink()
    assert page_figure(tmp_path / "f.svg") == {}


def test_the_script_of_a_spec_is_written_once(tmp_path: Path) -> None:
    """The script of a figure which is there with the same text is kept."""
    pytest.importorskip("sbmlsim_core")
    save_figure(_chart(), tmp_path / "f.svg")
    page_figure(tmp_path / "f.svg")
    path = spec_script_path(tmp_path / "f.svg")
    before = path.stat().st_mtime_ns
    page_figure(tmp_path / "f.svg", "exp/")
    assert path.stat().st_mtime_ns == before


def test_the_figure_script_is_written_once(tmp_path: Path) -> None:
    """The script of a report directory is written when it is missing or other."""
    pytest.importorskip("sbmlsim_core")
    path = write_figure_script(tmp_path)
    assert path == tmp_path / FIGURE_SCRIPT
    text = path.read_text(encoding="utf-8")
    assert "hydrateFigures" in text and "atob" in text
    before = path.stat().st_mtime_ns
    assert write_figure_script(tmp_path) == path
    assert path.stat().st_mtime_ns == before
    path.write_text("stale", encoding="utf-8")
    write_figure_script(tmp_path)
    assert path.read_text(encoding="utf-8") == text


#: a number of a JSON text
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _lines_chart() -> Chart:
    """Get a chart of long lines: curves of many draws, a band, an area and a log axis."""
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 312.0, 2000)
    chart = Chart(800.0, 600.0, rows=2, columns=2)
    plot = chart.plot(0, 0)
    for k in range(20):
        # a pressure around 120, which a span of a few mmHg shows
        y = 120.0 - (2.0 + 0.1 * k) * np.sin(t / 24.0) ** 2 + 1e-3 * rng.random(t.size)
        plot.curve(t, y, width=0.5, opacity=0.1)
    band = chart.plot(0, 1, x=ChartAxis(min=10.0, max=200.0))
    mid = np.exp(-t / 50.0) * (1.0 + 0.01 * rng.random(t.size))
    band.band(t, 0.8 * mid, 1.2 * mid, median=mid, label="band")
    band.area(t, 0.5 * mid, 0.7 * mid, label="area")
    log = chart.plot(1, 0, y=ChartAxis(scale="log"))
    y = np.exp(-t / 10.0) + 1e-9
    log.curve(t, np.where(np.arange(t.size) == 500, math.nan, y), label="decay")
    phase = chart.plot(1, 1)
    for k in range(5):
        c = (1.0 + 0.2 * k) * np.exp(-t / 30.0) * np.sin(t / 3.0) ** 2
        phase.curve(c, 118.0 + c * 0.7 + 1e-4 * rng.random(t.size), width=0.5)
    # data with error bars, whose ends the axes span
    phase.curve(
        t[::200] / 300.0, 117.0 + rng.random(10), yerr=rng.random(10), marker="circle"
    )
    return chart


def _readout(value: float) -> tuple[Any, ...]:
    """Get the read-out of a value by figures.js (`formatValue`).

    Four significant digits of the binary number, a tie away from zero
    (`toPrecision(4)` and `toExponential(3)`), as a decimal from `1e-3` to
    below `1e5` and in the exponential notation otherwise.
    """
    if value == 0 or not math.isfinite(value):
        return (repr(value),)
    exact = Decimal(value)
    exponent = exact.copy_abs().adjusted()
    digits = exact.scaleb(-exponent).quantize(Decimal("1.000"), ROUND_HALF_UP)
    if abs(digits) >= 10:
        digits, exponent = (digits / 10).quantize(Decimal("1.000")), exponent + 1
    decimal = 1e-3 <= abs(value) < 1e5
    return (decimal, str(digits), exponent)


def _without_ids(svg: str) -> str:
    """Get an SVG without the ids of its clip paths, a hash of its spec."""
    return re.sub(r"sbmlsim-[0-9a-f]{12}-", "sbmlsim-", svg)


def _numbers(svg: str) -> list[float]:
    """Get the numbers of an SVG."""
    return [float(n) for n in _NUMBER.findall(svg)]


def _columns(spec: dict[str, Any]) -> list[tuple[str, list[Any]]]:
    """Get the columns of the lines of a spec, an encoded column as an array."""
    spec = pytest.importorskip("sbmlsim_core.chart").plain_spec(spec)
    return [
        (key, element[key])
        for plot in spec["plots"]
        for element in plot["elements"]
        for key in ("x", "y", "low", "high", "median", "from", "to")
        if element.get(key) is not None
    ]


def test_the_spec_of_a_page_is_compact(tmp_path: Path) -> None:
    """A page carries the spec without whitespace and with bounded digits."""
    pytest.importorskip("sbmlsim_core")
    save_figure(_lines_chart(), tmp_path / "f.svg")
    on_disk = (tmp_path / "f.json").read_text(encoding="utf-8")
    page_figure(tmp_path / "f.svg")
    text = _spec_text(tmp_path / "f.svg")
    assert "\n" not in text and ": " not in text and ", " not in text
    # the file holds the long columns of its lines as the base64 of their
    # doubles, the page their rounded numbers as decimals
    assert '{"f64":' in on_disk and '{"f64":' not in text
    decimal = json.dumps(
        pytest.importorskip("sbmlsim_core.chart").plain_spec(json.loads(on_disk)),
        allow_nan=False,
        separators=(",", ":"),
    )
    # the page about half of the decimal JSON of the file, and smaller than
    # the file with its columns encoded; the decimal JSON is compact since
    # sbmlsim-core 0.78.0, so the page is a larger part of it than the 0.45
    # of the indented file it was compared with before
    assert len(text) < 0.5 * len(decimal)
    assert len(text) < len(on_disk)
    # a number of a line has at most the digits of the page and of its axis
    lengths = [len(n.lstrip("-").replace(".", "")) for n in _NUMBER.findall(text)]
    assert sum(lengths) / len(lengths) < 8
    assert json.loads(text) == page_spec(json.loads(on_disk))


def test_the_spec_of_a_page_draws_the_figure(tmp_path: Path) -> None:
    """The figure drawn from the spec of a page is the figure of its file.

    figures.js draws a figure of a page from its spec: the elements, the axes,
    the ticks and their labels are the ones of the SVG of the file, a point is
    at most one hundredth of a pixel apart (the precision of the SVG), and the
    values read out with their four digits are the ones of the file.
    """
    core = pytest.importorskip("sbmlsim_core")
    save_figure(_lines_chart(), tmp_path / "f.svg")
    full = json.loads((tmp_path / "f.json").read_text(encoding="utf-8"))
    page_figure(tmp_path / "f.svg")
    page = _spec_of(tmp_path / "f.svg")
    static = _without_ids((tmp_path / "f.svg").read_text(encoding="utf-8"))
    assert _without_ids(core.render_svg(json.dumps(full))) == static
    drawn = _without_ids(core.render_svg(json.dumps(page)))
    assert drawn != static
    assert _NUMBER.sub("#", drawn) == _NUMBER.sub("#", static)
    a, b = _numbers(static), _numbers(drawn)
    assert len(a) == len(b)
    assert max(abs(u - v) for u, v in zip(a, b, strict=True)) <= 0.01 + 1e-9
    for (key, before), (_, after) in zip(_columns(full), _columns(page), strict=True):
        values = np.array([math.nan if v is None else v for v in before])
        rounded = np.array([math.nan if v is None else v for v in after])
        gaps = np.isnan(values)
        assert np.array_equal(gaps, np.isnan(rounded)), key
        values, rounded = values[~gaps], rounded[~gaps]
        assert np.all(np.abs(rounded - values) <= 5e-6 * np.abs(values) + 1e-300)
        # the extremes, which give the limits of the axes, keep their bits
        assert rounded.min() == values.min() and rounded.max() == values.max()
        # the read-out of four digits is the one of the file
        assert [_readout(v) for v in rounded] == [_readout(v) for v in values], key
    # a curve with error bars keeps its numbers
    bars = [e for p in page["plots"] for e in p["elements"] if e.get("yerr")]
    assert bars and all(
        e == f
        for p, q in zip(full["plots"], page["plots"], strict=True)
        for e, f in zip(p["elements"], q["elements"], strict=True)
        if e.get("yerr")
    )


def test_the_read_out_of_a_page_is_the_one_of_the_file() -> None:
    """A number rounded onto a half of the last digit of its read-out keeps its bits.

    Rounding to six digits lands on a half of the fourth digit for about one
    number in two hundred, where the binary number decides the read-out; such
    numbers, the ones around them and the magnitudes where the read-out
    changes its notation are the cases here, with log-uniform numbers.
    """
    pytest.importorskip("sbmlsim_core")
    rng = np.random.default_rng(3)
    halves = np.array([1.0625, 2.0315, 9.9995, 123.45, 0.0012345, 47.115, 1.5e-6])
    near = np.concatenate([halves * (1 + d) for d in (-3e-7, -1e-9, 1e-9, 3e-7)])
    edges = np.array([0.000999999, 0.00099999949, 99999.99, 99999.9999, 9.9999996])
    common = 10.0 ** rng.uniform(-8, 8, 200_000)
    values = np.concatenate([near, -near, edges, -edges, common])
    columns: dict[str, list[float]] = {
        "x": values.tolist(),
        "y": values[::-1].tolist(),
    }
    spec = {
        "plots": [
            {
                "x": {"scale": "linear"},
                "y": {"scale": "linear"},
                "elements": [{"kind": "curve", **columns}],
            }
        ]
    }
    curve = page_spec(spec)["plots"][0]["elements"][0]
    for key, before in columns.items():
        after = curve[key]
        assert sum(a != b for a, b in zip(after, before, strict=True)) > 0.9 * len(
            before
        )
        assert [_readout(v) for v in after] == [_readout(v) for v in before], key


def test_the_spec_of_a_page_keeps_the_ends_of_the_x_axis() -> None:
    """The points around a given end of the x axis keep their bits."""
    pytest.importorskip("sbmlsim_core")
    x = [0.0, 0.33333333333333331, 0.66666666666666663, 1.0000000000000002, 1.5]
    y = [
        1.1111111111111112,
        2.2222222222222223,
        3.3333333333333335,
        4.444444444444445,
        9.0,
    ]
    spec = {
        "plots": [
            {
                "x": {"scale": "linear", "max": 1.0},
                "y": {"scale": "linear"},
                "elements": [
                    {"kind": "curve", "x": x, "y": y},
                    {"kind": "text", "x": 0.123456789},
                    {"kind": "curve", "coordinates": "axes", "x": x, "y": y},
                ],
            }
        ]
    }
    page = page_spec(spec)
    curve, text, axes = page["plots"][0]["elements"]
    # an element which is no line of the data is kept
    assert text == {"kind": "text", "x": 0.123456789}
    assert axes == spec["plots"][0]["elements"][2]
    # the last point inside the end and the first beyond it keep their bits,
    # and so does the smallest and the largest value
    assert curve["x"] == [0.0, 0.333333, 0.66666666666666663, 1.0000000000000002, 1.5]
    assert curve["y"][2:4] == y[2:4]
    assert curve["y"][1] == 2.22222
    assert spec["plots"][0]["elements"][0]["x"] == x


class _Saved:
    """A chart which records the threads of the files it saves.

    Its spec, which gives the size of its PNG, is the one of `_chart`.
    """

    dpi = None

    def __init__(self) -> None:
        self.threads: list[Any] = []

    def to_json(self) -> str:
        return _chart().to_json()

    def save(self, path: Path, dpi: Any = None, threads: Any = None) -> Path:
        self.threads.append(threads)
        return path


def test_the_figures_are_drawn_on_the_png_threads_of_the_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A report and an experiment draw a PNG on `parallel.png_threads`."""
    from sbmlsim import parallel
    from sbmlsim.experiment import SimulationExperiment

    monkeypatch.setattr(parallel, "png_threads", lambda: 3)
    chart = _Saved()
    save_figure(chart, tmp_path / "f.svg", png_dpi=100)  # ty: ignore[invalid-argument-type]
    assert chart.threads == [3, None, 3]

    class Experiment:
        sid = "e"
        _figure_path = SimulationExperiment._figure_path

    chart = _Saved()
    paths = SimulationExperiment._save_chart(
        Experiment(),  # ty: ignore[invalid-argument-type]
        tmp_path,
        "fig",
        chart,  # ty: ignore[invalid-argument-type]
        ["svg", "png"],
        None,
    )
    assert paths == [tmp_path / "e_fig.svg", tmp_path / "e_fig.png"]
    assert chart.threads == [3, 3]


def test_the_spec_of_a_page_reads_the_encoded_columns() -> None:
    """An encoded column is rounded as a column of numbers, a gap is `null`.

    A line the page keeps, a curve with error bars or a column on an axis
    which is neither linear nor log, keeps its columns as the file has them,
    encoded, which the figure script reads as well.
    """
    chart = pytest.importorskip("sbmlsim_core.chart")
    x = np.linspace(0.0, 1.0, 100)
    y = math.sqrt(2.0) * (1.0 + x)
    gaps = y.copy()
    gaps[10], gaps[20] = math.nan, math.inf
    encoded = {"x": chart.encode_column(x), "y": chart.encode_column(gaps)}
    errors = {
        "kind": "curve",
        "x": chart.encode_column(x),
        "y": chart.encode_column(y),
        "yerr": chart.encode_column(np.full(100, 0.1)),
    }
    area = {
        "kind": "area",
        "x": chart.encode_column(x),
        "from": chart.encode_column(0.5 * y),
        "to": chart.encode_column(y),
    }
    category = {"kind": "curve", "x": chart.encode_column(x), "y": encoded["y"]}
    spec = {
        "plots": [
            {
                "x": {"scale": "linear"},
                "y": {"scale": "linear"},
                "elements": [{"kind": "curve", **encoded}, errors, area],
            },
            {
                "x": {"scale": "linear"},
                "y": {"scale": "category"},
                "elements": [category],
            },
        ]
    }
    page = page_spec(spec)
    curve, kept, rounded = page["plots"][0]["elements"]
    assert all(isinstance(curve[c], list) for c in ("x", "y"))
    assert curve["y"][10] is None and curve["y"][20] is None
    finite = [i for i in range(100) if i not in (10, 20)]
    assert [_readout(curve["y"][i]) for i in finite] == [_readout(y[i]) for i in finite]
    assert kept == errors
    assert all(isinstance(rounded[c], list) for c in ("x", "from", "to"))
    assert [_readout(v) for v in rounded["to"]] == [_readout(v) for v in y]
    # the x of a line on a category axis is rounded, its y is kept encoded
    (other,) = page["plots"][1]["elements"]
    assert isinstance(other["x"], list) and other["y"] == encoded["y"]
    json.dumps(page, allow_nan=False)
