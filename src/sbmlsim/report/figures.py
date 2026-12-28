"""The figures of the reports: saved with their spec, shown with it on a page.

A figure of a report is a `Chart` of the renderer of sbmlsim-core, saved as
its image (`svg` or `png`) and its spec (`json`), see `save_figure`. A page
shows the image of a figure, and of an SVG with its spec the script of its
spec beside it, see `page_figure`: `<figure data-figure="<key>"
data-figure-spec-src="<key>.spec.js">` holds the image, and the script, which
`write_spec_script` writes next to the SVG, carries the spec. The script
`figures.js` beside the pages of a report (`write_figure_script`, the script
of sbmlsim-core, which carries its renderer) loads the spec of a figure when
it comes near the viewport, draws it again as an SVG in place of the image
and makes it interactive: a click on a legend entry hides its group, a click
on a curve selects it and the point under the pointer is read out. It loads
nothing but the specs beside the pages, so a report is read from `file://`
as well, and a page without the script shows the images.

The spec a page loads is the one of the file with the digits its figure
shows, see `page_spec`, written without whitespace (the file holds the long
columns of its lines as the base64 of their doubles, the page the rounded
numbers of its lines as decimals; a line the page keeps, e.g. a curve with
error bars, is as in the file), and neither it nor the
SVG is a copy inside the page: a line of an uncertainty run is drawn once per
draw, and the numbers of the spec with the 17 digits of a double and its
indentation, together with the copy of the SVG, made the page of the HCTZ
experiment over its draws 53 MB. The page of an experiment of the lenvatinib
model shrank from 160 kB to 46 kB when its spec moved beside it, and the
index of its report, which shows the figures of every experiment, carries the
numbers of none of them.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from sbmlsim import parallel
from sbmlsim.atomic import write_text_atomic
from sbmlsim.engine import core_module, import_core

if TYPE_CHECKING:
    from sbmlsim.plot.chart import Chart

logger = logging.getLogger(__name__)

__all__ = [
    "FIGURE_SCRIPT",
    "IMAGE_FORMATS",
    "MAX_PNG_PIXELS",
    "SPEC_SCRIPT_SUFFIX",
    "figure_script",
    "page_figure",
    "page_spec",
    "png_resolution",
    "save_figure",
    "spec_script_path",
    "write_figure_script",
    "write_spec_script",
]

#: the formats a figure of a report is saved in
IMAGE_FORMATS: tuple[str, ...] = ("svg", "png")

#: the script which makes the figures of the pages of a report interactive,
#: beside the pages, see `write_figure_script`
FIGURE_SCRIPT: Final = "figures.js"

#: the suffix of the script of the spec of a figure, beside its image, which
#: `FIGURE_SCRIPT` loads when the figure comes near the viewport
SPEC_SCRIPT_SUFFIX: Final = ".spec.js"


#: the resolution of a PNG which is the one of the figure itself
FIGURE_DPI: Final = "figure"


#: the most pixels of a PNG, the limit of an image of the renderer of
#: sbmlsim-core (64 Mpx), see `png_resolution`
MAX_PNG_PIXELS: Final = 64 * 1024 * 1024


def _png_pixels(width: float, height: float, dpi: float) -> int:
    """Get the pixels of the PNG of a figure of a drawn size at a resolution."""
    scale = dpi / 72.0
    return math.ceil(width * scale) * math.ceil(height * scale)


def png_resolution(chart: Chart, dpi: float | None = None, name: str = "") -> float:
    """Get the resolution of the PNG of a figure, which the renderer draws.

    A PNG has at most `MAX_PNG_PIXELS` pixels, the drawn size of the figure
    (`figure_geometry`) times `dpi / 72` in both directions. A figure too large
    for the resolution, e.g. one of very many panels, is drawn at the largest
    whole resolution whose PNG has no more pixels, with a warning, instead of
    no PNG at all; its SVG and its spec are the whole figure at any size.

    Args:
        chart: the figure.
        dpi: the resolution, the default of the chart without, see
            `Chart.png`.
        name: the name of the figure in the warning, e.g. its file.

    Returns:
        The resolution, `dpi` for a PNG within the limit.
    """
    from sbmlsim.plot.chart import DEFAULT_DPI

    if dpi is None:
        dpi = DEFAULT_DPI if chart.dpi is None else chart.dpi
    dpi = float(dpi)
    geometry = import_core().figure_geometry(chart.to_json())
    width, height = float(geometry["width"]), float(geometry["height"])
    pixels = _png_pixels(width, height, dpi)
    if pixels <= MAX_PNG_PIXELS:
        return dpi
    lower = float(math.floor(72.0 * math.sqrt(MAX_PNG_PIXELS / (width * height))))
    while lower > 1.0 and _png_pixels(width, height, lower) > MAX_PNG_PIXELS:
        lower -= 1.0
    logger.warning(
        "The PNG of the figure %sis drawn at %g dpi instead of %g dpi: it "
        "would be %.0f Mpx, more than the %d Mpx of an image; its SVG and its "
        "spec are the whole figure.",
        f"'{name}' " if name else "",
        lower,
        dpi,
        pixels / 2**20,
        MAX_PNG_PIXELS // 2**20,
    )
    return lower


def save_figure(
    chart: Chart, path: Path, png_dpi: float | str | None = None
) -> list[Path]:
    """Save a figure as its image and its spec.

    Args:
        chart: the figure.
        path: the image, its suffix `.svg` or `.png`; the spec is written
            next to it with the suffix `.json`.
        png_dpi: the resolution of a PNG: of the image of a `.png` path, the
            default of the chart without, and of a PNG copy of an SVG, which
            is written only with it, e.g. for LaTeX, which includes no SVG;
            `"figure"` is the resolution of the figure itself. A PNG which
            would exceed `MAX_PNG_PIXELS` at it is drawn at a lower one, see
            `png_resolution`.

    Returns:
        The files written, the image first.

    Raises:
        ValueError: for a path of another suffix.
    """
    suffix = path.suffix.lower().lstrip(".")
    if suffix not in IMAGE_FORMATS:
        raise ValueError(
            f"A figure of a report is saved as {' or '.join(IMAGE_FORMATS)}, "
            f"not as '{path.suffix}': '{path}'."
        )
    dpi = None if png_dpi == FIGURE_DPI else png_dpi
    if isinstance(dpi, str):
        raise ValueError(f"The resolution of a PNG is a number or '{FIGURE_DPI}'.")
    threads = parallel.png_threads()
    png = path.with_suffix(".png")
    written_png = suffix == "png" or png_dpi is not None
    if written_png:
        dpi = png_resolution(chart, dpi, name=str(png))
    save_many = getattr(chart, "save_many", None)
    if save_many is not None:
        paths = [path, path.with_suffix(".json")]
        if suffix != "png" and png_dpi is not None:
            paths.append(png)
        return save_many(paths, dpi=dpi, threads=threads)
    written = [
        chart.save(path, dpi=dpi, threads=threads),
        chart.save(path.with_suffix(".json")),
    ]
    if suffix != "png" and png_dpi is not None:
        written.append(chart.save(png, dpi=dpi, threads=threads))
    return written


#: the significant digits of a number of a line of the spec a page carries,
#: of the smaller of the number and the span of its axis, see `page_spec`
PAGE_DIGITS: Final = 6

#: the columns of the lines of a spec on the y axis of their element by its
#: kind, next to their `x`
_LINE_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = {
    "curve": ("y",),
    "band": ("low", "high", "median"),
    "area": ("from", "to"),
}

#: the bound below which a double holds every integer and its rounding to an
#: integer is exact (2**53 is the largest), beyond which a number is kept
_EXACT: Final = 2.0**52

#: the significant digits of a value the read-out of `figures.js` shows
#: (`formatValue` of sbmlsim-core: `toPrecision(4)`, `toExponential(3)`)
READOUT_DIGITS: Final = 4

#: the magnitudes between which the read-out writes a value as a decimal and
#: outside of which in the exponential notation
_READOUT_DECIMAL: Final = (1e-3, 1e5)


def page_spec(spec: Mapping[str, Any], digits: int = PAGE_DIGITS) -> dict[str, Any]:
    """Get the spec of a figure with the digits a page shows of its lines.

    The numbers of the lines (the columns of the curves, bands and areas) are
    rounded to `digits` significant digits of the smaller of the number and
    the span of its axis (on a logarithmic axis of the number times the span
    in decades, at most one): the error is at most `5e-6` of the span with
    the default, which moves a point of a panel of a thousand pixels by
    `0.005` pixels, below the hundredth of a pixel the SVG writes and the
    tolerance of the thinning of the lines, and at most `5e-6` of the number.
    A number whose read-out of four digits would change keeps its bits
    (`_read_otherwise`), so the read-out of every point is the one of the
    file. What derives the axes keeps its bits: the smallest and the largest
    value of a column (also of the points inside the ends the spec gives the
    x axis), the points around such an end, and a number whose rounding would
    cross an end or leave the extent of its column, so the limits and the
    ticks of the figure do not move. Every other element and every other
    field is kept, also a line in the coordinates of the axes and a curve
    with error bars, whose ends `v ± err` the axes span as well (data points,
    few numbers).

    Args:
        spec: a `figure/1` spec.
        digits: the significant digits.

    Returns:
        A new spec, whose plots and lines are new dictionaries.
    """
    out = dict(spec)
    if isinstance(spec.get("plots"), list):
        out["plots"] = [_page_plot(plot, digits) for plot in spec["plots"]]
    return out


def _page_plot(plot: Mapping[str, Any], digits: int) -> dict[str, Any]:
    """Get a plot of a spec with its lines rounded, see `page_spec`."""
    out = dict(plot)
    elements = plot.get("elements")
    if not isinstance(elements, list):
        return out
    lines = {
        i: ("x", *(c for c in _LINE_COLUMNS[e["kind"]] if e.get(c) is not None))
        for i, e in enumerate(elements)
        if e.get("kind") in _LINE_COLUMNS
        and e.get("x") is not None
        and e.get("coordinates", "data") == "data"
        and e.get("xerr") is None
        and e.get("yerr") is None
    }
    if not lines:
        return out
    x_axis = plot.get("x") or {}
    columns = {i: {c: _array(elements[i][c]) for c in cs} for i, cs in lines.items()}
    window = {i: _inside(x_axis, a["x"]) for i, a in columns.items()}
    spans = {"x": _span(x_axis, [a["x"] for a in columns.values()])}
    for name in {elements[i].get("axis", "y") for i in lines}:
        axis = plot.get(name) or {}
        values = [
            a[c][window[i]]
            for i, a in columns.items()
            if elements[i].get("axis", "y") == name
            for c in lines[i][1:]
        ]
        spans[name] = _span(axis, values)
    rounded = list(elements)
    for i, element in enumerate(elements):
        if i not in lines:
            continue
        name = element.get("axis", "y")
        kept = _around_ends(window[i])
        new = dict(element)
        for c in lines[i]:
            axis_name = "x" if c == "x" else name
            axis = plot.get(axis_name) or {}
            if axis.get("scale", "linear") not in ("linear", "log"):
                continue
            inside = None if c == "x" else window[i]
            values = _rounded(
                columns[i][c], axis, spans[axis_name], digits, kept, inside
            )
            new[c] = [None if math.isnan(v) else v for v in values.tolist()]
        rounded[i] = new
    out["elements"] = rounded
    return out


def _array(values: Sequence[float | None] | Mapping[str, str]) -> np.ndarray:
    """Get the values of a column as numbers, a gap `NaN`.

    A column is an array of numbers and `None`, or since sbmlsim-core 0.78.0
    the base64 of its doubles, `{"f64": "<base64>"}`, which the spec of a
    file holds for the long columns of its lines (`Chart.to_json`).
    """
    return core_module("chart").column_values(values)


def _ends(axis: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """Get the ends the spec of an axis gives, its `frame` without `min`/`max`."""
    low, high = axis.get("min"), axis.get("max")
    frame = axis.get("frame")
    if frame is not None and low is None and high is None:
        low, high = frame["low"], frame["high"]
    return low, high


def _inside(axis: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """Get whether the points are within the ends the spec gives the x axis."""
    low, high = axis.get("min"), axis.get("max")
    inside = np.ones(x.shape, dtype=bool)
    if low is not None:
        inside &= x >= low
    if high is not None:
        inside &= x <= high
    return inside


def _shown(axis: Mapping[str, Any], values: np.ndarray) -> np.ndarray:
    """Get whether values are points of an axis: finite, positive on a log one."""
    shown = np.isfinite(values)
    if axis.get("scale") == "log":
        shown &= values > 0
    return shown


def _span(axis: Mapping[str, Any], values: list[np.ndarray]) -> float:
    """Get the span of an axis in its coordinates, `inf` for none.

    The span is the one of the ends the spec gives, else of the values shown
    within them, in decades on a logarithmic axis and at most its
    `max_decades`: never more than the span the renderer draws.
    """
    log = axis.get("scale") == "log"
    low, high = _ends(axis)
    smallest, largest = math.inf, -math.inf
    for v in values:
        shown = _shown(axis, v)
        if low is not None:
            shown &= v >= low
        if high is not None:
            shown &= v <= high
        if shown.any():
            smallest = min(smallest, float(v[shown].min()))
            largest = max(largest, float(v[shown].max()))
    lo = smallest if low is None else low
    hi = largest if high is None else high
    if log:
        if not (lo > 0 and hi > 0):
            return math.inf
        decades = axis.get("max_decades")
        span = math.log10(hi) - math.log10(lo)
        return min(span, 6.0 if decades is None else float(decades))
    span = hi - lo
    return span if math.isfinite(span) and span > 0 else math.inf


def _around_ends(inside: np.ndarray) -> np.ndarray:
    """Get the points of a line around an end the spec gives the x axis.

    The renderer cuts a line at such an end and interpolates the point where
    it crosses it from the two points around it, which keep their bits.
    """
    kept = np.zeros(inside.shape, dtype=bool)
    crossing = inside[1:] != inside[:-1]
    kept[1:] |= crossing
    kept[:-1] |= crossing
    return kept


def _extremes(values: np.ndarray, shown: np.ndarray) -> tuple[float, float]:
    """Get the smallest and the largest value shown, `NaN` for none."""
    if not shown.any():
        return math.nan, math.nan
    return float(values[shown].min()), float(values[shown].max())


def _read_otherwise(values: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Get the rounded numbers whose read-out may differ from the one of theirs.

    The read-out rounds a value to `READOUT_DIGITS` significant digits, a tie
    away from zero. A rounding of the value to at least one more digit is
    monotone and has every half of the last digit of the read-out on its
    grid, so it changes the read-out only when it lands on such a half, where
    the binary number decides, or when it crosses a magnitude at which the
    read-out changes its notation. Such a number and one whose read-out digit
    differs in an approximate computation are marked, so with `PAGE_DIGITS`
    the read-out of every number is the one of the file.

    Args:
        values: the numbers.
        out: the rounded numbers.

    Returns:
        Whether a rounded number keeps the bits of its number.
    """
    changed = (out != values) & np.isfinite(values) & (values != 0)
    magnitude = np.abs(np.where(changed, values, 1.0))
    unit = np.power(10.0, np.floor(np.log10(magnitude)) - (READOUT_DIGITS - 1))
    before = magnitude / unit
    after = np.abs(np.where(changed, out, 1.0)) / unit
    half = np.abs(after - np.floor(after) - 0.5) < 1e-6
    digit = np.floor(before + 0.5) != np.floor(after + 0.5)
    notation = np.zeros(values.shape, dtype=bool)
    for bound in _READOUT_DECIMAL:
        notation |= (magnitude < bound) != (np.abs(out) < bound)
    return changed & (half | digit | notation)


def _rounded(
    values: np.ndarray,
    axis: Mapping[str, Any],
    span: float,
    digits: int,
    kept: np.ndarray,
    inside: np.ndarray | None,
) -> np.ndarray:
    """Get the values of a column of a line rounded, see `page_spec`.

    Args:
        values: the column, a gap `NaN`.
        axis: the spec of its axis.
        span: the span of the axis in its coordinates, `inf` for none.
        digits: the significant digits.
        kept: the points which keep their bits.
        inside: the points inside the ends the spec gives the x axis, for a
            column on a y axis.
    """
    shown = _shown(axis, values)
    magnitude = np.abs(values)
    if axis.get("scale") == "log":
        magnitude = magnitude * min(1.0, span)
    elif math.isfinite(span):
        magnitude = np.minimum(magnitude, span)
    with np.errstate(divide="ignore", invalid="ignore"):
        exponent = np.floor(np.log10(magnitude)) - (digits - 1)
    usable = shown & np.isfinite(exponent) & (np.abs(exponent) <= 300) & ~kept
    out = values.copy()
    e = exponent[usable]
    v = values[usable]
    scale = np.power(10.0, np.abs(e))
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.where(e < 0, v * scale, v / scale)
        r = np.where(e < 0, np.round(scaled) / scale, np.round(scaled) * scale)
    out[usable] = np.where(np.abs(scaled) < _EXACT, r, v)

    # the read-out of four digits is the one of the number
    keep = _read_otherwise(values, out)

    # what derives the limits of the axes keeps its bits
    low, high = _ends(axis)
    subsets = [shown] if inside is None else [shown, shown & inside]
    for subset in subsets:
        smallest, largest = _extremes(values, subset)
        keep |= subset & ((values == smallest) | (values == largest))
        keep |= subset & ((out < smallest) | (out > largest))
    for end in (low, high):
        if end is not None:
            keep |= (values < end) != (out < end)
            keep |= (values > end) != (out > end)
    out[keep] = values[keep]
    return out


def spec_script_path(path: Path) -> Path:
    """Get the path of the script of the spec of a figure.

    Args:
        path: the image of the figure, see `save_figure`.

    Returns:
        The path of its script, the image with `SPEC_SCRIPT_SUFFIX`.
    """
    return path.with_name(path.stem + SPEC_SCRIPT_SUFFIX)


def write_spec_script(path: Path) -> Path:
    """Write the spec of a saved figure as the script of a page beside it.

    The script calls `sbmlsimCore.figureSpec` with itself and the spec with
    the digits its figure shows (`page_spec`), which `figures.js` loads when
    the figure comes near the viewport (`figureSpec` of sbmlsim-core).

    Args:
        path: the image of the figure, see `save_figure`; its spec is the
            file with the suffix `.json`.

    Returns:
        The path of the script, see `spec_script_path`.
    """
    spec = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return _write_spec_script(path, spec)


def _write_spec_script(path: Path, spec: Mapping[str, Any]) -> Path:
    """Write a parsed figure, sharing the input with the page dimensions."""
    text = json.dumps(page_spec(spec), allow_nan=False, separators=(",", ":"))
    script = f"sbmlsimCore.figureSpec(document.currentScript,{text});\n"
    out = spec_script_path(path)
    # a script which is there with the same text is kept, so a page which is
    # written again, e.g. the index of a report next to the page of every
    # experiment, reads the file it read before
    if out.is_file() and out.read_text(encoding="utf-8") == script:
        return out
    write_text_atomic(out, script)
    return out


def page_figure(path: Path, prefix: str = "") -> dict[str, Any]:
    """Write the script of the spec of a saved figure and get it for a page.

    Args:
        path: the image of the figure, see `save_figure`.
        prefix: the path of the directory of the figure on the page, e.g.
            `"<experiment>/"` on the index of a report, empty for a page in
            the directory of the figure itself.

    Returns:
        `spec_src`, the script of its spec on the page (`write_spec_script`),
        and `width` and `height`, the size of the figure in pixels, which the
        image of the page reserves before it is loaded, for an SVG with its
        spec next to it, which `figures.js` draws; empty otherwise, e.g. for
        a PNG, which a page shows as an image only.
    """
    path_spec = path.with_suffix(".json")
    if path.suffix.lower() != ".svg" or not path.is_file() or not path_spec.is_file():
        return {}
    spec = json.loads(path_spec.read_text(encoding="utf-8"))
    script = _write_spec_script(path, spec)
    size = {k: round(spec[k]) for k in ("width", "height") if spec.get(k)}
    return {"spec_src": f"{prefix}{script.name}", **size}


@cache
def figure_script() -> str:
    """Get the script of the figures of a report, once per process.

    Returns:
        `sbmlsim_core.web.figure_script()`: the inline build of the JavaScript
        host of sbmlsim-core with its renderer, which hydrates every figure
        of a page when it is loaded.
    """
    web = core_module("web")
    return str(web.figure_script())


def write_figure_script(folder: Path) -> Path:
    """Write the script of the figures of a report beside its pages.

    A script which is there with the same text is kept, so the pages of a
    report written again read the file they read before.

    Args:
        folder: the directory of the report.

    Returns:
        The path of the script, `FIGURE_SCRIPT` in the directory.
    """
    path = folder / FIGURE_SCRIPT
    text = figure_script()
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return path
    write_text_atomic(path, text)
    return path
