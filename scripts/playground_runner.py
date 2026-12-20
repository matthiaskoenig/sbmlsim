"""Run an editable Python cell and expose its ScanResult in the documentation."""

import ast
import inspect
import json
import linecache
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from typing import Any

import numpy as np

from sbmlsim.result import ScanResult


def _numbers(values: np.ndarray) -> list[float | None]:
    """Preserve gaps without serializing nonfinite JSON numbers."""
    return [float(v) if np.isfinite(v) else None for v in values]


def _outputs(
    result: ScanResult, title: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate units and keep the labels of each scanned condition."""
    unit = result.units.get("time")
    xlabel = f"Time ({unit})" if unit else "Time"
    groups: dict[str, list[dict[str, Any]]] = {}
    time = result.array("time")
    for name in result.variables:
        data = result.array(name)
        if data.ndim != len(result.dims) + 1:
            continue
        curves = groups.setdefault(result.units.get(name) or "Value", [])
        for index in np.ndindex(data.shape[:-1]):
            labels = [
                str(result.array(dim)[i])
                for dim, i in zip(result.dims, index, strict=True)
            ]
            x = time[index] if time.ndim > 1 else time
            curves.append(
                {
                    "name": " · ".join([name, *labels]),
                    "x": _numbers(x),
                    "y": _numbers(data[index]),
                }
            )
    plots = []
    tables = []
    for ylabel, series in groups.items():
        plots.append(
            {"title": title, "xLabel": xlabel, "yLabel": ylabel, "series": series}
        )
        # A long-form table also covers scans with different time grids.
        rows = [
            [line["name"], x, y]
            for line in series
            for x, y in zip(line["x"], line["y"], strict=True)
            if x is not None
        ]
        tables.append(
            {"title": title, "columns": ["Output", xlabel, ylabel], "rows": rows}
        )
    return plots, tables


async def run_cell(code: str, uploaded_sbml: str = "") -> str:
    """Execute a fresh namespace with top-level await, as in a notebook."""
    env: dict[str, Any] = {"__name__": "__main__", "uploaded_sbml": uploaded_sbml}
    messages = StringIO()
    # Tracebacks need the actual cell text even though it has no file.
    linecache.cache["<scratchpad>"] = (
        len(code),
        None,
        code.splitlines(keepends=True),
        "<scratchpad>",
    )
    with redirect_stdout(messages), redirect_stderr(messages):
        cell = compile(
            code, "<scratchpad>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
        )
        value = eval(cell, env)
        if inspect.isawaitable(value):
            await value
    result = env.get("result")
    plots, tables = (
        _outputs(result, str(env.get("title", "Simulation")))
        if isinstance(result, ScanResult)
        else ([], [])
    )
    names = {name for name in env if not name.startswith("_")}
    names.update(
        (
            "Simulation",
            "Scan",
            "Dimension",
            "Change",
            "simulate_sbml",
            "selections",
            "result",
            "sbml",
            "title",
        )
    )
    return json.dumps(
        {
            "messages": messages.getvalue(),
            "plots": plots,
            "tables": tables,
            "sbml": env.get("sbml") if isinstance(env.get("sbml"), str) else "",
            "completions": sorted(names),
        },
        allow_nan=False,
    )
