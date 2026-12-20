"""Portable sbmlsim runs, including the Python cells of the browser examples."""

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from sbmlsim.browser import simulate_sbml
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.simulation import Simulation
from scripts.playground_runner import run_cell

EXAMPLES = Path(__file__).parents[1] / "examples" / "playground"


def test_repressilator() -> None:
    """A real model produces a result on exactly the requested output grid."""
    result = asyncio.run(
        simulate_sbml(
            REPRESSILATOR_SBML,
            Simulation(end=10, steps=10),
            selections=["PX", "PZ"],
        )
    )
    np.testing.assert_array_equal(result.array("time"), np.arange(11))
    assert set(result.variables) == {"PX", "PZ"}
    assert result.array("PX")[-1] == pytest.approx(621.043, rel=1e-4)
    assert result.units["PX"] == "item"


@pytest.mark.parametrize(
    ("stem", "curves", "unit"),
    [
        ("repressilator", 3, "item"),
        ("midazolam", 2, "nanomolar"),
        ("dose_scan", 3, "nanomolar"),
        ("upload", 4, "item"),
    ],
)
def test_cells(stem: str, curves: int, unit: str) -> None:
    """Run the exact examples through the native scan engine for comparison."""
    source = (EXAMPLES / f"{stem}.py.txt").read_text(encoding="utf-8")
    xml = REPRESSILATOR_SBML.read_text(encoding="utf-8") if stem == "upload" else ""
    output = json.loads(asyncio.run(run_cell(source, xml)))
    assert "<sbml " in output["sbml"]
    assert "simulate_sbml" in output["completions"]
    (plot,) = output["plots"]
    assert plot["yLabel"] == unit
    assert len(plot["series"]) == curves
    (table,) = output["tables"]
    assert len(table["rows"]) == sum(len(c["y"]) for c in plot["series"])
    if stem == "midazolam":
        assert max(plot["series"][0]["y"]) == pytest.approx(112.37564, rel=1e-4)
    if stem == "dose_scan":
        first, _, last = plot["series"]
        assert first["name"].endswith("10 mg")
        assert last["name"].endswith("50 mg")
        assert last["x"] == first["x"]
        assert max(last["y"]) > max(first["y"])


def test_selections_required() -> None:
    """No implicit selection of every output in a large uploaded model."""
    with pytest.raises(ValueError, match="output IDs"):
        asyncio.run(simulate_sbml("", Simulation(end=1), selections=[]))
