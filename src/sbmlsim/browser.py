"""Portable time courses and single-model scans with the sbmlsim-core planner.

The WebAssembly compiler and the native bindings both take the same scan/1
request. The asynchronous boundary lets a worker instantiate a WebAssembly
model without blocking the browser's main thread.
"""

import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sbmlsim.engine import DEFAULT_SETTINGS, ENGINE_SETTINGS
from sbmlsim.result import ScanResult
from sbmlsim.result.from_core import scan_result
from sbmlsim.simulation import Scan, Simulation


async def simulate_sbml(
    source: str | Path, simulation: Simulation | Scan, *, selections: Sequence[str]
) -> ScanResult:
    """Compile SBML and simulate it in Pyodide or a desktop interpreter.

    Args:
        source: SBML XML text or the path to a self-contained model.
        simulation: A simulation or scan over that model.
        selections: Outputs to return, e.g. `["PX", "PY"]`. Time is included.

    Returns:
        The scan result in model units. Use `result.q` for conversions.

    Raises:
        ValueError: If no output is selected or the request is invalid.
    """
    if isinstance(selections, str) or not selections:
        raise ValueError("Select one or more output IDs as a list.")
    xml = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
    scan = Scan.of(simulation)
    settings = {
        **DEFAULT_SETTINGS,
        **ENGINE_SETTINGS,
        "absolute_tolerance": {"scalar": 1e-12},
    }
    request: dict[str, Any] = {
        "contract": "scan/1",
        "scan": scan.definition(),
        "selections": ["time", *selections],
        "keep": list(selections),
        "observables": [],
        "settings": settings,
        "time": None,
        "on_error": "raise",
        "points": None,
    }
    if scan.seed is not None:
        request["seed"] = scan.seed
    payload = json.dumps(request, allow_nan=False)
    if sys.platform == "emscripten":
        bridge = importlib.import_module("_sbmlsim_wasm")
        answer = (await bridge.run_scan(xml, payload)).to_py()
        # The JS host returns flat Float64Arrays. Restore each dimension
        # before passing the response to the same reader as Simulator.run.
        for variable in answer["variables"]:
            variable["values"] = np.asarray(variable["values"]).reshape(
                variable["shape"]
            )
    else:
        import sbmlsim_core
        from sbmlsim_core.scan import run

        model = sbmlsim_core.Runtime().load_sbml(xml)
        answer = run(payload, model, threads=1)
    return scan_result(answer, scan=scan, observables=(), integrator_settings=settings)
