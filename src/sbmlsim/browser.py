"""Portable time courses, scans and PEtab v2 problems with the sbmlsim-core planner.

The WebAssembly compiler and the native bindings both take the same scan/1
request. The asynchronous boundary lets a worker instantiate a WebAssembly
model without blocking the browser's main thread.
"""

import importlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class PetabEvaluation:
    """Likelihood and simulated measurements in measurement table order."""

    parameters: tuple[str, ...]
    llh: float
    chi2: float
    simulated: tuple[float, ...]
    sigma: tuple[float, ...]
    simulation_table: str
    failures: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class PetabFit:
    """Estimated parameter values in parameter order and optimizer diagnostics."""

    parameters: tuple[str, ...]
    x: tuple[float, ...]
    objective: float
    iterations: int
    status: str


async def _petab(
    files: Mapping[str, str],
    yaml: str,
    *,
    x: Sequence[float] | None = None,
    max_iterations: int | None = None,
) -> dict[str, Any]:
    if sys.platform == "emscripten":
        bridge = importlib.import_module("_sbmlsim_wasm")
        request = {
            "files": dict(files),
            "yaml": yaml,
            "x": None if x is None else list(x),
            "maxIterations": max_iterations,
        }
        return (await bridge.run_petab(json.dumps(request, allow_nan=False))).to_py()

    from sbmlsim_core.petab import Problem

    problem = Problem.from_files(
        {name: text.encode("utf-8") for name, text in files.items()}, yaml
    )
    if max_iterations is None:
        answer = problem.evaluate(x)
    else:
        answer = problem.fit(
            {"algorithm": "trust_region", "max_iterations": max_iterations},
            threads=1,
        )
    return {"parameters": problem.parameters, **answer}


async def evaluate_petab(
    files: Mapping[str, str],
    *,
    yaml: str = "problem.yaml",
    x: Sequence[float] | None = None,
) -> PetabEvaluation:
    """Evaluate an in-memory PEtab v2 problem in Pyodide or desktop Python.

    Args:
        files: Relative filenames mapped to YAML, TSV and SBML text.
        yaml: Path to the entry YAML within the supplied files.
        x: Estimated parameters in problem order. Defaults to nominal values.
    """
    answer = await _petab(files, yaml, x=x)
    return PetabEvaluation(
        parameters=tuple(answer["parameters"]),
        llh=answer["llh"],
        chi2=answer["chi2"],
        simulated=tuple(answer["simulated"]),
        sigma=tuple(answer["sigma"]),
        simulation_table=answer["simulation_table"],
        failures=tuple((index, message) for index, message in answer["failures"]),
    )


async def fit_petab(
    files: Mapping[str, str],
    *,
    yaml: str = "problem.yaml",
    max_iterations: int = 100,
) -> PetabFit:
    """Fit a PEtab v2 problem from nominal values with the trust region solver.

    Args:
        files: Relative filenames mapped to YAML, TSV and SBML text.
        yaml: Path to the entry YAML within the supplied files.
        max_iterations: Positive limit on solver iterations.
    """
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")
    answer = await _petab(files, yaml, max_iterations=max_iterations)
    return PetabFit(
        parameters=tuple(answer["parameters"]),
        x=tuple(answer["x"]),
        objective=answer["objective"],
        iterations=answer["iterations"],
        status=answer["status"],
    )
