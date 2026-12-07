"""The `ScanResult` of the result `scanresult/1` of the planner of sbmlsim-core.

The planner of a scan of sbmlsim-core (`sbmlsim_core.scan`) answers with the
arrays of the result as columns: the sizes, the coordinates and the variables
in the order of the dataset, the units, the times of the changes, the failed
points and the block of a run of `points`, see the page Scans of the
documentation of sbmlsim-core. `scan_result` builds the `ScanResult` of them
with the names, coordinates and attributes of a result of `Simulator.run`:
the arrays are taken as the bindings give them, numpy arrays of float64 in
the shape of their variable; the provenance (`scan`, `engine`,
`integrator_settings`, `observables`) comes from the run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sbmlsim.result.scan import BLOCK, CHANGES, STATUS, ScanResult, warn_failed
from sbmlsim.simulation.observables import Observable
from sbmlsim.simulation.scan import Scan


def scan_result(
    answer: Mapping[str, Any],
    *,
    scan: Scan,
    observables: Sequence[Observable],
    integrator_settings: Mapping[str, Any],
    engine: str = "core",
) -> ScanResult:
    """Build the result of a scan from the answer of the planner.

    A run of `on_error: flag` logs a warning naming how many points failed and
    the first of them.

    Args:
        answer: the result `scanresult/1` of `sbmlsim_core.scan.run`.
        scan: the scan of the run, its record is the attribute `scan`.
        observables: the observables of the run, their definitions are the
            attribute `observables`.
        integrator_settings: the record of the integrator settings of the
            run, the attribute `integrator_settings`.
        engine: the engine of the run, the attribute `engine`.

    Returns:
        The result.
    """
    coords: dict[str, Any] = {}
    for coord in answer["coords"]:
        ((kind, values),) = coord["values"].items()
        # labels as `Dimension` keeps them, an array of the list
        array = np.array(values) if kind == "labels" else np.asarray(values)
        coords[coord["name"]] = (tuple(coord["dims"]), array)
    data_vars: dict[str, Any] = {}
    for variable in answer["variables"]:
        values = np.asarray(variable["values"])
        if variable["name"] == STATUS:
            values = values.astype(np.int8)
        data_vars[variable["name"]] = (tuple(variable["dims"]), values)
    attrs: dict[str, Any] = {
        "dims": list(answer["dims"]),
        "units": dict(answer["units"]),
        "scan": scan.to_dict(),
        "engine": engine,
        "integrator_settings": dict(integrator_settings),
        CHANGES: [float(t) for t in np.asarray(answer["changes"])],
    }
    if observables:
        attrs["observables"] = [o.to_dict() for o in observables]
    errors = answer.get("errors")
    if errors is not None:
        attrs["errors"] = [
            f"{e['point']}: {message}" if e["point"] else message
            for e in errors
            for message in (_interrupted(e["message"]),)
        ]
    block = answer.get("block")
    if block is not None:
        attrs[BLOCK] = {
            "start": int(block["start"]),
            "stop": int(block["stop"]),
            "shape": [int(n) for n in block["shape"]],
            "dims": list(block["dims"]),
            "coords": dict(block["coords"]),
        }
    # the dataset is built when one is asked for, see `ScanResult.of_parts`:
    # a reader which wants the numbers of a few variables, e.g. a panel, a
    # curve of a fit or a point of a scan, needs no `xarray.Variable` per
    # selection
    result = ScanResult.of_parts(data_vars, coords, attrs)
    if errors:
        warn_failed(
            result.array(STATUS),
            result.ds.attrs["errors"][0],
            None if block is None else (int(block["start"]), int(block["stop"])),
            scan.size,
        )
    return result


def _interrupted(message: str) -> str:
    """Get the message of a failed point, naming the deadline which interrupted it.

    A point the wall clock deadline of the runtime interrupted (which only a
    process that set one has, e.g. the service of the panels) is the trap of
    the engine in the answer of the planner; its message names the deadline,
    its length and what to do instead, as a point of a run which raises does
    (`sbmlsim.simulator.plans`).

    Args:
        message: the message of the point in the answer.

    Returns:
        The message of `sbmlsim.model.model_core.deadline_message`, else the
        message as it is.
    """
    from sbmlsim.model import model_core

    named = model_core.deadline_message("a point of the scan", message)
    return message if named is None else named
