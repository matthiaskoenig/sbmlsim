"""The `ScanResult` of the result `scanresult/1` of the planner of sbmlsim-core.

The planner of a scan of sbmlsim-core (`sbmlsim_core.scan`) answers with the
arrays of the result as columns: the sizes, the coordinates and the variables
in the order of the dataset, the units, the times of the changes, the failed
points and the block of a run of `points`, see the page Scans of the
documentation of sbmlsim-core. `scan_result` builds the `ScanResult` of them
with the names, coordinates and attributes `Simulator.run` gives every engine:
the arrays are taken as the bindings give them, numpy arrays of float64 in
the shape of their variable; the provenance (`scan`, `engine`,
`integrator_settings`, `observables`) comes from the run.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr

from sbmlsim.result.scan import BLOCK, CHANGES, STATUS, ScanResult
from sbmlsim.simulation.observables import Observable
from sbmlsim.simulation.scan import Scan

logger = logging.getLogger(__name__)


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
    the first of them, as every engine does.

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
            f"{e['point']}: {e['message']}" if e["point"] else e["message"]
            for e in errors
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
    result = ScanResult(xr.Dataset(data_vars, coords=coords, attrs=attrs))
    if errors:
        _warn_failed(result, block, scan.size)
    return result


def _warn_failed(
    result: ScanResult, block: Mapping[str, Any] | None, size: int
) -> None:
    """Log how many points of a run of `on_error: flag` failed, and the first."""
    status = result.ds[STATUS].values
    failed = int(status.sum())
    if not failed:
        return
    points = (
        f"{status.size} points of the scan"
        if block is None
        else f"the points {block['start']}-{block['stop']} of the {size} points of "
        f"the scan"
    )
    logger.warning(
        "%s of %s failed, their values are NaN, see the variable 'status': %s",
        failed,
        points,
        result.ds.attrs["errors"][0],
    )
