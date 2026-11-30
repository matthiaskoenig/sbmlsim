"""The records of roadrunner before the switch to the engine core, and their rule.

Six helpers of sbmlsim computed their results on roadrunner up to sbmlsim
0.59 and compute them on the engine core since: the loading of a model
(`load_model`, `Project.load_model`), the table of the parameters of a
sensitivity analysis (`parameters_from_sbml`), the typical scales of the
states (`typical_scales`), the tolerances of the panel bundles
(`sbmlsim.serve.export`), the dumps of `verify` and the battery of the
credibility (`sbmlsim.credibility.battery`). Their results on roadrunner
were recorded before the switch, each next to the same computation on the
engine core in the same environment (the reference of the core, `core`), in
the records of sbmlsim-compare; `tests/data/before_switch` holds the extracts
the tests read, see its README.

The rule of a record (`after` and `rule` of its source): a result of the
engine core equals the reference of the core within the native rule of sbmlsim
(`tests.native`) as long as sbmlsim-core is the version which was recorded;
otherwise every value lies within `max(2 |roadrunner - core|, TIGHT * m)` of
the value of roadrunner, `m` the largest magnitude of its quantity in
roadrunner (the magnitude of the value itself for a single number). A value
beyond the rule is a finding, never a new record.
"""

from __future__ import annotations

import importlib.metadata
import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from tests.native import native_close

#: the extracts of the records
RECORDS = Path(__file__).parent / "data" / "before_switch"
#: the agreement of the engines at atol 1e-12 and rtol 1e-10 on the packaged
#: models relative to the largest magnitude of a quantity, the criterion of
#: `docs/benchmarks.md`
TIGHT = 2.7e-7


@cache
def record(name: str) -> dict[str, Any]:
    """Get the extract of a record, its `source` and its `data`."""
    return json.loads((RECORDS / name).read_text(encoding="utf-8"))


def same_core(name: str) -> bool:
    """Get whether the installed sbmlsim-core is the version a record was taken with."""
    recorded = record(name)["source"]["versions"]["sbmlsim-core"]
    return importlib.metadata.version("sbmlsim-core") == recorded


def array(value: Any) -> np.ndarray:
    """Get the doubles of a value of a record, an encoded array or numbers."""
    if isinstance(value, dict) and "__ndarray__" in value:
        value = value["__ndarray__"]
    return np.asarray(value, dtype=np.float64)


def beyond(
    got: Any,
    roadrunner: Any,
    core: Any,
    *,
    native: bool,
    magnitude: float | None = None,
) -> float:
    """Get how far values are from the rule of the records, at most 1 within it.

    Args:
        got: the values of the engine core now.
        roadrunner: the recorded values of roadrunner.
        core: the recorded values of the engine core (the reference of the core).
        native: whether the reference of the core applies (`same_core`).
        magnitude: the largest magnitude of the quantity in roadrunner, the
            magnitude of every value itself without.

    Returns:
        With `native`, 0 when the values are the reference of the core within
        the native rule and infinity otherwise; else the largest ratio of the
        distance to roadrunner over the bound of a value, 0 where both are
        `NaN` and infinity where only one is.
    """
    got, rr, ref = array(got), array(roadrunner), array(core)
    assert got.shape == rr.shape == ref.shape, (got.shape, rr.shape, ref.shape)
    if native:
        return 0.0 if native_close(got, ref) else np.inf
    nan = np.isnan(got) | np.isnan(rr)
    if np.any(np.isnan(got) != np.isnan(rr)):
        return np.inf
    scale = np.abs(rr) if magnitude is None else magnitude
    bound = np.maximum(2 * np.abs(rr - ref), TIGHT * scale)
    distance = np.abs(got - rr)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(distance == 0, 0.0, distance / bound)
    ratio[nan] = 0.0
    return float(ratio.max(initial=0.0))
