"""The results of roadrunner of a test, recorded before the switch to the engine core.

A test which compared the engine core with roadrunner on the same simulation up
to sbmlsim 0.59 reads the results of roadrunner of that simulation from a
record of `tests/data/before_switch/` instead, see its README: every call of
`Simulator.simulate` or `Simulator.run` of roadrunner of the test was recorded
under the node id of the test, in the order of the calls, at the commit before
the engines left sbmlsim (`scripts/record_roadrunner.py` of sbmlsim-compare,
which runs in a checkout of sbmlsim 0.59). `recorded()` gives the next recorded result of the
current test, so a test reads them in the order it computed them; the
fixture `_recorded_calls` of `tests/conftest.py` starts every test, and every
rerun of a test, at its first result (`reset`).
"""

import functools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from sbmlsim.result import ScanResult, TimecourseResult

#: the records of the results of roadrunner of the tests
RECORDS = Path(__file__).parent / "data" / "before_switch"

#: the calls of `recorded` of the current test, the index of the next result
#: by the node id it reads, see `reset`
_CALLS: dict[str, int] = {}


def reset() -> None:
    """Start the next test at the first recorded result of every node id."""
    _CALLS.clear()


@functools.cache
def _record(name: str) -> dict[str, Any]:
    """Get the results of a record by the node id of their test."""
    return json.loads((RECORDS / f"{name}.json").read_text(encoding="utf-8"))["data"]


def _test() -> str:
    """Get the node id of the current test."""
    return os.environ["PYTEST_CURRENT_TEST"].rsplit(" (", 1)[0]


def recorded(name: str, test: str | None = None) -> Any:
    """Get the next recorded result of roadrunner of the current test.

    Args:
        name: the record, a file `<name>.json` of `RECORDS`.
        test: the node id the results were recorded under, the current test
            by default, e.g. the id of the test of the engine core of a test
            which ran with every engine.

    Returns:
        A `TimecourseResult` for a recorded simulation, a `ScanResult` for a
        recorded run of a scan.

    Raises:
        KeyError: if the record has no results of the test.
        IndexError: if the test has no further result in the record.
    """
    test = _test() if test is None else test
    index = _CALLS.get(test, 0)
    _CALLS[test] = index + 1
    entry = _record(name)[test][index]
    if entry["kind"] == "scan":
        return ScanResult.from_netcdf(RECORDS / entry["file"])
    return TimecourseResult(
        columns=tuple(entry["columns"]),
        values=np.asarray(entry["values"], dtype=float),
    )
