"""The records of roadrunner, read in the order of a test and from the start of every test."""

import numpy as np
import pytest

from tests import recorded


def _timecourse_test() -> tuple[str, int]:
    """Get a test whose first record is a timecourse, with its number of results."""
    data = recorded._record("simulator_core")
    for test, entries in sorted(data.items()):
        if entries[0]["kind"] == "timecourse":
            return test, len(entries)
    raise AssertionError("no timecourse in the record")


def test_a_rerun_reads_the_records_from_the_start() -> None:
    """`reset`, which every test calls first, starts again at the first result."""
    test, count = _timecourse_test()
    first = recorded.recorded("simulator_core", test=test)
    for _ in range(count - 1):
        recorded.recorded("simulator_core", test=test)
    with pytest.raises(IndexError):
        recorded.recorded("simulator_core", test=test)
    recorded.reset()
    again = recorded.recorded("simulator_core", test=test)
    assert again.columns == first.columns
    np.testing.assert_array_equal(again.values, first.values)


def test_a_test_without_records_raises() -> None:
    """A test which recorded nothing is no key of the record."""
    with pytest.raises(KeyError):
        recorded.recorded("simulator_core", test="tests/nothing.py::test_nothing")
