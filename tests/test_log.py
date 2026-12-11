"""Tests of the logging helpers."""

import logging

import pytest

from sbmlsim.log import forget_warnings, some_ids, warn_once


def test_some_ids_lists_the_first_ids_and_the_count() -> None:
    assert some_ids(["a", "b"]) == "['a', 'b']"
    assert (
        some_ids([f"x{k}" for k in range(7)], n=5)
        == "['x0', 'x1', 'x2', 'x3', 'x4'] ... (7 in total)"
    )
    assert some_ids([], n=5) == "[]"
    # exactly `n` ids are all listed, one more is counted
    assert some_ids(["a"] * 5, n=5) == str(["a"] * 5)
    assert some_ids(["a"] * 6, n=5) == f"{['a'] * 5} ... (6 in total)"


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_a_warning_is_logged_once_per_cause(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("sbmlsim.tests.once")
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            warn_once(logger, "The curve '%s' has no band.", "A")
        assert warn_once(logger, "The curve '%s' has no band.", "B")
        assert not warn_once(logger, "The curve '%s' has no band.", "A")
        # the same message of another logger is another cause
        assert warn_once(
            logging.getLogger("sbmlsim.tests.other"), "The curve 'A' has no band."
        )
    assert _warnings(caplog) == [
        "The curve 'A' has no band.",
        "The curve 'B' has no band.",
        "The curve 'A' has no band.",
    ]
    # the record is the one of the caller, not of the helper
    assert {r.funcName for r in caplog.records} == {
        "test_a_warning_is_logged_once_per_cause"
    }


def test_a_warning_of_a_silent_logger_is_logged_once_it_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = logging.getLogger("sbmlsim.tests.silent")
    with caplog.at_level(logging.ERROR, logger=logger.name):
        assert not warn_once(logger, "The fit '%s' is old.", "f1")
    with caplog.at_level(logging.WARNING, logger=logger.name):
        assert warn_once(logger, "The fit '%s' is old.", "f1")
    assert _warnings(caplog) == ["The fit 'f1' is old."]


def test_a_forgotten_warning_is_logged_again(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("sbmlsim.tests.forgotten")
    with caplog.at_level(logging.WARNING):
        warn_once(logger, "The group '%s' is ambiguous.", "g")
        forget_warnings()
        warn_once(logger, "The group '%s' is ambiguous.", "g")
    assert len(_warnings(caplog)) == 2


def test_a_warning_of_a_mapping_is_its_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One mapping of arguments is formatted by name, as `logging` does."""
    logger = logging.getLogger("sbmlsim.tests.mapping")
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            warn_once(logger, "The curve '%(curve)s' has no band.", {"curve": "A"})
    assert _warnings(caplog) == ["The curve 'A' has no band."]


def test_the_oldest_causes_are_forgotten(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registry keeps the last causes, so a process meeting new causes does not grow."""
    from sbmlsim import log

    monkeypatch.setattr(log, "_WARNED_MAX", 2)
    logger = logging.getLogger("sbmlsim.tests.bounded")
    with caplog.at_level(logging.WARNING):
        for cause in ("a", "b", "a", "c", "a", "b"):
            warn_once(logger, "The cause '%s'.", cause)
    # a is the most recent when c comes, so b is forgotten and logged again
    assert _warnings(caplog) == [
        "The cause 'a'.",
        "The cause 'b'.",
        "The cause 'c'.",
        "The cause 'b'.",
    ]
    assert len(log._WARNED) == 2
