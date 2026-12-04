"""The bar, the line and the event of the progress of a run."""

from __future__ import annotations

import contextlib
import io
import json
import logging
from collections.abc import Generator

import pytest
from rich.console import Console

from sbmlsim import events, progress


@pytest.fixture
def ticking(clock, monkeypatch):
    """A clock which the activities and the reporters share."""
    monkeypatch.setattr(progress.core, "_now", clock)
    return clock


@contextlib.contextmanager
def _propagating(logger: logging.Logger) -> Generator[None]:
    """Let the records of a logger reach the handlers of the root while this runs."""
    before = logger.propagate
    logger.propagate = True
    try:
        yield
    finally:
        logger.propagate = before


def test_resolve_picks_the_bar_on_a_terminal(monkeypatch):
    monkeypatch.delenv("SBMLSIM_PROGRESS", raising=False)
    console = Console(file=io.StringIO(), force_terminal=True)
    resolved = progress.resolve("auto", console=console)
    assert [type(r) for r in resolved.reporters] == [
        progress.BarReporter,
        progress.EventReporter,
    ]


def test_resolve_picks_the_log_reporter_without_a_terminal(monkeypatch):
    monkeypatch.delenv("SBMLSIM_PROGRESS", raising=False)
    console = Console(file=io.StringIO(), force_terminal=False)
    resolved = progress.resolve("auto", console=console)
    assert [type(r) for r in resolved.reporters] == [
        progress.LogReporter,
        progress.EventReporter,
    ]


def test_resolve_reads_the_environment(monkeypatch):
    monkeypatch.setenv("SBMLSIM_PROGRESS", "none")
    resolved = progress.resolve(None)
    assert [type(r) for r in resolved.reporters] == [progress.EventReporter]


def test_resolve_takes_the_booleans_of_the_old_arguments(monkeypatch):
    monkeypatch.delenv("SBMLSIM_PROGRESS", raising=False)
    console = Console(file=io.StringIO(), force_terminal=False)
    assert [type(r) for r in progress.resolve(False).reporters] == [
        progress.EventReporter
    ]
    assert [type(r) for r in progress.resolve(True, console=console).reporters] == [
        progress.LogReporter,
        progress.EventReporter,
    ]


def test_resolve_refuses_an_unknown_setting():
    with pytest.raises(ValueError, match="bars"):
        progress.resolve("bars")


def test_log_reporter_writes_the_first_line_at_once_then_every_interval(
    caplog, ticking
):
    caplog.set_level(logging.INFO, logger="sbmlsim.progress")
    reporter = progress.LogReporter(interval=30.0, now=ticking)
    with (
        progress.reporter(reporter),
        progress.activity("identifiability", "scans", total=70) as a,
    ):
        ticking.tick(100.0)
        a.advance()
        lines = [r.message for r in caplog.records]
        assert len(lines) == 1
        assert "identifiability scans 1/70" in lines[0]
        assert "eta" in lines[0]
        ticking.tick(10.0)
        a.advance()
        assert len(caplog.records) == 1
        ticking.tick(30.0)
        a.advance()
        assert len(caplog.records) == 2
    assert "identifiability scans 3/70" in caplog.records[-1].message


def test_log_reporter_writes_a_last_line_when_the_activity_finishes(caplog, ticking):
    caplog.set_level(logging.INFO, logger="sbmlsim.progress")
    reporter = progress.LogReporter(interval=30.0, now=ticking)
    with progress.reporter(reporter), progress.activity("fit", "NMP", total=2) as a:
        ticking.tick(31.0)
        a.update(completed=2)
    assert "fit NMP 2/2" in caplog.records[-1].message
    assert "done" in caplog.records[-1].message


def test_log_reporter_is_silent_for_an_activity_which_is_over_in_a_moment(
    caplog, ticking
):
    """The scans of a fit are thousands, their lines would be the log."""
    caplog.set_level(logging.INFO, logger="sbmlsim.progress")
    reporter = progress.LogReporter(interval=30.0, now=ticking)
    with progress.reporter(reporter), progress.activity("scan", total=2) as a:
        a.advance(2)
    assert caplog.records == []


def test_log_reporter_names_an_activity_which_failed(caplog, ticking):
    caplog.set_level(logging.INFO, logger="sbmlsim.progress")
    with (
        pytest.raises(ValueError, match="boom"),
        progress.reporter(progress.LogReporter(now=ticking)),
        progress.activity("fit", "NMP", total=2),
    ):
        raise ValueError("boom")
    assert "failed" in caplog.records[-1].message


def test_event_reporter_throttles_to_one_event_per_second(tmp_path, ticking):
    path = tmp_path / "progress.jsonl"
    with (
        events.recording(path),
        progress.reporter(progress.EventReporter(throttle=1.0, now=ticking)),
        progress.activity("scan", "hctz", total=3) as a,
    ):
        a.advance()
        a.advance()
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["event"] for r in records] == ["progress"] * 3
    assert [r["state"] for r in records] == ["started", "running", "finished"]
    assert records[-1]["completed"] == 2
    assert records[-1]["kind"] == "scan"
    assert records[-1]["label"] == "hctz"


def test_bar_reporter_draws_an_activity_and_its_child(monkeypatch):
    # Rich suppresses live frames on a dumb terminal, even with force_terminal.
    monkeypatch.setenv("TERM", "xterm")
    out = io.StringIO()
    console = Console(file=out, force_terminal=True, force_interactive=True, width=120)
    with (
        progress.reporter(progress.BarReporter(console=console)),
        progress.activity("fit", "NMP", total=2) as run,
    ):
        run.advance()
        with run.child("jacobian", total=4) as jac:
            jac.advance(2)
    output = out.getvalue()
    assert "fit NMP" in output
    assert "jacobian" in output
    assert "1/2" in output


def test_a_reporter_which_fails_does_not_stop_the_others(caplog, tmp_path, ticking):
    class Exploding:
        def __init__(self) -> None:
            self.calls = 0

        def started(self, activity):
            self.calls += 1
            raise RuntimeError("no console")

        def advanced(self, activity):
            self.calls += 1
            raise RuntimeError("no console")

        def finished(self, activity, error):
            self.calls += 1
            raise RuntimeError("no console")

    exploding = Exploding()
    path = tmp_path / "progress.jsonl"
    multi = progress.MultiReporter(
        [exploding, progress.EventReporter(throttle=0.0, now=ticking)]
    )
    # the logger of a failed reporter reaches caplog whatever a test before set
    logger = logging.getLogger(progress.core.__name__)
    with (
        caplog.at_level(logging.WARNING, logger=logger.name),
        _propagating(logger),
        events.recording(path),
        progress.reporter(multi),
        progress.activity("scan", total=2) as a,
    ):
        a.advance()
    # the reporter is dropped with its first failure and is not called again
    assert exploding.calls == 1
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3
    assert "progress reporter" in caplog.text


def test_the_remaining_column_shows_the_estimate_of_the_activity(ticking):
    """The column of the bar shows the estimate of the activity, not of rich."""
    from rich.progress import Progress

    from sbmlsim.progress.reporters import RemainingColumn

    column = RemainingColumn()
    with progress.activity("fit", "optimizing", total=4, workers=2) as a:
        bar = Progress(column)
        task_id = bar.add_task("optimizing", total=4, activity=a)
        assert str(column.render(bar.tasks[0])) == "eta -:--:--"
        ticking.tick(90.0)
        a.advance()
        bar.update(task_id, completed=1)
        # one of two batches is done after 90 seconds
        assert str(column.render(bar.tasks[0])) == "eta 0:01:30"
        ticking.tick(110.0)
        a.update(completed=4)
        assert str(column.render(bar.tasks[0])) == "eta 0:00:00"


def test_the_lines_of_the_log_stay_an_interval_apart(caplog, ticking):
    """Activities which run at the same time do not fill the log between them.

    The scans of an identifiability run on sixteen workers and report their
    points, so a line per activity and interval would be a line per second;
    the line of an activity which ends is written whatever else ran.
    """
    logger = logging.getLogger("progress.test")
    reporter = progress.LogReporter(interval=30.0, target=logger, now=ticking)
    with (
        caplog.at_level(logging.INFO, logger=logger.name),
        _propagating(logger),
        progress.reporter(reporter),
        progress.activity("identifiability", "profiling", total=4) as run,
        contextlib.ExitStack() as stack,
    ):
        children = [
            stack.enter_context(run.child("scan", f"p{k}", total=10)) for k in range(4)
        ]
        ticking.tick(31.0)
        for child in children:
            child.advance()
    advances = [
        record.message
        for record in caplog.records
        if "scan" in record.message and not record.message.endswith(("done", "failed"))
    ]
    assert len(advances) == 1
