"""Test submission and retries without writing to GitHub."""

from unittest.mock import Mock

import pytest
import release
from biosimulators_utils.simulator_registry.process_submission import (
    get_simulator_submission_from_gh_issue_body,
)

VERSION = "1.2.3"
DIGEST = "sha256:" + "a" * 64


def issue(*labels, state="open", commit=True):
    """Build a minimal response from the GitHub issues API."""
    return {
        "title": "Submit sbmlsim 1.2.3",
        "number": 42,
        "state": state,
        "body": release.issue_body(VERSION, commit),
        "labels": [{"name": label} for label in labels],
        "html_url": "https://github.com/biosimulators/Biosimulators/issues/42",
    }


def test_metadata():
    """Versions and digest come from the release, never the default branch."""
    spec = release.specification(VERSION, DIGEST)
    assert spec["image"]["url"] == f"{release.IMAGE}:{VERSION}"
    assert spec["image"]["digest"] == DIGEST
    assert spec["version"] == VERSION
    assert spec["id"] == "sbmlsim"
    with pytest.raises(ValueError):
        release.specification("develop", DIGEST)
    with pytest.raises(ValueError):
        release.specification(VERSION, "latest")


def test_published_asset(monkeypatch):
    """A retry cannot change a released specification."""
    spec = release.specification(VERSION, DIGEST)
    monkeypatch.setenv("GITHUB_TOKEN", "repo")
    existing = {
        "draft": False,
        "prerelease": False,
        "assets": [{"name": "biosimulators.json"}],
    }
    request = Mock(side_effect=[existing, spec, existing, {}])
    monkeypatch.setattr(release, "request", request)
    release.publish_spec(spec)
    with pytest.raises(ValueError, match="differ"):
        release.publish_spec(spec)
    assert all(c.args[0] == "GET" for c in request.call_args_list)


@pytest.mark.parametrize("commit", [True, False])
def test_new_issue(monkeypatch, commit):
    """Only the submission mode asks the bot to commit the simulator."""
    request = Mock(side_effect=[{"login": "user"}, [], issue(release.LABEL)])
    monkeypatch.setattr(release, "request", request)
    assert release.submit(VERSION, commit, "token") == 42
    payload = request.call_args.kwargs["json"]
    assert request.call_args.args == ("POST", release.ISSUES, "token")
    assert payload["labels"] == [release.LABEL]
    submission = get_simulator_submission_from_gh_issue_body(payload["body"])
    assert submission.id == "sbmlsim"
    assert submission.version == VERSION
    assert submission.specifications_url == release.asset_url(VERSION)
    assert submission.validate_image
    assert submission.commit_simulator == commit


@pytest.mark.parametrize(
    "existing", [issue(release.LABEL, "Invalid"), issue(release.LABEL, commit=False)]
)
def test_retry_or_promote(monkeypatch, existing):
    """Reuse the issue number when retrying or promoting a dry run."""
    request = Mock(side_effect=[{"login": "user"}, [existing], issue(release.LABEL)])
    monkeypatch.setattr(release, "request", request)
    assert release.submit(VERSION, True, "token") == 42
    assert request.call_args.args == ("PATCH", f"{release.ISSUES}/42", "token")
    assert "commitSimulator: true" in request.call_args.kwargs["json"]["body"]
    assert request.call_args.kwargs["json"]["body"] != existing["body"]


def test_missing_label(monkeypatch):
    """GitHub can silently drop labels for external contributors."""
    request = Mock(side_effect=[{"login": "user"}, [], issue()])
    monkeypatch.setattr(release, "request", request)
    with pytest.raises(RuntimeError, match="label permissions"):
        release.submit(VERSION, True, "token")


def test_completed_issue(monkeypatch):
    """A completed submission requires no extra write."""
    done = issue(release.LABEL, "Approved", "Validated", state="closed")
    request = Mock(side_effect=[{"login": "user"}, [done], done])
    monkeypatch.setattr(release, "request", request)
    release.monitor(release.submit(VERSION, True, "token"), True, "token")
    assert all(c.args[0] == "GET" for c in request.call_args_list)


def test_monitor(monkeypatch, capsys):
    """Report pending approval, failed validation and stalled runs distinctly."""
    monkeypatch.setattr(release.time, "sleep", Mock())
    request = Mock(return_value=issue(release.LABEL, "Validated"))
    monkeypatch.setattr(release, "request", request)
    release.monitor(42, True, "token", attempts=3)
    assert "Awaiting curator approval" in capsys.readouterr().out
    request.return_value = issue(release.LABEL, "Invalid")
    with pytest.raises(RuntimeError, match="validation failed"):
        release.monitor(42, True, "token", attempts=2)
    request.return_value = issue(release.LABEL)
    with pytest.raises(TimeoutError):
        release.monitor(42, True, "token", attempts=2)
