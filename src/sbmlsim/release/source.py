"""The source repository and the release repository of a model.

A release exports the tracked files of a model package from its source
repository (e.g. a monorepo of models) into a checkout of the release
repository. The functions here check both repositories and write the package;
every refusal is a `ReleaseError`. Git is called through a `Runner`, so the
tests can replace it.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tomllib
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol

from sbmlsim.release.settings import ReleaseSettings

if TYPE_CHECKING:
    from sbmlsim.project import Project

__all__ = [
    "ReleaseError",
    "ReleaseRepo",
    "Runner",
    "SourceRepo",
    "check_version",
    "clone_url",
    "current_runner",
    "export_package",
    "locked_version",
    "package_dirs",
    "parse_version",
    "release_repo",
    "run",
    "source_framework",
    "source_repo",
    "stage",
    "using_runner",
]

logger = logging.getLogger(__name__)

_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_GITHUB_URL = re.compile(
    r"^(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
    r"(?P<repository>[^/]+/[^/]+?)(?:\.git)?/?$"
)
_STDERR_TAIL = 20


class ReleaseError(Exception):
    """A refusal of the release command, the message is for the user."""


class Runner(Protocol):
    """Runs a command in a folder, see `run`."""

    def __call__(self, args: Sequence[str], cwd: Path, *, stream: bool = False) -> str:
        """Run the command `args` in `cwd`; `stream` shows its output."""
        ...


def stage(text: str) -> None:
    """Log the start of a stage of the release."""
    logger.info("%s", text)


def run(args: Sequence[str], cwd: Path, *, stream: bool = False) -> str:
    """Run a command and return its stdout.

    A command whose output is parsed (git, gh, docker queries) is captured. A long
    step of the build or the publishing (`uv`, the analyses of the model, `docker
    build`) is streamed: its output goes to the terminal as it runs. The command
    does not inherit `VIRTUAL_ENV`: the environment the release runs in is the
    one of the source repository, uv in the release repository uses its own.

    Args:
        args: the command and its arguments.
        cwd: the working directory.
        stream: show the output of the command instead of capturing it.

    Returns:
        The standard output of the command, empty if it is streamed.

    Raises:
        ReleaseError: if the command fails or does not exist; the message has the
            command and the tail of its standard error (a streamed command has
            shown its standard error already).
    """
    command = " ".join(str(a) for a in args)
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    if stream:
        try:
            subprocess.run([str(a) for a in args], cwd=cwd, env=env, check=True)
        except subprocess.CalledProcessError as err:
            raise ReleaseError(
                f"'{command}' failed in {cwd} with exit code {err.returncode}, "
                "see its output above"
            ) from err
        except OSError as err:
            raise ReleaseError(f"'{command}' could not run in {cwd}: {err}") from err
        return ""
    try:
        result = subprocess.run(
            [str(a) for a in args],
            cwd=cwd,
            env=env,
            check=True,
            text=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as err:
        tail = "\n".join((err.stderr or "").strip().splitlines()[-_STDERR_TAIL:])
        raise ReleaseError(f"'{command}' failed in {cwd}:\n{tail}") from err
    except OSError as err:
        raise ReleaseError(f"'{command}' could not run in {cwd}: {err}") from err
    return result.stdout


#: the runner of the commands of the kind `release`, see `using_runner`
_RUNNER: ContextVar[Runner | None] = ContextVar("release_runner", default=None)


def current_runner() -> Runner:
    """Get the runner of the commands of a release in this context.

    Returns:
        The runner of an enclosing `using_runner`, the real one, `run`, without.
    """
    return _RUNNER.get() or run


@contextmanager
def using_runner(runner: Runner) -> Generator[None]:
    """Run the commands of the kind `release` with a runner in this context.

    The kind runs inside of `sbmlsim.run.execute`, which takes no runner; the
    build of a release through the run layer
    (`sbmlsim.release.workflow.execute_release`) passes its runner so.

    Args:
        runner: runs git, uv and the analyses of the build.

    Yields:
        Nothing; the runner holds until the block ends.
    """
    token = _RUNNER.set(runner)
    try:
        yield
    finally:
        _RUNNER.reset(token)


@dataclass(frozen=True)
class SourceRepo:
    """The clean source repository of a model.

    Attributes:
        root: the top level folder of the git repository.
        commit: the commit the release is built from.
    """

    root: Path
    commit: str


@dataclass(frozen=True)
class ReleaseRepo:
    """The checkout of the release repository.

    Attributes:
        path: the folder of the checkout.
        last_tag: the highest released version, `None` without a release.
        ahead: the number of local commits which `origin/main` lacks.
        releases: the released versions, the tags which are versions, in
            ascending order.
    """

    path: Path
    last_tag: str | None
    ahead: int = 0
    releases: tuple[str, ...] = ()

    def released_before(self, version: str) -> str | None:
        """Get the highest release below a version, `None` without one.

        The release of the version itself, e.g. the tag of a resumed
        publishing, is not one.
        """
        new = parse_version(version)
        return max(
            (r for r in self.releases if parse_version(r) < new),
            key=parse_version,
            default=None,
        )


def source_repo(project: Project, runner: Runner = run) -> SourceRepo:
    """Find the source repository of a project and check it is clean.

    Args:
        project: the project, its `root` lies in the repository.
        runner: runs the git commands.

    Returns:
        The root and the current commit of the repository.

    Raises:
        ReleaseError: if there are uncommitted or untracked files.
    """
    root = Path(runner(["git", "rev-parse", "--show-toplevel"], project.root).strip())
    if runner(["git", "status", "--porcelain"], root).strip():
        raise ReleaseError(f"commit the changes of {root} first")
    commit = runner(["git", "rev-parse", "HEAD"], root).strip()
    return SourceRepo(root=root, commit=commit)


def clone_url(repository: str) -> str:
    """The URL the release repository is cloned from.

    Args:
        repository: the GitHub repository as `owner/name`.

    Returns:
        The https URL of the repository.
    """
    return f"https://github.com/{repository}.git"


def _is_repository(origin: str, repository: str) -> bool:
    if origin == clone_url(repository):
        return True
    match = _GITHUB_URL.match(origin)
    return bool(match) and match["repository"].lower() == repository.lower()


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse a version of a release.

    Args:
        version: the version `X.Y.Z`.

    Returns:
        The three numbers of the version.

    Raises:
        ReleaseError: if the version is not `X.Y.Z`.
    """
    match = _VERSION.match(version)
    if match is None:
        raise ReleaseError(f"'{version}' is not a version 'X.Y.Z'")
    return int(match[1]), int(match[2]), int(match[3])


def locked_version(package: Mapping[str, Any]) -> str:
    """Get the version of a package of `uv.lock`.

    uv locks a local package (a path, directory or editable source) whose version
    is dynamic without a version, e.g. a checkout of the framework given as
    `framework_path`; its version is then the kind and the location of its
    source, e.g. `editable /home/user/sbmlsim`.

    Args:
        package: a `[[package]]` table of `uv.lock`.

    Returns:
        The locked version or the description of the local source.
    """
    if "version" in package:
        return str(package["version"])
    source = package.get("source", {})
    return " ".join(f"{kind} {location}" for kind, location in source.items()) or "?"


def source_framework(source: SourceRepo, framework: str) -> str | None:
    """Get the version of the framework which the source repository locks.

    The release repository is locked to the library versions of the source (see
    `sbmlsim.release.project`), so this is the framework of the release,
    whichever version runs the command.

    Args:
        source: the source repository.
        framework: the name of the framework, see
            `sbmlsim.release.settings.ReleaseSettings.framework`.

    Returns:
        The locked version (see `locked_version`), `None` without `uv.lock` or
        without the framework in it.
    """
    lock_path = source.root / "uv.lock"
    if not lock_path.is_file():
        return None
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    for package in lock.get("package", []):
        if package.get("name") == framework:
            return locked_version(package)
    return None


def _releases(tags: Sequence[str]) -> tuple[str, ...]:
    """Get the tags which are versions, in ascending order."""
    return tuple(sorted((t for t in tags if _VERSION.match(t)), key=parse_version))


def _last_tag(tags: Sequence[str]) -> str | None:
    releases = _releases(tags)
    return releases[-1] if releases else None


def _clone(
    settings: ReleaseSettings, path: Path, checkout: Path | None, runner: Runner
) -> None:
    """Clone the release repository into `path`.

    A checkout of the release repository is only a cache: it is cloned with
    its history and the origin of the clone is set to the origin of the
    checkout, so the clone fetches from and pushes to the release repository;
    the checkout itself is only read, and its branch, its local commits and
    tags are no part of the clone after `release_repo` (`_to_origin`).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if checkout is None:
        runner(["git", "clone", clone_url(settings.repository), str(path)], path.parent)
        return
    if not checkout.is_dir():
        raise ReleaseError(
            f"The checkout of the release repository {checkout} does not exist."
        )
    origin = runner(["git", "remote", "get-url", "origin"], checkout).strip()
    runner(["git", "clone", "--no-hardlinks", str(checkout), str(path)], path.parent)
    runner(["git", "remote", "set-url", "origin", origin], path)


def _remove_out(path: Path) -> str:
    """Get the remedy of a clone in an out which no build made so."""
    return f"remove the out {path.parent} or give another one"


def _to_origin(path: Path, runner: Runner, *, fresh: bool) -> None:
    """Bring `main` of a clone of the release repository to `origin/main`.

    A fresh clone takes `main` of `origin/main` whatever the branch, the local
    commits and the tags of the checkout it was cloned from were (its tags are
    the ones of the release repository). A reused clone, the one of an earlier
    run into the out, is fast-forwarded when it is behind; its local commits,
    i.e. the release commit of a publishing which failed half way, are kept
    and judged by the caller (`ReleaseRepo.ahead`).

    Raises:
        ReleaseError: for a reused clone on another branch than `main`, one
            whose `main` and `origin/main` diverged and one which is not
            fast-forwarded; the message names the clone and says to remove the
            out or give another one.
    """
    remote = _has_ref(path, "refs/remotes/origin/main", runner)
    if fresh:
        runner(["git", "fetch", "--tags", "--prune", "--prune-tags", "origin"], path)
        if remote:
            runner(["git", "checkout", "-q", "-B", "main", "origin/main"], path)
        return
    # empty on a detached HEAD; the branch of an empty repository has no commit
    branch = runner(["git", "branch", "--show-current"], path).strip()
    if branch != "main":
        raise ReleaseError(
            f"{path} is on branch '{branch or 'HEAD'}', not 'main', which no build "
            f"of a release made; {_remove_out(path)}"
        )
    runner(["git", "fetch", "--tags", "origin"], path)
    if not remote or not _has_ref(path, "refs/heads/main", runner):
        return
    behind = _count(path, "HEAD..origin/main", runner)
    if not behind:
        return
    ahead = _count(path, "origin/main..HEAD", runner)
    if ahead:
        raise ReleaseError(
            f"{path} has {ahead} local commit(s) and is behind origin/main by "
            f"{behind}, they diverged; {_remove_out(path)}"
        )
    try:
        runner(["git", "merge", "-q", "--ff-only", "origin/main"], path)
    except ReleaseError as err:
        raise ReleaseError(
            f"{path} is behind origin/main and is not fast-forwarded: {err}; "
            f"{_remove_out(path)}"
        ) from err


def _check_pushed(path: Path, checkout: Path, runner: Runner) -> None:
    """Refuse a checkout whose `main` has commits the release repository lacks.

    A maintainer who did not push a commit of the release repository would
    release without it. `main` of the checkout is fetched into the clone
    (`FETCH_HEAD`, the checkout is only read) and compared with
    `origin/main`; a checkout which is behind or on another branch is fine.

    Raises:
        ReleaseError: naming the checkout and its commits which are not pushed.
    """
    if not _has_ref(checkout, "refs/heads/main", runner):
        return
    runner(["git", "fetch", "-q", "--no-tags", str(checkout), "refs/heads/main"], path)
    if _has_ref(path, "refs/remotes/origin/main", runner):
        unpushed = _count(path, "origin/main..FETCH_HEAD", runner)
    else:
        unpushed = _count(path, "FETCH_HEAD", runner)
    if unpushed:
        raise ReleaseError(
            f"{checkout} has {unpushed} commit(s) on main which the release "
            "repository does not have; push them first"
        )


def release_repo(
    settings: ReleaseSettings,
    path: Path,
    runner: Runner = run,
    *,
    checkout: Path | None = None,
) -> ReleaseRepo:
    """Find or clone the release repository and bring it to `origin/main`.

    The clone is the one of an out, `<out>/repository`: a missing one is
    cloned (`_clone`), and a fresh or reused clone is brought to
    `origin/main` (`_to_origin`), so a checkout it was cloned from is only a
    cache.

    Args:
        settings: the release settings of the model.
        path: the clone the release is built in, cloned when it does not
            exist.
        runner: runs the git commands.
        checkout: a checkout of the release repository which a missing `path`
            is cloned from instead of the repository on GitHub, see `_clone`;
            its `main` must have no commit the release repository lacks
            (`_check_pushed`).

    Returns:
        The clone, its highest released version and the number of its
        commits which are not pushed (only the release commit of a release
        which failed while publishing may be, see `sbmlsim.release.workflow`).

    An empty repository (a new repository on GitHub without a commit) has no
    release and no commit ahead.

    Raises:
        ReleaseError: if `origin` is another repository, the clone cannot be
            brought to `origin/main` (`_to_origin`) or `main` of the checkout
            has commits which are not pushed (`_check_pushed`).
    """
    fresh = not path.exists()
    if fresh:
        _clone(settings, path, checkout, runner)
    origin = runner(["git", "remote", "get-url", "origin"], path).strip()
    if not _is_repository(origin, settings.repository):
        raise ReleaseError(
            f"{path} has origin {origin}, not the release repository "
            f"{settings.repository}"
        )
    _to_origin(path, runner, fresh=fresh)
    if checkout is not None:
        _check_pushed(path, checkout, runner)
    local = _has_ref(path, "refs/heads/main", runner)
    remote = _has_ref(path, "refs/remotes/origin/main", runner)
    if not local:
        ahead = 0
    elif remote:
        ahead = _count(path, "origin/main..HEAD", runner)
    else:
        ahead = _count(path, "HEAD", runner)
    tags = runner(["git", "tag", "--list"], path).split()
    return ReleaseRepo(
        path=path, last_tag=_last_tag(tags), ahead=ahead, releases=_releases(tags)
    )


def _has_ref(path: Path, ref: str, runner: Runner) -> bool:
    return bool(
        runner(["git", "for-each-ref", "--format=%(refname)", ref], path).strip()
    )


def _count(path: Path, revisions: str, runner: Runner) -> int:
    return int(runner(["git", "rev-list", "--count", revisions], path).strip() or "0")


def check_version(version: str, last_tag: str | None) -> None:
    """Check that a version is newer than the last release.

    Args:
        version: the new version `X.Y.Z`.
        last_tag: the last released version, `None` without a release.

    Raises:
        ReleaseError: if a version is malformed or `version` is not greater.
    """
    new = parse_version(version)
    if last_tag is not None and new <= parse_version(last_tag):
        raise ReleaseError(
            f"version {version} must be greater than the last release {last_tag}"
        )


def _excluded(relative: PurePosixPath, exclude: Sequence[str]) -> bool:
    for entry in exclude:
        entry_path = PurePosixPath(entry.strip("/"))
        if relative == entry_path or entry_path in relative.parents:
            return True
    return False


def package_dirs(project: Project) -> Path:
    """Get the folders of the package of a project, `pkg/models/hctz` of `pkg.models.hctz`.

    Raises:
        ReleaseError: for a project without a package, which is not released.
    """
    if not project.package:
        raise ReleaseError(
            f"The project '{project.name}' has no package, a release exports it."
        )
    return Path(*project.package.split("."))


def export_package(
    project: Project,
    settings: ReleaseSettings,
    source: SourceRepo,
    release_path: Path,
    runner: Runner = run,
) -> list[Path]:
    """Write the tracked files of the model package into the release repository.

    The files below `src/<package as folders>` are replaced. The parent folders
    of the package (and `src`) are namespace folders, so an `__init__.py` there is removed
    and none is created.

    Args:
        project: the project, `root` is the folder and `package` the dotted
            name of its package.
        settings: the release settings, `exclude` lists paths of the model folder
            which are not released (a folder excludes everything below it).
        source: the source repository.
        release_path: the checkout of the release repository.
        runner: runs the git commands.

    Returns:
        The written files, relative to `release_path`.

    Raises:
        ReleaseError: for a project without a package.
    """
    folders = package_dirs(project)
    listing = runner(["git", "ls-files", "-z", "--", "."], project.root)
    files = [
        PurePosixPath(name)
        for name in listing.split("\0")
        if name and not _excluded(PurePosixPath(name), settings.exclude)
    ]
    src = release_path / "src"
    target = src / folders
    if target.exists():
        shutil.rmtree(target)
    for parent in folders.parents:
        stale = src / parent / "__init__.py"
        if stale.exists():
            stale.unlink()
    written: list[Path] = []
    for relative in files:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project.root / relative, destination)
        written.append(destination.relative_to(release_path))
    return written
