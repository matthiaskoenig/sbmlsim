"""Provenance of a fit: what it ran with, so that it can be reproduced.

A fit stores the arguments it was started with, the seeds of its runs, the
versions of the simulation stack, the revision of the repository of its model
and the checksums of its models and data (sbmlsim #334). The provenance is
written with every run and with the result and read back by the report.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from sbmlsim.hashing import file_sha256

if TYPE_CHECKING:
    from sbmlsim.project import Project

#: the environment variable of the file simrun writes with the provenance of
#: the sources of a snapshot, a JSON list of objects with the keys `name`,
#: `branch`, `commit`, `dirty`, `changed_files`, `diff_sha256`, `snapshot` and
#: `patch`
SIMRUN_PROVENANCE = "SIMRUN_PROVENANCE"

#: the packages whose versions a fit records: sbmlsim, its engine
#: sbmlsim-core and the numerics
PACKAGES: tuple[str, ...] = ("sbmlsim", "sbmlsim-core", "scipy", "numpy")

#: directories below a data path which hold no data: caches of python, of
#: notebooks and of version control
IGNORED_DIRECTORIES: frozenset[str] = frozenset(
    {"__pycache__", ".ipynb_checkpoints", ".git", ".svn", ".hg"}
)

#: files below a data path which hold no data: the code of a data package,
#: e.g. the script which collects the data, and the files of the system and of
#: version control
IGNORED_SUFFIXES: frozenset[str] = frozenset({".py", ".pyc", ".pyo"})
IGNORED_NAMES: frozenset[str] = frozenset(
    {".DS_Store", "Thumbs.db", ".gitignore", ".gitattributes", ".gitkeep"}
)


@dataclass(frozen=True)
class GitInfo:
    """Revision of the git repository which contains the model of a fit.

    The repository is named by its remote, never by its directory: a record
    is published with the model (its release), and the directory of a
    checkout is a path of the machine of the fit.

    Attributes:
        repository: the URL of the remote `origin` of the repository, as
            `https://<host>/<path>` without user, password and `.git`
            (`remote_url`), `None` for a repository without a remote on a
            host.
        sha: commit of the working tree.
        dirty: the working tree has uncommitted changes.
    """

    repository: str | None
    sha: str
    dirty: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary."""
        return asdict(self)

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> GitInfo:
        """Create from a dictionary of `to_dict`."""
        repository = d["repository"]
        return GitInfo(
            repository=str(repository) if repository is not None else None,
            sha=str(d["sha"]),
            dirty=bool(d["dirty"]),
        )


@dataclass(frozen=True)
class FitProvenance:
    """Provenance of a fit.

    Attributes:
        created: date and time the fit started, ISO 8601 in UTC.
        arguments: the arguments the fit was started with.
        seed: seed of the fit, `None` for a fit which is not reproducible.
        run_seeds: seed of every run, `None` for a run which needs none and
            for a run of sbmlsim-core, which draws from the stream of the seed
            of the fit advanced by its index; a fit of sbmlsim 0.57 or earlier
            recorded the seed of every run of differential evolution.
        versions: versions of python and of the simulation stack.
        git: revision of the repository of the model, `None` outside of one
            and for a fit with `sources`.
        files: SHA-256 of the models and the data by path.
        start_values: start value of every fit parameter.
        fixed_values: values of the model which the problem keeps fixed, by
            entity in the units of the model (`OptimizationProblem`).
        sources: provenance of the sources of a snapshot a run on a cluster
            runs from (`snapshot_provenance`), `None` for a fit of a checkout.
        draw_seed: the seed of the draws of distrib of the models of the
            problem (`OptimizationProblem.draw_seed`), `None` without.
    """

    created: str
    arguments: dict[str, Any]
    seed: int | None
    run_seeds: list[int | None]
    versions: dict[str, str]
    git: GitInfo | None
    files: dict[str, str] = field(default_factory=dict)
    start_values: dict[str, float | None] = field(default_factory=dict)
    fixed_values: dict[str, float] = field(default_factory=dict)
    sources: list[dict[str, Any]] | None = None
    draw_seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary of JSON types."""
        d = asdict(self)
        d["git"] = self.git.to_dict() if self.git else None
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> FitProvenance:
        """Create from a dictionary of `to_dict`.

        Raises:
            KeyError: for a field the dictionary lacks, e.g. `fixed_values`
                of a record of an older version, which
                `sbmlsim.fit.records.migrate` rewrites.
        """
        git = d["git"]
        sources = d["sources"]
        return FitProvenance(
            created=str(d["created"]),
            arguments=dict(d["arguments"]),
            seed=d["seed"],
            run_seeds=list(d["run_seeds"]),
            versions=dict(d["versions"]),
            git=GitInfo.from_dict(git) if git else None,
            files=dict(d["files"]),
            start_values=dict(d["start_values"]),
            fixed_values=dict(d["fixed_values"]),
            sources=[dict(s) for s in sources] if sources is not None else None,
            draw_seed=d["draw_seed"],
        )


def collect_versions() -> dict[str, str]:
    """Get the versions of python and of the simulation stack, `PACKAGES`.

    Returns:
        The version by package, "not installed" for a package which is missing.
    """
    packages = PACKAGES
    installed = installed_versions(packages)
    return {
        "python": platform.python_version(),
        **{package: installed.get(package, "not installed") for package in packages},
    }


def installed_versions(names: Iterable[str]) -> dict[str, str]:
    """Get the versions of the distributions which are installed.

    Args:
        names: the names of the distributions, a repeated one once.

    Returns:
        The version by name in the order of the names, without a distribution
        which is not installed.
    """
    versions: dict[str, str] = {}
    for name in dict.fromkeys(names):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def module_distributions(module: str) -> list[str]:
    """Get the distributions of the top level module of a dotted name.

    Args:
        module: a module name or a dotted path.

    Returns:
        The distributions which ship the top level module, found by its files;
        for an editable install, whose files are no part of the distribution,
        its name.
    """
    top = module.partition(".")[0]
    return importlib.metadata.packages_distributions().get(top) or [top]


def project_versions(
    project: Project, extra: Iterable[str] = (), *, distribution: bool = True
) -> dict[str, str]:
    """Get the versions of the packages a record of a project names.

    Args:
        project: the project.
        extra: further distributions, e.g. the libraries of a release.
        distribution: whether to include the distribution of the package of the
            project.

    Returns:
        The versions of sbmlsim, the distribution of the package of the
        project and `extra` which are installed.
    """
    names = ["sbmlsim", *extra]
    if distribution and project.package:
        names.insert(1, *module_distributions(project.package))
    return installed_versions(names)


def snapshot_provenance(path: Path | None = None) -> list[dict[str, Any]] | None:
    """Read the provenance of the sources of a snapshot.

    Args:
        path: the file simrun wrote; the file the environment variable
            `SIMRUN_PROVENANCE` names if `None`.

    Returns:
        The list of the sources, `None` without a path and a variable.

    Raises:
        ValueError: if the file is no JSON list of objects.
    """
    if path is None:
        name = os.environ.get(SIMRUN_PROVENANCE)
        if not name:
            return None
        path = Path(name)
    try:
        sources = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ValueError(f"The provenance '{path}' is no JSON: {err}") from err
    if not isinstance(sources, list) or not all(isinstance(s, dict) for s in sources):
        raise ValueError(f"The provenance '{path}' is no list of objects.")
    return sources


def remote_url(url: str) -> str | None:
    """Get the URL of a git remote as it can be published.

    The forms of git, `git@<host>:<path>`, `ssh://[user@]<host>[:port]/<path>`
    and `http(s)://[user[:password]@]<host>/<path>`, become
    `https://<host>/<path>` without the suffix `.git`: no user, password or
    token is kept. A remote on the file system (a path or `file://`) is a path
    of the machine and gives `None`.

    Args:
        url: the URL of the remote, `git remote get-url`.

    Returns:
        The URL, `None` for a remote without a host.
    """
    url = url.strip()
    if match := re.fullmatch(r"(?:[^@/]+@)?([^:/]+):(?!//)(.+)", url):
        # the scp form of ssh, `git@github.com:owner/repo.git`; a drive of
        # windows, `C:\\repo`, is a path
        host, path = match.groups()
        if len(host) == 1:
            return None
    else:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https", "ssh", "git"} or not parts.hostname:
            return None
        host, path = parts.hostname, parts.path
    path = path.strip("/").removesuffix(".git")
    return f"https://{host}/{path}" if path else None


def start_name(start: str) -> str:
    """Get the start of a fit as its provenance records it.

    A fit starts from a fit id, a directory of the records of a fit or a JSON
    file of values, see `sbmlsim.fit.project_fits.start_point`; the
    provenance records the name, the fit id or the name of the directory or
    the file, and no path of the machine of the fit: the values it started
    from are its `start_values`.

    Args:
        start: the start as it was given.

    Returns:
        The last part of the path, the fit id as it is.
    """
    return re.split(r"[\\/]", start.rstrip("\\/"))[-1]


def git_info(path: Path) -> GitInfo | None:
    """Get the revision of the git repository which contains a path.

    Args:
        path: a file or directory.

    Returns:
        The revision with the remote `origin` (`remote_url`), `None` if the
        path is in no repository or git is not installed.
    """
    directory = path if path.is_dir() else path.parent

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    try:
        sha = run("rev-parse", "HEAD")
        dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    except OSError, subprocess.CalledProcessError:
        return None
    try:
        repository = remote_url(run("remote", "get-url", "origin"))
    except subprocess.CalledProcessError:
        # a repository without the remote `origin`
        repository = None
    return GitInfo(repository=repository, sha=sha, dirty=dirty)


def git_root(path: Path) -> Path | None:
    """Get the top level directory of the git repository which contains a path.

    Args:
        path: a file or directory.

    Returns:
        The directory, `None` if the path is in no repository or git is not
        installed.
    """
    directory = path if path.is_dir() else path.parent
    try:
        root = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        return None
    return Path(root)


def data_files(roots: Iterable[Path]) -> list[Path]:
    """Get the data files below data paths.

    The data of a study are hidden files in many repositories (the
    `.<study>_<figure>.tsv` of PK-DB), so a hidden file counts. Left out are
    the files of `IGNORED_DIRECTORIES`, python code (`IGNORED_SUFFIXES`) and
    the files of the system and of version control (`IGNORED_NAMES`).

    Args:
        roots: the data paths, directories or files; a path which does not
            exist is left out.

    Returns:
        The sorted resolved paths of the data files.
    """
    paths: set[Path] = set()
    for root in roots:
        if root.is_file():
            paths.add(root.resolve())
            continue
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if IGNORED_DIRECTORIES.intersection(relative.parts[:-1]):
                continue
            if path.suffix in IGNORED_SUFFIXES or path.name in IGNORED_NAMES:
                continue
            paths.add(path.resolve())
    return sorted(paths)


def checksum_key(path: PurePath, root: PurePath | None) -> str:
    """Get the key of the checksum of a file, the same on every platform.

    Args:
        path: the resolved path of the file.
        root: the resolved root the key is relative to; `None` for no root.

    Returns:
        The path relative to `root` where possible, the absolute path
        otherwise, with `/` as separator.
    """
    if root is not None and path.is_relative_to(root):
        return path.relative_to(root).as_posix()
    return path.as_posix()


def file_checksums(paths: Iterable[Path], root: Path | None = None) -> dict[str, str]:
    """Get the SHA-256 of files.

    Args:
        paths: the files; a path which is no file is left out.
        root: the keys are relative to it where possible, absolute otherwise.

    Returns:
        The hex digest by path (`checksum_key`, `/` as separator on every
        platform), sorted by path.
    """
    sums: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            continue
        key = checksum_key(path.resolve(), root.resolve() if root else None)
        sums[key] = file_sha256(path)
    return dict(sorted(sums.items()))


def create_provenance(
    *,
    arguments: Mapping[str, Any],
    seed: int | None,
    run_seeds: Sequence[int | None],
    base_path: Path,
    files: Iterable[Path],
    start_values: Mapping[str, float | None],
    fixed_values: Mapping[str, float] | None = None,
    sources: list[dict[str, Any]] | None = None,
    draw_seed: int | None = None,
) -> FitProvenance:
    """Create the provenance of a fit before it starts.

    Args:
        arguments: the arguments of the fit, JSON types.
        seed: seed of the fit.
        run_seeds: seed of every run.
        base_path: directory of the experiments, it locates the repository.
        files: the models and the data of the problem.
        start_values: start value of every fit parameter.
        fixed_values: values of the model which the problem keeps fixed, by
            entity in the units of the model (`OptimizationProblem`).
        sources: provenance of the sources of a snapshot; without them the file
            of the environment variable `SIMRUN_PROVENANCE` is read, if set; with sources there is no git revision (a snapshot has no
            checkout) and the checksums are relative to `base_path`.
        draw_seed: the seed of the draws of distrib of the problem.

    Returns:
        The provenance.
    """
    if sources is None:
        sources = snapshot_provenance()
    git = git_info(base_path) if sources is None else None
    root = (git_root(base_path) if git else None) or base_path
    return FitProvenance(
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        arguments=dict(arguments),
        seed=seed,
        run_seeds=list(run_seeds),
        versions=collect_versions(),
        git=git,
        files=file_checksums(files, root=root),
        start_values=dict(start_values),
        fixed_values=dict(fixed_values or {}),
        sources=sources,
        draw_seed=draw_seed,
    )
