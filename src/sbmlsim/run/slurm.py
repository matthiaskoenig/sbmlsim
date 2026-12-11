"""The Slurm executor of the run layer: an analysis as jobs of a Slurm cluster.

A splittable kind runs as an array job of its units, one task per unit on
`unit_cpus` CPUs (a unit runs serially), and its merge as a job which depends
on the array (`afterok`, with `--kill-on-invalid-dep=yes`, so a failed unit
cancels the merge instead of leaving it pending). A kind which runs whole is
one job of `workers` CPUs, `whole_cpus` without. The jobs run the commands of
`python -m sbmlsim.run` (`unit`, `merge`, `run`) with the python of the caller,
so they need its environment and the output on a file system which the nodes
share. The result is the one of `sbmlsim.run.execute` on one machine, bitwise
but for the times (the guarantee of the units and merges of the run layer).

The merge of a fit which profiles its parameters computes the profiles in the
pool of the merge, so it gets one CPU per profiled parameter (at most
`MAX_MERGE_CPUS`), the parallelism of an array of the profiles without a
second plan of the run.

The executor keeps its records in `slurm/` of the output, which the run layer
does not count as output (`sbmlsim.run.context.EXECUTOR_DIR`): `jobs.json`
(the kind, the spec, the inputs, the jobs and the versions of sbmlsim and
sbmlsim-core the jobs must run with) and the logs of the jobs. A job checks the
versions first (`python -m sbmlsim.run slurm check OUT`), so the units of one
run never mix two environments.

`submit` submits and returns, `wait` polls `sacct` until the final job ended
and returns the summary of the run or raises `SlurmRunFailed`, naming the jobs
which failed with their logs. `SlurmExecutor` is both, the executor of
`execute` (`SBMLSIM_EXECUTOR=slurm`). `resume` submits a run again into its
output: the units which have their files skip themselves.

`submit_command` submits a command line as one job, which runs the analyses
of the command in its own processes on its own CPUs (`SBMLSIM_EXECUTOR=local`):
a short job of a few CPUs starts in the gaps of a cluster whose nodes are
taken, where an array of units and its merge wait at every stage. `fit_job`
sizes the job of a fit: a CPU per start and per scan of its profiles, at most
`command_cpus`, and the time its starts and profiles took in the records of an
earlier fit of the problem, with a margin (`job_time`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sbmlsim.atomic import write_text_atomic
from sbmlsim.run.context import (
    EXECUTOR_DIR,
    SPEC_FILE,
    SUMMARY_FILE,
    check_out_of,
    check_plan,
    load_spec,
    spec_hash,
    to_json,
)
from sbmlsim.run.executors import (
    EXECUTOR_VARIABLE,
    LocalExecutor,
    check_workers,
    planned,
    write_summary,
)
from sbmlsim.run.kinds import ConfigurationError, Kind, Spec, get_kind

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sbmlsim.run.executors import SpecLike
    from sbmlsim.run.slurm_settings import SlurmSettings

#: the records of the executor in its directory of the output
JOBS_FILE = "jobs.json"
#: the spec of a kind which runs whole, in the directory of the executor
WHOLE_SPEC_FILE = "spec.json"
#: the most CPUs of the merge of a fit which profiles its parameters
MAX_MERGE_CPUS = 64
#: the seconds `sinfo` has to say how many CPUs a node of a partition has
SINFO_SECONDS = 30
#: the state of a job which succeeded
COMPLETED = "COMPLETED"
#: the states of a job which ended without success; every job is submitted with
#: `--no-requeue` (`_resources`), so `NODE_FAIL` and `PREEMPTED` end it as well
#: instead of putting it back into the queue, and `SPECIAL_EXIT` and `REVOKED`
#: end it without having run (#901)
FAILED_STATES = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "REVOKED",
        "SPECIAL_EXIT",
        "TIMEOUT",
    }
)
#: the states of a job which waits for a hand: it neither ran nor ended, and
#: `wait` says so once per job and state and goes on polling (#901)
HELD_STATES = frozenset({"REQUEUE_HOLD", "RESV_DEL_HOLD"})
#: the variables of the threads of the numerical libraries, one per process
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
#: the placeholder of the index of an array task in a command
TASK_INDEX = '"$SLURM_ARRAY_TASK_ID"'
#: the variable of a file every submitted job id is appended to, e.g. by the
#: runner of a pipeline, which reads the CPU time of the jobs of a step
JOBS_FILE_VARIABLE = "SBMLSIM_SLURM_JOBS_FILE"
#: the seconds a job of a fit needs besides its starts and its profiles: the
#: start of python, the loading of the models and the report of the fit
JOB_OVERHEAD = 300.0
#: the factor of the time limit of a job over the time its records estimate,
#: for a slower node, the variance of the starts and a busy file system
TIME_MARGIN = 2.0
#: the shortest time limit of a job in seconds
MIN_TIME = 900
#: the step the time limit of a job is rounded up to in seconds
TIME_STEP = 300


class SlurmRunFailed(Exception):
    """A run on Slurm whose jobs failed.

    Attributes:
        failed: the jobs or array tasks which failed, `(id, state, log)`.
    """

    def __init__(self, message: str, failed: list[tuple[str, str, Path]]) -> None:
        """Keep the message and the failed jobs."""
        super().__init__(message)
        self.failed = failed


@dataclass(frozen=True)
class Submission:
    """The jobs of a run submitted to Slurm.

    Attributes:
        out: the output directory, absolute.
        kind: the kind of the run.
        jobs: the ids of the jobs by their role, `units` and `merge` of a
            split kind, `whole` of a kind which runs whole.
        final: the id of the job whose success is the success of the run.
        logs: the log file of every role, with the placeholders of Slurm.
    """

    out: Path
    kind: str
    jobs: dict[str, str]
    final: str
    logs: dict[str, str] = field(default_factory=dict)


def versions() -> dict[str, str]:
    """Get the versions of sbmlsim and sbmlsim-core of this environment."""
    return {name: version(name) for name in ("sbmlsim", "sbmlsim-core")}


def _records_dir(out: Path) -> Path:
    return out / EXECUTOR_DIR


def _read_jobs(out: Path) -> dict[str, Any]:
    path = _records_dir(out) / JOBS_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigurationError(
            f"The output '{out}' has no run submitted to Slurm ({path})."
        ) from None


def check_versions(out: Path) -> None:
    """Refuse an environment with other versions than the run in `out` was submitted with.

    Raises:
        ConfigurationError: naming the versions which differ.
    """
    recorded = _read_jobs(out)["versions"]
    current = versions()
    differ = {
        name: (value, current.get(name))
        for name, value in recorded.items()
        if current.get(name) != value
    }
    if differ:
        text = ", ".join(f"{n} {a} submitted, {b} here" for n, (a, b) in differ.items())
        raise ConfigurationError(
            f"The run in '{out}' was submitted with other versions: {text}. Submit "
            "it again from this environment or run its jobs in the one it was "
            "submitted from."
        )


def _quoted(command: Sequence[str]) -> str:
    return " ".join(
        part if part == TASK_INDEX else shlex.quote(part) for part in command
    )


def _script(settings: SlurmSettings, out: Path | None, command: Sequence[str]) -> str:
    """Write the batch script of a job: its environment, the check, the command.

    The job runs its analyses in its own processes (`SBMLSIM_EXECUTOR=local`),
    also when it was submitted from a process with `SBMLSIM_EXECUTOR=slurm`,
    which sbatch passes on.
    """
    lines = ["#!/bin/bash", "set -euo pipefail"]
    lines.append(f"export {EXECUTOR_VARIABLE}=local")
    lines += [f"export {name}=1" for name in THREAD_VARIABLES]
    lines += [
        f"export {name}={shlex.quote(value)}" for name, value in settings.env.items()
    ]
    if out is not None:
        python = settings.python or sys.executable
        lines.append(_quoted([python, "-m", "sbmlsim.run", "slurm", "check", str(out)]))
    lines.append(_quoted(command))
    return "\n".join(lines) + "\n"


def _resources(
    settings: SlurmSettings, role: str, cpus: int, time: str | None = None
) -> list[str]:
    # `--no-requeue`: a job which a node failure or a preemption ends stays
    # ended, so its state is final and `wait` does not cancel a run Slurm
    # would have run again; a resume is `slurm resume` and never Slurm's
    # (#901). `sbatch_args` of the settings comes last and overrides it.
    args = [
        f"--cpus-per-task={cpus}",
        "--no-requeue",
        f"--time={time or settings.time_of(role)}",
    ]
    args.append(f"--mem-per-cpu={settings.mem_per_cpu}")
    for name, value in (
        ("partition", settings.partition),
        ("account", settings.account),
        ("qos", settings.qos),
    ):
        if value:
            args.append(f"--{name}={value}")
    return [*args, *settings.sbatch_args]


def _sbatch(args: Sequence[str], script: str) -> str:
    """Submit a batch script on stdin and return the id of its job."""
    try:
        process = subprocess.run(
            ["sbatch", "--parsable", *args],
            input=script,
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        raise ConfigurationError(
            "sbatch is not found: the Slurm executor runs on a host of a Slurm cluster."
        ) from None
    if process.returncode != 0:
        raise ConfigurationError(
            f"sbatch {' '.join(args)} failed: {process.stderr.strip()}"
        )
    job = process.stdout.strip().split(";")[0]
    jobs_file = os.environ.get(JOBS_FILE_VARIABLE)
    if jobs_file:
        with Path(jobs_file).open("a", encoding="utf-8") as handle:
            handle.write(f"{job}\n")
    return job


def sacct_seconds(text: str) -> float:
    """Read a time of `sacct`, `[DD-][HH:]MM:SS[.mmm]`, in seconds; 0 for none."""
    text = text.strip()
    if not text:
        return 0.0
    days, _, clock = text.rpartition("-")
    parts = [float(part) for part in clock.split(":")]
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds + (float(days) * 86400 if days else 0.0)


def cpu_seconds(job_ids: Sequence[str]) -> float:
    """Get the CPU seconds of jobs and their array tasks, `TotalCPU` of `sacct`.

    The CPU time is the one of the steps of a job (`<job>.batch`, which runs
    its script, `<job>.extern` and the steps of `srun`): the line of the
    allocation repeats their sum, and with `-X` it has none.
    """
    if not job_ids:
        return 0.0
    try:
        process = subprocess.run(
            [
                "sacct",
                "-n",
                "-P",
                "-o",
                "JobID,TotalCPU",
                "-j",
                ",".join(job_ids),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        raise ConfigurationError("sacct is not found: the host has no Slurm.") from None
    return sum(
        sacct_seconds(line.split("|")[1])
        for line in process.stdout.splitlines()
        if "." in line.split("|")[0] and line.count("|") >= 1
    )


def partition_cpus(partition: str | None) -> int | None:
    """Get the most CPUs a node of a partition has, which `sinfo` says.

    Args:
        partition: the partition of the jobs, `None` for the default one.

    Returns:
        The CPUs of its largest node, `None` where `sinfo` says nothing, is
        not installed or fails, e.g. where the jobs are submitted from a
        machine without the tools of Slurm.
    """
    if not partition:
        return None
    try:
        answer = subprocess.run(
            ["sinfo", "--noheader", "--partition", partition, "--format", "%c"],
            capture_output=True,
            text=True,
            check=False,
            timeout=SINFO_SECONDS,
        )
    except OSError, subprocess.SubprocessError:
        return None
    cpus = [int(line) for line in answer.stdout.split() if line.isdigit()]
    return max(cpus) if cpus else None


def _merge_cpus(kind: Kind[Any], spec: Spec, settings: SlurmSettings) -> int:
    """Get the CPUs of the merge of a kind, see the module."""
    if kind.name in settings.merge_cpus:
        return settings.merge_cpus[kind.name]
    from sbmlsim.run.fit_kinds import FitSpec, _definition

    if isinstance(spec, FitSpec) and spec.identifiability:
        pids = spec.profile.pids or [p.pid for p in _definition(spec).parameters]
        # a job of more CPUs than a node of the partition has is refused by
        # `sbatch`, which would leave the units of the run without a merge
        # (#901); `merge_cpus` of the settings overrides both bounds
        node = partition_cpus(settings.partition)
        cap = min(MAX_MERGE_CPUS, node) if node else MAX_MERGE_CPUS
        if len(pids) > cap:
            logger.info(
                "The merge of '%s' profiles %d parameters and asks for %d CPUs, "
                "the most a node of the partition '%s' has.",
                kind.name,
                len(pids),
                cap,
                settings.partition,
            )
        return max(1, min(len(pids), cap))
    return 1


def _check_log_directory(path: Path, what: str) -> None:
    """Refuse a directory of the logs of a run which Slurm does not write into.

    Slurm reads the pattern of `--output` and replaces every `%x` of it, the
    job id, the task and the name among them, so a `%` of the path is a
    pattern and the logs of the run are written elsewhere (#901).

    Args:
        path: the directory.
        what: what it is, for the message.

    Raises:
        ConfigurationError: if the path has a `%`.
    """
    if "%" in str(path):
        raise ConfigurationError(
            f"The {what} '{path}' of a run on Slurm has a '%', which Slurm reads "
            "as the pattern of a log file (`--output`) and replaces: give a "
            "directory without one."
        )


def _input_args(inputs: Mapping[str, Path]) -> list[str]:
    return [
        arg for name, path in inputs.items() for arg in ("--input", f"{name}={path}")
    ]


def submit(
    kind: str,
    spec: SpecLike,
    out: Path,
    settings: SlurmSettings,
    *,
    workers: int | None = None,
    inputs: Mapping[str, Path] | None = None,
    after: Sequence[str] = (),
    resume: bool = False,
    provenance: Path | None = None,
) -> Submission:
    """Submit an analysis to Slurm, see the module.

    The spec is planned here, so a spec which does not plan and an output of
    another plan are refused before anything is submitted.

    Args:
        kind: the name of the kind or `module:attribute` of a kind.
        spec: the spec, its settings or a YAML or JSON file of them.
        out: the output directory, on a file system the nodes share.
        settings: the settings of the jobs.
        workers: the CPUs of a kind which runs whole, `whole_cpus` without.
        inputs: the paths of the input fields of the spec by their name.
        after: the ids of jobs the first job of the run waits for (`afterok`).
        resume: continue the run in `out`: a split kind takes its planned
            spec of `out`, a whole kind runs with `--resume`.
        provenance: the file of the provenance of the sources of a whole run.

    Returns:
        The submitted jobs.

    Raises:
        ConfigurationError: for a spec which is invalid or does not plan and a
            failed `sbatch`.
        PlanMismatch: for an output which holds the units of another plan.
    """
    check_workers(workers)
    the_kind = get_kind(kind)
    out = Path(out).resolve()
    _check_log_directory(out, "output directory")
    resolved = {name: Path(path).resolve() for name, path in (inputs or {}).items()}
    given = load_spec(the_kind, spec, resolved)
    if not the_kind.splittable:
        # a split kind checks its plan against the output below
        check_out_of(the_kind, spec_hash(given, the_kind.inputs), out, resume)
    records = _records_dir(out)
    records.mkdir(parents=True, exist_ok=True)
    python = settings.python or sys.executable
    name = the_kind.name
    dependency = (
        [f"--dependency=afterok:{':'.join(after)}", "--kill-on-invalid-dep=yes"]
        if after
        else []
    )
    jobs: dict[str, str] = {}
    logs: dict[str, str] = {}

    record: dict[str, Any] = {
        "kind": kind,
        "inputs": {key: str(path) for key, path in resolved.items()},
        "workers": workers,
        "provenance": str(Path(provenance).resolve()) if provenance else None,
        "versions": versions(),
        "python": python,
        "submitted": datetime.now(UTC).isoformat(timespec="seconds"),
        "jobs": jobs,
        "logs": logs,
    }

    def write_record() -> None:
        write_text_atomic(records / JOBS_FILE, json.dumps(record, indent=2) + "\n")

    if the_kind.splittable:
        from sbmlsim.run import count_units

        stored = out / SPEC_FILE
        the_spec = (
            load_spec(the_kind, stored, resolved)
            if resume and stored.exists()
            else planned(the_kind, given)
        )
        n_units = count_units(kind, the_spec)
        check_plan(the_kind, the_spec, out)
        record["spec"] = str(stored)
        write_record()
        logs["units"] = str(records / f"{name}-unit-%A_%a.out")
        logs["merge"] = str(records / f"{name}-merge-%j.out")
        unit = [python, "-m", "sbmlsim.run", "unit", kind, str(stored), TASK_INDEX]
        unit += ["--out", str(out), "--progress", "log", *_input_args(resolved)]
        jobs["units"] = _sbatch(
            [
                f"--job-name=sbmlsim-{name}-unit",
                f"--array=0-{n_units - 1}",
                f"--output={logs['units']}",
                *dependency,
                *_resources(settings, "unit", settings.unit_cpus),
            ],
            _script(settings, out, unit),
        )
        write_record()
        merge = [python, "-m", "sbmlsim.run", "merge", kind, str(stored)]
        merge += ["--out", str(out), "--progress", "log", *_input_args(resolved)]
        try:
            jobs["merge"] = _sbatch(
                [
                    f"--job-name=sbmlsim-{name}-merge",
                    f"--output={logs['merge']}",
                    f"--dependency=afterok:{jobs['units']}",
                    "--kill-on-invalid-dep=yes",
                    *_resources(
                        settings, "merge", _merge_cpus(the_kind, the_spec, settings)
                    ),
                ],
                _script(settings, out, merge),
            )
        except ConfigurationError:
            # no merge waits for the units: they would run for nothing
            subprocess.run(["scancel", jobs["units"]], capture_output=True, check=False)
            raise
        final = jobs["merge"]
    else:
        spec_file = records / WHOLE_SPEC_FILE
        write_text_atomic(spec_file, to_json(given))
        record["spec"] = str(spec_file)
        write_record()
        cpus = workers or settings.whole_cpus
        logs["whole"] = str(records / f"{name}-%j.out")
        command = [python, "-m", "sbmlsim.run", "run", kind, str(spec_file)]
        command += ["--out", str(out), "--workers", str(cpus), "--progress", "log"]
        command += _input_args(resolved)
        if resume:
            command.append("--resume")
        if provenance is not None:
            command += ["--provenance", str(Path(provenance).resolve())]
        jobs["whole"] = _sbatch(
            [
                f"--job-name=sbmlsim-{name}",
                f"--output={logs['whole']}",
                *dependency,
                *_resources(settings, "whole", cpus),
            ],
            _script(settings, out, command),
        )
        final = jobs["whole"]
    record["final"] = final
    write_record()
    return Submission(out=out, kind=kind, jobs=dict(jobs), final=final, logs=dict(logs))


class SacctFailed(ConfigurationError):
    """`sacct` failed, e.g. without accounting or with its database down."""


#: the polls of `wait` in a row in which `sacct` may fail before `wait` raises
SACCT_FAILURES = 10


def _sacct(job_ids: Sequence[str]) -> dict[str, tuple[str, str]]:
    """Get the state and the exit code of the jobs and their array tasks.

    A job `sacct` does not list yet is missing from the result; a pending array
    is listed by its range, e.g. `123_[0-9]`.
    """
    try:
        process = subprocess.run(
            [
                "sacct",
                "-n",
                "-P",
                "-X",
                "-o",
                "JobID,State,ExitCode",
                "-j",
                ",".join(job_ids),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        raise ConfigurationError("sacct is not found: the host has no Slurm.") from None
    if process.returncode != 0:
        raise SacctFailed(f"sacct failed: {process.stderr.strip()}")
    states: dict[str, tuple[str, str]] = {}
    for line in process.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 3 or not parts[0]:
            continue
        states[parts[0]] = (parts[1].split()[0] if parts[1] else "", parts[2])
    return states


def _log(logs: Mapping[str, str], jobs: Mapping[str, str], key: str) -> Path:
    job, _, task = key.partition("_")
    role = next((r for r, j in jobs.items() if j == job), "whole")
    pattern = logs.get(role, "")
    return Path(pattern.replace("%A", job).replace("%a", task).replace("%j", job))


#: what the message of a failed run says instead of a log a job never wrote,
#: e.g. of a merge which its dependency cancelled before it started (#901)
NEVER_STARTED = "never started, no log"


def _warn_held(
    states: Mapping[str, tuple[str, str]], out: Path, warned: set[tuple[str, str]]
) -> None:
    """Say that a job waits for a hand, once per job and state.

    A held job (`HELD_STATES`) neither runs nor ends, so a run waits for it
    without a word otherwise (#901).

    Args:
        states: the states of the jobs, by job or array task.
        out: the output directory of the run, for the message.
        warned: the jobs and states already said, which this call adds to.
    """
    for key, (state, _) in sorted(states.items()):
        if state in HELD_STATES and (key, state) not in warned:
            warned.add((key, state))
            logger.warning(
                "The job %s of the run in '%s' is %s: it waits until it is "
                "released (`scontrol release %s`), and the run waits for it.",
                key,
                out,
                state,
                key,
            )


def _states_of(states: Mapping[str, tuple[str, str]], job: str) -> list[str]:
    return [
        state
        for key, (state, _) in states.items()
        if key == job or key.startswith(f"{job}_")
    ]


def wait(submission: Submission, settings: SlurmSettings) -> dict[str, Any]:
    """Wait until the final job of a run ended and return the summary of the run.

    A job which `sacct` does not list yet is pending. A failed job of the run
    fails the run: the jobs which did not end yet are cancelled.

    Raises:
        SlurmRunFailed: naming every job and array task which failed with its
            state and its log.
    """
    ids = list(submission.jobs.values())
    failures = 0
    listed = False
    warned: set[tuple[str, str]] = set()
    begin = time.monotonic()
    while True:
        try:
            states = _sacct(ids)
        except SacctFailed:
            failures += 1
            if failures >= SACCT_FAILURES:
                raise
            time.sleep(settings.poll_seconds)
            continue
        failures = 0
        listed = listed or bool(states)
        if not listed and time.monotonic() - begin > settings.unknown_seconds:
            raise ConfigurationError(
                f"sacct does not list the jobs {', '.join(ids)} of the run in "
                f"'{submission.out}' {settings.unknown_seconds:g} s after they were "
                "submitted: the cluster keeps no accounting of its jobs, or they "
                "run on another cluster. See `python -m sbmlsim.run slurm status "
                f"{submission.out}`."
            )
        _warn_held(states, submission.out, warned)
        failed = [
            (key, state, _log(submission.logs, submission.jobs, key))
            for key, (state, _) in sorted(states.items())
            if state in FAILED_STATES
        ]
        final = _states_of(states, submission.final)
        if failed:
            if not final or any(s not in FAILED_STATES | {COMPLETED} for s in final):
                subprocess.run(["scancel", *ids], capture_output=True, check=False)
            lines = "\n".join(
                f"  {key} {state}: {log if log.exists() else NEVER_STARTED}"
                for key, state, log in failed
            )
            raise SlurmRunFailed(
                f"The run of '{submission.kind}' in '{submission.out}' failed on "
                f"Slurm:\n{lines}\nResubmit it with `python -m sbmlsim.run slurm "
                f"resume {submission.out}` when the cause is fixed.",
                failed,
            )
        if final and all(state == COMPLETED for state in final):
            path = submission.out / SUMMARY_FILE
            return json.loads(path.read_text(encoding="utf-8"))
        time.sleep(settings.poll_seconds)


def status(out: Path) -> list[dict[str, str]]:
    """List the jobs of the run in `out` with their roles and states."""
    record = _read_jobs(Path(out).resolve())
    jobs: dict[str, str] = record["jobs"]
    roles = {job: role for role, job in jobs.items()}
    states = _sacct(list(jobs.values()))
    rows = [
        {
            "job": key,
            "role": roles.get(key.partition("_")[0], ""),
            "state": state,
            "exit_code": code,
        }
        for key, (state, code) in sorted(states.items())
    ]
    listed = {row["job"].partition("_")[0] for row in rows}
    rows += [
        {"job": job, "role": role, "state": "UNKNOWN", "exit_code": ""}
        for role, job in jobs.items()
        if job not in listed
    ]
    return rows


def resume(out: Path, settings: SlurmSettings) -> Submission:
    """Submit the run in `out` again: its units with files skip themselves."""
    out = Path(out).resolve()
    record = _read_jobs(out)
    provenance = record.get("provenance")
    return submit(
        record["kind"],
        Path(record["spec"]),
        out,
        settings,
        workers=record.get("workers"),
        inputs={name: Path(path) for name, path in record["inputs"].items()},
        resume=True,
        provenance=Path(provenance) if provenance else None,
    )


def submit_command(
    argv: Sequence[str],
    settings: SlurmSettings,
    *,
    name: str,
    log_dir: Path,
    cpus: int | None = None,
    time: str | None = None,
) -> str:
    """Submit a command line as one job which runs its analyses on its CPUs.

    The job runs the command in the current directory with
    `SBMLSIM_EXECUTOR=local`, so every `execute` of the command and of the
    processes it starts runs in the job, on its `cpus` CPUs of `mem_per_cpu`
    each in `partition`, see the module.

    Args:
        argv: the command line.
        settings: the settings of the job.
        name: the name of the job and of its log, `<name>-<job id>.out`.
        log_dir: the directory of the log.
        cpus: the CPUs of the job, `command_cpus` without.
        time: the time limit of the job, `sbatch --time`, the one of the role
            `command` without.

    Returns:
        The id of the job.
    """
    if cpus is not None and cpus < 1:
        raise ConfigurationError(f"A job of {cpus} CPUs.")
    log_dir = Path(log_dir).resolve()
    _check_log_directory(log_dir, "log directory")
    log_dir.mkdir(parents=True, exist_ok=True)
    script = _script(settings, None, argv).replace(
        "set -euo pipefail\n",
        f"set -euo pipefail\ncd {shlex.quote(str(Path.cwd()))}\n",
        1,
    )
    return _sbatch(
        [
            f"--job-name={name}",
            f"--output={log_dir / f'{name}-%j.out'}",
            *_resources(
                settings,
                "command",
                settings.command_cpus if cpus is None else cpus,
                time,
            ),
        ],
        script,
    )


@dataclass(frozen=True)
class JobSize:
    """The size of a job of a command.

    Attributes:
        cpus: the CPUs of the job.
        time: the time limit of the job, `sbatch --time`.
        seconds: the time the records of an earlier run estimate, `None`
            without one, when the limit is the one of the settings.
    """

    cpus: int
    time: str
    seconds: float | None = None


def _limit_seconds(seconds: float) -> int:
    """Get the seconds of the time limit of a job of an estimated time, see `job_time`.

    Raises:
        ValueError: for an estimate which is negative or not finite.
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"The estimated time of a job is {seconds} s.")
    limit = max(float(MIN_TIME), TIME_MARGIN * seconds)
    return int(math.ceil(limit / TIME_STEP) * TIME_STEP)


def _slurm_time(total: int) -> str:
    """Write seconds as a time of `sbatch --time`, `D-HH:MM:SS`."""
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"


def job_time(seconds: float) -> str:
    """Get the time limit of a job of an estimated time, `D-HH:MM:SS`.

    The limit is `TIME_MARGIN` times the estimate, at least `MIN_TIME`,
    rounded up to `TIME_STEP`: a tight limit lets the job start in a gap
    which the scheduler keeps free for a later job (backfill).

    Raises:
        ValueError: for an estimate which is negative or not finite.
    """
    return _slurm_time(_limit_seconds(seconds))


def partition_seconds(partition: str | None) -> int | None:
    """Get the time limit of the jobs of a partition in seconds, which `sinfo` says.

    Args:
        partition: the partition of the jobs, `None` for the default one.

    Returns:
        The seconds, `None` where the partition has no limit (`infinite`) or
        `sinfo` says nothing, is not installed or fails.
    """
    if not partition:
        return None
    try:
        answer = subprocess.run(
            ["sinfo", "--noheader", "--partition", partition, "--format", "%l"],
            capture_output=True,
            text=True,
            check=False,
            timeout=SINFO_SECONDS,
        )
    except OSError, subprocess.SubprocessError:
        return None
    limits = []
    for value in answer.stdout.split():
        try:
            limits.append(sacct_seconds(value))
        except ValueError:
            continue
    return int(max(limits)) if limits else None


def _durations(records: Path) -> tuple[list[float], float | None]:
    """Read the durations of the starts and of the profiles of a fit.

    The starts and the profiles of a fit whose optimizer ran in python, the
    fits before the engine of sbmlsim-core (`optimizer_of`, `profiles_of`),
    took many times as long as they take now and estimate nothing.

    Returns:
        The durations of the starts, empty without a record of them in the
        engine, and the duration of the profiles, `None` without.
    """
    from sbmlsim.fit.options import RUN_IN_THE_ENGINE
    from sbmlsim.run.fit_kinds import IDENTIFIABILITY_FILE, RESULT_FILE

    def valid(value: float) -> bool:
        return math.isfinite(value) and value >= 0

    starts: list[float] = []
    try:
        result = json.loads((records / RESULT_FILE).read_text(encoding="utf-8"))
        if result.get("optimizer_of") == RUN_IN_THE_ENGINE:
            # a start which failed, e.g. before it ran, says nothing of the
            # time of a start
            starts = [
                float(fit["duration"])
                for fit in result["fits"]
                if isinstance(fit.get("cost"), int | float)
                and math.isfinite(fit["cost"])
            ]
            if not all(valid(value) for value in starts):
                starts = []
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        logger.info("The starts of the fit '%s' are not read: %s", records, err)
        starts = []
    duration = None
    try:
        profiles = json.loads(
            (records / IDENTIFIABILITY_FILE).read_text(encoding="utf-8")
        )
        if profiles.get("profiles_of") == RUN_IN_THE_ENGINE:
            duration = float(profiles["duration"])
            duration = duration if valid(duration) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        logger.info("The profiles of the fit '%s' are not read: %s", records, err)
    return starts, duration


def fit_job(
    settings: SlurmSettings,
    *,
    starts: int,
    profiles: int = 0,
    records: Path | None = None,
    cpus: int | None = None,
) -> JobSize:
    """Size the job of a fit, see the module.

    The job has a CPU per start and per scan of the profiles (two per
    profiled parameter, one in each direction), at most `command_cpus`. Its
    time is estimated from the records of an earlier fit of the problem, e.g.
    the adopted one: its starts take their mean duration each, side by side on
    the CPUs, and the longest of them at the end; its profiles take the
    duration of the profiles of the records per round of the CPUs, as if
    these ran side by side, which overestimates the profiles of a fit which
    ran them on fewer CPUs; and `JOB_OVERHEAD`, which covers the start, the
    models and the report, not further analyses such as a posterior. The
    starts which failed are left out. Without records of a fit in the engine,
    or without its profiles for a fit which profiles, the time limit is the
    one of the role `command`. The CPUs are at most the ones of a node of the
    partition and the time limit at most the one of the partition, which
    `sinfo` says; a given `cpus` is taken as it is.

    Args:
        settings: the settings of the jobs.
        starts: the number of starts of the fit.
        profiles: the number of profiled parameters, 0 without profiles.
        records: the records of an earlier fit of the problem.
        cpus: the CPUs of the job, instead of the ones of the fit.

    Returns:
        The size of the job.

    Raises:
        ValueError: for a negative number of starts or profiles and for fewer
            than one CPU.
    """
    if starts < 0 or profiles < 0:
        raise ValueError(f"A fit of {starts} starts and {profiles} profiles.")
    if cpus is not None and cpus < 1:
        raise ValueError(f"A job of {cpus} CPUs.")
    scans = 2 * profiles
    if cpus is None:
        cpus = max(1, min(settings.command_cpus, max(starts, scans)))
        # sbatch refuses a job of more CPUs than a node of the partition has
        node = partition_cpus(settings.partition)
        cpus = min(cpus, node) if node else cpus
    durations, profile_seconds = _durations(records) if records else ([], None)
    if not durations or (profiles and profile_seconds is None):
        return JobSize(cpus=cpus, time=settings.time_of("command"))
    seconds = sum(durations) / len(durations) * starts / cpus + max(durations)
    if profiles and profile_seconds is not None:
        seconds += profile_seconds * math.ceil(scans / cpus)
    seconds += JOB_OVERHEAD
    total = _limit_seconds(seconds)
    # a job of a longer limit than the partition allows is refused or waits
    # for ever (`PartitionTimeLimit`)
    most = partition_seconds(settings.partition)
    if most is not None and total > most:
        logger.info(
            "The fit is estimated to take %.0f s, the limit of the partition "
            "'%s' is %d s: the job asks for the limit.",
            seconds,
            settings.partition,
            most,
        )
        total = most
    return JobSize(cpus=cpus, time=_slurm_time(total), seconds=seconds)


class SlurmExecutor:
    """Runs an analysis as jobs of Slurm and waits for them, see the module."""

    def __init__(self, settings: SlurmSettings) -> None:
        """Run the analyses with these settings of the jobs."""
        self.settings = settings

    def execute(
        self,
        kind: str,
        spec: SpecLike,
        out: Path,
        *,
        workers: int | None = None,
        resume: bool = False,
        provenance: Path | None = None,
        inputs: Mapping[str, Path] | None = None,
        summary: Path | None = None,
        progress: str | None = None,
    ) -> dict[str, Any]:
        """Run the analysis on Slurm, or here for a kind of `local_kinds`."""
        if get_kind(kind).name in self.settings.local_kinds:
            return LocalExecutor().execute(
                kind,
                spec,
                out,
                workers=workers,
                resume=resume,
                provenance=provenance,
                inputs=inputs,
                summary=summary,
                progress=progress,
            )
        submission = submit(
            kind,
            spec,
            out,
            self.settings,
            workers=workers,
            inputs=inputs,
            resume=resume,
            provenance=provenance,
        )
        result = wait(submission, self.settings)
        write_summary(submission.out, summary)
        return result
