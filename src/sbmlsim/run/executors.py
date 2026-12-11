"""The executors of the run layer: where `sbmlsim.run.execute` runs an analysis.

An executor runs an analysis whole into its output directory and returns its
summary. `LocalExecutor` runs it in this process and the pool of the kind, the
executor of `execute` unless another one is given. `SlurmExecutor`
(`sbmlsim.run.slurm`) runs the units of a split kind as an array job of Slurm
and their merge as a job which depends on it, and waits for them, so a caller
of `execute` gets the same output and summary from either.

Without an executor `execute` takes the one `SBMLSIM_EXECUTOR` names: `local`
(the default) or `slurm`, with the settings of `load_slurm_settings`. The
variable reaches every process a command starts, e.g. the steps of a pipeline,
so a command run with `SBMLSIM_EXECUTOR=slurm` submits all its analyses. A
command submitted as one job (`sbmlsim.run.slurm.submit_command`) runs them
in the job with `local`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from sbmlsim.atomic import write_text_atomic
from sbmlsim.run.context import (
    SUMMARY_FILE,
    RunContext,
    load_spec,
    prepare_out,
    read_provenance,
    record_run,
    resolved_workers,
    spec_hash,
    with_inputs,
)
from sbmlsim.run.kinds import ConfigurationError, Kind, Spec, get_kind

if TYPE_CHECKING:
    #: a spec as the API takes it: a spec, its settings or a YAML or JSON file
    type SpecLike = Spec | Mapping[str, Any] | Path | str

#: the variable which names the executor of `execute` without one
EXECUTOR_VARIABLE = "SBMLSIM_EXECUTOR"
#: the names of the executors `EXECUTOR_VARIABLE` may name
EXECUTORS = ("local", "slurm")


class Executor(Protocol):
    """Runs an analysis whole into an output directory, see `sbmlsim.run.execute`."""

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
        """Run the analysis and return its summary."""
        ...


def planned[S: Spec](kind: Kind[S], spec: S) -> S:
    """Plan a spec with the plan of its kind."""
    result = kind.plan(spec)
    if not isinstance(result, kind.spec):
        raise TypeError(
            f"The plan of the kind '{kind.name}' returned a "
            f"'{type(result).__name__}', not a '{kind.spec.__name__}'."
        )
    return result


def write_summary(out: Path, summary: Path | None) -> None:
    """Copy the summary of a run in `out` to the file `summary`, atomically."""
    if summary is None:
        return
    text = (out / SUMMARY_FILE).read_text(encoding="utf-8")
    summary.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(summary, text)


def check_workers(workers: int | None) -> None:
    """Refuse a number of workers below 1."""
    if workers is not None and workers < 1:
        raise ConfigurationError(f"A run needs at least one worker, not {workers}.")


class LocalExecutor:
    """Runs an analysis in this process and the pool of its kind."""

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
        """Run the analysis whole, see `sbmlsim.run.execute`."""
        the_kind = get_kind(kind)
        given = load_spec(the_kind, spec, inputs)
        given_hash = spec_hash(given, the_kind.inputs)
        check_workers(workers)
        sources = read_provenance(provenance)
        out = Path(out)
        stored = prepare_out(the_kind, given_hash, out, resume)
        the_spec = (
            planned(the_kind, given)
            if stored is None
            else with_inputs(the_kind, stored, given)
        )
        ctx = RunContext(
            out=out,
            workers=resolved_workers(the_kind, workers),
            resume=resume,
            provenance=sources,
            progress=progress,
        )
        result = record_run(
            the_kind,
            the_spec,
            given_hash,
            ctx,
            lambda: the_kind.run(the_spec, ctx),
        )
        write_summary(out, summary)
        return result


def resolve_executor(executor: Executor | None) -> Executor:
    """Get the executor of a run: the given one, else the one of the environment.

    Raises:
        ConfigurationError: for a value of `SBMLSIM_EXECUTOR` which names no
            executor, and from the settings of the Slurm executor.
    """
    if executor is not None:
        return executor
    name = os.environ.get(EXECUTOR_VARIABLE, "local").strip().lower() or "local"
    if name == "local":
        return LocalExecutor()
    if name == "slurm":
        from sbmlsim.run.slurm import SlurmExecutor
        from sbmlsim.run.slurm_settings import load_slurm_settings

        return SlurmExecutor(load_slurm_settings())
    raise ConfigurationError(
        f"{EXECUTOR_VARIABLE}='{name}' names no executor, one of "
        f"{', '.join(EXECUTORS)}."
    )
