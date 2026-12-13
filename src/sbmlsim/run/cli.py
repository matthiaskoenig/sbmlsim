"""The command line of the run layer, `python -m sbmlsim.run`.

    python -m sbmlsim.run <kind> <spec> --out DIR [--workers N] [--resume]
        [--provenance FILE] [--summary FILE] [--input PORT=PATH ...]
    python -m sbmlsim.run plan <kind> <spec> [-o FILE] [--input PORT=PATH ...]
    python -m sbmlsim.run unit <kind> <spec> <index> --out DIR [--input PORT=PATH ...]
    python -m sbmlsim.run merge <kind> <spec> --out DIR [--summary FILE]
        [--input PORT=PATH ...]
    python -m sbmlsim.run list <project> [--json] [--experiments]
    python -m sbmlsim.run migrate <path> ... [--count-weighting RULE]
        [--repository URL] [--dry-run]
    python -m sbmlsim.run verify <subcommand> ...
    python -m sbmlsim.run serve <kind>

`--profile` anywhere after the program runs a command which writes into
`--out` (`run`, `unit`, `merge`) under the sampling profiler of python 3.15 and
writes the profile into `profiling/` of the output, see
`sbmlsim.run.profiling`; with an older python it is a bad command line.

`serve` answers the messages of the unit ABI `simrun.unit/1` of a kind on the standard input and output, the carrier `serve` of its task type (`sbmlsim.run.serve`), and is no kind either.

`verify` is a family of commands which compare the results of local checkouts
(`dump`, `compare`, `ranges`, `fits`, `definitions`, `settings`, `png`, `sbml`,
`scorecard`, see `sbmlsim.verify`), not a kind: it writes only where it is told
to and has its own exit codes (0 nothing differs, 1 a difference, 2 a command
which cannot be run), imported when it runs.

`migrate` rewrites the stored records of fits of an older version to the
schema of this one, once (`sbmlsim.fit.records.migrate`): every JSON file of
a fit below each path, e.g. `fits/<fit id>/` of a model, in place, with the
count weighting of settings without one (`smallest`, the rule of sbmlsim 0.59
and earlier, unless `--count-weighting` names another) and the URL of the
remote of the repository (`--repository`) in place of the directory of the
repository which sbmlsim 0.78 and earlier recorded; it prints every file
it rewrote, `--dry-run` writes nothing. It prints the profile likelihood of
every fit which did not converge (`did not converge: <file>`), whose profiles
found a better optimum beyond the threshold and which has no confidence
intervals, see `sbmlsim.fit.identifiability.IdentifiabilityResult.not_converged`.
A record which cannot be migrated is a configuration error naming the file and
the field, and nothing is written.

A kind is the name of a registered kind or `module:attribute` of a kind, a
spec a YAML or JSON file, an input `PORT=PATH` split at the first `=`, also
as `--input=PORT=PATH`. `run` is the command when the first argument names no
other command. `plan` writes the planned spec as JSON, `list` the analyses of
a project as a table or as JSON, with `--experiments` also its groups of
experiments and every experiment, which the kind `simulate` runs by these
names. `--summary FILE` writes the summary of a
successful run or merge also into a file, e.g. where simrun reads the summary
of a task.

The exit codes: 0 done, 2 a bad command line, 3 the analysis failed (its
traceback is logged), also by an invalid object the analysis builds, 4 a
configuration error (`ConfigurationError`: an invalid spec or input, an
unknown kind or project, a planned spec which does not match what it resolves
to, an output which is not empty without `--resume` or a resume of another
spec), its message on stderr.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from sbmlsim.progress import NAMES as PROGRESS_NAMES
from sbmlsim.run.kinds import RESERVED_NAMES, ConfigurationError
from sbmlsim.run.profiling import (
    PROFILE_OPTION,
    ProfilerUnavailable,
    profile_dir,
    run_profiled,
)

__all__ = [
    "EXIT_ANALYSIS",
    "EXIT_CONFIGURATION",
    "EXIT_OK",
    "EXIT_USAGE",
    "input_pair",
    "main",
    "positive_number",
]

logger = logging.getLogger(__name__)

#: the run is done
EXIT_OK = 0
#: the command line is bad (argparse)
EXIT_USAGE = 2
#: the analysis failed
EXIT_ANALYSIS = 3
#: the run is configured wrongly
EXIT_CONFIGURATION = 4

#: the commands; `run` is the command of a first argument which is none
COMMANDS: frozenset[str] = RESERVED_NAMES

#: the commands which write into `--out`, which `--profile` profiles
PROFILED_COMMANDS: frozenset[str] = frozenset({"run", "unit", "merge"})


def input_pair(value: str) -> tuple[str, Path]:
    """Parse an input `PORT=PATH`, split at the first `=`.

    Args:
        value: the argument.

    Returns:
        The port and the path.

    Raises:
        argparse.ArgumentTypeError: without `=` or with an empty port or path.
    """
    port, equals, path = value.partition("=")
    if not equals or not port or not path:
        raise argparse.ArgumentTypeError(f"an input is PORT=PATH, not '{value}'")
    return port, Path(path)


def positive_number(value: str) -> int:
    """Parse a positive number."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is no number") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"'{value}' is not positive")
    return number


def _parser() -> argparse.ArgumentParser:
    """Build the parser of the commands."""
    parser = argparse.ArgumentParser(
        prog="python -m sbmlsim.run",
        description=(
            "Run an analysis of sbmlsim from a spec into an output directory, "
            "whole or in units which merge. `run` is the command when the first "
            "argument is a kind."
        ),
    )
    # taken out of the arguments before they are parsed, so it may be given
    # anywhere; here for the help
    parser.add_argument(
        PROFILE_OPTION,
        action="store_true",
        help="run a command which writes into --out under the sampling profiler "
        "of python 3.15, the profile into profiling/ of the output",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def kind_and_spec(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "kind", help="the kind, e.g. fit, or module:attribute of a kind"
        )
        command.add_argument("spec", type=Path, help="the spec, a YAML or JSON file")

    def out_and_inputs(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--out", type=Path, required=True, help="the output directory"
        )
        inputs_option(command)

    def inputs_option(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--input",
            type=input_pair,
            action="append",
            default=[],
            metavar="PORT=PATH",
            help="the path of an input field of the spec, repeated per input",
        )

    def progress_option(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--progress",
            choices=PROGRESS_NAMES,
            default=None,
            help="how the progress is shown: bars on a terminal and lines "
            "without one (auto), bars (bar), a line every 30 seconds (log) or "
            "nothing (none); $SBMLSIM_PROGRESS without. The progress is "
            "recorded in progress.jsonl whatever is shown",
        )

    def summary_file(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--summary",
            type=Path,
            default=None,
            metavar="FILE",
            help="write the summary of a successful run also into this file",
        )

    run = commands.add_parser("run", help="run an analysis whole")
    kind_and_spec(run)
    out_and_inputs(run)
    summary_file(run)
    progress_option(run)
    run.add_argument(
        "--workers",
        type=positive_number,
        default=None,
        help="the number of processes, the kind decides without",
    )
    run.add_argument(
        "--resume",
        action="store_true",
        help="continue the run of the same spec in the output",
    )
    run.add_argument(
        "--provenance",
        type=Path,
        default=None,
        help="the provenance of the sources, $SIMRUN_PROVENANCE without",
    )

    plan = commands.add_parser("plan", help="write the planned spec as JSON")
    kind_and_spec(plan)
    plan.add_argument(
        "-o", "--output", type=Path, default=None, help="the file, stdout without"
    )
    inputs_option(plan)

    unit = commands.add_parser("unit", help="compute one unit of a planned spec")
    kind_and_spec(unit)
    unit.add_argument("index", type=int, help="the index of the unit")
    out_and_inputs(unit)
    progress_option(unit)

    merge = commands.add_parser("merge", help="merge the units of a planned spec")
    kind_and_spec(merge)
    out_and_inputs(merge)
    summary_file(merge)
    progress_option(merge)

    analyses = commands.add_parser("list", help="list the analyses of a project")
    analyses.add_argument("project", help="the project, module:attribute")
    analyses.add_argument("--json", action="store_true", help="write JSON")
    analyses.add_argument(
        "--experiments",
        action="store_true",
        help="also list the groups of experiments and every experiment",
    )
    migrate = commands.add_parser(
        "migrate", help="rewrite stored records of fits to the current schema"
    )
    migrate.add_argument(
        "paths", nargs="+", type=Path, help="records of fits, directories or files"
    )
    migrate.add_argument(
        "--count-weighting",
        choices=["smallest", "row"],
        default=None,
        help="the count weighting of settings without one, smallest by default "
        "(the rule of sbmlsim 0.59 and earlier)",
    )
    migrate.add_argument(
        "--repository",
        default=None,
        help="the URL of the remote of the repository the fits ran in, "
        "https://<host>/<path>, in place of the directory of the repository "
        "(sbmlsim 0.78 and earlier); none without",
    )
    migrate.add_argument(
        "--dry-run", action="store_true", help="write nothing, list what changes"
    )
    slurm = commands.add_parser(
        "slurm",
        help="run an analysis on Slurm: submit, status, resume, check",
        description="Run an analysis as jobs of Slurm, see sbmlsim.run.slurm: "
        "the units of a split kind as an array job and its merge as a job which "
        "depends on it, a whole kind as one job. The settings of the jobs are "
        "read from --config, $SBMLSIM_SLURM_CONFIG or ~/.config/sbmlsim/slurm.toml.",
    )
    slurm_commands = slurm.add_subparsers(dest="slurm_command", required=True)

    def settings_and_wait(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--config",
            type=Path,
            default=None,
            help="the TOML file of the settings of the jobs",
        )
        command.add_argument(
            "--wait",
            action="store_true",
            help="wait until the run ended and exit as `run` does",
        )

    submit = slurm_commands.add_parser(
        "submit", help="submit an analysis and print its jobs as JSON"
    )
    kind_and_spec(submit)
    out_and_inputs(submit)
    settings_and_wait(submit)
    submit.add_argument(
        "--after",
        action="append",
        default=[],
        metavar="JOBID",
        help="a job the first job of the run waits for (afterok), repeated",
    )
    submit.add_argument(
        "--workers",
        type=int,
        default=None,
        help="the CPUs of a kind which runs whole, whole_cpus of the settings without",
    )
    status = slurm_commands.add_parser(
        "status", help="list the jobs of the run in OUT with their states"
    )
    status.add_argument("out", type=Path, help="the output directory of the run")
    resume = slurm_commands.add_parser(
        "resume",
        help="submit the run in OUT again, its units with files skip themselves",
    )
    resume.add_argument("out", type=Path, help="the output directory of the run")
    settings_and_wait(resume)
    check = slurm_commands.add_parser(
        "check",
        help="refuse an environment with other versions than the run in OUT was "
        "submitted with (the first command of its jobs)",
    )
    check.add_argument("out", type=Path, help="the output directory of the run")
    commands.add_parser(
        "verify",
        help="compare the results of checkouts: dump, compare, ranges, fits, "
        "definitions, settings, png, sbml, scorecard (python -m sbmlsim.run "
        "verify --help)",
        add_help=False,
    )
    return parser


def _table(entries: list[dict[str, str]]) -> str:
    """Format the analyses of a project as a table of kind, name and description."""
    columns = ("kind", "name", "description")
    rows = [columns, *[tuple(entry[c] for c in columns) for entry in entries]]
    widths = [max(len(row[i]) for row in rows) for i in range(2)]
    return "".join(
        f"{row[0]:<{widths[0]}}  {row[1]:<{widths[1]}}  {row[2]}\n" for row in rows
    )


def _command(args: argparse.Namespace) -> int:
    """Run a parsed command and return its exit code."""
    import sbmlsim.run as api

    inputs = dict(getattr(args, "input", None) or [])
    if args.command == "run":
        api.execute(
            args.kind,
            args.spec,
            args.out,
            workers=args.workers,
            resume=args.resume,
            provenance=args.provenance,
            inputs=inputs,
            summary=args.summary,
            progress=args.progress,
        )
    elif args.command == "plan":
        planned = api.plan(args.kind, args.spec, inputs=inputs)
        text = planned.model_dump_json(indent=2) + "\n"
        if args.output is None:
            sys.stdout.write(text)
        else:
            args.output.write_text(text, encoding="utf-8")
    elif args.command == "unit":
        api.compute_unit(
            args.kind,
            args.spec,
            args.index,
            args.out,
            inputs=inputs,
            progress=args.progress,
        )
    elif args.command == "merge":
        api.merge(
            args.kind,
            args.spec,
            args.out,
            inputs=inputs,
            summary=args.summary,
            progress=args.progress,
        )
    elif args.command == "migrate":
        _migrate(args)
    elif args.command == "slurm":
        return _slurm(args, inputs)
    else:
        entries = api.list_analyses(args.project, experiments=args.experiments)
        if args.json:
            sys.stdout.write(json.dumps(entries, indent=2) + "\n")
        else:
            sys.stdout.write(_table(entries))
    return EXIT_OK


def _slurm(args: argparse.Namespace, inputs: dict[str, Path]) -> int:
    """Run a command of `slurm`, see `sbmlsim.run.slurm`.

    Returns:
        The exit code: `EXIT_ANALYSIS` for a run which failed on Slurm.
    """
    from sbmlsim.run import slurm
    from sbmlsim.run.slurm_settings import load_slurm_settings

    if args.slurm_command == "check":
        slurm.check_versions(args.out)
        return EXIT_OK
    if args.slurm_command == "status":
        rows = slurm.status(args.out)
        columns = ("job", "role", "state", "exit_code")
        widths = [max([len(c), *(len(r[c]) for r in rows)]) for c in columns]
        for row in [dict(zip(columns, columns, strict=True)), *rows]:
            cells = (f"{row[c]:<{w}}" for c, w in zip(columns, widths, strict=True))
            sys.stdout.write("  ".join(cells).rstrip() + "\n")
        return EXIT_OK
    settings = load_slurm_settings(args.config)
    if args.slurm_command == "submit":
        submission = slurm.submit(
            args.kind,
            args.spec,
            args.out,
            settings,
            workers=args.workers,
            inputs=inputs,
            after=args.after,
        )
    else:
        submission = slurm.resume(args.out, settings)
    sys.stdout.write(
        json.dumps(
            {
                "out": str(submission.out),
                "kind": submission.kind,
                "jobs": submission.jobs,
                "final": submission.final,
            },
            indent=2,
        )
        + "\n"
    )
    if not args.wait:
        return EXIT_OK
    try:
        slurm.wait(submission, settings)
    except slurm.SlurmRunFailed as err:
        sys.stderr.write(f"{err}\n")
        return EXIT_ANALYSIS
    return EXIT_OK


def _migrate(args: argparse.Namespace) -> None:
    """Run the command `migrate`, see `sbmlsim.fit.records.migrate`.

    Every path is checked before the first one is written.

    Raises:
        ConfigurationError: for a path which does not exist or a record which
            cannot be migrated.
    """
    from sbmlsim.fit.records import MigrationError, migrate

    try:
        options = {
            "count_weighting": args.count_weighting,
            "repository": args.repository,
        }
        for path in args.paths:
            migrate(path, **options, dry_run=True)
        results = [
            migrate(path, **options, dry_run=args.dry_run) for path in args.paths
        ]
    except (FileNotFoundError, MigrationError) as err:
        raise ConfigurationError(str(err)) from err
    verb = "would rewrite" if args.dry_run else "rewrote"
    for result in results:
        for file in result.changed:
            sys.stdout.write(f"{verb} {file}\n")
        for file in result.not_converged:
            # a better optimum beyond the threshold: no confidence intervals
            sys.stdout.write(f"did not converge: {file}\n")
    changed = sum(len(result.changed) for result in results)
    unchanged = sum(len(result.unchanged) for result in results)
    done = "to rewrite" if args.dry_run else "rewritten"
    sys.stdout.write(f"{changed} {done}, {unchanged} current\n")


def _profiled(args: argparse.Namespace, arguments: list[str]) -> int:
    """Run a parsed command under the profiler, see `sbmlsim.run.profiling`.

    Args:
        args: the parsed command.
        arguments: the arguments of the command, without `--profile`.

    Returns:
        The exit code the command recorded (1 if none, see
        `sbmlsim.run.profiling`), `EXIT_USAGE` for a command which writes no
        output and a python without the profiler.
    """
    if args.command not in PROFILED_COMMANDS:
        sys.stderr.write(
            f"{PROFILE_OPTION} profiles the commands which write into --out, "
            f"{sorted(PROFILED_COMMANDS)}, not '{args.command}'.\n"
        )
        return EXIT_USAGE
    try:
        folder = profile_dir(
            args.out, args.command, args.kind, getattr(args, "index", None)
        )
        return run_profiled(arguments, folder)
    except ProfilerUnavailable as err:
        sys.stderr.write(f"{err}\n")
        return EXIT_USAGE


def _serve(arguments: list[str]) -> int:
    """Run the command `serve`, imported only now, see `sbmlsim.run.serve`.

    Args:
        arguments: the arguments after `serve`.

    Returns:
        The exit code: 0 at the end of the input.
    """
    from sbmlsim.run.serve import main

    return main(arguments)


def _verify(arguments: list[str]) -> int:
    """Run the command `verify`, imported only now, see `sbmlsim.verify`.

    Args:
        arguments: the arguments after `verify`.

    Returns:
        The exit code of the subcommand.
    """
    from sbmlsim.verify.cli import verify

    try:
        return verify(arguments)
    except Exception:
        logger.exception("The command 'verify %s' failed.", " ".join(arguments))
        return EXIT_ANALYSIS


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: the arguments without the program, `sys.argv[1:]` without.

    Returns:
        The exit code, see the module.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    profile = PROFILE_OPTION in arguments
    arguments = [argument for argument in arguments if argument != PROFILE_OPTION]
    if arguments and arguments[0] not in COMMANDS and not arguments[0].startswith("-"):
        arguments.insert(0, "run")
    if arguments and arguments[0] == "serve":
        if profile:
            sys.stderr.write(
                f"{PROFILE_OPTION} profiles the commands which write into --out, "
                f"{sorted(PROFILED_COMMANDS)}, not 'serve'.\n"
            )
            return EXIT_USAGE
        return _serve(arguments[1:])
    if arguments and arguments[0] == "verify":
        if profile:
            sys.stderr.write(
                f"{PROFILE_OPTION} profiles the commands which write into --out, "
                f"{sorted(PROFILED_COMMANDS)}, not 'verify'.\n"
            )
            return EXIT_USAGE
        return _verify(arguments[1:])
    try:
        args = _parser().parse_args(arguments)
    except SystemExit as exit_:
        return exit_.code if isinstance(exit_.code, int) else EXIT_USAGE
    if profile:
        return _profiled(args, arguments)

    try:
        code = _command(args)
    except ConfigurationError as err:
        sys.stderr.write(f"{err}\n")
        return EXIT_CONFIGURATION
    except Exception:
        logger.exception("The command '%s' failed.", " ".join(arguments))
        return EXIT_ANALYSIS
    return code
