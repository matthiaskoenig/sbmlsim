"""Run the SBML Test Suite and produce its report and its submission.

The semantic cases of the [SBML Test Suite](https://github.com/sbmlteam/sbml-test-suite)
say which parts of SBML the simulation of `sbmlsim` supports. This script is
the command line around `sbmlsim.testsuite`:

```bash
# fetch the pinned commit into the cache, which the tests need
uv run python scripts/testsuite.py download

# run the cases and write the interactive report
uv run python scripts/testsuite.py report --output site/testsuite/report

# refresh the expected outcomes after a change which fixes or breaks cases
uv run python scripts/testsuite.py baseline

# the archive which is submitted to the SBML Test Suite Database
uv run python scripts/testsuite.py submission --output dist
```

`--commit latest` resolves the head of the branch `develop` of the suite
instead of the pinned commit, e.g. to see what a newer commit changes before
the scheduled pull request adopts it. The cases run on the engine core of
sbmlsim; `--engine` is deprecated, accepted for `core` with a warning and
refused for another engine, whose comparison is sbmlsim-compare's.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from sbmlsim import log
from sbmlsim.console import console
from sbmlsim.engine import COMPARE, Engine
from sbmlsim.testsuite import SemanticSuite, run_suite
from sbmlsim.testsuite.cases import SUITE_BRANCH, SUITE_COMMIT
from sbmlsim.testsuite.report import TestSuiteReport
from sbmlsim.testsuite.runner import CaseResult, CaseStatus
from sbmlsim.testsuite.submission import write_submission

#: the expected outcomes the tests compare a run with
BASELINE_PATH = (
    Path(__file__).parent.parent / "tests" / "data" / "testsuite_baseline.json"
)


def resolve_commit(commit: str) -> str:
    """Resolve the commit of the suite to run.

    Args:
        commit: the hash of a commit, or `latest` for the head of the branch
            the pinned commit follows.

    Returns:
        The hash of the commit.
    """
    return SemanticSuite.latest_commit() if commit == "latest" else commit


def load(commit: str) -> SemanticSuite:
    """Get the suite, downloading it if it is not cached."""
    return SemanticSuite.load(resolve_commit(commit))


def run(suite: SemanticSuite, workers: int | None = None) -> list[CaseResult]:
    """Run every timecourse case of the suite and report the outcome."""
    console.print(
        f"Running the SBML Test Suite '{suite.commit}' from {suite.path} "
        f"on the engine core"
    )
    results = run_suite(suite, workers=workers)
    counts = Counter(r.status for r in results)
    n = len(results)
    console.print(f"[bold]{counts[CaseStatus.PASS]}/{n} cases pass[/bold]")
    for status, count in counts.most_common():
        console.print(f"  {status.value:18s} {count:5d}  {100 * count / n:5.1f}%")
    return results


def write_baseline(results: list[CaseResult], suite: SemanticSuite) -> Path:
    """Write the expected outcomes the tests compare a run with."""
    failures = {r.cid: r.status.value for r in results if not r.passed}
    BASELINE_PATH.write_text(
        json.dumps(
            {
                "suite_commit": suite.commit,
                "engine": Engine.CORE.value,
                "n_cases": len(results),
                "n_passed": len(results) - len(failures),
                "expected_failures": failures,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    console.print(f"Baseline with {len(failures)} expected failures: {BASELINE_PATH}")
    return BASELINE_PATH


def main(argv: list[str] | None = None) -> int:
    """Run the command line tool.

    Args:
        argv: command line arguments, `sys.argv` by default.

    Returns:
        The exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "command",
        choices=["download", "run", "report", "baseline", "submission"],
        help="what to do",
    )
    parser.add_argument(
        "-c",
        "--commit",
        default=SUITE_COMMIT,
        help=(
            f"commit of the suite, or 'latest' for the head of its branch "
            f"'{SUITE_BRANCH}'; the pinned '{SUITE_COMMIT[:7]}' by default"
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("site") / "testsuite" / "report",
        help="directory of the report or of the submission archive",
    )
    parser.add_argument(
        "-e",
        "--engine",
        help="deprecated: the cases run on the engine core, which this may name",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=None,
        help="processes the cases run in, the available cores by default",
    )
    options = parser.parse_args(argv)
    if options.engine is not None:
        if options.engine != Engine.CORE.value:
            parser.error(
                f"--engine {options.engine}: the cases run on the engine core of "
                f"sbmlsim; the comparison of engines is {COMPARE}."
            )
        console.print(
            "[yellow]--engine is deprecated and goes in the next release: the "
            "cases run on the engine core.[/yellow]"
        )
    log.enable_rich_logging()

    suite = load(options.commit)
    if options.command == "download":
        console.print(f"SBML Test Suite '{suite.commit}': {suite.path}")
        return 0

    if options.command == "submission":
        # the submission needs the results of every case and not their outcome,
        # so it simulates in one pass of its own
        write_submission(suite, options.output, workers=options.workers)
        return 0

    results = run(suite, workers=options.workers)
    if options.command == "report":
        TestSuiteReport(results, suite_commit=suite.commit).create(options.output)
    elif options.command == "baseline":
        write_baseline(results, suite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
