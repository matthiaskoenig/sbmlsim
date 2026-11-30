"""Running a semantic case of the SBML Test Suite.

`run_case` reads the model of a case, simulates it on the engine core as its
settings ask and compares the results with the expected ones. It answers with
a `CaseResult` rather than raising: a case whose model cannot be read or whose
integration fails is a result of the suite like any other, and the report
groups the cases by exactly these outcomes. A case which passes is simulated
a second time after a shorter simulation of the same model, which must give
the first results bitwise: the simulation is deterministic and does not depend
on the one before it, see `repeat_check`.

The cases run on the engine core only. The engine of the runner was an
argument up to sbmlsim 0.60; it is deprecated and refused for any other
engine than the engine core, whose comparison with other simulators is
sbmlsim-compare's (`sbmlsim.engine.COMPARE`), see `check_engine`.
"""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from sbmlsim import cgroup, parallel
from sbmlsim.engine import COMPARE, Engine
from sbmlsim.model import AbstractModel, SBMLModel
from sbmlsim.result import TimecourseResult
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator
from sbmlsim.testsuite.cases import SemanticCase, SemanticSuite
from sbmlsim.testsuite.comparison import CaseComparison, compare_case

logger = logging.getLogger(__name__)

#: tolerances of the integration. They are not the tolerances of the case,
#: which decide whether a result is correct: integrating no more accurately
#: than the comparison demands is how a suite runner passes cases it should
#: not. The integration is an order of magnitude tighter than the tightest
#: tolerance the cases compare with
INTEGRATOR_ABSOLUTE_TOLERANCE = 1e-12
INTEGRATOR_RELATIVE_TOLERANCE = 1e-12


class CaseStatus(StrEnum):
    """The outcome of a case of the suite.

    `pass` : the results are within the tolerances of the case.

    `tolerance` : the case was simulated and its results are outside the
    tolerances, i.e. the simulation is wrong.

    `not_read` : the model could not be loaded, e.g. an SBML construct which
    the simulator does not support.

    `simulation_error` : the model was loaded and the integration failed.

    `missing_variable` : the simulation ran and did not produce a variable the
    case compares, e.g. a symbol the simulator does not expose.

    `repeat` : the results are within the tolerances, and the simulation of
    the case after a shorter one differs from the first or fails, i.e. the
    simulation is not deterministic or depends on the one before it, see
    `repeat_check`.

    `not_converted` : the case ships no level 3 version 2 encoding and libsbml
    could not bring its newest one to it. This is a document which could not be
    converted, not one the engine could not read (`not_read`).

    `not_read`, `simulation_error` and `missing_variable` are failures of the
    simulator and not of its numerics, so a report separates them: they say
    something different about what is missing.
    """

    PASS = "pass"
    TOLERANCE = "tolerance"
    NOT_READ = "not_read"
    SIMULATION_ERROR = "simulation_error"
    MISSING_VARIABLE = "missing_variable"
    REPEAT = "repeat"
    NOT_CONVERTED = "not_converted"


@dataclass(frozen=True)
class CaseResult:
    """The result of running a case of the suite.

    Attributes:
        cid: identifier of the case.
        status: outcome of the case.
        message: what went wrong, empty for a case which passed.
        duration: seconds the case took, including reading the model.
        comparison: comparison with the expected results, `None` if the case
            was never simulated.
        component_tags: SBML components of the case, for the report.
        test_tags: what the case tests, for the report.
        encoding: SBML encoding which was simulated, e.g. `l3v2`.
    """

    cid: str
    status: CaseStatus
    message: str = ""
    duration: float = 0.0
    comparison: CaseComparison | None = None
    component_tags: frozenset[str] = field(default_factory=frozenset)
    test_tags: frozenset[str] = field(default_factory=frozenset)
    encoding: str = ""

    @property
    def passed(self) -> bool:
        """Check whether the case passed."""
        return self.status is CaseStatus.PASS

    def to_dict(self) -> dict[str, object]:
        """Convert to a dictionary of JSON serializable values."""
        return {
            "cid": self.cid,
            "status": self.status.value,
            "message": self.message,
            "duration": self.duration,
            "component_tags": sorted(self.component_tags),
            "test_tags": sorted(self.test_tags),
            "encoding": self.encoding,
        }

    def __str__(self) -> str:
        """Get string representation."""
        return f"{self.cid}: {self.status.value}{f' ({self.message})' if self.message else ''}"


def check_engine(engine: Engine | str | None) -> None:
    """Check the deprecated engine of the runner of the suite.

    The cases run on the engine core only. The argument `engine` is
    deprecated: the engine core is accepted with a `DeprecationWarning`, any
    other engine is refused, since the comparison of engines is
    sbmlsim-compare's (`sbmlsim.engine.COMPARE`).

    Args:
        engine: the engine an argument names, `None` for none.

    Raises:
        ValueError: for another engine than the engine core.
    """
    if engine is None:
        return
    if str(engine) != Engine.CORE.value:
        raise ValueError(
            f"The SBML Test Suite runs on the engine core of sbmlsim, not on "
            f"'{engine}'; the comparison of engines is {COMPARE}."
        )
    warnings.warn(
        "The argument 'engine' of the runner of the SBML Test Suite is "
        "deprecated and goes in the next release: the cases run on the engine "
        "core.",
        DeprecationWarning,
        stacklevel=3,
    )


def case_simulation(case: SemanticCase, fraction: float = 1.0) -> Simulation:
    """Get the simulation of a case, as its settings ask.

    Args:
        case: the case.
        fraction: the part of its duration, with as many of its steps.

    Returns:
        The simulation.
    """
    return Simulation(
        start=case.start,
        end=case.start + case.duration * fraction,
        steps=max(1, round(case.steps * fraction)),
    )


def load_case_model(case: SemanticCase, simulator: Simulator) -> SBMLModel:
    """Load the model of a case in the engine core.

    Args:
        case: the case.
        simulator: the simulator with the tolerances of the test suite.

    Returns:
        The model of the case.
    """
    return simulator.load(AbstractModel(source=case.model_path))


def case_simulator() -> Simulator:
    """Get the simulator of the cases: the engine core with the tolerances of the suite."""
    return Simulator(
        n_workers=1,
        engine=Engine.CORE,
        absolute_tolerance=INTEGRATOR_ABSOLUTE_TOLERANCE,
        relative_tolerance=INTEGRATOR_RELATIVE_TOLERANCE,
    )


def simulate_case(
    case: SemanticCase,
    simulator: Simulator,
    model: SBMLModel,
    simulation: Simulation | None = None,
) -> TimecourseResult:
    """Simulate a case with the selections and the output of its settings.

    Args:
        case: the case.
        simulator: the simulator with the tolerances of the test suite.
        model: the model of the case, loaded by the simulator.
        simulation: the simulation, the one of the settings of the case by
            default, see `case_simulation`.

    Returns:
        The values of the selections of the case at its output times, a `time`
        column and one column per selection.
    """
    model.set_selections(case.selections)
    return simulator.simulate(model, simulation or case_simulation(case))


def repeat_difference(
    first: TimecourseResult,
    second: TimecourseResult,
    what: str = "the second simulation of the case",
) -> str:
    """Describe how a later simulation differs from the first, bitwise.

    Args:
        first: the first simulation.
        second: the later simulation.
        what: what the later simulation is, for the description.

    Returns:
        An empty string for equal results, `NaN` equal to `NaN`, else what
        differs.
    """
    a = np.asarray(first.values, dtype=float)
    b = np.asarray(second.values, dtype=float)
    if first.columns != second.columns or a.shape != b.shape:
        return f"{what} has the shape {b.shape} and not {a.shape} of the first"
    differ = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    if not differ.any():
        return ""
    worst = int(np.argmax(np.where(differ, np.abs(a - b), -1.0).ravel()))
    row, col = divmod(worst, a.shape[1])
    return (
        f"{what} differs from the first in {int(differ.sum())} values, at most "
        f"{abs(a[row, col] - b[row, col]):.3g} in '{first.columns[col]}' at the "
        f"time {a[row, 0]:g} ({a[row, col]!r} and {b[row, col]!r})"
    )


def repeat_check(
    case: SemanticCase,
    simulator: Simulator,
    model: SBMLModel,
    first: TimecourseResult,
) -> str:
    """Simulate a case a second time and describe what differs from the first.

    Every point of a scan and every simulation of an experiment runs on a
    model which was simulated before, so a simulation must be deterministic
    and must not depend on the ones before it on the same model. After the
    first simulation of a case which passed, a simulation of half its
    duration runs on the loaded model and then the simulation of the case
    again, which must equal the first, bitwise. The engine core is stateless,
    a simulation is one request which carries everything it needs, and the
    check holds it to that.

    Args:
        case: the case.
        simulator: the simulator of the case.
        model: the loaded model, simulated once.
        first: the first simulation.

    Returns:
        An empty string, or what differs.
    """
    simulate_case(case, simulator, model, case_simulation(case, fraction=0.5))
    return repeat_difference(
        first,
        simulate_case(case, simulator, model),
        "the simulation of the case after a shorter one",
    )


def map_cases[T](
    function: Callable[[SemanticCase], T],
    cases: Sequence[SemanticCase],
    workers: int | None = None,
) -> list[T]:
    """Apply a function to every case, in parallel processes.

    The cases are independent of each other, so they are spread over a pool of
    processes. A case takes from milliseconds to seconds, so they are handed
    out in small chunks, which keeps every process busy until the end. The
    pool is the kept pool of `sbmlsim.parallel`; a run which is interrupted,
    e.g. by Ctrl-C, which the workers ignore, stops it.

    Args:
        function: a module level function, the processes import it.
        cases: the cases.
        workers: number of processes, the cores available to this process by
            default; `1` applies the function in this process.

    Returns:
        The answers of the function, in the order of the cases.
    """
    workers = workers or cgroup.available_cpus()
    if workers == 1 or len(cases) <= 1:
        return [function(case) for case in cases]
    chunksize = max(1, min(8, len(cases) // (4 * workers)))
    executor = parallel.pool(workers)
    try:
        return list(executor.map(function, cases, chunksize=chunksize))
    except BaseException as err:
        if not isinstance(err, Exception):
            # e.g. Ctrl-C: the workers still run their chunks, the pool stops;
            # after an error of a case the pending chunks are cancelled
            parallel.stop(executor)
        raise


def run_suite(
    suite: SemanticSuite,
    cids: Iterable[str] | None = None,
    workers: int | None = None,
    engine: Engine | str | None = None,
) -> list[CaseResult]:
    """Run the cases of a suite on the engine core.

    Args:
        suite: the suite to run.
        cids: identifiers to run, all timecourse cases by default.
        workers: number of processes the cases are run in, the cores available
            to this process by default; `1` runs them in this process.
        engine: deprecated, the engine core or nothing, see `check_engine`.

    Returns:
        The results, in the order of the case identifiers.
    """
    check_engine(engine)
    selected = set(cids) if cids is not None else None
    cases = [case for case in suite.cases() if selected is None or case.cid in selected]
    return map_cases(run_case, cases, workers=workers)


def run_case(case: SemanticCase, engine: Engine | str | None = None) -> CaseResult:
    """Run a case of the suite on the engine core and compare it with the expected results.

    Every failure is a result: a model which cannot be read, an integration
    which fails and results outside the tolerances are the outcomes the report
    is grouped by, so nothing is raised.

    Args:
        case: the case to run.
        engine: deprecated, the engine core or nothing, see `check_engine`.

    Returns:
        The result of the case with its status and its comparison.
    """
    check_engine(engine)
    start = time.time()

    def result(
        status: CaseStatus,
        message: str = "",
        comparison: CaseComparison | None = None,
    ) -> CaseResult:
        """Build the result of the case with its tags and its duration."""
        return CaseResult(
            cid=case.cid,
            status=status,
            message=message,
            duration=time.time() - start,
            comparison=comparison,
            component_tags=case.component_tags,
            test_tags=case.test_tags,
            encoding=case.encoding,
        )

    if case.conversion_error:
        return result(CaseStatus.NOT_CONVERTED, case.conversion_error[:300])

    simulator = case_simulator()
    try:
        model = load_case_model(case, simulator)
    except Exception as err:
        logger.debug("'%s': the model could not be read: %s", case.cid, err)
        return result(CaseStatus.NOT_READ, str(err).strip().splitlines()[0][:300])

    try:
        observed = simulate_case(case, simulator, model)
    except Exception as err:
        logger.debug("'%s': the simulation failed: %s", case.cid, err)
        return result(
            CaseStatus.SIMULATION_ERROR, str(err).strip().splitlines()[0][:300]
        )

    comparison = compare_case(case, observed)
    if comparison.missing:
        return result(CaseStatus.MISSING_VARIABLE, comparison.summary, comparison)
    if not comparison.valid:
        return result(CaseStatus.TOLERANCE, comparison.summary, comparison)

    # the repeat check: the determinism of the engine
    try:
        difference = repeat_check(case, simulator, model, observed)
    except Exception as err:
        logger.debug("'%s': a repeated simulation failed: %s", case.cid, err)
        message = str(err).strip().splitlines()[0][:250]
        return result(
            CaseStatus.REPEAT,
            f"a simulation of the case after the first failed: {message}",
            comparison,
        )
    if difference:
        return result(CaseStatus.REPEAT, difference, comparison)
    return result(CaseStatus.PASS, comparison=comparison)
