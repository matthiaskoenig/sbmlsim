"""The problem of a fit in sbmlsim-core, built once from its document.

Every evaluation of an `OptimizationProblem` runs in sbmlsim-core: the
document `fitproblem/1` of the initialized problem
(`sbmlsim.fit.problem_contract.fit_problem`) and the SBML of its models are
handed to `sbmlsim_core.fitproblem.document_problem`, which plans the
requests of the fit, compiles the models of the fit and keeps the problems of
the engine, so the residuals, the cost, the jacobians, the evaluation of every
mapping, the curves of a report and the predictions of subjects come from one
handle which `initialize` builds and the problem keeps
(`OptimizationProblem.core`). A problem the engine does not fit raises
`CoreProblemError` there, with the codes and the words of its gaps.

What the engine asks the host of the fit is answered here: the values of the
`Custom` observables of the experiments, functions of python of the
simulation (`observe`), and the derived changes of the hybridizations,
functions of python of the parameters (`derive`, `sbmlsim.fit.derived`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from sbmlsim import cgroup, parallel
from sbmlsim.engine import core_module, import_core
from sbmlsim.fit.derived import derived_values
from sbmlsim.fit.problem_contract import (
    group_customs,
    model_ids,
    models_of,
)
from sbmlsim.model import model_core
from sbmlsim.simulation.observables import Custom
from sbmlsim.simulator.scan_core import observer

if TYPE_CHECKING:
    from sbmlsim.fit.optimization import OptimizationProblem

logger = logging.getLogger(__name__)

#: a function of the host which the engine asks, `observe` or `derive`
Host = Callable[[dict[str, Any]], Mapping[str, Any]]

#: the attribute of the problem of the engine which holds its host of the
#: derived changes, see `core_call`
DERIVE = "sbmlsim_derive"

#: what the refusal of a problem says, see `core_call`
REFUSED_PROBLEM = "sbmlsim-core does not fit the problem"


class CoreProblemError(ValueError):
    """A problem which sbmlsim-core does not fit, with the gaps it names.

    Attributes:
        kind: the kind of the refusal of sbmlsim-core: `gap`, `document`,
            `model` or `unsupported`.
        gaps: the code and the words of every gap of the kind `gap`, empty
            for another kind.
        document: the document `fitproblem/1` sbmlsim-core refused, `None`
            for the refusal of a call of a problem it built.
        problem: the problem as it was resolved up to the refusal of its
            document, whose `initialize` failed, `None` with `document`.
    """

    def __init__(
        self,
        message: str,
        kind: str,
        gaps: list[tuple[str, str]],
        document: Mapping[str, Any] | None = None,
        problem: OptimizationProblem | None = None,
    ) -> None:
        """Create the error, see the class."""
        super().__init__(message)
        self.kind = kind
        self.gaps = gaps
        self.document = document
        self.problem = problem


def core_call[T](
    opid: str,
    call: Callable[[], T],
    handle: Any = None,
    refused: str | None = REFUSED_PROBLEM,
) -> T:
    """Call the problem of the engine, its refusals as `CoreProblemError`.

    Args:
        opid: the id of the problem, for the message.
        call: the call of the problem of the engine.
        handle: the problem of the engine which is called, whose host of the
            derived changes may have raised (`Derive`).
        refused: what a refusal says before the words of sbmlsim-core,
            `None` for the words alone, which the refusals of the analyses
            are: sbmlsim-core refuses them in the words of sbmlsim, which
            name the problem.

    Returns:
        What the call answers.

    Raises:
        CoreProblemError: if sbmlsim-core refuses the call, e.g. the complete
            data of a failed simulation or a target of the factors of a
            subject which a simulation sets.
        RuntimeError: naming the deadline, if the wall clock deadline of the
            runtime interrupted the call, see `deadline_error`.
        Exception: the error a hook of the derived changes raised in the call.
    """
    fitproblem = core_module("fitproblem")
    try:
        return call()
    except fitproblem.FitProblemError as err:
        derive = getattr(handle, DERIVE, None)
        if isinstance(derive, Derive) and derive.error is not None:
            error, derive.error = derive.error, None
            raise error from err
        interrupted = deadline_error(opid, str(err))
        if interrupted is not None:
            raise interrupted from err
        raise _refusal(opid, err, refused) from err


def deadline_error(opid: str, message: str) -> RuntimeError | None:
    """Get the error of a call of a fit which the wall clock deadline interrupted.

    The problems of a fit run on the runtime of the simulations of the process
    (`sbmlsim.model.model_core.runtime`), which has no deadline unless
    `SBMLSIM_CORE_TIMEOUT_MS` gives one. A deadline which fired is the trap
    `wasm trap: interrupt` of the engine, which names neither the deadline nor
    what to do, so it is this error, as in a simulation
    (`sbmlsim.model.model_core.deadline_error`).

    Args:
        opid: the id of the problem, for the message.
        message: the message of the error of sbmlsim-core.

    Returns:
        The `RuntimeError` naming the deadline, its length and what to do,
        `None` for an error the deadline did not cause.
    """
    text = model_core.deadline_message(f"the fit '{opid}'", message)
    return None if text is None else RuntimeError(text)


def _refusal(
    opid: str, err: Any, refused: str | None = REFUSED_PROBLEM
) -> CoreProblemError:
    """Get the refusal of sbmlsim-core as a `CoreProblemError`."""
    gaps = [(str(code), str(message)) for code, message in err.gaps]
    words = "; ".join(f"{code}: {message}" for code, message in gaps) or str(err)
    return CoreProblemError(
        words if refused is None else f"'{opid}': {refused}: {words}",
        kind=str(err.kind),
        gaps=gaps,
    )


def threads() -> int:
    """Get the threads of the engine an evaluation runs on.

    Every CPU of the process, `sbmlsim.cgroup.available_cpus`, and one in a
    worker of a pool, whose processes already use the CPUs of the machine.
    """
    return 1 if parallel.in_worker() else cgroup.available_cpus()


def model_sources(problem: OptimizationProblem) -> dict[str, Any]:
    """Get the models of the document of a problem by their ids.

    A model is given as the SBML the engine loads (`SBMLModel.engine_sbml`)
    with the model the engine core loaded from it, so the document is planned
    without compiling the models again.

    Args:
        problem: the initialized problem.

    Returns:
        The model id of `model_ids` -> its SBML and its loaded model.
    """
    sources: dict[str, Any] = {}
    for name, model in zip(model_ids(problem), models_of(problem), strict=True):
        loaded = getattr(model, "loaded", None)
        sbml = model.engine_sbml()
        sources[name] = sbml if loaded is None else (sbml, loaded)
    return sources


@dataclass(frozen=True)
class CoreInputs:
    """Read-only model sources and observable layout of one initialized session."""

    models: Mapping[str, Any]
    observe: Host | None

    @classmethod
    def prepare(cls, problem: OptimizationProblem) -> CoreInputs:
        """Resolve inputs once, independently of worker count and measurement masks."""
        return cls(MappingProxyType(model_sources(problem)), observe_of(problem))


def model_runtime(problem: OptimizationProblem, backend: str | None = None) -> Any:
    """Select the runtime for planning and compiling the fit's edited models."""
    if backend is None:
        backends = {
            getattr(
                getattr(model, "loaded", None),
                "backend",
                getattr(model, "backend", model_core.BACKEND),
            )
            for model in models_of(problem)
        }
        if len(backends) > 1:
            raise ValueError(
                "A fit with mixed model backends requires an explicit backend."
            )
        backend = next(iter(backends), model_core.BACKEND)
    return model_core.runtime(backend)


def document_problem(
    problem: OptimizationProblem, *, backend: str | None = None
) -> Any:
    """Build the problem of the engine of an initialized problem.

    Args:
        problem: the initialized problem, whose document
            (`OptimizationProblem.document`) is built.
        backend: runtime for the fit, inferred from its loaded models by default.

    Returns:
        The `sbmlsim_core.fitproblem.DocumentProblem` of the problem.

    Raises:
        CoreProblemError: if sbmlsim-core does not fit the problem, naming
            what it refuses.
        RuntimeError: if the parameters of sbmlsim-core are not `pids`.
    """
    handle = build(problem, problem.document, backend=backend)
    if list(handle.parameters) != problem.pids:
        # the vector of a point is the one of `pids`: sbmlsim-core appends the
        # noise parameters of the error models in the order of the problem, an
        # other order would read every point wrong
        raise RuntimeError(
            f"'{problem.opid}': the parameters of sbmlsim-core "
            f"{list(handle.parameters)} are not the parameters of the problem "
            f"{problem.pids}."
        )
    _check_hooks(problem)
    return handle


def _check_hooks(problem: OptimizationProblem) -> None:
    """Ask the hooks of a group which derive no value once.

    The engine asks the hybridizations of a group for the values of their
    targets; a hook without a target, e.g. a network compiled into the model,
    is never asked, while it checks the values of the model it reads, e.g. the
    frozen elements of the network the model was compiled from, which it does
    here when the problem is initialized.

    Raises:
        Exception: the error of such a hook.
    """
    for k_group, derived in enumerate(problem.group_derived):
        if derived and not any(hook.targets() for hook, _ in derived):
            derived_values(problem, k_group, {})


def build(
    problem: OptimizationProblem,
    document: Mapping[str, Any],
    n_threads: int | None = None,
    *,
    backend: str | None = None,
) -> Any:
    """Build the problem of the engine of a document of a problem.

    The document of the problem (`OptimizationProblem.document`), or one
    derived from it, e.g. the one of the likelihood of a problem of least
    squares, see `log_likelihood`.

    Args:
        problem: the initialized problem, whose models and hosts the document
            reads.
        document: the document.
        backend: runtime for the fit, inferred from its loaded models by default.
        n_threads: the threads of the problem of the engine, `threads()`
            without.

    Returns:
        The `sbmlsim_core.fitproblem.DocumentProblem` of the document.

    Raises:
        CoreProblemError: if sbmlsim-core does not fit the document.
        RuntimeError: naming the deadline, if the wall clock deadline of the
            runtime interrupted the start of the fit, see `deadline_error`.
    """
    fitproblem = core_module("fitproblem")
    core = import_core()
    inputs = problem._core_inputs or CoreInputs.prepare(problem)
    derive = derive_of(problem)
    if n_threads is None:
        n_threads = threads()
    try:
        handle = fitproblem.document_problem(
            dict(document),
            inputs.models,
            # the runtime of the simulations: without one the bindings load
            # the models of the fit into a runtime of their own, whose wall
            # clock deadline of 30 s interrupted a long evaluation of a fit
            runtime=model_runtime(problem, backend),
            threads=n_threads,
            observe=inputs.observe,
            derive=derive,
            # every condition draws the draws of distrib of its model from
            # its child seed, at every evaluation the same
            draw_seed=problem.draw_seed,
        )
    except fitproblem.FitProblemError as err:
        if derive is not None and derive.error is not None:
            # a hook raised when the engine asked for the start of the fit
            error, derive.error = derive.error, None
            raise error from err
        interrupted = deadline_error(problem.opid, str(err))
        if interrupted is not None:
            raise interrupted from err
        refusal = _refusal(problem.opid, err)
        refusal.document = document
        refusal.problem = problem
        raise refusal from err
    except (core.CompileError, core.UnsupportedError, core.LoadError) as err:
        interrupted = deadline_error(problem.opid, str(err))
        if interrupted is not None:
            raise interrupted from err
        raise CoreProblemError(
            f"'{problem.opid}': {REFUSED_PROBLEM}: {err}",
            kind="model",
            gaps=[],
            document=document,
            problem=problem,
        ) from err
    setattr(handle, DERIVE, derive)
    return handle


def analysis_set(problem: OptimizationProblem, parameter_set: Any) -> dict[str, Any]:
    """Get a parameter set as the parameter set of a request of the analyses.

    The values of the parameters of the problem in their units, which the
    set is bound to first (`OptimizationProblem.bind_parameter_set`), so a
    value of another unit is converted.

    Args:
        problem: the initialized problem.
        parameter_set: the `ParameterSet`.

    Returns:
        `{"sid", "values": {pid: value}}`.
    """
    values = problem.bind_parameter_set(parameter_set).x(problem.pids)
    return {
        "sid": parameter_set.sid,
        "values": {
            pid: float(value) for pid, value in zip(problem.pids, values, strict=True)
        },
    }


def analyses(
    problem: OptimizationProblem,
    request: Mapping[str, Any],
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Run analyses of a problem in sbmlsim-core.

    The Fisher information, the Laplace posterior, the tables of the metrics,
    the profiles of the likelihood and the predictive check of the document
    of the problem, `DocumentProblem.analyses` of sbmlsim-core, which answers
    in the shapes of the records of sbmlsim (`to_dict()` and the tables of
    columns and rows), on the threads of a problem of the engine: the one of
    the evaluations (`OptimizationProblem.core`) for every CPU of the process
    (`threads`) and else the one of a fit of that many threads. The answers
    do not depend on the number of threads.

    Args:
        problem: the initialized problem.
        request: the request of the analyses, see the page Fit problems of
            the documentation of sbmlsim-core.
        n_threads: the threads of the engine, `threads()` without.

    Returns:
        The answer of every analysis asked for.

    Raises:
        CoreProblemError: for what sbmlsim-core refuses, e.g. the Fisher
            information of a failed evaluation, naming it.
    """
    every = threads()
    n = every if n_threads is None else max(1, int(n_threads))
    handle = problem.core if n == every else problem._fit_handle(n)
    return core_call(
        problem.opid,
        lambda: handle.analyses(dict(request)),
        handle,
        refused=None,
    )


def table_frame(table: Mapping[str, Any]) -> pd.DataFrame:
    """Get a table of an answer of sbmlsim-core as a data frame.

    The columns of numbers of the table have `NaN` as `None`, which become
    `NaN` again: a column of numbers which has a `None` is a column of floats.
    """
    frame = pd.DataFrame(
        [list(row) for row in table["rows"]],
        columns=pd.Index([str(c) for c in table["columns"]]),
    )
    for column in frame.columns:
        values = frame[column].tolist()
        numbers = all(
            v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))
            for v in values
        )
        if numbers and any(v is None for v in values):
            frame[column] = np.array(
                [np.nan if v is None else float(v) for v in values], dtype=float
            )
    return frame


def observe_of(problem: OptimizationProblem) -> Host | None:
    """Get the `observe` of the `Custom` observables of a problem, `None` without one.

    The functions of the observables of the experiments of the problem by
    their ids in the document (`sbmlsim.fit.problem_contract.group_customs`,
    an id which two experiments define differently an id of every group),
    answered as the observables of a scan of the engine are, see
    `sbmlsim.simulator.scan_core.observer`.
    """
    customs: dict[str, Custom] = {}
    runner = problem.runner_initialized
    renamed = group_customs(problem)
    for g, group in enumerate(problem.mapping_groups):
        k0 = group[0]
        experiment = runner.experiments[problem.experiment_keys[k0]]
        observed = [problem.yid_observable[k] for k in group if problem._observed[k]]
        for observable in experiment._needed_observables(observed) if observed else []:
            written = renamed[g].get(observable.id, observable)
            if isinstance(written, Custom):
                customs.setdefault(written.id, written)
    return observer(list(customs.values()))


class Derive:
    """The `derive` of the derived changes of a problem, which the engine asks.

    The engine asks for the values of the derived targets of every condition
    of a group with derived changes, with what the condition sets before the
    initialization (the parameters of the fit among it, a parameter which is
    no entity of the model by its id), and the hybridizations of the group
    answer, see `sbmlsim.fit.derived.derived_values`. A hook which raises
    raises out of the call of the problem of the engine which asked, with its
    own error (`core_call`), as it raised out of an evaluation of sbmlsim
    0.57: the engine ends the call, and the error is kept here until the call
    raises it.

    Attributes:
        problem: the problem of the hooks.
        error: the error a hook raised in the call which asks, `None` without.
    """

    def __init__(self, problem: OptimizationProblem) -> None:
        """Create the host of the derived changes of a problem."""
        self.problem = problem
        self.error: BaseException | None = None

    def __call__(self, question: dict[str, Any]) -> dict[str, Any]:
        """Answer the question of the engine, the values of every point."""
        values: list[list[float]] = []
        for point in question["points"]:
            targets = [str(target) for target in point["targets"]]
            try:
                derived = derived_values(
                    self.problem,
                    int(point["group"]),
                    {str(key): float(v) for key, v in point["values"].items()},
                )
            except BaseException as err:
                self.error = err
                raise
            values.append([float(derived[target]) for target in targets])
        return {"values": values, "errors": []}


def derive_of(problem: OptimizationProblem) -> Derive | None:
    """Get the `derive` of the derived changes of a problem, `None` without one.

    See `Derive`.
    """
    if not any(problem.group_derived):
        return None
    return Derive(problem)
