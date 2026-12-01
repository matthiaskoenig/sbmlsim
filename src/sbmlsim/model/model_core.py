"""The engine core of sbmlsim: the runtime of sbmlsim-core and its compiled models.

`sbmlsim.model.SBMLModel` compiles the SBML of a model with the bindings of
sbmlsim-core (`sbmlsim.engine.import_core`): the compiler writes it as a
WebAssembly module with a description of the contract `model/2` (its states,
parameters and selections), which the runtime of the engine loads into a
`LoadedModel`. The compiled model of an SBML is kept per process and shared by
every model of that SBML (`COMPILED`, compiled once however many threads ask
for it, see `compiled_model`), and the runtime, which compiles the engine
itself, is created once (`runtime`): the HCTZ model compiles in 3 ms and loads
in 4 ms, while the runtime takes 51 ms.

The engine is stateless: a simulation is a request of the contract
`simulation/1` which carries the values set before the initialization, the
changes, the output and the settings of the integrator, and a model holds
nothing of the simulations which ran.

The settings of the integrator have the names sbmlsim gives the settings of
CVODE: the ones a request has a field for are taken (`REQUEST_SETTINGS`), the
others are ignored with one report per model (`IGNORED_SETTINGS`), and
`SBMLModel.request_settings` is the complete `settings` of a request, with the
absolute tolerance of every state, see `sbmlsim.model.tolerances`.

A model the compiler refuses, e.g. one with a fast reaction, a package it
requires, a cycle of assignment rules or a draw of a distribution of distrib,
raises `UnsupportedModelError` with the message of the compiler, which names
the feature, and so does a model the engine cannot load, so that nothing of
the bindings reaches a caller of `load_model`. Algebraic rules are integrated
with IDA and the delay csymbol with the integrator of the delays of the
engine.

`CoreSBMLModel` is a deprecated alias of `sbmlsim.model.SBMLModel`.
"""

from __future__ import annotations

import logging
import os
import threading
import warnings
from functools import cache
from typing import Any, Final

from sbmlsim.engine import DEPRECATION, UnsupportedModelError, import_core
from sbmlsim.units import sbml_unit_kinds

logger = logging.getLogger(__name__)

#: the name of the integrator of the engine, CVODE of SUNDIALS
INTEGRATOR: Final[str] = "cvode"

#: the time of a simulation, the first column of every request and no entry of
#: the selections of the description
TIME: Final[str] = "time"

#: whether the compiler optimizes the module it writes, the compile option of
#: `COMPILED` with the Jacobian
OPTIMIZE: Final[bool] = True

#: the Jacobian the compiler writes, `auto` the analytic one of a model it can
#: differentiate, the compile option of `COMPILED` with the optimization
JACOBIAN: Final[str] = "auto"

#: the kind of a compartment in the description of a model, `model/2`
COMPARTMENT: Final[str] = "compartment"

#: the name of the variable which gives the runtime of this process a wall
#: clock deadline per execution of the engine, in milliseconds; empty or unset
#: is `TIMEOUT_MS`
TIMEOUT_VARIABLE: Final[str] = "SBMLSIM_CORE_TIMEOUT_MS"

#: the wall clock deadline of an execution of the engine, in milliseconds, `0`
#: for none, see `runtime`. A simulation of sbmlsim has none: its result does
#: not depend on the load of the machine, and with a deadline whether it
#: completes does, so the same model with the same parameters answered on an
#: idle machine and was interrupted next to other work (#581). The work of an
#: integration is bounded by `maximum_num_steps`, which ends an integration
#: that does not converge whatever the clock does, so a deadline buys a script,
#: a test or a page nothing. A caller which wants one, e.g. a service which
#: simulates models it does not control, sets `TIMEOUT_VARIABLE` before the
#: first simulation of its process.
TIMEOUT_MS: Final[int] = 0

#: the settings of the integrator which a request of the engine has a field
#: for, see `SBMLModel.set_integrator_settings`
REQUEST_SETTINGS: Final[frozenset[str]] = frozenset(
    {
        "absolute_tolerance",
        "relative_tolerance",
        "maximum_num_steps",
        "maximum_time_step",
        "initial_time_step",
        "minimum_time_step",
        "stiff",
        "maximum_bdf_order",
        "maximum_adams_order",
    }
)

#: the settings of the integrator which a request has no field for, ignored
#: with one report per model: the linear solver and the Jacobian, which the
#: engine chooses (`ENGINE_SETTINGS`), the output, which a request states
#: itself (`variable_step_size`, `max_output_rows`, `multiple_steps`), and the
#: deprecated `jit_optimization`
IGNORED_SETTINGS: Final[frozenset[str]] = frozenset(
    {
        "jacobian",
        "jit_optimization",
        "linear_solver",
        "max_output_rows",
        "multiple_steps",
        "variable_step_size",
    }
)

#: the settings which are the order of a method and so whole numbers, `0` for
#: the default of the solver
ORDER_SETTINGS: Final[frozenset[str]] = frozenset(
    {"maximum_adams_order", "maximum_bdf_order"}
)

#: the settings of the integrator of a request which a model does not set, the
#: defaults of `simulation/1`
DEFAULT_SETTINGS: Final[dict[str, float | int | bool]] = {
    "relative_tolerance": 1e-6,
    "maximum_num_steps": 20000,
    "maximum_time_step": 0.0,
    "initial_time_step": 0.0,
    "stiff": True,
}

#: the settings of a request which a model does not set, left at the choice of
#: the engine: the linear solver and the Jacobian of the integration
ENGINE_SETTINGS: Final[dict[str, str]] = {
    "linear_solver": "auto",
    "jacobian": "auto",
}

#: the models which were compiled and loaded in this process, by the SBML and
#: the compile options, see `compiled_model`; the values are `LoadedModel`s of
#: the bindings, which are not imported statically
COMPILED: dict[tuple[str, bool, str], Any] = {}

#: the lock of the compilations, which guards `_COMPILING` and nothing else,
#: see `compiled_model`
_LOCK: Final[threading.Lock] = threading.Lock()

#: the lock of every key of `COMPILED` which is being compiled, created under
#: `_LOCK`, so two threads which ask for one SBML compile it once while two
#: which ask for different SBML compile at the same time, see `compiled_model`
_COMPILING: dict[tuple[str, bool, str], threading.Lock] = {}


def runtime_timeout_ms() -> int:
    """Get the wall clock deadline of the runtime of this process, see `runtime`.

    Returns:
        `TIMEOUT_VARIABLE` as milliseconds, else `TIMEOUT_MS`.

    Raises:
        ValueError: if the variable is no number of milliseconds that is not
            negative.
    """
    given = os.environ.get(TIMEOUT_VARIABLE, "").strip()
    if not given:
        return TIMEOUT_MS
    try:
        milliseconds = int(given)
    except ValueError:
        raise ValueError(
            f"{TIMEOUT_VARIABLE} is '{given}', which is no number of "
            f"milliseconds; give a deadline in milliseconds or 0 for none."
        ) from None
    if milliseconds < 0:
        raise ValueError(
            f"{TIMEOUT_VARIABLE} is '{given}', which is negative; give a "
            f"deadline in milliseconds or 0 for none."
        )
    return milliseconds


#: what the message of an error of the engine carries when the wall clock
#: deadline of the runtime interrupted an execution, see `deadline_error`
INTERRUPT: Final[str] = "wasm trap: interrupt"


def deadline_error(label: str, message: str) -> RuntimeError | None:
    """Get the error of an execution the wall clock deadline interrupted.

    The bindings report a deadline which fired as the trap `INTERRUPT` of the
    engine, which tells a reader neither that a deadline fired nor what to do
    (#581). The deadline interrupts every execution of the engine: the load of
    a model with the read of its values as loaded, the instance of a model and
    a simulation, so each of them gives this one error.

    Args:
        label: the name of the model in the message.
        message: the message of the error of the bindings.

    Returns:
        The `RuntimeError` naming the deadline, `None` for an error the deadline
        did not cause.
    """
    text = deadline_message(f"the model '{label}'", message)
    return None if text is None else RuntimeError(text)


def deadline_message(subject: str, message: str) -> str | None:
    """Get the message of an execution the wall clock deadline interrupted.

    The text of `deadline_error` for any execution of the engine on the
    runtime of this process: a simulation, the evaluation of a fit and the
    run of a fit (`sbmlsim.fit.core_problem`), the point of a scan.

    Args:
        subject: what was interrupted, e.g. `the model 'x'` or `the fit 'y'`.
        message: the message of the error of the bindings.

    Returns:
        The message naming the deadline, its length and what to do, `None`
        for a message the deadline did not cause.
    """
    if INTERRUPT not in message:
        return None
    return (
        f"The engine 'core' was interrupted on {subject} by the wall clock "
        f"deadline of its runtime, {runtime_timeout_ms()} ms of "
        f"{TIMEOUT_VARIABLE}: the simulation needed longer than that, which "
        f"depends on the load of the machine. Raise the deadline or unset it "
        f"for none: {message}"
    )


def load_error(label: str, err: Exception) -> RuntimeError | UnsupportedModelError:
    """Get the error of a load of a model which the engine failed.

    The load is the module loaded into the runtime and the read of the values
    of the model as loaded, both executions of the engine, so a deadline which
    fires in either names itself (`deadline_error`) and any other failure is a
    model the engine cannot load: nothing of the bindings reaches a caller of
    `load_model`.

    Args:
        label: the name of the model in the message.
        err: the `LoadError` of the bindings.

    Returns:
        The `RuntimeError` naming the deadline, else the
        `UnsupportedModelError` of a model the engine cannot load.
    """
    interrupted = deadline_error(label, str(err))
    if interrupted is not None:
        return interrupted
    return UnsupportedModelError(
        f"The engine 'core' cannot load the model '{label}': {err}"
    )


@cache
def runtime() -> Any:
    """Get the runtime of the engine of this process, created once.

    The runtime compiles the engine and its math library, 51 ms, and loads
    the models of the process, see `compiled_model`. It is created behind
    `_LOCK`, so one runtime is created however many threads ask for it at
    once; the bindings themselves are imported on a thread which lives as
    long as the process, see `sbmlsim.engine.import_core`.

    It has no wall clock deadline, `TIMEOUT_MS`, which `TIMEOUT_VARIABLE`
    gives one: a deadline is a property of the machine and not of the
    simulation, see `TIMEOUT_MS`. One runtime holds the compiled models of the
    process (`COMPILED`), so the deadline belongs to the process and is no
    setting of a `Simulator`, which would need a runtime and a compilation of
    every model per deadline.

    Returns:
        The `Runtime` of the bindings.

    Raises:
        ImportError: if the bindings of sbmlsim-core are not installed.
        ValueError: if `TIMEOUT_VARIABLE` is set to something which is no
            number of milliseconds that is not negative.
    """
    with _LOCK:
        return import_core().Runtime(timeout_ms=runtime_timeout_ms())


@cache
def carries_root_guard() -> bool:
    """Whether the bindings carry the guard of the roots across requests.

    The field `root_guard` of a request of `simulation/1` and of its output
    (`SimulationOutput.root_guard`), which sbmlsim-core 0.53.0 adds: an older
    engine refuses a request with the field, so the fold of a model with
    discontinuities of its math is no chain with it, see
    `sbmlsim.model.model_sbml.SBMLModel.resumes_exactly`.

    Returns:
        Whether the output of a simulation has the state of the guard.

    Raises:
        ImportError: if the bindings of sbmlsim-core are not installed.
    """
    return hasattr(import_core().SimulationOutput, "root_guard")


def compiled_model(
    sbml: str,
    *,
    optimize: bool = OPTIMIZE,
    jacobian: str = JACOBIAN,
    label: str = "model",
) -> Any:
    """Compile an SBML with the engine and load it, once per SBML in this process.

    The compiled model of an SBML and its compile options is kept in
    `COMPILED` and shared by every model of them: it is the module of the
    engine and its description, which a simulation does not change, while the
    values of a simulation are the ones of its request.

    Args:
        sbml: the SBML of the model, level 3, as the engine compiles it, see
            `SBMLModel.engine_sbml`.
        optimize: whether the compiler optimizes the module.
        jacobian: the Jacobian the compiler writes.
        label: the name of the model in a message.

    Returns:
        The `LoadedModel` of the bindings.

    Raises:
        UnsupportedModelError: naming the feature, for a model the compiler
            refuses, and for one the engine cannot load, so that nothing of
            the bindings reaches a caller of `load_model`.
        RuntimeError: if the wall clock deadline of the runtime interrupted
            the load, see `load_error`.
        ImportError: if the bindings of sbmlsim-core are not installed.
    """
    key = (sbml, optimize, jacobian)
    loaded = COMPILED.get(key)
    if loaded is not None:
        return loaded
    with _LOCK:
        compiling = _COMPILING.setdefault(key, threading.Lock())
    with compiling:
        # the thread which held the lock before this one may have compiled it
        loaded = COMPILED.get(key)
        if loaded is not None:
            return loaded
        core = import_core()
        try:
            compiled = core.compile_sbml(
                sbml_unit_kinds(sbml), optimize=optimize, jacobian=jacobian
            )
        except core.CompileError as err:
            raise UnsupportedModelError(
                f"The engine 'core' cannot compile the model '{label}': {err}"
            ) from err
        try:
            loaded = runtime().load(compiled.wasm, compiled.description)
        except core.LoadError as err:
            raise load_error(label, err) from err
        COMPILED[key] = loaded
        return loaded


def __getattr__(name: str) -> Any:
    """Get the deprecated alias `CoreSBMLModel` of `sbmlsim.model.SBMLModel`.

    Raises:
        AttributeError: for a name which the module does not have.
    """
    if name == "CoreSBMLModel":
        warnings.warn(
            "`sbmlsim.model.model_core.CoreSBMLModel` is deprecated and goes in "
            "the next release: the model of the engine core is "
            "`sbmlsim.model.SBMLModel`.",
            DEPRECATION,
            stacklevel=2,
        )
        from sbmlsim.model.model_sbml import SBMLModel

        return SBMLModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
