"""The engine core of sbmlsim: the runtime of sbmlsim-core and its compiled models.

`sbmlsim.model.SBMLModel` compiles the SBML of a model with the bindings of
sbmlsim-core (`sbmlsim.engine.import_core`): Rust compiles its model functions
into a native library with a description of the contract `model/2` (its states,
parameters and selections). The native runtime loads it into a `LoadedModel`.
The compiled model of an SBML is kept per process and shared by
every model of that SBML (`COMPILED`, compiled once however many threads ask
for it, see `compiled_model`). The Rust/PyO3 runtime is created once (`runtime`)
and executes model callbacks directly against native solver buffers.

The engine is stateless: a simulation is a request of the contract
`simulation/1` which carries the values set before the initialization, the
changes, the output and the settings of the integrator, and a model holds
nothing of the simulations which ran.

The settings of the integrator have the names sbmlsim gives the settings of
CVODE which a request has a field for (`REQUEST_SETTINGS`), every other name is
refused, and `SBMLModel.request_settings` is the complete `settings` of a request, with the
absolute tolerance of every state, see `sbmlsim.model.tolerances`.

A model the compiler refuses, e.g. one with a fast reaction, a package it
requires, a cycle of assignment rules or a draw of a distribution of distrib
outside of an initial assignment, raises `UnsupportedModelError` with the
message of the compiler, which names the feature, and so does a model the
engine cannot load, so that nothing of the bindings reaches a caller of
`load_model`. A draw of distrib in an initial assignment, e.g. `normal(1,
0.1)`, is compiled: the engine draws it from the seed of a request, see
`loaded_values` for the values of such a model as loaded. Algebraic rules are integrated
with IDA and the delay csymbol with the integrator of the delays of the
engine.
"""

from __future__ import annotations

import logging
import os
import threading
from functools import cache
from typing import Any, Final

from sbmlsim.engine import UnsupportedModelError, import_core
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

#: whether the compiler writes the derivatives of the right hand side in the
#: parameters (`model_jac_p`), the compile option of `COMPILED` which only the
#: forward sensitivities read: a model is loaded without them and compiled with
#: them at its first simulation of sensitivities, see
#: `sbmlsim.model.SBMLModel.sensitivity_model`. Deriving and planning them was
#: 35 to 64 % of the compile of BIOMD0000000505, BIOMD0000000835 and of the
#: perfusion model of pkdb_models, and the module without them integrates every
#: simulation as the one with them does, the other functions of the module
#: being the same
PARAMETER_JACOBIAN: Final[bool] = False

#: The native backends of a runtime of sbmlsim-core, which give a model the
#: same bits: `native-jit` compiles it in the process with Cranelift and takes
#: the C target for a model the JIT does not compile (a model with delays),
#: `native-c` compiles it with the C compiler of the machine, and
#: `native-tiered` starts on the JIT and switches to the C library once it is
#: built. sbmlsim never retries a model which a runtime refuses with another
#: backend.
BACKENDS: Final[frozenset[str]] = frozenset({"native-jit", "native-c", "native-tiered"})

#: the backend of a model without a choice: the JIT, which compiles a model in
#: milliseconds where the C compiler takes seconds to a minute, and runs it
#: within a few percent of the C target
BACKEND: Final[str] = "native-jit"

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
#: the compile options (the optimization, the Jacobian and the parameter
#: Jacobian), see `compiled_model`; the values are `LoadedModel`s of the
#: bindings, which are not imported statically
COMPILED: dict[tuple[str, bool, str, bool, str], Any] = {}

#: the lock of the compilations, which guards `_COMPILING` and nothing else,
#: see `compiled_model`
_LOCK: Final[threading.Lock] = threading.Lock()

#: the lock of every key of `COMPILED` which is being compiled, created under
#: `_LOCK`, so two threads which ask for one SBML compile it once while two
#: which ask for different SBML compile at the same time, see `compiled_model`
_COMPILING: dict[tuple[str, bool, str, bool, str], threading.Lock] = {}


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
INTERRUPT: Final[str] = "native execution interrupted: wall clock deadline exceeded"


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


#: what the message of `deadline_message` carries, which `is_deadline_message`
#: finds in the message of a failed point
DEADLINE_TEXT: Final[str] = "by the wall clock deadline of its runtime"


def is_deadline_message(message: str) -> bool:
    """Whether a message is the one of an execution the deadline interrupted.

    A point the deadline interrupted failed because the machine was slow and
    not because of its model, so a cache of the answers of a service keeps no
    answer of such a point (`sbmlsim.serve.runner.interrupted`).

    Args:
        message: the message of a failed point or of an error.

    Returns:
        Whether it is the message of `deadline_message` or the trap of the
        engine it names.
    """
    return (
        DEADLINE_TEXT in message
        or INTERRUPT in message
        or "wasm trap: interrupt" in message
    )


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
    if INTERRUPT not in message and "wasm trap: interrupt" not in message:
        return None
    return (
        f"The engine 'core' was interrupted on {subject} {DEADLINE_TEXT}, "
        f"{runtime_timeout_ms()} ms of "
        f"{TIMEOUT_VARIABLE}: the simulation needed longer than that, which "
        f"depends on the load of the machine. Raise the deadline or unset it "
        f"for none: {message}"
    )


#: the prefix of the hidden parameter of the uniform number of a draw of
#: distrib, `distrib__u__<draw>`, which a value before the initialization pins
#: the draw with, see `loaded_values`
DRAW_PREFIX: Final[str] = "distrib__u__"

#: the uniform number of the median of a draw, the value of the draws of a
#: model as loaded, see `loaded_values`
MEDIAN_DRAW: Final[float] = 0.5

#: the seed of the read of the values of a model with draws as loaded, which
#: draws nothing since every draw is pinned: the seed 1 a request without a
#: seed orders simultaneous events with, so the values are the ones a model
#: without draws gives
PINNED_SEED: Final[int] = 1


def draws_of(description: dict[str, Any]) -> tuple[str, ...]:
    """Get the ids of the draws of distrib of a compiled model, empty without.

    Args:
        description: the description of the model, `model/2`.

    Returns:
        The ids `<target>__<n>` of the draws in the initial assignments.
    """
    return tuple(description.get("draws", ()))


def loaded_values(loaded: Any) -> dict[str, float]:
    """Get the values of the selections of a compiled model as loaded.

    The values after the initialization at the time 0, without a simulation.
    A model with draws of distrib in its initial assignments has no such
    values: the engine draws them from the seed of a request and refuses the
    values of the model without one. Its values as loaded are the ones at the
    medians of its draws: the first row of a request which pins every draw
    to its median, the uniform number `MEDIAN_DRAW` of its hidden parameter
    `distrib__u__<draw>`, and which integrates no step. Its seed draws
    nothing, see `PINNED_SEED`. What the draws move has no value as loaded,
    see `drawn_selections`.

    Args:
        loaded: the `LoadedModel` of the bindings.

    Returns:
        Selection -> its value as loaded.

    Raises:
        SbmlsimCoreError: the error of the bindings, a `LoadError` or a
            `SimulationError`, which `load_error` turns into the one of
            sbmlsim.
    """
    draws = draws_of(loaded.description)
    if not draws:
        return dict(loaded.initial_values())
    return _pinned_values(loaded, draws, MEDIAN_DRAW)


def drawn_selections(info: dict[str, Any], draws: tuple[str, ...]) -> frozenset[str]:
    """Get the selections whose values the draws of distrib of a model move.

    The targets of the draws and every symbol whose initial assignment or
    assignment rule reads one of them, transitively (`reads` of `modelinfo/1`),
    the amount and the concentration of a species which is moved or whose
    compartment is, and the rate of every reaction, whose kinetic laws
    `modelinfo/1` does not list the reads of. The set reads the structure of
    the model, so it holds whatever values the draws take, e.g. a threshold
    of a `piecewise` or a difference of two draws which cancel at one point.

    Args:
        info: what sbmlsim-core reads of the model, `modelinfo/1`.
        draws: the ids `<target>__<n>` of its draws.

    Returns:
        The selections, empty for a model without draws.
    """
    if not draws:
        return frozenset()
    moved = {draw.rsplit("__", 1)[0] for draw in draws}
    derived = [
        (entry["symbol"], set(entry["reads"])) for entry in info["initial_assignments"]
    ] + [
        (entry["variable"], set(entry["reads"]))
        for entry in info["rules"]
        if entry["kind"] == "assignment"
    ]
    species = info["species"]
    while True:
        grown = {symbol for symbol, reads in derived if reads & moved}
        grown |= {s["id"] for s in species if s["compartment"] in moved}
        if grown <= moved:
            break
        moved |= grown
    moved |= {f"[{s['id']}]" for s in species if s["id"] in moved}
    moved |= {reaction["id"] for reaction in info["reactions"]}
    return frozenset(moved)


def _pinned_values(
    loaded: Any, draws: tuple[str, ...], uniform: float
) -> dict[str, float]:
    """Get the values of the selections of a model as loaded, every draw pinned.

    Args:
        loaded: the `LoadedModel` of the bindings.
        draws: the ids of its draws.
        uniform: the uniform number every draw is pinned to.

    Returns:
        Selection -> its value after the initialization.
    """
    return _initial_row(
        loaded, [[f"{DRAW_PREFIX}{draw}", uniform] for draw in draws], PINNED_SEED
    )


def drawn_values(loaded: Any, seed: int) -> dict[str, float]:
    """Get the values of the selections of a model after its initialization from a seed.

    The values at the time 0 of a simulation of the seed: a model with draws
    of distrib draws them from it, a model without has its values as loaded.

    Args:
        loaded: the `LoadedModel` of the bindings.
        seed: the seed of the draws, an integer in `[0, 2^64)`.

    Returns:
        Selection -> its value after the initialization.

    Raises:
        SbmlsimCoreError: the error of the bindings, a `SimulationError` for a
            draw whose initialization fails, see `load_error`.
    """
    return _initial_row(loaded, [], seed)


def _initial_row(loaded: Any, preinit: list[list[Any]], seed: int) -> dict[str, float]:
    """Get the values of the selections of a model after its initialization.

    Args:
        loaded: the `LoadedModel` of the bindings.
        preinit: the values of the pre-initialization, `[id, value]` pairs.
        seed: the seed of the request.

    Returns:
        Selection -> its value after the initialization.
    """
    selections = [s["id"] for s in loaded.description["selections"]]
    request = {
        "contract": "simulation/1",
        "start": 0.0,
        "end": 1.0,
        "output": {"times": [0.0]},
        "preinit": preinit,
        "changes": [],
        "steady_state": None,
        "steady_state_after": None,
        "selections": selections,
        # no step is integrated, the default tolerance of the contract
        "settings": {
            **DEFAULT_SETTINGS,
            **ENGINE_SETTINGS,
            "absolute_tolerance": {"scalar": 1e-12},
        },
        "seed": seed,
    }
    output = loaded.instance().simulate(request)
    row = dict(zip(output.columns, output.values[0].tolist(), strict=True))
    return {sid: row[sid] for sid in selections}


def load_error(label: str, err: Exception) -> RuntimeError | UnsupportedModelError:
    """Get the error of a load of a model which the engine failed.

    The load is the module loaded into the runtime and the read of the values
    of the model as loaded, both executions of the engine, so a deadline which
    fires in either names itself (`deadline_error`) and any other failure is a
    model the engine cannot load: nothing of the bindings reaches a caller of
    `load_model`.

    Args:
        label: the name of the model in the message.
        err: the `LoadError` of the bindings, or the `SimulationError` of
            the read of the values of a model with draws as loaded.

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


def _create_runtime(backend: str) -> Any:
    """Get one runtime per model backend in this process.

    The runtime loads native compiled models, see `compiled_model`.
    It is created behind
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
    if backend not in BACKENDS:
        raise ValueError(
            f"Unknown core model backend '{backend}'; choose {sorted(BACKENDS)}"
        )
    return import_core().Runtime(backend=backend, timeout_ms=runtime_timeout_ms())


class _RuntimeCache:
    """Canonicalize the default backend and serialize initial runtime creation."""

    def __init__(self) -> None:
        self._cached = cache(_create_runtime)

    def __call__(self, backend: str = BACKEND) -> Any:
        with _LOCK:
            return self._cached(backend)

    def cache_clear(self) -> None:
        with _LOCK:
            self._cached.cache_clear()

    def cache_info(self) -> Any:
        with _LOCK:
            return self._cached.cache_info()


runtime = _RuntimeCache()


def compiled_model(
    sbml: str,
    *,
    optimize: bool = OPTIMIZE,
    jacobian: str = JACOBIAN,
    parameter_jacobian: bool = PARAMETER_JACOBIAN,
    label: str = "model",
    backend: str = BACKEND,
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
        parameter_jacobian: whether the compiler writes the derivatives of the
            right hand side in the parameters, which the forward
            sensitivities read and nothing else, see `PARAMETER_JACOBIAN`.
        label: the name of the model in a message.
        backend: one of `BACKENDS`, `BACKEND` without a choice.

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
    if backend not in BACKENDS:
        raise ValueError(
            f"Unknown core model backend '{backend}'; choose {sorted(BACKENDS)}"
        )
    key = (sbml, optimize, jacobian, parameter_jacobian, backend)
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
                sbml_unit_kinds(sbml),
                optimize=optimize,
                jacobian=jacobian,
                parameter_jacobian=parameter_jacobian,
            )
        except (core.CompileError, core.UnsupportedError) as err:
            raise UnsupportedModelError(
                f"The engine 'core' cannot compile the model '{label}' natively: {err}"
            ) from err
        try:
            loaded = runtime(backend).load_compiled(compiled)
        except core.LoadError as err:
            raise load_error(label, err) from err
        COMPILED[key] = loaded
        return loaded
