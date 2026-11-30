"""The engine which simulates a model: sbmlsim-core.

sbmlsim simulates with one engine, the engine core of sbmlsim-core (Rust,
SBML compiled to WebAssembly, CVODE and IDA of SUNDIALS), whose bindings are
imported with `import_core`. The engines roadrunner, COPASI and AMICI left
sbmlsim in 0.61.0 for sbmlsim-compare (`COMPARE`), which compares the engine
core with them.

An argument or a setting `engine` is deprecated: the name of the engine core,
`"core"`, is accepted with a `DeprecationWarning` and ignored, any other name
raises a `ValueError` naming sbmlsim-compare (`check_engine`), and so is the
setting `jit_optimization` of roadrunner (`check_jit_optimization`). The
names `Engine`, `DEFAULT_ENGINE` and `JitOptimization` of this module are
deprecated as well: `Engine` has the member `CORE` only.
"""

from __future__ import annotations

import importlib
import sys
import threading
import warnings
from enum import StrEnum
from types import ModuleType
from typing import Any, Final

#: the name of the engine of sbmlsim, sbmlsim-core
CORE: Final[str] = "core"

#: where the engine core is compared with other simulators, which a feature
#: names when it is asked for another engine than the engine core (an
#: `engine` argument or setting, `verify dump --engine`, the runner of the
#: SBML Test Suite) and the factor of numerical code verification of a
#: credibility assessment cites
COMPARE: Final[str] = (
    "sbmlsim-compare (https://github.com/matthiaskoenig/sbmlsim-compare)"
)

#: the environment variable of the optimization level of roadrunner, which
#: is ignored since roadrunner left sbmlsim
JIT_OPTIMIZATION_VARIABLE: Final[str] = "SBMLSIM_JIT_OPTIMIZATION"


class UnsupportedModelError(ValueError, NotImplementedError):
    """The engine does not simulate a model or a plan.

    The engine core raises it for what its compiler refuses, e.g. a fast
    reaction or a package the model requires; it is a limitation of the
    engine, not an error of the model. It is a `ValueError` (the checks of a
    model) and a `NotImplementedError` (the checks of a plan) alike.
    """


class _Engine(StrEnum):
    """The engine which integrates a model, deprecated: the engine core only."""

    CORE = CORE


class _JitOptimization(StrEnum):
    """The optimization level of roadrunner, deprecated and ignored."""

    O0 = "O0"
    O1 = "O1"
    O2 = "O2"
    O3 = "O3"


#: the names of the module which are deprecated, see `__getattr__`
_DEPRECATED: Final[dict[str, Any]] = {
    "Engine": _Engine,
    "DEFAULT_ENGINE": _Engine.CORE,
    "JitOptimization": _JitOptimization,
}


def __getattr__(name: str) -> Any:
    """Get a deprecated name of the module with a `DeprecationWarning`.

    Raises:
        AttributeError: for a name which the module does not have.
    """
    if name in _DEPRECATED:
        warnings.warn(
            f"`sbmlsim.engine.{name}` is deprecated and goes in the next release: "
            f"sbmlsim simulates with the engine core (sbmlsim-core) only, the other "
            f"engines moved to {COMPARE}.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _DEPRECATED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def engine_name(engine: object) -> str:
    """Get the name of an engine given as an enum member or a text."""
    value = getattr(engine, "value", engine)
    return str(value)


def check_engine(engine: object, where: str, *, stacklevel: int = 3) -> None:
    """Check a deprecated argument or setting `engine`.

    `None` is no engine and passes silently; the engine core, `"core"`, passes
    with a `DeprecationWarning` and changes nothing, since sbmlsim simulates
    with it alone; any other engine raises.

    Args:
        engine: the engine or its name, `None` for none.
        where: what takes the engine, e.g. `"Simulator(engine=...)"`, which
            the warning and the error name.
        stacklevel: the level of the caller the warning names.

    Raises:
        ValueError: for another engine than the engine core.
    """
    if engine is None:
        return
    name = engine_name(engine)
    if name != CORE:
        raise ValueError(
            f"{where}: sbmlsim simulates with the engine core (sbmlsim-core) only, "
            f"not with '{name}'; the engines roadrunner, COPASI and AMICI moved to "
            f"{COMPARE}."
        )
    warnings.warn(
        f"{where}: `engine` is deprecated and ignored, sbmlsim simulates with the "
        f"engine core (sbmlsim-core) only; it goes in the next release.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def check_jit_optimization(value: object, where: str, *, stacklevel: int = 3) -> None:
    """Check the deprecated setting `jit_optimization` of roadrunner.

    `None` passes silently; a level warns with a `DeprecationWarning` and is
    ignored, since the engine core compiles a model to WebAssembly and has no
    level of LLJIT.

    Args:
        value: the level, `None` for none.
        where: what takes the level, which the warning names.
        stacklevel: the level of the caller the warning names.
    """
    if value is None:
        return
    warnings.warn(
        f"{where}: `jit_optimization` is deprecated and ignored, it was the "
        f"optimization level of roadrunner, which left sbmlsim; it goes in the "
        f"next release.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def _import_optional(
    name: str, message: str, *, lasting_thread: bool = False
) -> ModuleType:
    """Import a module of a dependency once it is initialized.

    The module of `sys.modules` is returned only once it is initialized:
    python puts a module into `sys.modules` before it executes its body, so
    a thread which reads it while another thread imports it for the first
    time would get a module whose attributes do not exist yet (its spec is
    `_initializing`, which is how `importlib` itself tells the two apart).
    Every other call goes through `importlib.import_module`, which holds the
    lock of the module and returns once it is initialized, so the bindings of
    an engine are imported once however many threads ask for them at the same
    time (the service answers the panels of a model in the threads of its
    server, see `sbmlsim.serve.runner`).

    :param name: the name of the module
    :param message: the message of the `ImportError` when the module is missing
    :param lasting_thread: import the module on a thread which lives as long
        as the process when this one may not, see `_imported_lastingly`
    :return: the module
    :raises ImportError: when the module is not installed
    """
    module = sys.modules.get(name)
    if module is not None and not getattr(
        getattr(module, "__spec__", None), "_initializing", False
    ):
        return module
    if lasting_thread and threading.current_thread() is not threading.main_thread():
        return _imported_lastingly(name, message)
    return _imported(name, message)


def _imported(name: str, message: str) -> ModuleType:
    """Import a module.

    :param name: the name of the module
    :param message: the message of the `ImportError` when the module is missing
    :return: the module
    :raises ImportError: when the module is not installed
    """
    try:
        return importlib.import_module(name)
    except ImportError as err:
        raise ImportError(message) from err


def _imported_lastingly(name: str, message: str) -> ModuleType:
    """Import a module on a thread which lives as long as the process.

    The bindings of sbmlsim-core do not outlive the thread which imported
    them: a process which imported them on a thread which then exited crashes
    when another thread compiles a model or simulates with them, while
    bindings whose thread is alive are used from any thread (measured in
    #607). The threads of a server come and go, so the first request of a
    panel imported them on a thread which was reaped before the next request
    came (`sbmlsim.serve.runner`, whose panels the service answers in the
    threads of its server), and the second request crashed the process.

    The thread imports the module, hands it over and parks on an event which
    is never set, so it never exits and the module stays valid for every
    thread. It is a daemon, so it does not keep the process alive, and it is
    started only for the first import and only off the main thread, which
    lives as long as the process itself.

    :param name: the name of the module
    :param message: the message of the `ImportError` when the module is missing
    :return: the module
    :raises ImportError: when the module is not installed
    """
    imported: list[ModuleType] = []
    failed: list[BaseException] = []
    ready = threading.Event()

    def own() -> None:
        try:
            imported.append(_imported(name, message))
        except BaseException as err:
            failed.append(err)
            ready.set()
            return
        ready.set()
        # park forever: the bindings are valid only while this thread lives
        threading.Event().wait()

    threading.Thread(target=own, name=f"sbmlsim-{name}", daemon=True).start()
    ready.wait()
    if failed:
        raise failed[0]
    return imported[0]


def import_core() -> ModuleType:
    """Import the bindings of sbmlsim-core, the Rust engine `core`.

    `sbmlsim-core` is a dependency of sbmlsim, so the bindings come with every
    install of the package and the engine needs no extra; they are imported
    here, and never at the import of sbmlsim.

    :return: the module `sbmlsim_core`
    :raises ImportError: when the bindings are not installed
    """
    return _import_optional(
        "sbmlsim_core",
        "The engine 'core' needs the python bindings of sbmlsim-core, which "
        "is a dependency of sbmlsim, install them with "
        "`pip install sbmlsim-core`.",
        lasting_thread=True,
    )


def core_module(name: str) -> ModuleType:
    """Import a module of the bindings of sbmlsim-core, `sbmlsim_core.<name>`.

    The one way of the package to the modules of the bindings (`sampling`,
    `stats`, `sensitivity`, `chaos`, `uncertainty`, `scan`, `web`, ...): the
    bindings are imported with `import_core`, so a module of them is never
    imported statically and never at the import of sbmlsim.

    :param name: the name of the module in `sbmlsim_core`
    :return: the module
    :raises ImportError: when the bindings are not installed
    """
    return importlib.import_module(f"{import_core().__name__}.{name}")
