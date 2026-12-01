"""The engine which simulates a model: sbmlsim-core.

sbmlsim simulates with one engine, the engine core of sbmlsim-core (Rust,
SBML compiled to WebAssembly, CVODE and IDA of SUNDIALS), whose bindings are
imported with `import_core`. The engines roadrunner, COPASI and AMICI left
sbmlsim in 0.61.0 for sbmlsim-compare (`COMPARE`), which compares the engine
core with them.

An argument or a setting `engine` is deprecated: the name of the engine core,
`"core"`, is accepted with a warning and ignored, and any other name raises a
`ValueError` naming sbmlsim-compare (`check_engine`). The setting
`jit_optimization` of roadrunner is accepted with a warning and ignored
whatever its level (`check_jit_optimization`), and the environment variable
`SBMLSIM_JIT_OPTIMIZATION` is reported once and ignored
(`check_jit_variable`). The names `Engine`, `DEFAULT_ENGINE`, `resolve_engine`
and `JitOptimization` of this module, `sbmlsim.simulator` and `sbmlsim.model`
are deprecated as well (`deprecated_name`): `Engine` has the member `CORE`
only, and a member of another engine, `Engine.ROADRUNNER`, or
`Engine("copasi")` raises naming sbmlsim-compare.

Every deprecation of the removal (an argument, a setting of a stored
configuration, a field of a spec, an option of the battery, a name) warns with
a `FutureWarning` (`DEPRECATION`), the category python shows by default
wherever the warning is attributed, so a setting a project module or a stored
file carries is seen outside of pytest as well; a `DeprecationWarning` is
shown only when it is attributed to `__main__`. The environment variable, which
no code names, is logged once instead. The functions `import_copasi`,
`import_amici` and `check_roadrunner` of the engines which left are kept for one
release and raise an `ImportError` with the migration when they are called, the
error their callers handled when an engine was not installed
(`sbmlsim.project.Project.load_roadrunner` raises with its migration alike).
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import threading
import warnings
from enum import EnumType, StrEnum
from types import ModuleType
from typing import Any, Final, NoReturn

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
#: is reported once and ignored since roadrunner left sbmlsim, see
#: `check_jit_variable`
JIT_OPTIMIZATION_VARIABLE: Final[str] = "SBMLSIM_JIT_OPTIMIZATION"

#: the engines which left sbmlsim, the members `Engine` had for them
REMOVED_ENGINES: Final[tuple[str, ...]] = ("roadrunner", "copasi", "amici")

#: the category of the warning of every deprecation of the removal of the
#: engines, shown by default wherever it is attributed, see the module
DEPRECATION: Final[type[Warning]] = FutureWarning


logger = logging.getLogger(__name__)


class UnsupportedModelError(ValueError, NotImplementedError):
    """The engine does not simulate a model or a plan.

    The engine core raises it for what its compiler refuses, e.g. a fast
    reaction or a package the model requires; it is a limitation of the
    engine, not an error of the model. It is a `ValueError` (the checks of a
    model) and a `NotImplementedError` (the checks of a plan) alike.
    """


def _removed_engine(name: str) -> str:
    """Get the message of an engine which left sbmlsim."""
    return (
        f"the engine '{name}' was removed in sbmlsim 0.61.0: sbmlsim simulates with "
        f"the engine core (sbmlsim-core) only, the engines roadrunner, COPASI and "
        f"AMICI moved to {COMPARE}."
    )


class _EngineType(EnumType):
    """The type of `Engine`, which names where a removed engine went."""

    def __getattr__(cls, name: str) -> Any:
        """Name the migration of a member of a removed engine.

        Raises:
            AttributeError: always, naming sbmlsim-compare for a removed engine.
        """
        if name.lower() in REMOVED_ENGINES:
            raise AttributeError(f"`Engine.{name}`: {_removed_engine(name.lower())}")
        raise AttributeError(f"type object 'Engine' has no attribute {name!r}")


class _Engine(StrEnum, metaclass=_EngineType):
    """The engine which integrates a model, deprecated: the engine core only."""

    CORE = CORE

    @classmethod
    def _missing_(cls, value: object) -> Any:
        """Name the migration of a removed engine.

        Raises:
            ValueError: always, naming sbmlsim-compare for a removed engine.
        """
        name = str(value).lower()
        if name in REMOVED_ENGINES:
            raise ValueError(_removed_engine(name))
        raise ValueError(f"{value!r} is no engine, sbmlsim has the engine 'core' only")


def _resolve_engine(engine: object) -> _Engine:
    """Resolve an engine from its name or itself, deprecated.

    Raises:
        ValueError: for another engine than the engine core.
    """
    return _Engine(engine_name(engine))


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
    "resolve_engine": _resolve_engine,
    "JitOptimization": _JitOptimization,
}


def deprecated_name(module: str, name: str, *, stacklevel: int = 2) -> Any:
    """Get a deprecated name of a module with a `FutureWarning`.

    The module `__getattr__` of this module, `sbmlsim.simulator` and
    `sbmlsim.model` call it, so the warning names the code which reads the
    name.

    Args:
        module: the module the name was read of, which the warning names.
        name: the name.
        stacklevel: the level of the reader of the name, from the caller.

    Raises:
        AttributeError: for a name which is not deprecated.
    """
    if name not in _DEPRECATED:
        raise AttributeError(f"module {module!r} has no attribute {name!r}")
    warnings.warn(
        f"`{module}.{name}` is deprecated and goes in the next release: sbmlsim "
        f"simulates with the engine core (sbmlsim-core) only, the other engines "
        f"moved to {COMPARE}.",
        DEPRECATION,
        stacklevel=stacklevel + 1,
    )
    return _DEPRECATED[name]


def __getattr__(name: str) -> Any:
    """Get a deprecated name of the module with a `FutureWarning`.

    Raises:
        AttributeError: for a name which the module does not have.
    """
    return deprecated_name(__name__, name, stacklevel=2)


def engine_name(engine: object) -> str:
    """Get the name of an engine given as an enum member or a text."""
    value = getattr(engine, "value", engine)
    return str(value)


def check_engine(engine: object, where: str, *, stacklevel: int = 3) -> None:
    """Check a deprecated argument or setting `engine`.

    `None` is no engine and passes silently; the engine core, `"core"`, passes
    with a `FutureWarning` and changes nothing, since sbmlsim simulates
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
        DEPRECATION,
        stacklevel=stacklevel,
    )


def check_jit_optimization(value: object, where: str, *, stacklevel: int = 3) -> None:
    """Check the deprecated setting `jit_optimization` of roadrunner.

    `None` passes silently; a level warns with a `FutureWarning` and is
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
        DEPRECATION,
        stacklevel=stacklevel,
    )


#: whether `check_jit_variable` reported the environment variable
_JIT_VARIABLE_REPORTED: list[bool] = [False]


def check_jit_variable() -> None:
    """Report the environment variable `SBMLSIM_JIT_OPTIMIZATION` once, ignored.

    It was the optimization level of roadrunner; a model of the engine core
    reports it when it is loaded, once per process.
    """
    value = os.environ.get(JIT_OPTIMIZATION_VARIABLE)
    if value is None or _JIT_VARIABLE_REPORTED[0]:
        return
    _JIT_VARIABLE_REPORTED[0] = True
    logger.warning(
        "The environment variable %s=%s is ignored: it was the optimization level "
        "of roadrunner, which left sbmlsim; it goes in the next release.",
        JIT_OPTIMIZATION_VARIABLE,
        value,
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


def _removed(name: str, migration: str) -> ImportError:
    """Get the error of a function which left with the engines."""
    return ImportError(
        f"`sbmlsim.engine.{name}` was removed in sbmlsim 0.61.0: sbmlsim simulates "
        f"with the engine core (sbmlsim-core) only; {migration}"
    )


def import_copasi() -> NoReturn:
    """Import COPASI, removed: COPASI left sbmlsim for sbmlsim-compare.

    Kept for one release, so a caller which handled a missing COPASI goes on.

    Raises:
        ImportError: always, naming sbmlsim-compare.
    """
    raise _removed("import_copasi", f"COPASI moved to {COMPARE}.")


def import_amici() -> NoReturn:
    """Import AMICI, removed: AMICI left sbmlsim for sbmlsim-compare.

    Kept for one release, so a caller which handled a missing AMICI goes on.

    Raises:
        ImportError: always, naming sbmlsim-compare.
    """
    raise _removed("import_amici", f"AMICI moved to {COMPARE}.")


def check_roadrunner() -> NoReturn:
    """Check the installed libroadrunner, removed: sbmlsim does not use it.

    Kept for one release, so a caller learns the migration.

    Raises:
        ImportError: always, naming sbmlsim-compare.
    """
    raise _removed(
        "check_roadrunner",
        f"sbmlsim does not depend on libroadrunner, roadrunner moved to {COMPARE}.",
    )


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
