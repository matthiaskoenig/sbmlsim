"""The engine which simulates a model: sbmlsim-core.

sbmlsim simulates with one engine, the engine core of sbmlsim-core (Rust,
SBML compiled to WebAssembly, CVODE and IDA of SUNDIALS), whose bindings are
imported with `import_core`. The engines roadrunner, COPASI and AMICI left
sbmlsim in 0.61.0 for sbmlsim-compare (`COMPARE`), which compares the engine
core with them; sbmlsim takes no argument or setting naming an engine.
"""

from __future__ import annotations

import importlib
import logging
import sys
import threading
from types import ModuleType
from typing import Final

#: the name of the engine of sbmlsim, sbmlsim-core
CORE: Final[str] = "core"

#: where the engine core is compared with other simulators, which the factor
#: of numerical code verification of a credibility assessment cites
COMPARE: Final[str] = (
    "sbmlsim-compare (https://github.com/matthiaskoenig/sbmlsim-compare)"
)


logger = logging.getLogger(__name__)


class UnsupportedModelError(ValueError, NotImplementedError):
    """The engine does not simulate a model or a plan.

    The engine core raises it for what its compiler refuses, e.g. a fast
    reaction or a package the model requires; it is a limitation of the
    engine, not an error of the model. It is a `ValueError` (the checks of a
    model) and a `NotImplementedError` (the checks of a plan) alike.
    """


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
