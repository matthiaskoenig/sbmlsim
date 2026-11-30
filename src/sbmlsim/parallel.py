"""The process pools of sbmlsim.

Every pool of the package comes from here:

- `process_context` is the start method of every pool, never `fork` of a
  process which runs threads;
- `pool(n)` is a pool kept per process and number of workers, so that the
  start of the workers (the imports, roadrunner) is paid once per process and
  not once per run; `start_pool(n)` is a new pool which the caller stops, e.g.
  the pool of a run of experiments, whose workers keep the loaded models, and
  the one worker of a compilation of the battery of a credibility assessment
  which a deadline may stop;
  `start_pool_soon(n)` starts one in a thread while the caller goes on, e.g.
  the pool of a run of experiments while they are initialized;
- `resolve_workers` turns `n_workers` into the number of processes;
- `worker_cache` keeps objects in a worker, e.g. the models of a scan or of
  the experiments of a run, and builds one only when its key is new;
- `worker_cores` is the share of the CPUs of a worker for threads of its own:
  the CPUs which the workers of its pool which run a task (`working`) leave
  in python go to the ones which run threads (`threads`), also to a process
  which runs a task beside its pool (`beside`).

A worker draws the PNG of a figure on one thread (`PNG_THREADS`): the
renderer of sbmlsim-core draws it on every CPU of the process otherwise, and
the workers of a pool would each start every CPU. A process which runs a task
beside its pool draws a PNG on its share of the CPUs (`png_threads`).

Ctrl-C belongs to the process of the user: a terminal sends SIGINT to every
process of the job, the workers ignore it and the parent stops a pool whose
run it interrupts, see `start_pool` and `stop`. On POSIX a worker starts with
SIGINT blocked, so Ctrl-C does not reach it while it still imports, see
`_SigintBlocked`.

A pool starts worker processes which import the main module again (the start
methods `forkserver` and `spawn`), so a script which starts a pool must do it
behind the guard `if __name__ == "__main__":`. Without it the workers die while
they start and the parent reports the guard, see `GUARD_MESSAGE`. A worker
itself never starts a pool, a task which runs in a worker runs serially.
"""

from __future__ import annotations

import atexit
import hashlib
import logging
import multiprocessing
import os
import signal
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Generator, Hashable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.connection import wait
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, cast, override

from sbmlsim import cgroup

if TYPE_CHECKING:
    from multiprocessing.sharedctypes import Synchronized

    from sbmlsim.experiment import SimulationExperiment

if sys.platform != "win32":
    from multiprocessing.context import (
        ForkContext,
        ForkProcess,
        ForkServerContext,
        ForkServerProcess,
        SpawnContext,
        SpawnProcess,
    )

logger = logging.getLogger(__name__)

#: the smallest number of tasks which `resolve_workers` runs in a pool for
#: `n_workers=None`, set by the benchmark `test_the_pool_pays_from_the_threshold`
#: on linux with the start method `forkserver` and 20 CPUs. The start of the
#: pool and its workers is not counted, it is paid once per process (the first
#: pooled scan of 256 points of the repressilator, 0.8 ms per point, takes
#: about 870 ms against 200 ms serially and 30 ms in the next pooled run);
#: the load of the model in every worker is counted, it is paid per model
#: (about 150 ms on 20 workers). With it the pool is as fast as serially at
#: about 200 points and 1.2 times faster at 256; with the model already in the
#: workers it pays from fewer than 32 points. A short script with a single
#: scan of a cheap model can therefore be faster with `n_workers=1`.
POOL_THRESHOLD: int = 256

#: seconds the workers of a new pool may take to start
WORKER_STARTUP_TIMEOUT: float = 300.0

#: seconds `stop` waits for the pool to end its workers
STOP_TIMEOUT: float = 30.0

#: the most objects a worker keeps, see `worker_cache`
WORKER_CACHE_SIZE: int = 16

#: the modules the forkserver imports once for all workers
PRELOAD: tuple[str, ...] = ("sbmlsim.simulator.executor",)

#: the module the forkserver imports after the others, which preloads the
#: experiment classes it imported, see `preload_experiments`
PRELOAD_EXPERIMENTS: str = "sbmlsim._forkserver"

#: the variable of the environment which bounds the threads of the PNG of a
#: figure of sbmlsim-core (`Chart.png`, `Chart.save`), which a worker sets to
#: `PNG_THREADS`, see `_initialize_worker`
PNG_THREADS_VARIABLE = "SBMLSIM_CORE_PNG_THREADS"

#: the threads a worker of a pool draws a PNG on: its pool runs the figures
#: in parallel, the processes and not the threads of one PNG
PNG_THREADS = 1

#: what to do about workers which do not start
GUARD_MESSAGE = (
    "A parallel run starts worker processes which import the script again, so "
    "the run must be behind a guard:\n\n"
    '    if __name__ == "__main__":\n        main()\n\n'
    "Use one worker to run without worker processes."
)

#: the pools of the process by their number of workers, see `pool`
_POOLS: dict[int, ProcessPoolExecutor] = {}

#: the objects of a worker process, see `worker_cache`
_CACHE: OrderedDict[Hashable, object] = OrderedDict()


@contextmanager
def shared_payloads(sources: Sequence[str]) -> Generator[list[str]]:
    """Share immutable snapshots with local workers without repeated IPC copies.

    The caller keeps this context until submitted work has finished or its
    workers have stopped. The temporary directory is private to this process.
    Equal snapshots share one file, independently of integrator settings.

    Args:
        sources: the snapshots, e.g. the SBML of the models of a run.

    Yields:
        The path of the file of every snapshot, in the order of `sources`; the
        files are removed when the context exits, also after an error.
    """
    with TemporaryDirectory(prefix="sbmlsim_models_") as directory:
        paths: list[str] = []
        written: set[str] = set()
        for source in sources:
            content = source.encode("utf-8")
            digest = hashlib.sha256(content).hexdigest()
            path = Path(directory) / f"{digest}.xml"
            if digest not in written:
                path.write_bytes(content)
                written.add(digest)
            paths.append(str(path))
        yield paths


def process_context() -> BaseContext:
    """Get the multiprocessing context a pool of sbmlsim is created from.

    A start method set with `multiprocessing.set_start_method` is used, else
    the default of the platform: `forkserver` on linux, `spawn` on macOS and
    windows. No default forks, the process of a simulation runs the threads of
    roadrunner and of the linear algebra, and a fork of a process with threads
    may deadlock in the child.

    Every pool of sbmlsim comes from this module, see `pool` and `start_pool`,
    and the start method of the process is not fixed by the call
    (`get_context()` without a method would), because a start method which is
    set is read as one the user chose.

    Returns:
        The context.
    """
    method = multiprocessing.get_start_method(allow_none=True)
    if method is None:
        # the first of the supported methods is the default of the platform
        method = multiprocessing.get_all_start_methods()[0]
    return multiprocessing.get_context(method)


def in_worker() -> bool:
    """Check whether this process is a child process of multiprocessing."""
    return multiprocessing.parent_process() is not None


#: the processes of the pool of this worker, which the pool tells its workers
#: when they start; `None` outside of a worker of `start_pool`
_POOL_SIZE: int | None = None

#: the workers of the pool of this worker which run a task in `working`, a
#: counter the pool shares with its workers; `None` outside of a worker of
#: `start_pool`
_BUSY: Synchronized[int] | None = None

#: the processes of the pool of this worker which run threads of their own
#: in `threads`, a counter the pool shares with its workers; `None` outside of
#: a worker of `start_pool`
_THREADED: Synchronized[int] | None = None

#: the size and the counters of the processes which run a task (`working`)
#: and threads (`threads`) of every pool of `start_pool` of this process, by
#: the pool
_COUNTERS: weakref.WeakKeyDictionary[
    ProcessPoolExecutor, tuple[int, Synchronized[int], Synchronized[int]]
] = weakref.WeakKeyDictionary()

#: the size and the counters of the pool this process runs a task beside, see
#: `beside`; `None` while it runs none
_BESIDE: tuple[int, Synchronized[int], Synchronized[int]] | None = None

#: whether this process counts itself among the processes which run threads,
#: see `threads`
_IN_THREADS: bool = False


def _value(counter: Synchronized[int] | None) -> int:
    """Get the value of a shared counter, 0 without one."""
    return 0 if counter is None else int(counter.value)


@dataclass(frozen=True)
class Share:
    """The share of the CPUs of a process and the counts it was computed from.

    The counters of a pool change while its workers start and end their
    tasks, so the counts which a share was computed from are read once and
    kept with it: a count read again afterwards may be another one
    (sbmlsim#731).

    Attributes:
        cpus: the CPUs of the quota (`cgroup.available_cpus`).
        size: the processes of the pool this process shares the CPUs with,
            `None` for a process which shares them with none.
        busy: the processes of the pool which run a task (`working`, and a
            process `beside` it), as read for the share.
        threaded: the processes of the pool which run threads (`threads`),
            this process counted, as read for the share; 0 when no process
            is busy.
        cores: the cores this process may use for threads of its own, at
            least one.
    """

    cpus: int
    size: int | None
    busy: int
    threaded: int
    cores: int


def worker_share() -> Share:
    """Get the share of the CPUs of this process with the counts it is of.

    A worker of a pool shares the CPUs of the quota with the workers which
    run a task (`working`): one which runs no threads of its own takes one
    CPU, its python, and the ones which run threads (`threads`, this process
    counted) share the others, at least one each, so the threads of a busy
    pool are about the CPUs and the long experiment of a run takes the CPUs
    which the workers in python or out of tasks leave, at its next batch
    (sbmlsim#664). With no worker counted busy it has the `1/n` share of a
    pool of `n` processes. A process which runs a task beside a pool of its
    own (`beside`) counts among the workers and has a share as well; any
    other process has every CPU of the quota, a worker of no pool of
    `start_pool` one. Every counter is read once, and the share keeps the
    values it was computed from (sbmlsim#731).

    Returns:
        The share.
    """
    cpus = max(1, cgroup.available_cpus())
    if _POOL_SIZE is not None:
        size, busy_counter, threaded_counter = _POOL_SIZE, _BUSY, _THREADED
    elif _BESIDE is not None:
        size, busy_counter, threaded_counter = _BESIDE
    else:
        return Share(cpus, None, 0, 0, 1 if in_worker() else cpus)
    busy = _value(busy_counter)
    if busy <= 0:
        return Share(cpus, size, busy, 0, max(1, cpus // size))
    threaded = _value(threaded_counter) + (0 if _IN_THREADS else 1)
    single = max(0, busy - threaded)
    return Share(cpus, size, busy, threaded, max(1, (cpus - single) // threaded))


def worker_cores() -> int:
    """Get the cores this process may use for threads of its own.

    The cores of its share of the CPUs (`worker_share`). The threads of the
    batches of sbmlsim-core in a worker take them
    (`sbmlsim.simulator.scan_core.core_threads`).

    Returns:
        The number of cores, at least one.
    """
    return worker_share().cores


def png_threads() -> int | None:
    """Get the threads this process draws the PNG of a figure on.

    A process which runs a task beside a pool of its own (`beside`) draws it
    on its share of the CPUs (`worker_cores`), as its other threads; the
    renderer of sbmlsim-core would take every CPU, besides the workers of the
    pool. A worker of a pool draws it on `PNG_THREADS`, set as the variable
    `PNG_THREADS_VARIABLE` when it starts, and any other process on every CPU.

    Returns:
        The threads of `Chart.png` and `Chart.save`, `None` for the default
        of the renderer (the variable, else every CPU).
    """
    return worker_cores() if _BESIDE is not None else None


def shares_cpus() -> bool:
    """Check whether this process shares the CPUs with the workers of a pool.

    A worker of a pool does, and a process while it runs a task beside a
    pool of its own (`beside`): its threads take its share of the CPUs,
    `worker_cores`.
    """
    return _BESIDE is not None or in_worker()


@contextmanager
def _counted(counter: Synchronized[int] | None) -> Generator[None]:
    """Count this process in a shared counter while the context runs."""
    if counter is None:
        yield
        return
    with counter.get_lock():
        counter.value += 1
    try:
        yield
    finally:
        with counter.get_lock():
            counter.value -= 1


@contextmanager
def working() -> Generator[None]:
    """Count this worker among the workers of its pool which run a task.

    A task of a pool whose threads follow the CPUs the other workers leave
    (`worker_cores`) runs in it, e.g. an experiment of the runner; outside of
    a worker of `start_pool` it counts nothing.
    """
    with _counted(_BUSY):
        yield


@contextmanager
def threads() -> Generator[None]:
    """Count this process among the processes of its pool which run threads.

    The batches of sbmlsim-core run in it, whose threads share the CPUs which
    the busy processes of the pool in python leave (`worker_cores`); outside
    of a worker of `start_pool` and of `beside`, or within it already, it
    counts nothing.
    """
    global _IN_THREADS
    counter = _THREADED if _POOL_SIZE is not None else None
    if counter is None and _BESIDE is not None:
        counter = _BESIDE[2]
    if counter is None or _IN_THREADS:
        yield
        return
    with _counted(counter):
        _IN_THREADS = True
        try:
            yield
        finally:
            _IN_THREADS = False


@contextmanager
def beside(executor: ProcessPoolExecutor) -> Generator[None]:
    """Count this process among the workers of its pool which run a task.

    A process which runs a task while the workers of a pool it started run
    theirs, e.g. the experiment which a run of experiments keeps in its own
    process, shares the CPUs with them: its threads take its share
    (`worker_cores`), and the share of every worker counts it. Outside of a
    pool of `start_pool` of this process, or while it runs a task beside one
    already, it counts nothing.

    Args:
        executor: the pool, started by `start_pool`.
    """
    global _BESIDE
    pool = _COUNTERS.get(executor)
    if pool is None or _BESIDE is not None:
        yield
        return
    with _counted(pool[1]):
        _BESIDE = pool
        try:
            yield
        finally:
            _BESIDE = None


def check_workers(n_workers: int | None) -> None:
    """Check a number of workers.

    Args:
        n_workers: `None` or the number of processes.

    Raises:
        ValueError: if `n_workers` is less than 1.
    """
    if n_workers is not None and n_workers < 1:
        raise ValueError(f"The number of workers must be at least 1, not {n_workers}.")


def resolve_workers(n_workers: int | None, n_tasks: int) -> int:
    """Get the number of processes of a run.

    Args:
        n_workers: `1` runs serially in the calling process, a number is taken
            as given, `None` is the number of CPUs for `POOL_THRESHOLD` tasks
            or more and serial below, and serial in a worker process.
        n_tasks: the number of tasks of the run, e.g. the points of a scan.

    Returns:
        The number of processes, `1` for a serial run.

    Raises:
        ValueError: if `n_workers` is less than 1.
    """
    check_workers(n_workers)
    if n_workers is not None:
        return n_workers
    if in_worker() or n_tasks < POOL_THRESHOLD:
        return 1
    return max(1, cgroup.available_cpus())


#: the contexts of the pools by their start method, see `_context`
_WORKER_CONTEXTS: dict[str, BaseContext] = {}

if sys.platform != "win32":

    class _SigintBlocked(BaseProcess):
        """A worker process which starts with SIGINT blocked.

        A worker imports the main module and sbmlsim before its initializer
        ignores SIGINT, which takes seconds under `spawn`. Ctrl-C in that time
        would end it with a traceback and break the pool. The signal mask of
        the starting thread is inherited by the process through fork and
        exec, so SIGINT stays pending until `_initialize_worker` ignores it,
        which discards it.
        """

        @override
        def start(self) -> None:
            """Start the process with SIGINT blocked."""
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
            try:
                super().start()
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)

    class _SpawnWorker(_SigintBlocked, SpawnProcess):
        """A worker started by `spawn`, see `_SigintBlocked`."""

    class _ForkServerWorker(_SigintBlocked, ForkServerProcess):
        """A worker started by `forkserver`, see `_SigintBlocked`.

        The worker is forked by the forkserver and has its mask, i.e. the mask
        of the thread which started the forkserver, the first worker.
        """

    class _ForkWorker(_SigintBlocked, ForkProcess):
        """A worker started by `fork`, see `_SigintBlocked`."""

    class _SpawnContext(SpawnContext):
        """The context of a pool started by `spawn`."""

        Process = _SpawnWorker

    class _ForkServerContext(ForkServerContext):
        """The context of a pool started by `forkserver`."""

        Process = _ForkServerWorker

    class _ForkContext(ForkContext):
        """The context of a pool started by `fork`."""

        Process = _ForkWorker

    _WORKER_CONTEXTS.update(
        spawn=_SpawnContext(), forkserver=_ForkServerContext(), fork=_ForkContext()
    )


def _context(preload: Sequence[str]) -> BaseContext:
    """Get the context of a pool, the forkserver preloads the modules.

    The forkserver imports the modules once and the workers inherit them; the
    main module is never preloaded, so a worker imports it and a script without
    the guard is found, see the module. The last module it imports preloads
    the experiment classes of the others (`preload_experiments`). On POSIX the
    workers start with SIGINT blocked, see `_SigintBlocked`.
    """
    context = process_context()
    method = context.get_start_method()
    if method == "forkserver":
        context.set_forkserver_preload(
            [*sorted({*PRELOAD, *preload} - {PRELOAD_EXPERIMENTS}), PRELOAD_EXPERIMENTS]
        )
    return _WORKER_CONTEXTS.get(method, context)


def preload_experiments() -> list[str]:
    """Preload the experiment classes of the process, the forkserver after its imports.

    Calls `preload_in_forkserver` of every subclass of `SimulationExperiment`
    which the process imported, in the order of their names, so that the
    workers the forkserver forks inherit what they load, e.g. the model which
    pkpdsim equilibrates a condition on (1 to 2 s of every worker of a run
    of the HCTZ model of pkdb_models). A process which imported no
    experiment preloads nothing and imports none. An error of a class is
    logged, the others are preloaded and a worker loads what failed itself;
    the forkserver must not end, every pool of the process needs it.

    Returns:
        The names of the classes whose preload failed.
    """
    module = sys.modules.get("sbmlsim.experiment.experiment")
    if module is None:
        return []
    classes: dict[str, type[SimulationExperiment]] = {}
    pending: list[type[SimulationExperiment]] = [module.SimulationExperiment]
    while pending:
        for subclass in pending.pop().__subclasses__():
            name = f"{subclass.__module__}.{subclass.__qualname__}"
            if name not in classes:
                classes[name] = subclass
                pending.append(subclass)
    failed = []
    for name in sorted(classes):
        try:
            classes[name].preload_in_forkserver()
        except Exception:
            logger.warning("The preload of %s failed.", name, exc_info=True)
            failed.append(name)
    return failed


def _alive() -> int:
    """Probe of a worker, which answers when it started."""
    return os.getpid()


def _end_with_the_parent() -> None:
    """End the worker when the process which started its pool ends (#316).

    A worker waits for its next task on a queue which other workers keep
    open, so it does not notice a parent which was killed or crashed: it
    stayed alive, idle, with the memory of its models, and kept the
    forkserver and the resource tracker alive, which end with the last
    process which uses them. A thread of the worker waits for the sentinel of
    its parent, which every start method provides (the read end of a pipe
    whose write end the parent holds, a handle of the process on Windows),
    and ends the worker when it is ready, i.e. when the parent ended: an idle
    worker at once, a busy one when the call of roadrunner it is in returns,
    since roadrunner holds the GIL while it integrates (a long or stuck
    integration keeps the worker until it ends). Under `fork` every later
    worker and every child which the parent forks without exec inherit the
    write end: the workers still end one after the other, from the last
    one, but a child which the parent forked outside sbmlsim keeps them alive
    as long as it lives.
    """
    parent = multiprocessing.parent_process()
    if parent is None:
        return
    sentinel = parent.sentinel

    def watch() -> None:
        """Wait for the parent and end the worker."""
        wait([sentinel])
        os._exit(1)

    threading.Thread(target=watch, name="sbmlsim-parent", daemon=True).start()


def _initialize_worker(
    initializer: Callable[..., object] | None = None,
    initargs: tuple[Any, ...] = (),
    pool_size: int | None = None,
    busy: Synchronized[int] | None = None,
    threaded: Synchronized[int] | None = None,
) -> None:
    """Initialize a worker: it ends with its parent, and SIGINT is ignored.

    The worker draws the PNG of a figure on `PNG_THREADS` threads, set as
    `PNG_THREADS_VARIABLE` before it starts a thread of its own, since the
    workers of the pool draw their figures side by side.

    The initializer of the caller of `start_pool` runs after it, with its
    arguments. The worker keeps the size of its pool and the counters of its
    workers which run a task and threads, see `worker_cores`.

    A worker ends when the process which started its pool ends, also when it
    was killed, see `_end_with_the_parent`.

    A terminal sends Ctrl-C to every process of the job: a worker which waits
    for a task would die with a traceback and break the pool. The parent
    handles it and stops a pool whose run it interrupts, see `stop`. On POSIX
    the worker started with SIGINT blocked, see `_SigintBlocked`: ignoring it
    discards a SIGINT which arrived since, and it is unblocked again.

    SIGTERM is unblocked as well. A worker of `forkserver` has the mask of the
    thread which started the forkserver, and a thread which blocks SIGTERM -
    a thread of a library, or of a test runner, which started the first pool -
    would give every worker of the process SIGTERM blocked: a pool which broke
    terminates its workers with it and waits for them, and waited forever for
    a worker which never received it.
    """
    global _POOL_SIZE, _BUSY, _THREADED
    _POOL_SIZE = pool_size
    _BUSY = busy
    _THREADED = threaded
    os.environ[PNG_THREADS_VARIABLE] = str(PNG_THREADS)
    _end_with_the_parent()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if sys.platform != "win32":
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT, signal.SIGTERM})
    if initializer is not None:
        initializer(*initargs)


def start_pool(
    n_workers: int,
    preload: Sequence[str] = (),
    initializer: Callable[..., object] | None = None,
    initargs: tuple[Any, ...] = (),
) -> ProcessPoolExecutor:
    """Start a pool whose workers answer, see `pool` for one which is kept.

    The workers ignore SIGINT, Ctrl-C interrupts the parent only, see the
    module.

    Args:
        n_workers: the number of worker processes.
        preload: modules the forkserver imports once for all workers; it
            takes effect only when the forkserver starts for the first time in
            this process.
        initializer: a module level function every worker calls when it
            starts, e.g. to keep a queue to the parent, which a worker can
            only receive when it starts (a queue cannot be sent with a task).
        initargs: the arguments of the initializer.

    Returns:
        The pool, the caller stops it with `stop`.

    Raises:
        RuntimeError: in a worker process (no nested pools), or if the
            workers die while they start or do not start within
            `WORKER_STARTUP_TIMEOUT`; both are what a script without the
            guard does, see `GUARD_MESSAGE`.
    """
    if in_worker():
        raise RuntimeError(
            "A pool was started inside a worker process; run the inner part "
            "serially (n_workers=1)."
        )
    context = _context(preload)
    # the workers which run a task and threads, see `working` and `threads`
    busy, threaded = context.Value("i", 0), context.Value("i", 0)
    executor = ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=context,
        initializer=_initialize_worker,
        initargs=(initializer, initargs, n_workers, busy, threaded),
    )
    _COUNTERS[executor] = (n_workers, busy, threaded)
    logger.debug("Starting a pool of %s workers", n_workers)
    try:
        # a pool spawns a worker per task submitted while none is idle, so a
        # probe per worker starts every worker now and they start together:
        # one probe would start one worker and the others only with the
        # tasks, after the first had run the initializer, e.g. received the
        # queue of the progress of a run of experiments. The first answer shows
        # that the workers start.
        probes = [executor.submit(_alive) for _ in range(n_workers)]
        next(as_completed(probes, timeout=WORKER_STARTUP_TIMEOUT)).result()
    except BrokenProcessPool as err:
        stop(executor)
        raise RuntimeError(
            f"The workers died while they started. {GUARD_MESSAGE}"
        ) from err
    except TimeoutError as err:
        stop(executor)
        raise RuntimeError(
            f"No worker started within {WORKER_STARTUP_TIMEOUT:.0f} s. {GUARD_MESSAGE}"
        ) from err
    except BaseException:
        # e.g. Ctrl-C while the workers start: nobody else can stop the pool
        stop(executor)
        raise
    return executor


class PendingPool:
    """A pool which starts in a thread of its own while its caller goes on.

    The start of a pool waits for its workers: the forkserver imports the
    modules of the workers (`preload`, about 2 s for the experiments of a
    model of pkdb_models) and the first worker answers. A caller which has
    other work before it needs the pool, e.g. a run of experiments which
    initializes them, starts it with `start_pool_soon` and takes it with
    `take` when it needs it, so the workers start meanwhile.

    The thread only starts processes: under `fork` it would fork a process
    which runs another thread, so `start_pool_soon` refuses that start
    method. The caller stops a pool it did not take with `stop`.
    """

    def __init__(
        self,
        n_workers: int,
        start: Callable[[], ProcessPoolExecutor],
        then: Callable[[ProcessPoolExecutor], object] | None = None,
    ) -> None:
        """Start the pool in a thread.

        Args:
            n_workers: the number of worker processes.
            start: starts the pool, e.g. `start_pool` with its arguments.
            then: called with the pool in the thread once it started, e.g. to
                submit the first tasks.
        """
        self.n_workers: int = n_workers
        self._executor: ProcessPoolExecutor | None = None
        self._error: BaseException | None = None

        def run() -> None:
            """Start the pool, keep it or the error of its start."""
            try:
                self._executor = start()
                if then is not None:
                    then(self._executor)
            except BaseException as err:  # the caller raises it
                self._error = err

        self._thread = threading.Thread(target=run, name="sbmlsim-pool-start")
        self._thread.start()

    def take(self) -> ProcessPoolExecutor:
        """Wait for the pool to start and take it: the caller stops it from now on.

        Raises:
            RuntimeError: if the workers do not start (see `start_pool`), or
                the pool was taken or stopped already.
        """
        self._thread.join()
        executor, self._executor = self._executor, None
        if self._error is not None:
            if executor is not None:
                stop(executor)
            raise self._error
        if executor is None:
            raise RuntimeError("The pool was taken or stopped already.")
        return executor

    def stop(self) -> None:
        """Wait for the start of the pool and stop it, see `stop`."""
        self._thread.join()
        if self._executor is not None:
            stop(self._executor)
            self._executor = None


def start_pool_soon(
    n_workers: int,
    preload: Sequence[str] = (),
    initializer: Callable[..., object] | None = None,
    initargs: tuple[Any, ...] = (),
    then: Callable[[ProcessPoolExecutor], object] | None = None,
) -> PendingPool | None:
    """Start a pool in the background, see `PendingPool` and `start_pool`.

    Args:
        n_workers: the number of worker processes.
        preload: modules the forkserver imports once for all workers.
        initializer: a module level function every worker calls when it
            starts.
        initargs: the arguments of the initializer.
        then: called with the pool once it started, in the thread which
            started it, e.g. to submit the first tasks.

    Returns:
        The pool which starts, `None` in a worker or under the start method
        `fork`, which does not fork a process which runs threads: the caller
        starts its pool with `start_pool` when it needs it.
    """
    if in_worker() or process_context().get_start_method() == "fork":
        return None
    return PendingPool(
        n_workers,
        lambda: start_pool(
            n_workers, preload=preload, initializer=initializer, initargs=initargs
        ),
        then=then,
    )


def _dead(executor: ProcessPoolExecutor) -> bool:
    """Check whether a pool broke or was shut down and takes no more tasks.

    Reads attributes of the executor which the standard library does not
    document; they are read directly, so a python which renames them fails
    here and not by handing out a dead pool.
    """
    return bool(executor._broken or executor._shutdown_thread)


def pool(n_workers: int) -> ProcessPoolExecutor:
    """Get the pool of the process with a number of workers.

    The pool is kept, so the workers start once per process; a pool which
    broke, e.g. because a worker died, is replaced. Every pool is stopped when
    the process ends, see `shutdown`.

    Args:
        n_workers: the number of worker processes.

    Returns:
        The pool.

    Raises:
        RuntimeError: see `start_pool`.
    """
    executor = _POOLS.get(n_workers)
    if executor is not None and not _dead(executor):
        return executor
    if executor is not None:
        logger.debug("Replacing the pool of %s workers", n_workers)
        stop(executor)
    executor = start_pool(n_workers)
    _POOLS[n_workers] = executor
    return executor


def stop(executor: ProcessPoolExecutor) -> None:
    """Stop a pool: the pending tasks are cancelled and the workers end.

    The workers are terminated, so a pool whose workers still run, e.g. after
    Ctrl-C or a timeout, stops at once. A kept pool is dropped, the next
    `pool` starts a new one.

    The thread of the pool which manages its workers is the only one which
    waits for them to end, and `stop` waits for that thread: when it returns,
    the workers have ended and the pool knows it. A second thread which
    waited for a worker would race with it under the start method `spawn` on
    POSIX: the one which loses finds no process to wait for, and the worker
    looks alive for a moment after it ended.
    """
    _COUNTERS.pop(executor, None)
    for n_workers, kept in list(_POOLS.items()):
        if kept is executor:
            del _POOLS[n_workers]
    logger.debug("Stopping a pool")
    processes = list((executor._processes or {}).values())
    # typeshed declares the thread as the object which wakes it up
    manager = cast(threading.Thread | None, executor._executor_manager_thread)
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        # a worker which ended already is not signalled again
        process.terminate()
    if manager is not None:
        manager.join(timeout=STOP_TIMEOUT)
        if manager.is_alive():
            logger.warning(
                "The workers of a pool did not end within %s s.", STOP_TIMEOUT
            )


def shutdown() -> None:
    """Stop every kept pool of the process."""
    for executor in list(_POOLS.values()):
        stop(executor)


atexit.register(shutdown)


def worker_cache[T](key: Hashable, factory: Callable[[], T]) -> T:
    """Get an object of the worker process, built once per key.

    The newest `WORKER_CACHE_SIZE` objects are kept.

    Args:
        key: identifies the object, e.g. a model with the settings of its
            integrator.
        factory: builds the object when the key is new.

    Returns:
        The object of the key.
    """
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return cast(T, _CACHE[key])
    value = factory()
    _CACHE[key] = value
    while len(_CACHE) > WORKER_CACHE_SIZE:
        _CACHE.popitem(last=False)
    return value
