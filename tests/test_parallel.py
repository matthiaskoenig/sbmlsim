"""The pools of sbmlsim."""

import json
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, ClassVar, override

import pytest

from sbmlsim import cgroup, parallel
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.parallel import process_context

REPO = Path(__file__).parents[1]


@pytest.mark.skipif(sys.platform == "win32", reason="windows has no forkserver")
def test_process_context_takes_the_default_of_the_platform(
    start_methods: Callable[[str | None, str], None],
) -> None:
    """The default `forkserver` of linux is used."""
    start_methods(None, "forkserver")
    assert process_context().get_start_method() == "forkserver"


@pytest.mark.skipif(sys.platform == "win32", reason="windows has no fork")
def test_process_context_keeps_the_start_method_of_the_user(
    start_methods: Callable[[str | None, str], None],
) -> None:
    """A start method set with `multiprocessing.set_start_method` is used."""
    start_methods("fork", "forkserver")
    assert process_context().get_start_method() == "fork"
    start_methods("spawn", "forkserver")
    assert process_context().get_start_method() == "spawn"


def test_process_context_keeps_another_default(
    start_methods: Callable[[str | None, str], None],
) -> None:
    """The default `spawn` of macos and windows is used."""
    start_methods(None, "spawn")
    assert process_context().get_start_method() == "spawn"


def test_process_context_does_not_fix_the_start_method() -> None:
    """The start method of the process stays unset, so it is not read as a choice.

    A start method which is set cannot be told from one the user chose.
    """
    code = (
        "import multiprocessing\n"
        "from sbmlsim.parallel import process_context\n"
        "method = process_context().get_start_method()\n"
        "print(method, multiprocessing.get_start_method(allow_none=True))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    method, fixed = out.stdout.split()
    assert method != "fork"
    assert fixed == "None"


def test_pools_of_the_process_context_do_not_fork_a_process_with_threads() -> None:
    """The workers of a pool are not forked from a process which runs threads.

    A second pool is created after the first one has started its workers, the
    fixture `_no_fork_of_threads` of the tests fails the test if one of them
    forks.
    """
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        for _ in range(2):
            context = process_context()
            assert context.get_start_method() != "fork"
            with context.Pool(processes=2) as pool:
                assert pool.map(abs, [-1, -2, -3]) == [1, 2, 3]
    finally:
        stop.set()
        thread.join()


def test_one_worker_is_serial() -> None:
    assert parallel.resolve_workers(1, 10_000) == 1


def test_a_number_of_workers_is_taken_as_given() -> None:
    assert parallel.resolve_workers(3, 2) == 3


def test_less_than_one_worker_is_an_error() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        parallel.resolve_workers(0, 10)
    with pytest.raises(ValueError, match="at least 1"):
        parallel.check_workers(0)
    parallel.check_workers(None)
    parallel.check_workers(1)


def test_none_is_serial_below_the_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cgroup, "available_cpus", lambda: 8)
    assert parallel.resolve_workers(None, parallel.POOL_THRESHOLD - 1) == 1
    assert parallel.resolve_workers(None, parallel.POOL_THRESHOLD) == 8
    assert parallel.resolve_workers(None, 10**6) == 8


def test_none_is_serial_in_a_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    assert parallel.in_worker()
    assert parallel.resolve_workers(None, 10**6) == 1


def test_a_worker_starts_no_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    with pytest.raises(RuntimeError, match="inside a worker"):
        parallel.start_pool(2)


def test_the_pool_is_kept_per_size() -> None:
    first = parallel.pool(2)
    assert parallel.pool(2) is first
    assert first.submit(os.getpid).result() != os.getpid()


def test_a_stopped_pool_is_replaced() -> None:
    first = parallel.pool(2)
    parallel.stop(first)
    second = parallel.pool(2)
    assert second is not first
    assert second.submit(os.getpid).result() != os.getpid()


def test_the_pool_alone_waits_for_its_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    """`stop` leaves the waiting for the workers to the thread of the pool.

    Two threads which wait for one process race under the start method
    `spawn` on POSIX: the one which loses finds no process and a worker which
    ended looks alive for a moment. `stop` waits for the thread of the pool,
    so the workers have ended when it returns, under every start method.
    """
    executor = parallel.start_pool(2)
    processes = list((executor._processes or {}).values())
    caller = threading.current_thread()
    waits: list[str] = []
    for name in ("join", "is_alive"):
        original = getattr(multiprocessing.process.BaseProcess, name)

        def recording(
            self: Any,
            *args: Any,
            _original: Any = original,
            _name: str = name,
            **kwargs: Any,
        ) -> Any:
            if threading.current_thread() is caller and self in processes:
                waits.append(_name)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(multiprocessing.process.BaseProcess, name, recording)
    parallel.stop(executor)
    monkeypatch.undo()
    assert processes
    assert waits == []
    assert all(process.exitcode is not None for process in processes)


def _start_together(barrier: Any) -> None:
    """Start a worker once every worker of its pool runs the initializer.

    The initializer of a fit initializes its problem, which takes a while; the
    barrier stands for it and holds the first worker until the others run
    their initializers as well, as long as the workers may take to start.
    """
    barrier.wait(timeout=parallel.WORKER_STARTUP_TIMEOUT)


def test_the_workers_of_a_pool_start_together() -> None:
    """Every worker starts with the pool, not the first alone before the others.

    A pool spawns a worker per task which finds none idle, and a start which
    waited for one probe started one worker, whose initializer ran before the
    others were spawned by the first tasks. The initializers meet at a
    barrier, which only workers that start together pass: a worker spawned by
    the tasks after the first had answered would never meet it. The check
    holds however loaded the machine is, where a bound of the time the tasks
    take to spread over the workers failed next to other work.
    """
    barrier = process_context().Barrier(3)
    executor = parallel.start_pool(3, initializer=_start_together, initargs=(barrier,))
    try:
        assert len(executor._processes or {}) == 3
        assert not barrier.broken
    finally:
        parallel.stop(executor)


def test_shutdown_stops_every_pool() -> None:
    parallel.pool(2)
    parallel.shutdown()
    assert parallel._POOLS == {}


def test_the_cache_builds_an_object_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel, "_CACHE", OrderedDict())
    built: list[int] = []

    def factory() -> int:
        built.append(1)
        return len(built)

    assert parallel.worker_cache(("test", "once"), factory) == 1
    assert parallel.worker_cache(("test", "once"), factory) == 1
    assert built == [1]


def test_the_cache_keeps_the_newest_objects(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel, "WORKER_CACHE_SIZE", 2)
    monkeypatch.setattr(parallel, "_CACHE", OrderedDict())
    for k in range(3):
        parallel.worker_cache(("test", k), lambda k=k: k)
    assert list(parallel._CACHE) == [("test", 1), ("test", 2)]


@pytest.mark.skipif(sys.platform == "win32", reason="windows has no forkserver")
def test_the_forkserver_preloads_the_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    context = multiprocessing.get_context("forkserver")
    preloaded: list[list[str]] = []
    monkeypatch.setattr(parallel, "process_context", lambda: context)
    monkeypatch.setattr(context, "set_forkserver_preload", preloaded.append)

    assert parallel._context(["examples.demo.demo"]).get_start_method() == "forkserver"
    assert preloaded == [
        [
            *sorted({*parallel.PRELOAD, "examples.demo.demo"}),
            parallel.PRELOAD_EXPERIMENTS,
        ]
    ]


class _Preloaded(SimulationExperiment):
    """An experiment which records its preload."""

    calls: ClassVar[list[str]] = []

    @classmethod
    @override
    def preload_in_forkserver(cls) -> None:
        cls.calls.append(cls.__name__)


class _PreloadedChild(_Preloaded):
    """A subclass of an experiment which records its preload."""


class _PreloadFails(SimulationExperiment):
    """An experiment whose preload fails."""

    @classmethod
    @override
    def preload_in_forkserver(cls) -> None:
        raise RuntimeError("no model")


def test_every_experiment_class_is_preloaded_and_a_failure_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(_Preloaded, "calls", [])

    failed = parallel.preload_experiments()

    assert failed == [f"{__name__}._PreloadFails"]
    assert _Preloaded.calls == ["_Preloaded", "_PreloadedChild"]
    assert f"The preload of {__name__}._PreloadFails failed." in caplog.text


def test_a_process_without_experiments_preloads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "sbmlsim.experiment.experiment")
    monkeypatch.setattr(_Preloaded, "calls", [])

    assert parallel.preload_experiments() == []
    assert _Preloaded.calls == []


@pytest.mark.skipif(sys.platform == "win32", reason="windows has no forkserver")
def test_the_workers_inherit_what_the_forkserver_preloaded(tmp_path: Path) -> None:
    """The forkserver preloads the experiment once, every worker has it."""
    (tmp_path / "preloaded_experiment.py").write_text(
        "import os\n"
        "from sbmlsim.experiment import SimulationExperiment\n\n"
        "LOADED_BY: list[int] = []\n\n"
        "class Loading(SimulationExperiment):\n"
        "    @classmethod\n"
        "    def preload_in_forkserver(cls):\n"
        "        LOADED_BY.append(os.getpid())\n\n"
        "def loaded_by():\n"
        "    return LOADED_BY, os.getpid()\n",
        encoding="utf-8",
    )
    script = tmp_path / "run.py"
    script.write_text(
        "import json, multiprocessing, os, sys\n"
        "from sbmlsim import parallel\n"
        "import preloaded_experiment\n\n"
        'if __name__ == "__main__":\n'
        '    multiprocessing.set_start_method("forkserver")\n'
        '    executor = parallel.start_pool(2, preload=["preloaded_experiment"])\n'
        "    answers = [\n"
        "        executor.submit(preloaded_experiment.loaded_by).result()\n"
        "        for _ in range(4)\n"
        "    ]\n"
        "    parallel.stop(executor)\n"
        "    json.dump(\n"
        "        {'parent': os.getpid(), 'here': preloaded_experiment.LOADED_BY,\n"
        "         'answers': answers}, sys.stdout\n"
        "    )\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{REPO / 'src'}"},
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)

    # the parent never preloads, the forkserver once for all workers
    assert out["here"] == []
    forkservers = {pid for loaded, _ in out["answers"] for pid in loaded}
    workers = {worker for _, worker in out["answers"]}
    assert all(len(loaded) == 1 for loaded, _ in out["answers"])
    assert len(forkservers) == 1
    assert forkservers.isdisjoint({out["parent"], *workers})


def test_another_start_method_is_used_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    context = multiprocessing.get_context("spawn")
    monkeypatch.setattr(parallel, "process_context", lambda: context)
    monkeypatch.setattr(
        context,
        "set_forkserver_preload",
        lambda modules: pytest.fail("only the forkserver preloads"),
    )
    assert parallel._context(["examples.demo.demo"]).get_start_method() == "spawn"


@pytest.mark.skipif(sys.platform == "win32", reason="windows has no forkserver")
def test_a_script_without_the_guard_is_reported(tmp_path: Path) -> None:
    """The workers import the script again and die, the parent names the guard."""
    script = tmp_path / "unguarded.py"
    script.write_text(
        "from sbmlsim import parallel\n\nparallel.pool(2)\n", encoding="utf-8"
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
    )
    assert result.returncode != 0
    assert 'if __name__ == "__main__":' in result.stderr


def test_a_pool_which_broke_is_replaced() -> None:
    first = parallel.pool(2)
    with pytest.raises(BrokenProcessPool):
        first.submit(os._exit, 1).result()
    second = parallel.pool(2)
    assert second is not first
    assert second.submit(os.getpid).result() != os.getpid()


def test_a_pool_which_was_shut_down_is_replaced() -> None:
    with parallel.pool(2) as first:
        pass
    second = parallel.pool(2)
    assert second is not first
    assert second.submit(os.getpid).result() != os.getpid()


def test_an_interrupted_start_stops_the_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[ProcessPoolExecutor] = []
    stopped: list[ProcessPoolExecutor] = []
    processes: list[Any] = []
    real_stop = parallel.stop

    def stop(executor: ProcessPoolExecutor) -> None:
        stopped.append(executor)
        processes.extend((executor._processes or {}).values())
        real_stop(executor)

    def interrupted(self: Future, timeout: float | None = None) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(parallel, "stop", stop)
    monkeypatch.setattr(Future, "result", interrupted)

    class Recording(ProcessPoolExecutor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            started.append(self)

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", Recording)
    with pytest.raises(KeyboardInterrupt):
        parallel.start_pool(2)
    assert stopped == started and len(started) == 1
    assert parallel._POOLS == {}
    assert processes
    assert not any(p.is_alive() for p in processes)


def _png_threads() -> str | None:
    return os.environ.get(parallel.PNG_THREADS_VARIABLE)


def test_a_worker_draws_a_png_on_one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """The workers of a pool draw their figures side by side, each on one thread."""
    monkeypatch.delenv(parallel.PNG_THREADS_VARIABLE, raising=False)
    assert parallel.pool(1).submit(_png_threads).result() == "1"
    executor = parallel.start_pool(2)
    try:
        assert [executor.submit(_png_threads).result() for _ in range(2)] == ["1", "1"]
    finally:
        parallel.stop(executor)
    # a serial run draws on every CPU of the process
    assert _png_threads() is None


def _interrupt_handler() -> object:
    return signal.getsignal(signal.SIGINT)


def test_a_worker_leaves_ctrl_c_to_the_parent() -> None:
    """A worker ignores SIGINT, which a terminal sends to every process of the job."""
    assert parallel.pool(1).submit(_interrupt_handler).result() == signal.SIG_IGN
    executor = parallel.start_pool(1)
    try:
        assert executor.submit(_interrupt_handler).result() == signal.SIG_IGN
    finally:
        parallel.stop(executor)
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def _sigint_blocked() -> bool:
    return signal.SIGINT in signal.pthread_sigmask(signal.SIG_BLOCK, set())


@pytest.mark.skipif(sys.platform == "win32", reason="a signal mask of POSIX")
def test_a_worker_runs_its_tasks_with_sigint_unblocked() -> None:
    """A worker starts with SIGINT blocked and unblocks it once it ignores it."""
    assert parallel.pool(1).submit(_sigint_blocked).result() is False
    assert not _sigint_blocked()


#: a script which starts its first pool from a thread which blocks SIGTERM
SIGTERM_SCRIPT = """
import signal
import sys

from sbmlsim import parallel


def blocked():
    return signal.SIGTERM in signal.pthread_sigmask(signal.SIG_BLOCK, set())


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.set_start_method(sys.argv[1])
    # the forkserver, and every worker it forks, takes the mask of this thread
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    executor = parallel.start_pool(1)
    try:
        print(executor.submit(blocked).result())
    finally:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        parallel.stop(executor)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="a signal mask of POSIX")
@pytest.mark.parametrize("method", ["forkserver", "spawn"])
def test_a_worker_takes_sigterm_whatever_the_thread_which_started_it_blocks(
    tmp_path: Path, method: str
) -> None:
    """A pool which broke terminates its workers and waits for them to end."""
    script = tmp_path / "blocked.py"
    script.write_text(SIGTERM_SCRIPT, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script), method],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert done.stdout.strip() == "False"


#: a script whose workers import it slowly and get Ctrl-C meanwhile
STARTING_SCRIPT = """
import multiprocessing
import os
import sys
import time

from sbmlsim import parallel

if __name__ == "__mp_main__":
    # a worker imports the main module before its initializer runs
    time.sleep(2.0)


def main():
    multiprocessing.set_start_method(sys.argv[1])
    executor = parallel.pool(3)
    # the first worker answers while the two others start
    for future in [executor.submit(os.getpid) for _ in range(3)]:
        future.result()
    try:
        print("READY", flush=True)
        time.sleep(60)
    except KeyboardInterrupt:
        print("INTERRUPTED", flush=True)
    assert parallel.pool(3) is executor
    list(executor.map(time.sleep, [0.2] * 12))
    processes = list(executor._processes.values())
    assert len(processes) == 3 and all(p.is_alive() for p in processes)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
"""


@pytest.mark.skipif(sys.platform == "win32", reason="a terminal of POSIX")
@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_ctrl_c_while_the_workers_start(method: str, tmp_path: Path) -> None:
    """Ctrl-C reaches a worker which still imports the main module, before it ignores SIGINT.

    `spawn` and `forkserver` start the workers of a pool when it gets its
    first tasks; on a slow machine a worker still starts while the pool waits
    for the next run. Such a worker must neither print a traceback nor die.
    """
    script = tmp_path / "starting.py"
    script.write_text(STARTING_SCRIPT, encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, str(script), method],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "READY"
        os.killpg(process.pid, signal.SIGINT)
        stdout, stderr = process.communicate(timeout=120)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
    assert stderr == ""
    assert stdout.split() == ["INTERRUPTED", "DONE"]
    assert process.returncode == 0


#: a script which starts a pool of two workers, writes the processes of the
#: pool into a file and kills itself with a signal, see
#: `test_the_processes_of_a_pool_end_with_its_main_process`
DYING_SCRIPT = """
import json
import multiprocessing
import multiprocessing.forkserver
import multiprocessing.resource_tracker
import os
import resource
import signal
import sys
import time

from sbmlsim import parallel

if __name__ == "__main__":
    method, name, path = sys.argv[1:4]
    multiprocessing.set_start_method(method)
    executor = parallel.pool(2)
    # two tasks at once start the second worker
    for future in [executor.submit(time.sleep, 0.5) for _ in range(2)]:
        future.result()
    pids = sorted(p.pid for p in executor._processes.values())
    for pid in (
        multiprocessing.forkserver._forkserver._forkserver_pid,
        multiprocessing.resource_tracker._resource_tracker._pid,
    ):
        if pid is not None:
            pids.append(pid)
    with open(path, "w") as f:
        json.dump(pids, f)
    # no core dump of the abort
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.kill(os.getpid(), getattr(signal, name))
    time.sleep(60)
"""


def _running(pid: int) -> bool:
    """Check whether a process runs; a zombie, which has ended, does not."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if not stat.parent.exists():
        return True
    try:
        return stat.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _start_time(pid: int) -> str | None:
    """Get the start time of a process on linux, which tells a reused pid apart."""
    try:
        return (
            Path(f"/proc/{pid}/stat")
            .read_text(encoding="utf-8")
            .rsplit(")", 1)[1]
            .split()[19]
        )
    except OSError, IndexError:
        return None


@pytest.mark.skipif(sys.platform == "win32", reason="the signals of POSIX")
@pytest.mark.parametrize("method", ["fork", "forkserver", "spawn"])
@pytest.mark.parametrize("name", ["SIGKILL", "SIGABRT"])
def test_the_processes_of_a_pool_end_with_its_main_process(
    method: str, name: str, tmp_path: Path
) -> None:
    """The workers, the forkserver and the resource tracker end when the main process dies (#316).

    A killed or crashed main process left them alive and idle, reparented to
    init, with the memory of the models of the workers. The workers watch
    the main process, the forkserver and the resource tracker end when the
    last process which uses them ended. Whatever is left after 30 s is killed.
    Under `fork` a later worker inherits the pipes of the earlier ones, they
    end one after the other from the last one.
    """
    script = tmp_path / "dying.py"
    script.write_text(DYING_SCRIPT, encoding="utf-8")
    path = tmp_path / "pids.json"
    with (tmp_path / "output.txt").open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [sys.executable, str(script), method, name, str(path)],
            stdout=output,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        )
        try:
            process.wait(timeout=300)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    output = (tmp_path / "output.txt").read_text(encoding="utf-8")
    assert path.exists(), output
    pids = json.loads(path.read_text(encoding="utf-8"))
    started = {pid: _start_time(pid) for pid in pids}
    try:
        left = pids
        deadline = time.monotonic() + 30.0
        while left and time.monotonic() < deadline:
            time.sleep(0.1)
            left = [pid for pid in pids if _running(pid)]
    finally:
        for pid in pids:
            # a pid which another process reused is not killed
            if _running(pid) and _start_time(pid) == started[pid]:
                os.kill(pid, signal.SIGKILL)
    assert process.returncode == -getattr(signal, name), output
    # the two workers, the resource tracker and under forkserver the forkserver;
    # a pool started by fork needs no tracker
    assert len(pids) >= (2 if method == "fork" else 3)
    assert left == [], output


def _square(x: int) -> int:
    return x * x


def test_a_pool_started_soon_is_taken_once_it_started() -> None:
    """The caller goes on while the workers start and takes the pool after.

    The tasks submitted when it started, e.g. the warm-up of a run of
    experiments, run before the ones of the caller.
    """
    submitted: list[Future[int]] = []
    pending = parallel.start_pool_soon(
        2, then=lambda executor: submitted.append(executor.submit(_square, 3))
    )
    assert pending is not None
    assert pending.n_workers == 2
    executor = pending.take()
    try:
        assert submitted[0].result(timeout=60) == 9
        assert list(executor.map(_square, [1, 2])) == [1, 4]
        assert executor in parallel._COUNTERS
        with pytest.raises(RuntimeError, match="taken or stopped"):
            pending.take()
        # a pool which was taken is the caller's to stop
        pending.stop()
        assert executor.submit(_square, 4).result(timeout=60) == 16
    finally:
        parallel.stop(executor)


def test_a_pool_started_soon_which_is_not_taken_is_stopped() -> None:
    pending = parallel.start_pool_soon(2)
    assert pending is not None
    pending.stop()
    with pytest.raises(RuntimeError, match="taken or stopped"):
        pending.take()


def test_the_error_of_a_pool_started_soon_is_raised_when_it_is_taken() -> None:
    def broken() -> ProcessPoolExecutor:
        raise RuntimeError("The workers died while they started.")

    pending = parallel.PendingPool(2, broken)
    with pytest.raises(RuntimeError, match="died while they started"):
        pending.take()
    pending.stop()


def test_no_pool_is_started_soon_in_a_worker_or_under_fork(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thread which starts processes must not run while the process forks."""
    monkeypatch.setattr(parallel, "in_worker", lambda: True)
    assert parallel.start_pool_soon(2) is None
    monkeypatch.setattr(parallel, "in_worker", lambda: False)
    if "fork" in multiprocessing.get_all_start_methods():
        context = multiprocessing.get_context("fork")
        monkeypatch.setattr(parallel, "process_context", lambda: context)
        assert parallel.start_pool_soon(2) is None


def test_a_process_beside_its_pool_draws_a_png_on_its_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The experiment a run keeps in its process draws its PNGs on its share of the CPUs.

    The renderer drew them on every CPU, besides the workers of the pool.
    """
    monkeypatch.setattr(parallel.cgroup, "available_cpus", lambda: 8)
    assert parallel.png_threads() is None
    executor = parallel.start_pool(3)
    try:
        with parallel.beside(executor):
            # idle workers leave the CPUs to the process beside them
            assert parallel.png_threads() == parallel.worker_cores() == 8
            # three workers in python take one CPU each
            busy = parallel._COUNTERS[executor][1]
            with busy.get_lock():
                busy.value += 3
            try:
                assert parallel.png_threads() == 5
            finally:
                with busy.get_lock():
                    busy.value -= 3
        assert parallel.png_threads() is None
    finally:
        parallel.stop(executor)
