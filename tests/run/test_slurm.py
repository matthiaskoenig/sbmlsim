"""The Slurm executor of the run layer, on the fake Slurm of `fake_slurm/`."""

import json
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from sbmlsim import run
from sbmlsim.run import ConfigurationError, Kind, OutInUse, PlanMismatch, cli
from sbmlsim.run.slurm import (
    JOB_OVERHEAD,
    NEVER_STARTED,
    SlurmExecutor,
    SlurmRunFailed,
    _merge_cpus,
    _warn_held,
    check_versions,
    cpu_seconds,
    fit_job,
    job_time,
    partition_cpus,
    resume,
    sacct_seconds,
    status,
    submit,
    submit_command,
    wait,
)
from sbmlsim.run.slurm_settings import SlurmSettings
from tests.run import kinds_dummy

DUMMY = "tests.run.kinds_dummy:DUMMY"
PROJECT = "examples.hctz_fitting.project:PROJECT"
FAKE = Path(__file__).parent / "fake_slurm"
SETTINGS = SlurmSettings(poll_seconds=0.01, partition="part")

#: the dummy kind as a kind which runs whole, on the workers of its run
WHOLE = Kind(
    name="dummy_whole",
    spec=kinds_dummy.DummySpec,
    run=kinds_dummy.run,
    plan=kinds_dummy.plan,
)

#: a fit of three repeats which stop after a few steps, profiling two parameters
FIT: dict[str, Any] = {
    "project": PROJECT,
    "subset": "IV",
    "repeats": 3,
    "seed": 1,
    "optimizer": {"max_nfev": 3},
    "identifiability": True,
    "profile": {
        "pids": ["GU__HCTZABS_k", "KI__HCTZEX_k"],
        "max_points": 2,
        "optimizer": {"max_nfev": 2},
    },
}


@pytest.fixture
def slurm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put the fake Slurm on the path; return the file of its state."""
    if sys.platform == "win32":
        pytest.skip("Slurm runs on posix, its fake is a set of scripts with a shebang")
    db = tmp_path / "slurm-db.json"
    monkeypatch.setenv("PATH", f"{FAKE}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SLURM_DB", str(db))
    # the jobs import the kinds of the tests from any working directory
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parents[2]))
    for name in list(os.environ):
        if name.startswith("SIMRUN_"):
            monkeypatch.delenv(name)
    return db


def _calls(db: Path) -> list[dict[str, Any]]:
    return json.loads(db.read_text(encoding="utf-8"))["calls"] if db.exists() else []


def _option(call: dict[str, Any], name: str) -> str | None:
    for arg in call["args"]:
        if arg.startswith(f"--{name}="):
            return arg.split("=", 1)[1]
    return None


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_split_kind_runs_as_an_array_and_a_merge(slurm: Path, tmp_path: Path) -> None:
    submission = submit(DUMMY, {"n": 5, "seed": 2}, tmp_path / "out", SETTINGS)
    summary = wait(submission, SETTINGS)

    units, merge = _calls(slurm)
    n_units = run.count_units(DUMMY, run.plan(DUMMY, {"n": 5, "seed": 2}))
    assert _option(units, "array") == f"0-{n_units - 1}"
    assert _option(units, "cpus-per-task") == "1"
    assert _option(units, "partition") == "part"
    assert _option(merge, "dependency") == f"afterok:{submission.jobs['units']}"
    assert _option(merge, "kill-on-invalid-dep") == "yes"
    assert submission.final == submission.jobs["merge"]

    whole = run.execute(DUMMY, {"n": 5, "seed": 2}, tmp_path / "whole")
    assert summary["total"] == whole["total"]
    assert _json(tmp_path / "out" / "total.json") == _json(
        tmp_path / "whole" / "total.json"
    )


def test_a_fit_on_slurm_equals_the_whole_fit(slurm: Path, tmp_path: Path) -> None:
    out = tmp_path / "slurm"
    summary = SlurmExecutor(SETTINGS).execute("fit", FIT, out)
    whole = run.execute("fit", FIT, tmp_path / "whole")

    def files(root: Path) -> set[str]:
        return {
            str(path.relative_to(root))
            for path in root.rglob("*")
            if path.is_file()
            and "slurm" not in path.relative_to(root).parts
            and "progress" not in path.relative_to(root).parts
        }

    assert files(out) == files(tmp_path / "whole")
    opid = whole["opid"]
    for name in ("optimization_result.json", "identifiability.json", "fisher.json"):
        assert (out / opid / name).exists()
    costs = [r["cost"] for r in _json(out / opid / "optimization_result.json")["fits"]]
    whole_costs = [
        r["cost"]
        for r in _json(tmp_path / "whole" / opid / "optimization_result.json")["fits"]
    ]
    assert costs == whole_costs
    assert summary["best_cost"] == whole["best_cost"]
    merge = _calls(slurm)[-1]
    assert _option(merge, "cpus-per-task") == "2"


def test_a_failed_unit_cancels_the_merge_and_wait_names_it(
    slurm: Path, tmp_path: Path
) -> None:
    os.environ["DUMMY_FAIL_UNIT"] = "1"
    try:
        submission = submit(DUMMY, {"n": 5, "seed": 2}, tmp_path / "out", SETTINGS)
    finally:
        del os.environ["DUMMY_FAIL_UNIT"]
    with pytest.raises(SlurmRunFailed) as info:
        wait(submission, SETTINGS)
    failed = {job: (state, log) for job, state, log in info.value.failed}
    task = f"{submission.jobs['units']}_1"
    assert failed[task][0] == "FAILED"
    assert failed[task][1].exists()
    assert "the dummy unit fails" in failed[task][1].read_text(encoding="utf-8")
    assert failed[submission.jobs["merge"]][0] == "CANCELLED"
    assert task in str(info.value)
    # the merge was cancelled by its dependency and wrote no log (#901)
    merge = submission.jobs["merge"]
    assert not failed[merge][1].exists()
    assert f"{merge} CANCELLED: {NEVER_STARTED}" in str(info.value)


def test_paths_are_absolute_and_quoted(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "with space"
    base.mkdir()
    monkeypatch.chdir(base)
    submission = submit(DUMMY, {"n": 3, "seed": 2}, Path("out"), SETTINGS)
    wait(submission, SETTINGS)
    assert submission.out == base / "out"
    assert (base / "out" / "total.json").exists()
    assert f"'{base / 'out'}'" in _calls(slurm)[0]["script"]


def test_another_plan_in_out_is_refused_before_submitting(
    slurm: Path, tmp_path: Path
) -> None:
    wait(submit(DUMMY, {"n": 3, "seed": 2}, tmp_path / "out", SETTINGS), SETTINGS)
    n_calls = len(_calls(slurm))
    with pytest.raises(PlanMismatch):
        submit(DUMMY, {"n": 3, "seed": 3}, tmp_path / "out", SETTINGS)
    assert len(_calls(slurm)) == n_calls


def test_a_whole_kind_gets_whole_cpus(slurm: Path, tmp_path: Path) -> None:
    settings = SETTINGS.model_copy(update={"whole_cpus": 3})
    out = tmp_path / "out"
    summary = SlurmExecutor(settings).execute(
        "tests.run.test_slurm:WHOLE", {"n": 3, "seed": 2}, out
    )
    (call,) = _calls(slurm)
    assert _option(call, "cpus-per-task") == "3"
    assert summary["workers"] == 3
    assert summary["total"] == 4 + 9 + 16


def test_a_given_number_of_workers_sets_the_cpus_of_a_whole_kind(
    slurm: Path, tmp_path: Path
) -> None:
    summary = SlurmExecutor(SETTINGS).execute(
        "tests.run.test_slurm:WHOLE", {"n": 3, "seed": 2}, tmp_path / "out", workers=5
    )
    assert _option(_calls(slurm)[0], "cpus-per-task") == "5"
    assert summary["workers"] == 5


def test_an_unknown_job_is_pending(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SLURM_LAG", "2")
    submission = submit(DUMMY, {"n": 3, "seed": 2}, tmp_path / "out", SETTINGS)
    assert wait(submission, SETTINGS)["total"] == 4 + 9 + 16
    assert _json(slurm)["sacct_calls"] >= 3


def test_local_kinds_run_in_process(slurm: Path, tmp_path: Path) -> None:
    settings = SETTINGS.model_copy(update={"local_kinds": frozenset({"dummy"})})
    summary = SlurmExecutor(settings).execute(
        DUMMY, {"n": 3, "seed": 2}, tmp_path / "o"
    )
    assert summary["total"] == 4 + 9 + 16
    assert _calls(slurm) == []


def test_execute_goes_to_slurm_with_the_environment(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "slurm.toml"
    config.write_text("poll_seconds = 0.01\n", encoding="utf-8")
    monkeypatch.setenv("SBMLSIM_EXECUTOR", "slurm")
    monkeypatch.setenv("SBMLSIM_SLURM_CONFIG", str(config))
    summary = run.execute(DUMMY, {"n": 3, "seed": 2}, tmp_path / "out")
    assert summary["total"] == 4 + 9 + 16
    assert len(_calls(slurm)) == 2


def test_jobs_are_recorded_and_their_status_listed(slurm: Path, tmp_path: Path) -> None:
    submission = submit(DUMMY, {"n": 3, "seed": 2}, tmp_path / "out", SETTINGS)
    wait(submission, SETTINGS)
    jobs = _json(tmp_path / "out" / "slurm" / "jobs.json")
    assert jobs["kind"] == DUMMY
    assert jobs["jobs"] == submission.jobs
    rows = status(tmp_path / "out")
    assert {row["state"] for row in rows} == {"COMPLETED"}
    assert {row["job"].split("_")[0] for row in rows} == set(submission.jobs.values())


def test_a_job_with_other_versions_is_refused(slurm: Path, tmp_path: Path) -> None:
    wait(submit(DUMMY, {"n": 3, "seed": 2}, tmp_path / "out", SETTINGS), SETTINGS)
    check_versions(tmp_path / "out")
    path = tmp_path / "out" / "slurm" / "jobs.json"
    jobs = _json(path)
    jobs["versions"]["sbmlsim"] = "0.0.1"
    path.write_text(json.dumps(jobs), encoding="utf-8")
    with pytest.raises(ConfigurationError, match=r"0\.0\.1"):
        check_versions(tmp_path / "out")


def test_submit_command_runs_the_command_in_one_job(
    slurm: Path, tmp_path: Path
) -> None:
    marker = tmp_path / "marker.txt"
    job = submit_command(
        ["bash", "-c", f'echo "$SBMLSIM_EXECUTOR $OMP_NUM_THREADS" > "{marker}"'],
        SETTINGS,
        name="command",
        log_dir=tmp_path / "logs",
        cpus=6,
        time="0-00:45:00",
    )
    (call,) = _calls(slurm)
    assert call["job"] == job
    assert _option(call, "partition") == "part"
    assert _option(call, "cpus-per-task") == "6"
    assert _option(call, "time") == "0-00:45:00"
    assert _option(call, "mem-per-cpu") == SETTINGS.mem_per_cpu
    assert _option(call, "mem") is None
    assert _option(call, "output") == str(tmp_path / "logs" / "command-%j.out")
    # the analyses of the command run on the CPUs of its job, one thread of
    # the numerical libraries per process
    assert marker.read_text(encoding="utf-8").split() == ["local", "1"]


def test_submit_command_without_a_size_takes_the_settings(
    slurm: Path, tmp_path: Path
) -> None:
    settings = SETTINGS.model_copy(
        update={"command_cpus": 3, "time": {"command": "0-02:00:00"}}
    )
    submit_command(["true"], settings, name="command", log_dir=tmp_path / "logs")
    (call,) = _calls(slurm)
    assert _option(call, "cpus-per-task") == "3"
    assert _option(call, "time") == "0-02:00:00"


def test_submit_command_runs_where_it_was_submitted_with_the_local_executor(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    # the executor of the caller does not reach the analyses of the job
    monkeypatch.setenv("SBMLSIM_EXECUTOR", "slurm")
    settings = SETTINGS.model_copy(update={"sbatch_args": ["--time=0-00:20:00"]})
    submit_command(
        ["bash", "-c", 'echo "$SBMLSIM_EXECUTOR" > here.txt'],
        settings,
        name="command",
        log_dir=tmp_path / "logs",
        time="0-00:45:00",
    )
    (call,) = _calls(slurm)
    assert (tmp_path / "here.txt").read_text(encoding="utf-8").strip() == "local"
    # the arguments of the settings come last and win, as sbatch takes the last
    times = [arg for arg in call["args"] if arg.startswith("--time=")]
    assert times == ["--time=0-00:45:00", "--time=0-00:20:00"]


def test_submit_command_refuses_a_job_without_cpus(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="0 CPUs"):
        submit_command(
            ["true"], SETTINGS, name="command", log_dir=tmp_path / "logs", cpus=0
        )


def _fit_records(
    path: Path,
    durations: list[float],
    identifiability: float | None = None,
    optimizer_of: str = "engine",
) -> Path:
    """Write the records of a fit with these durations of its starts."""
    path.mkdir(parents=True)
    fits = [{"cost": 1.0, "duration": duration} for duration in durations]
    (path / "optimization_result.json").write_text(
        json.dumps({"fits": fits, "optimizer_of": optimizer_of}), encoding="utf-8"
    )
    if identifiability is not None:
        (path / "identifiability.json").write_text(
            json.dumps({"duration": identifiability, "profiles_of": optimizer_of}),
            encoding="utf-8",
        )
    return path


def test_a_fit_job_asks_for_a_cpu_per_start_at_most_command_cpus() -> None:
    settings = SETTINGS.model_copy(update={"command_cpus": 16})
    assert fit_job(settings, starts=4).cpus == 4
    assert fit_job(settings, starts=48).cpus == 16
    # the profiles scan both directions of every parameter side by side
    assert fit_job(settings, starts=4, profiles=6).cpus == 12
    assert fit_job(settings, starts=48, cpus=32).cpus == 32


def test_a_fit_job_without_records_has_the_time_of_a_command() -> None:
    settings = SETTINGS.model_copy(update={"time": {"command": "0-06:00:00"}})
    job = fit_job(settings, starts=16)
    assert job.seconds is None
    assert job.time == "0-06:00:00"


def test_a_fit_job_takes_its_time_from_the_records_of_a_fit(tmp_path: Path) -> None:
    records = _fit_records(tmp_path / "fit", [100.0, 300.0], identifiability=200.0)
    settings = SETTINGS.model_copy(update={"command_cpus": 4})
    job = fit_job(settings, starts=8, profiles=3, records=records)
    assert job.cpus == 4
    assert job.seconds is not None
    # 8 starts of 200 s on 4 CPUs and the longest start, the 6 scans of the
    # profiles in 2 rounds of the profiles of the records, the overhead
    assert job.seconds == pytest.approx(
        8 * 200.0 / 4 + 300.0 + 2 * 200.0 + JOB_OVERHEAD
    )
    assert job.time == job_time(job.seconds)


def test_a_fit_job_without_profiles_ignores_the_ones_of_the_records(
    tmp_path: Path,
) -> None:
    records = _fit_records(tmp_path / "fit", [60.0], identifiability=1000.0)
    job = fit_job(SETTINGS, starts=2, records=records)
    assert job.seconds == pytest.approx(2 * 60.0 / 2 + 60.0 + JOB_OVERHEAD)


def test_a_fit_job_with_profiles_the_records_lack_takes_the_time_of_a_command(
    tmp_path: Path,
) -> None:
    records = _fit_records(tmp_path / "fit", [60.0])
    job = fit_job(SETTINGS, starts=2, profiles=2, records=records)
    assert job.seconds is None
    assert job.time == SETTINGS.time_of("command")


def test_a_fit_of_the_optimizer_in_python_estimates_nothing(tmp_path: Path) -> None:
    # the fits before the engine took many times as long as they take now
    records = _fit_records(
        tmp_path / "fit", [5000.0], identifiability=9000.0, optimizer_of="python"
    )
    job = fit_job(SETTINGS, starts=4, profiles=2, records=records)
    assert job.seconds is None
    assert job.time == SETTINGS.time_of("command")


def test_a_fit_without_records_of_its_starts_estimates_nothing(
    tmp_path: Path,
) -> None:
    records = tmp_path / "fit"
    records.mkdir()
    (records / "optimization_result.json").write_text("{", encoding="utf-8")
    assert fit_job(SETTINGS, starts=4, records=records).seconds is None
    assert fit_job(SETTINGS, starts=4, records=tmp_path / "missing").seconds is None


@pytest.mark.parametrize("duration", ["NaN", "Infinity", "-5.0"])
def test_a_duration_which_is_no_time_estimates_nothing(
    tmp_path: Path, duration: str
) -> None:
    records = tmp_path / "fit"
    records.mkdir()
    (records / "optimization_result.json").write_text(
        '{"optimizer_of": "engine", "fits": [{"cost": 1.0, "duration": 10.0}, '
        f'{{"cost": 1.0, "duration": {duration}}}]}}',
        encoding="utf-8",
    )
    job = fit_job(SETTINGS, starts=4, records=records)
    assert job.seconds is None
    assert job.time == SETTINGS.time_of("command")


def test_the_starts_which_failed_estimate_nothing(tmp_path: Path) -> None:
    records = _fit_records(tmp_path / "fit", [100.0, 100.0])
    result = json.loads(
        (records / "optimization_result.json").read_text(encoding="utf-8")
    )
    result["fits"].append({"cost": None, "duration": 0.1})
    result["fits"].append({"cost": float("inf"), "duration": 0.1})
    (records / "optimization_result.json").write_text(
        json.dumps(result), encoding="utf-8"
    )
    job = fit_job(SETTINGS, starts=2, records=records)
    assert job.seconds == pytest.approx(2 * 100.0 / 2 + 100.0 + JOB_OVERHEAD)


def test_a_fit_job_fits_on_a_node_and_into_the_partition(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SLURM_PARTITION_CPUS", "8")
    monkeypatch.setenv("FAKE_SLURM_PARTITION_TIME", "1-00:00:00")
    records = _fit_records(tmp_path / "fit", [86400.0])
    job = fit_job(SETTINGS, starts=48, records=records)
    assert job.cpus == 8
    assert job.time == "1-00:00:00"
    # a given number of CPUs is taken as it is
    assert fit_job(SETTINGS, starts=48, cpus=12).cpus == 12


def test_a_fit_job_refuses_a_size_which_is_none() -> None:
    with pytest.raises(ValueError, match="CPUs"):
        fit_job(SETTINGS, starts=4, cpus=0)
    with pytest.raises(ValueError, match="starts"):
        fit_job(SETTINGS, starts=-1)
    for seconds in (math.nan, math.inf, -1.0):
        with pytest.raises(ValueError, match="estimated time"):
            job_time(seconds)


def test_the_time_of_a_job_has_a_margin_a_floor_and_whole_minutes() -> None:
    assert job_time(0.0) == "0-00:15:00"
    assert job_time(600.0) == "0-00:20:00"
    assert job_time(3600.0) == "0-02:00:00"
    assert job_time(3 * 86400.0 + 1) == "6-00:05:00"


def test_resume_submits_again_and_finishes(slurm: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    os.environ["DUMMY_FAIL_UNIT"] = "1"
    try:
        submission = submit(DUMMY, {"n": 5, "seed": 2}, out, SETTINGS)
    finally:
        del os.environ["DUMMY_FAIL_UNIT"]
    with pytest.raises(SlurmRunFailed):
        wait(submission, SETTINGS)
    again = resume(out, SETTINGS)
    assert (
        wait(again, SETTINGS)["total"]
        == run.execute(DUMMY, {"n": 5, "seed": 2}, tmp_path / "whole")["total"]
    )


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "slurm.toml"
    path.write_text('poll_seconds = 0.01\npartition = "part"\n', encoding="utf-8")
    return path


def _spec_file(tmp_path: Path, content: dict[str, Any]) -> Path:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_slurm_submit_prints_the_jobs(
    slurm: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    spec = _spec_file(tmp_path, {"n": 3, "seed": 2})
    config = str(_config(tmp_path))
    args = ["slurm", "submit", DUMMY, str(spec), "--out", str(out), "--config", config]
    assert cli.main(args) == cli.EXIT_OK
    printed = json.loads(capsys.readouterr().out)
    assert set(printed["jobs"]) == {"units", "merge"}
    assert printed["final"] == printed["jobs"]["merge"]
    assert printed["out"] == str(out)


def test_slurm_submit_wait_exits_3_on_a_failed_run(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DUMMY_FAIL_UNIT", "1")
    spec = _spec_file(tmp_path, {"n": 5, "seed": 2})
    args = ["slurm", "submit", DUMMY, str(spec), "--out", str(tmp_path / "out")]
    args += ["--config", str(_config(tmp_path)), "--wait"]
    assert cli.main(args) == cli.EXIT_ANALYSIS


def test_slurm_status_and_resume_from_the_command_line(
    slurm: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    spec = _spec_file(tmp_path, {"n": 5, "seed": 2})
    config = str(_config(tmp_path))
    monkeypatch.setenv("DUMMY_FAIL_UNIT", "1")
    submit_args = ["slurm", "submit", DUMMY, str(spec), "--out", str(out)]
    assert cli.main([*submit_args, "--config", config, "--wait"]) == cli.EXIT_ANALYSIS
    capsys.readouterr()
    assert cli.main(["slurm", "status", str(out)]) == cli.EXIT_OK
    table = capsys.readouterr().out
    assert "FAILED" in table
    assert "CANCELLED" in table
    monkeypatch.delenv("DUMMY_FAIL_UNIT")
    resumed = ["slurm", "resume", str(out), "--config", config, "--wait"]
    assert cli.main(resumed) == cli.EXIT_OK
    assert (out / "total.json").exists()


def test_slurm_submit_takes_the_jobs_to_wait_for(
    slurm: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(_config(tmp_path))
    spec = _spec_file(tmp_path, {"n": 3, "seed": 2})
    first = ["slurm", "submit", DUMMY, str(spec), "--out", str(tmp_path / "a")]
    assert cli.main([*first, "--config", config]) == cli.EXIT_OK
    merge = json.loads(capsys.readouterr().out)["final"]
    second = ["slurm", "submit", DUMMY, str(spec), "--out", str(tmp_path / "b")]
    assert cli.main([*second, "--config", config, "--after", merge]) == cli.EXIT_OK
    units = _calls(slurm)[2]
    assert _option(units, "dependency") == f"afterok:{merge}"


def test_the_jobs_are_appended_to_the_jobs_file(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_file = tmp_path / "step.slurm-jobs"
    monkeypatch.setenv("SBMLSIM_SLURM_JOBS_FILE", str(jobs_file))
    submission = submit(DUMMY, {"n": 3, "seed": 2}, tmp_path / "out", SETTINGS)
    wait(submission, SETTINGS)
    assert jobs_file.read_text(encoding="utf-8").split() == [
        submission.jobs["units"],
        submission.jobs["merge"],
    ]


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("00:01.500", 1.5),
        ("02:03.250", 123.25),
        ("01:02:03", 3723.0),
        ("1-00:00:10", 86410.0),
        ("", 0.0),
    ],
)
def test_the_cpu_time_of_sacct_is_read(text: str, seconds: float) -> None:
    assert sacct_seconds(text) == pytest.approx(seconds)


def test_the_cpu_time_of_jobs_sums_their_tasks(slurm: Path, tmp_path: Path) -> None:
    submission = submit(DUMMY, {"n": 3, "seed": 2}, tmp_path / "out", SETTINGS)
    wait(submission, SETTINGS)
    # the fake Slurm gives the batch step of every job and array task 1.5 s of
    # CPU, and its allocation the sum of its steps, as Slurm does
    assert cpu_seconds(list(submission.jobs.values())) == pytest.approx(4 * 1.5)


def test_a_whole_job_runs_its_kind_in_its_process_under_the_slurm_executor(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a process which runs with SBMLSIM_EXECUTOR=slurm submits its analyses,
    # and sbatch passes the variable on to their jobs
    monkeypatch.setenv("SBMLSIM_EXECUTOR", "slurm")
    monkeypatch.setenv("SBMLSIM_SLURM_CONFIG", str(_config(tmp_path)))
    summary = run.execute(
        "tests.run.test_slurm:WHOLE", {"n": 3, "seed": 2}, tmp_path / "out"
    )
    assert summary["total"] == 4 + 9 + 16
    (call,) = _calls(slurm)
    assert "export SBMLSIM_EXECUTOR=local" in call["script"]


def test_wait_raises_when_sacct_fails(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submission = submit(DUMMY, {"n": 3, "seed": 2}, tmp_path / "out", SETTINGS)
    monkeypatch.setenv("FAKE_SLURM_SACCT_FAIL", "1")
    with pytest.raises(ConfigurationError, match="Problem talking to the database"):
        wait(submission, SETTINGS)


def test_wait_raises_when_sacct_never_lists_the_jobs(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submission = submit(DUMMY, {"n": 3, "seed": 2}, tmp_path / "out", SETTINGS)
    monkeypatch.setenv("FAKE_SLURM_LAG", "1000000")
    settings = SETTINGS.model_copy(update={"unknown_seconds": 0.2})
    with pytest.raises(ConfigurationError, match="does not list"):
        wait(submission, settings)


def test_the_first_job_is_killed_when_a_job_it_waits_for_failed(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DUMMY_FAIL_UNIT", "1")
    failed = submit(DUMMY, {"n": 3, "seed": 2}, tmp_path / "first", SETTINGS)
    monkeypatch.delenv("DUMMY_FAIL_UNIT")
    second = submit(
        DUMMY,
        {"n": 3, "seed": 2},
        tmp_path / "second",
        SETTINGS,
        after=[failed.jobs["units"]],
    )
    with pytest.raises(SlurmRunFailed):
        wait(second, SETTINGS)
    db = json.loads(slurm.read_text(encoding="utf-8"))
    assert set(db["jobs"][second.jobs["units"]]["tasks"].values()) == {"CANCELLED"}


def test_a_whole_kind_into_a_used_out_is_refused_before_submitting(
    slurm: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    SlurmExecutor(SETTINGS).execute(
        "tests.run.test_slurm:WHOLE", {"n": 3, "seed": 2}, out
    )
    record = (out / "slurm" / "jobs.json").read_text(encoding="utf-8")
    with pytest.raises(OutInUse):
        submit("tests.run.test_slurm:WHOLE", {"n": 4, "seed": 2}, out, SETTINGS)
    assert len(_calls(slurm)) == 1
    assert (out / "slurm" / "jobs.json").read_text(encoding="utf-8") == record


def test_a_failed_submission_of_the_merge_cancels_the_units(
    slurm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SLURM_FAIL_SBATCH", "merge")
    with pytest.raises(ConfigurationError, match="Batch job submission failed"):
        submit(DUMMY, {"n": 3, "seed": 2}, tmp_path / "out", SETTINGS)
    (units,) = _calls(slurm)
    db = json.loads(slurm.read_text(encoding="utf-8"))
    assert units["job"] in db["scancelled"]


def _waited(submission: Any, seconds: float = 30.0) -> tuple[str, Any]:
    """Wait for a run in a thread, so a `wait` which never ends fails the test.

    Returns:
        `("ok", summary)` or `("error", exception)`.
    """
    outcome: list[tuple[str, Any]] = []

    def run_wait() -> None:
        try:
            outcome.append(("ok", wait(submission, SETTINGS)))
        except BaseException as error:
            outcome.append(("error", error))

    thread = threading.Thread(target=run_wait, daemon=True)
    thread.start()
    thread.join(seconds)
    assert outcome, "wait polls a run whose jobs have all ended"
    return outcome[0]


def test_every_job_is_submitted_without_requeue(slurm: Path, tmp_path: Path) -> None:
    """A job which a node failure or a preemption ends stays ended (#901).

    Slurm puts such a job back into the queue where the cluster requeues, and
    `wait`, which takes those states as final, would cancel a run it is about
    to run again; `slurm resume` is the only resume of a run.
    """
    submit(DUMMY, {"n": 2, "seed": 2}, tmp_path / "out", SETTINGS)

    for call in _calls(slurm):
        assert "--no-requeue" in call["args"], call["args"]


def test_a_job_which_slurm_ends_without_running_it_fails_the_run(
    slurm: Path, tmp_path: Path
) -> None:
    """`SPECIAL_EXIT` and `REVOKED` end a job, so they end the run (#901).

    They were neither failed nor completed, so `wait` polled a run which had
    already ended until it was stopped by hand.
    """
    submission = submit(DUMMY, {"n": 2, "seed": 2}, tmp_path / "out", SETTINGS)
    db = json.loads(slurm.read_text(encoding="utf-8"))
    merge = submission.jobs["merge"]
    db["jobs"][merge]["tasks"][merge] = "SPECIAL_EXIT"
    slurm.write_text(json.dumps(db), encoding="utf-8")

    kind, outcome = _waited(submission)

    assert kind == "error", f"wait ended with {outcome}"
    assert isinstance(outcome, SlurmRunFailed)
    assert f"{merge} SPECIAL_EXIT" in str(outcome)


def test_a_held_job_is_said_once(caplog: pytest.LogCaptureFixture) -> None:
    """A job which waits for a hand neither runs nor ends, and `wait` says so (#901)."""
    states = {"7": ("REQUEUE_HOLD", "0:0"), "8": ("RUNNING", "0:0")}
    warned: set[tuple[str, str]] = set()

    with caplog.at_level("WARNING"):
        _warn_held(states, Path("/out"), warned)
        _warn_held(states, Path("/out"), warned)

    held = [
        record for record in caplog.records if "REQUEUE_HOLD" in record.getMessage()
    ]
    assert len(held) == 1
    assert "scontrol release 7" in held[0].getMessage()
    assert warned == {("7", "REQUEUE_HOLD")}


def test_an_out_whose_path_has_a_percent_is_refused(
    slurm: Path, tmp_path: Path
) -> None:
    """Slurm reads a `%` of `--output` as a pattern and writes the logs elsewhere (#901)."""
    out = tmp_path / "run-%j"

    with pytest.raises(ConfigurationError, match="%"):
        submit(DUMMY, {"n": 2, "seed": 2}, out, SETTINGS)

    assert not _calls(slurm)


def test_resume_keeps_the_provenance_of_a_whole_run(
    slurm: Path, tmp_path: Path
) -> None:
    """A whole run which was submitted with a provenance is resumed with it (#901)."""
    out = tmp_path / "out"
    sources = tmp_path / "sources.json"
    sources.write_text("[]", encoding="utf-8")
    whole = "tests.run.test_slurm:WHOLE"
    submit(whole, {"n": 2, "seed": 2}, out, SETTINGS, provenance=sources)

    again = resume(out, SETTINGS)

    script = _calls(slurm)[-1]["script"]
    assert f"--provenance {sources}" in script
    assert again.jobs["whole"]


def test_the_merge_of_profiles_fits_on_a_node_of_the_partition(
    slurm: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The merge of a fit asks for no more CPUs than a node of its partition has (#901).

    `sbatch` refuses a job of more CPUs than any node of its partition has,
    which would leave the units of the run without a merge.
    """
    from sbmlsim.run.fit_kinds import FitSpec

    kind = run.get_kind("fit")
    spec = FitSpec.model_validate(FIT)

    assert partition_cpus(None) is None
    assert _merge_cpus(kind, spec, SETTINGS) == 2
    monkeypatch.setenv("FAKE_SLURM_PARTITION_CPUS", "1")
    assert partition_cpus("part") == 1
    assert _merge_cpus(kind, spec, SETTINGS) == 1
