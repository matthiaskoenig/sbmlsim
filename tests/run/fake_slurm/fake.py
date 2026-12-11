"""A fake Slurm of the tests: `sbatch`, `sacct` and `scancel` on one JSON file.

`sbatch` runs a job at once, in the process of the call, each task of an array
one after the other; a job whose `afterok` dependency did not complete is not
run: it is `CANCELLED` with `--kill-on-invalid-dep=yes` and stays `PENDING`
without, as on a cluster which does not kill such jobs. `sacct` prints the
states of the jobs; with `FAKE_SLURM_LAG` it lists no job in its first that
many calls, as a real `sacct` lags behind `sbatch`, and with
`FAKE_SLURM_SACCT_FAIL` it fails, as without accounting. `sbatch` refuses a job
whose name contains `FAKE_SLURM_FAIL_SBATCH`, and more than 20 jobs (a run
which submits itself). `scancel` cancels the jobs which did not end. `sinfo` prints the CPUs of a node
of a partition, `FAKE_SLURM_PARTITION_CPUS`, and nothing without it. The state
of the fake is the JSON file `$FAKE_SLURM_DB`, with every call of `sbatch` (its
arguments and its script) in `calls` and the jobs `scancel` was given in
`scancelled`.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

DB = Path(os.environ["FAKE_SLURM_DB"])


def _load() -> dict:
    if DB.exists():
        return json.loads(DB.read_text(encoding="utf-8"))
    return {"next": 1000, "jobs": {}, "calls": [], "sacct_calls": 0, "scancelled": []}


def _save(db: dict) -> None:
    DB.write_text(json.dumps(db, indent=1), encoding="utf-8")


def _option(args: list[str], name: str) -> str | None:
    for arg in args:
        if arg.startswith(f"--{name}="):
            return arg.split("=", 1)[1]
    return None


def _states(db: dict, job: str) -> list[str]:
    entry = db["jobs"].get(job)
    if entry is None:
        return ["UNKNOWN"]
    return list(entry["tasks"].values())


def sbatch(args: list[str]) -> int:
    db = _load()
    script = sys.stdin.read()
    name = _option(args, "job-name") or "job"
    refused = os.environ.get("FAKE_SLURM_FAIL_SBATCH")
    if refused and refused in name:
        print("sbatch: error: Batch job submission failed", file=sys.stderr)
        return 1
    if len(db["calls"]) >= 20:
        print("sbatch: error: the fake takes no more than 20 jobs", file=sys.stderr)
        return 1
    job = str(db["next"])
    db["next"] += 1
    db["calls"].append({"job": job, "args": args, "script": script})
    array = _option(args, "array")
    indices = [None]
    if array is not None:
        first, last = (int(x) for x in array.split("%")[0].split("-"))
        indices = list(range(first, last + 1))
    output = _option(args, "output") or "slurm-%j.out"
    dependency = _option(args, "dependency") or ""
    blocked = any(
        state != "COMPLETED"
        for part in dependency.split(",")
        if part.startswith("afterok:")
        for dep in part.split(":")[1:]
        for state in _states(db, dep)
    )
    tasks: dict[str, str] = {}
    _save(db)
    for index in indices:
        key = job if index is None else f"{job}_{index}"
        if blocked:
            kill = "--kill-on-invalid-dep=yes" in args
            tasks[key] = "CANCELLED" if kill else "PENDING"
            continue
        env = {
            **os.environ,
            "SLURM_JOB_ID": job,
            "SLURM_CPUS_PER_TASK": _option(args, "cpus-per-task") or "1",
        }
        if index is not None:
            env["SLURM_ARRAY_JOB_ID"] = job
            env["SLURM_ARRAY_TASK_ID"] = str(index)
        values = {"%A": job, "%a": str(index), "%j": job, "%x": name}
        log = re.sub(r"%[Aajx]", lambda m, values=values: values[m.group(0)], output)
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as handle:
            code = subprocess.run(
                ["bash", "-s"],
                input=script,
                text=True,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
            ).returncode
        tasks[key] = "COMPLETED" if code == 0 else "FAILED"
    db = _load()
    db["jobs"][job] = {"name": name, "tasks": tasks}
    _save(db)
    print(job)
    return 0


def sacct(args: list[str]) -> int:
    db = _load()
    db["sacct_calls"] += 1
    _save(db)
    if os.environ.get("FAKE_SLURM_SACCT_FAIL"):
        print("sacct: error: Problem talking to the database", file=sys.stderr)
        return 1
    if db["sacct_calls"] <= int(os.environ.get("FAKE_SLURM_LAG", "0")):
        return 0
    ids = args[args.index("-j") + 1].split(",")
    fields = args[args.index("-o") + 1]
    for job in ids:
        for key, state in db["jobs"].get(job, {"tasks": {}})["tasks"].items():
            if fields == "JobID,TotalCPU":
                # as Slurm: the allocation and its batch step, which ran the
                # script; with -X the allocation alone, without its CPU time
                print(f"{key}|{'00:00:00' if '-X' in args else '00:01.500'}")
                if "-X" not in args:
                    print(f"{key}.batch|00:01.500")
                continue
            code = "0:0" if state == "COMPLETED" else "1:0"
            print(f"{key}|{state}|{code}")
    return 0


def scancel(args: list[str]) -> int:
    db = _load()
    db["scancelled"] += args
    for job in args:
        tasks = db["jobs"].get(job, {"tasks": {}})["tasks"]
        for key, state in tasks.items():
            if state in {"PENDING", "RUNNING"}:
                tasks[key] = "CANCELLED"
    _save(db)
    return 0


def sinfo(args: list[str]) -> int:
    """Print the CPUs of a node of the partition, `FAKE_SLURM_PARTITION_CPUS`.

    With `--format %l` it prints the time limit of the partition,
    `FAKE_SLURM_PARTITION_TIME`. Without the variable it prints nothing, as
    `sinfo` does for a partition the cluster does not have.
    """
    if "%l" in args:
        limit = os.environ.get("FAKE_SLURM_PARTITION_TIME")
        if limit:
            print(limit)
        return 0
    cpus = os.environ.get("FAKE_SLURM_PARTITION_CPUS")
    if cpus:
        for value in cpus.split(","):
            print(value)
    return 0


def main(command: str) -> int:
    """Run the fake of a command of Slurm with the arguments of the process."""
    commands = {"sbatch": sbatch, "sacct": sacct, "scancel": scancel, "sinfo": sinfo}
    return commands[command](sys.argv[1:])
