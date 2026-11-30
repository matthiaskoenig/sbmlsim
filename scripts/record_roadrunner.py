"""Record the results of roadrunner of the tests, the records of `tests/data/before_switch/`.

This script runs in a checkout of sbmlsim 0.59 with its engines, not in this
one: the commit before the engines left sbmlsim, commit `7ad7c2c8` of the
branch `archive/engine-removal-records` of matthiaskoenig/sbmlsim, with
sbmlsim-core 0.49.1 and libroadrunner 2.12.0.dev714 installed, since it reads
`Engine.ROADRUNNER`, `load_model(..., Engine.ROADRUNNER)` and the integrator of
roadrunner. The records are never written again; it documents how they were
written.

Three commands:

- the pytest plugin of this module records every `Simulator.simulate` and
  `Simulator.run` of a simulator of roadrunner under the node id of the
  current test, in the order of its calls, into the JSON file `RR_RECORD`, a
  scan as netCDF in the directory of the same stem next to it::

      RR_RECORD=<dir>/simulator_core.json PYTHONPATH=<checkout>/src:<checkout>:scripts
      python -m pytest -p record_roadrunner -n 0 tests/simulator/test_simulator_core.py

- `finalize RAW OUT GUARDS` wraps a raw record as a file of
  `tests/data/before_switch/` (`{"source": ..., "data": ...}`) and copies its
  scans;
- `model_core OUT` records the states, three values as loaded and the
  absolute tolerance vectors of CVODE of the HCTZ model (`model_core.json`).

The tests read the records with `tests/recorded.py`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

#: the versions of the environment the records were written in
VERSIONS = {
    "sbmlsim": "0.59.1",
    "sbmlsim-core": "0.49.1",
    "libroadrunner": "2.12.0.dev714",
    "python-libsbml": "5.21.2",
    "platform": "Linux x86_64 (glibc 2.39)",
}

#: the results of the tests by their node ids, see `pytest_configure`
DATA: dict[str, list[dict[str, Any]]] = {}


def _key() -> str:
    """Get the node id of the current test."""
    return os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]


def _record() -> Path:
    """Get the raw record, the file `RR_RECORD`."""
    return Path(os.environ["RR_RECORD"])


def pytest_configure(config: object) -> None:
    """Record the simulations and runs of roadrunner of the tests."""
    from sbmlsim.engine import Engine
    from sbmlsim.simulator import simulator as module

    simulate, run = module.Simulator.simulate, module.Simulator.run
    record = _record()
    scans = record.parent / record.stem

    def recorded_simulate(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = simulate(self, *args, **kwargs)
        if self.engine is Engine.ROADRUNNER:
            DATA.setdefault(_key(), []).append(
                {
                    "kind": "timecourse",
                    "columns": list(result.columns),
                    "values": np.asarray(result.values, dtype=float).tolist(),
                }
            )
        return result

    def recorded_run(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = run(self, *args, **kwargs)
        if self.engine is Engine.ROADRUNNER:
            key = _key()
            index = len(DATA.get(key, []))
            name = hashlib.sha256(f"{key}#{index}".encode()).hexdigest()[:16] + ".nc"
            scans.mkdir(parents=True, exist_ok=True)
            result.to_netcdf(scans / name)
            DATA.setdefault(key, []).append(
                {"kind": "scan", "file": f"{scans.name}/{name}"}
            )
        return result

    module.Simulator.simulate = recorded_simulate
    module.Simulator.run = recorded_run


def pytest_unconfigure(config: object) -> None:
    """Write the raw record, merged into one of an earlier session."""
    record = _record()
    old = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
    old.update(DATA)
    record.write_text(json.dumps(old, sort_keys=True), encoding="utf-8")


def finalize(raw: Path, out: Path, guards: str) -> None:
    """Wrap a raw record as a file of `tests/data/before_switch/`."""
    data = json.loads(raw.read_text(encoding="utf-8"))
    source = {
        "recorded_at": (
            "7ad7c2c8 (sbmlsim, branch archive/engine-removal-records, the commit "
            "before the engines left)"
        ),
        "versions": VERSIONS,
        "method": (
            "every Simulator.simulate and Simulator.run of a simulator of "
            f"roadrunner of the tests of {guards}, by the node id of the test in "
            "the order of its calls; a scan as netCDF in the directory of the "
            "same name"
        ),
    }
    target = out / f"{raw.stem}.json"
    target.write_text(
        json.dumps({"source": source, "data": data}, sort_keys=True, indent=1) + "\n",
        encoding="utf-8",
    )
    scans = raw.parent / raw.stem
    if scans.exists():
        destination = out / raw.stem
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(scans, destination)


def model_core(out: Path) -> None:
    """Record the states, values as loaded and tolerance vectors of roadrunner of HCTZ."""
    from sbmlsim.engine import Engine
    from sbmlsim.model import load_model
    from sbmlsim.model.tolerances import AbsoluteTolerance
    from sbmlsim.resources import HCTZ_SBML

    def vector(model: Any) -> list[float]:
        integrator = model.r_loaded.getIntegrator()
        return [float(v) for v in integrator.getAbsoluteToleranceVector()]

    model: Any = load_model(HCTZ_SBML, Engine.ROADRUNNER)
    data: dict[str, Any] = {
        "state_ids": model.state_ids(),
        "loaded_values": {
            sid: model.loaded_value(sid) for sid in ("PODOSE_hctz", "Vli", "[Cve_hctz]")
        },
        "tolerance_vectors": {},
    }
    for name, tolerance in {
        "per_kind": AbsoluteTolerance(amount=1e-10, concentration=1e-9, other=1e-8),
        "relative": AbsoluteTolerance(relative=1e-8),
        "float": 1e-9,
    }.items():
        each: Any = load_model(HCTZ_SBML, Engine.ROADRUNNER)
        each.set_integrator_settings(absolute_tolerance=tolerance)
        data["tolerance_vectors"][name] = vector(each)
    out.write_text(json.dumps(data), encoding="utf-8")


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    if command == "finalize":
        finalize(Path(arguments[0]), Path(arguments[1]), arguments[2])
    elif command == "model_core":
        model_core(Path(arguments[0]))
    else:
        raise SystemExit(f"unknown command {command!r}: finalize or model_core")
