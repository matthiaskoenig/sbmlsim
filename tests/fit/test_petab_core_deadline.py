"""The wall clock deadline of a problem of PEtab evaluated in sbmlsim-core.

`sbmlsim.fit.petab_v2.core` read a problem without a runtime, so the bindings
loaded its models into a runtime of their own, whose deadline is 30 s: the
evaluation of a problem of a large model, the PEtab test suite and the
benchmark collection depended on the load of the machine (sbmlsim-core#229).
A problem now runs on the runtime of the simulations of the process
(`sbmlsim.model.model_core.runtime`), whose deadline is the one of
`SBMLSIM_CORE_TIMEOUT_MS` alone, and a deadline which fires names itself.
"""

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from sbmlsim.fit.options import FitSettings
from sbmlsim.fit.petab_v2 import core
from sbmlsim.model import model_core
from sbmlsim.model.model_core import INTERRUPT, TIMEOUT_VARIABLE
from tests.fit.deadline_fit import OSCILLATOR, TIMES
from tests.simulator.models import sbml

#: the deadline of the runtime in this module [ms]: an evaluation of the
#: oscillator at `w = 0.55` takes about a second
DEADLINE_MS = 100

YAML = """format_version: 2.0.0
parameter_files: [parameters.tsv]
model_files:
  oscillator: {location: model.xml, language: sbml}
observable_files: [observables.tsv]
measurement_files: [measurements.tsv]
"""


@pytest.fixture
def problem_file(tmp_path: Path) -> Path:
    """Write the oscillator of `tests.fit.deadline_fit` as a problem of PEtab.

    The nominal `w = 0.55` is the frequency 1001, where a simulation takes
    about a second of steps of the integrator.
    """
    pytest.importorskip("sbmlsim_core")
    (tmp_path / "model.xml").write_text(sbml(OSCILLATOR), encoding="utf-8")
    (tmp_path / "observables.tsv").write_text(
        "observableId\tobservableFormula\tnoiseFormula\nobs_x\tx\t0.1\n",
        encoding="utf-8",
    )
    rows = "".join(f"obs_x\t{float(t)!r}\t{math.cos(t)!r}\n" for t in TIMES)
    (tmp_path / "measurements.tsv").write_text(
        "observableId\ttime\tmeasurement\n" + rows, encoding="utf-8"
    )
    (tmp_path / "parameters.tsv").write_text(
        "parameterId\tlowerBound\tupperBound\tnominalValue\testimate\n"
        "w\t0.1\t1\t0.55\ttrue\n",
        encoding="utf-8",
    )
    yaml_file = tmp_path / "problem.yaml"
    yaml_file.write_text(YAML, encoding="utf-8")
    return yaml_file


@pytest.fixture
def process_deadline(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give the runtime of the process the deadline `DEADLINE_MS`.

    The runtime is created once per process with the deadline of
    `TIMEOUT_VARIABLE`, so it is made again for the test and the one of the
    process is restored after it.
    """
    monkeypatch.setenv(TIMEOUT_VARIABLE, str(DEADLINE_MS))
    model_core.runtime.cache_clear()
    yield
    model_core.runtime.cache_clear()


def test_a_problem_runs_on_the_runtime_of_the_simulations(
    problem_file: Path,
) -> None:
    """The runtime of the process has no deadline, and neither has a problem."""
    evaluation = core.evaluate(problem_file)
    assert evaluation.failures == []
    assert np.isfinite(evaluation.llh)


def test_a_deadline_which_fires_in_a_problem_names_itself(
    problem_file: Path, process_deadline: None
) -> None:
    """The deadline of `SBMLSIM_CORE_TIMEOUT_MS` reaches the problem and names itself."""
    evaluation = core.evaluate(problem_file, settings=FitSettings())
    (failure,) = evaluation.failures
    assert failure.startswith("simulation 0: ")
    assert INTERRUPT in failure
    assert "wall clock deadline" in failure
    assert f"{DEADLINE_MS} ms of {TIMEOUT_VARIABLE}" in failure
    assert math.isnan(evaluation.llh)
