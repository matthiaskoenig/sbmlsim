"""The records and settings of sbmlsim 0.59, which named roadrunner, read with this version.

See `tests/data/sbmlsim_0_59/README.md`: the files were written by sbmlsim 0.59
with its engines and are never written again.
"""

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from sbmlsim import run
from sbmlsim.fit.result import OptimizationResult
from sbmlsim.project import SimulatorSettings

#: the files of sbmlsim 0.59
STORED = Path(__file__).parent / "data" / "sbmlsim_0_59"

#: the dummy kind of the tests of the run layer
DUMMY = "tests.run.kinds_dummy:DUMMY"


def test_the_settings_of_a_project_of_0_59_load_with_a_warning() -> None:
    """`engine` and `jit_optimization` warn and are ignored, the rest is kept."""
    stored = json.loads(
        (STORED / "simulator_settings.json").read_text(encoding="utf-8")
    )
    assert stored["engine"] == "core" and stored["jit_optimization"] == "O0"
    with pytest.warns(DeprecationWarning) as caught:
        settings = SimulatorSettings.model_validate(stored)
    messages = [str(w.message) for w in caught]
    assert any("`engine`" in m for m in messages)
    assert any("`jit_optimization`" in m for m in messages)
    assert settings.engine is None and settings.jit_optimization is None
    assert settings.relative_tolerance == 1e-8
    assert settings.simulator(n_workers=1).engine == "core"
    # the same settings naming roadrunner are refused, naming sbmlsim-compare
    roadrunner = {**stored, "engine": "roadrunner", "jit_optimization": None}
    with pytest.raises(ValidationError, match="sbmlsim-compare"):
        SimulatorSettings.model_validate(roadrunner)


def test_a_run_of_0_59_resumes(tmp_path: Path) -> None:
    """The out of a run of 0.59, which recorded the variable of the JIT, resumes."""
    out = tmp_path / "out"
    shutil.copytree(STORED / "run_dummy", out)
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["environment"] == {"SBMLSIM_JIT_OPTIMIZATION": "O0"}
    assert "libroadrunner" in record["versions"]
    spec = json.loads((STORED / "run_dummy_spec.json").read_text(encoding="utf-8"))
    summary = run.execute(DUMMY, spec, out, resume=True)
    assert summary["total"] == json.loads(
        (STORED / "run_dummy" / "total.json").read_text(encoding="utf-8")
    )
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "done"
    assert "libroadrunner" not in record["versions"]
    assert "SBMLSIM_JIT_OPTIMIZATION" not in record["environment"]


def test_a_fit_of_0_59_reads() -> None:
    """The record of a fit of 0.59, whose provenance names libroadrunner, reads."""
    result = OptimizationResult.from_json(STORED / "fit" / "optimization_result.json")
    assert result.provenance is not None
    assert result.provenance.versions["libroadrunner"] == "2.12.0.dev714"
    assert result.provenance.versions["sbmlsim"] == "0.59.1"
    assert result.size == 2
    best = result.parameter_set()
    stored = json.loads(
        (STORED / "fit" / "parameters.json").read_text(encoding="utf-8")
    )
    assert best.values["k"] == stored["sets"][0]["values"]["k"]
