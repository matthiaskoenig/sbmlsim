"""The example PEtab problems of the browser app."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from sbmlsim.petab_app.examples import EXAMPLES, REFERENCE_KINDS, Example

ROOT = Path(__file__).parents[2]


def test_every_example_names_a_directory_of_a_petab_problem() -> None:
    """Every example is a directory with the YAML its problem is entered by."""
    assert EXAMPLES, "the app has no examples"
    for example in EXAMPLES:
        directory = ROOT / example.directory
        assert directory.is_dir(), f"{example.id}: {directory} is no directory"
        assert (directory / "problem.yaml").is_file(), f"{example.id}: no problem.yaml"


def test_the_reference_of_an_example_is_one_of_the_three_kinds() -> None:
    """A reference is an optimum, a nominal value or absent, and never unmarked."""
    for example in EXAMPLES:
        assert example.reference_kind in REFERENCE_KINDS, example.id
        if example.reference_kind == "none":
            assert example.reference is None, example.id
        else:
            assert example.reference is not None, example.id


@pytest.mark.parametrize(
    "example",
    [e for e in EXAMPLES if e.reference_kind == "nominal"],
    ids=lambda e: e.id,
)
def test_a_nominal_reference_is_the_log_likelihood_of_the_problem(
    example: Example,
) -> None:
    """A nominal reference is the llh of the problem at the values of its table."""
    from sbmlsim.fit.petab_v2 import core

    evaluation: Any = core.evaluate(ROOT / example.directory / "problem.yaml")
    llh = evaluation["llh"] if isinstance(evaluation, dict) else evaluation.llh
    assert llh == pytest.approx(example.reference, abs=1e-4), example.id


def test_the_hctz_example_is_the_export_of_the_hctz_iv_fit(tmp_path: Path) -> None:
    """The committed HCTZ example is what the `petab` kind exports today."""
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "project": "examples.hctz_fitting.project:PROJECT",
                "subset": "IV",
                "split": False,
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    done = subprocess.run(
        [sys.executable, "-m", "sbmlsim.run", "petab", str(spec), "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    written = out / "petab"
    committed = ROOT / "examples" / "petab" / "hctz_iv"
    for path in sorted(written.iterdir()):
        if path.suffix not in {".tsv", ".yaml", ".xml"}:
            continue
        beside = committed / path.name
        assert beside.is_file(), f"the export has {path.name}, the example does not"
        assert beside.read_text(encoding="utf-8") == path.read_text(encoding="utf-8"), (
            f"{path.name} of the example is not what the export writes;"
            " run the petab kind again and commit it"
        )
    assert shutil.which("git") is not None
