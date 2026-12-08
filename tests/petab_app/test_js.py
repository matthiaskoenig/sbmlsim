"""The tests of the fit core of the PEtab app, which are JavaScript and run under node.

`fit.mjs` is the code the page, its worker and these tests share, so a regression in it is a
regression of the app. Without this wrapper nothing of a run of the test suite would run them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.petab_app import ROOT, write_assets

TEST = ROOT / "tests" / "petab_app" / "fit.test.mjs"


@pytest.fixture(scope="module")
def assets(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The files of the app, written once for the tests of this module."""
    out = tmp_path_factory.mktemp("petab_app_js")
    write_assets(out)
    return out


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_fit_core_passes_its_tests(assets: Path) -> None:
    """`node --test tests/petab_app/fit.test.mjs` against the files the app is served with."""
    done = subprocess.run(
        [str(shutil.which("node")), "--test", str(TEST)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "SBMLSIM_PETAB_APP_ASSETS": str(assets)},
        check=False,
        timeout=900,
    )
    sys.stdout.write(done.stdout[-4000:])
    sys.stderr.write(done.stderr[-2000:])
    assert "# skipped 1" not in done.stdout, (
        "the tests skipped: the assets were not found"
    )
    assert done.returncode == 0, (
        "the tests of the fit core failed, see the output above"
    )
