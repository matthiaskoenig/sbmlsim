"""Generate 0.70.1 native controls on fixed physical times for the adaptive HCTZ scans."""

import argparse
import copy
import hashlib
import json
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from sbmlsim.model import model_sbml
from sbmlsim.simulation import Scan
from scripts import scan_fixtures

CASES = ("multiple_dosing", "pk_oral", "tutorial_scan")
DIRECTORY = Path(__file__).resolve().parents[1] / "tests/data/native_oracles/0.70.1"


def fixed(case, *, times=None):
    """Preserve the scan and all simulation settings except the requested output grid."""

    def build():
        simulation, observables = case.build()
        scan = Scan.of(simulation)
        assert scan.simulation.times is None and scan.simulation.steps is None
        fixed_simulation = copy.copy(scan.simulation)
        if times is None:
            fixed_simulation.steps = 288
        else:
            fixed_simulation.times = tuple(times)
        return Scan(fixed_simulation, scan.dimensions), observables

    return replace(case, build=build)


def generate(directory):
    """Write verified fixed-grid numeric controls for both HCTZ timecourses."""
    if (version("sbmlsim-core"), version("sbmlsim")) != ("0.70.1", "0.70.0"):
        raise ValueError("Expected public sbmlsim-core 0.70.1 and sbmlsim 0.70.0")
    directory.mkdir(parents=True, exist_ok=True)
    compile_model = model_sbml.compiled_model
    builds = {}

    def capture(*args, **kwargs):
        result = compile_model(*args, **kwargs)
        assert result.backend == "native-c"
        build = dict(result.native_c_provenance)
        library = Path(build.pop("library_path"))
        assert (
            hashlib.sha256(library.read_bytes()).hexdigest() == build["library_sha256"]
        )
        builds[build["source_sha256"]] = build
        return result

    for case in scan_fixtures.cases():
        if case.name not in CASES:
            continue
        builds.clear()
        with patch.object(model_sbml, "compiled_model", capture):
            data, model = scan_fixtures.run_case(fixed(case))
        assert builds
        result = {
            "core": "0.70.1",
            "backend": "native-c",
            "models": list(builds.values()),
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "steps": 288,
            "variables": data["result"]["variables"],
        }
        (directory / f"{case.name}_fixed.json").write_text(
            json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
