"""Measure native PEtab SciML compilation and repeated likelihood evaluation.

Run `python scripts/sciml_benchmark.py` with the SciML test suite available.
The in-memory problems use case 001 with synthetic weights and a variable
hidden width. The original files stay untouched.
"""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import h5py
import numpy as np
import yaml
from sbmlsim_core import petab

from sbmlsim.sciml.testsuite import PROBLEM_IMPORT, SciMLSuite


def problem_files(directory: Path, width: int) -> dict[str, bytes]:
    """Build a reproducible 2-width-width-1 interaction network."""
    files = {f.name: f.read_bytes() for f in directory.iterdir() if f.is_file()}
    model = yaml.safe_load(files["net1.yaml"])
    rng = np.random.default_rng(42)
    buffer = BytesIO()
    with h5py.File(buffer, "w") as weights:
        weights["metadata/pytorch_format"] = True
        for layer, n_in, n_out in zip(
            model["layers"], (2, width, width), (width, width, 1), strict=True
        ):
            layer["args"].update(in_features=n_in, out_features=n_out)
            path = "parameters/net1/" + layer["layer_id"]
            weights[path + "/weight"] = rng.normal(0, 0.05, (n_out, n_in))
            weights[path + "/bias"] = np.full(n_out, 0.8 if n_out == 1 else 0.0)
    files["net1.yaml"] = yaml.safe_dump(model).encode()
    files["net1_ps.hdf5"] = buffer.getvalue()
    return files


def milliseconds(fn: Callable[[], object], repeats: int) -> float:
    """Median elapsed time, excluding teardown of the returned object."""
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        value = fn()
        samples.append(perf_counter_ns() - start)
        del value
    return median(samples) / 1e6


def benchmark(directory: Path, width: int) -> None:
    """Warm the process once and time loading and evaluation separately."""
    files = problem_files(directory, width)

    def load() -> petab.Problem:
        return petab.Problem.from_files(
            files, "problem.yaml", relative_tolerance=1e-10, absolute_tolerance=1e-10
        )

    problem = load()
    if not np.isfinite(problem.llh()):
        raise ValueError(f"Nonfinite likelihood for width {width}")
    count = problem.networks[0]["parameters"]
    print(
        f"{width:5} {count:10} {milliseconds(load, 3):10.3f} {milliseconds(problem.llh, 20):10.3f}"
    )


if __name__ == "__main__":
    case = SciMLSuite.load().path / PROBLEM_IMPORT / "001" / "petab"
    print("width parameters    load_ms     llh_ms")
    for size in (5, 20, 50):
        benchmark(case, size)
