"""Write the oracle fixtures of the sampling, the sensitivity and the uncertainty.

    uv run python scripts/sampling_fixtures.py --out /tmp/sampling_fixtures

The numerics of the sampling (distributions, the distrib grammar, domains,
designs, the references of their targets), of the sensitivity (the chaos fit,
the local index, the classification) and of the uncertainty (uncertain values,
the propagation) move from python into the crates of sbmlsim-core. The
committed fixtures (`tests/data/sampling_fixtures` and their copies in
`testdata/sampling` of sbmlsim-core) are the frozen record of what sbmlsim
0.56 computes, the oracle the crates are tested against: they are never
written again. The script writes the fixtures of the current code into
`--out`, which `tests/sensitivity/test_sampling_fixtures.py` compares with the
committed record by meaning.

Every file is a JSON object of a `header` (what the file records, the fields
written as bits and how a number is written) and its `cases`, each

- `case`, the name of the case;
- `compare`, the rule of the numbers of its output by the top-level key of the
  output, `default` for every other key: `{"rule": "bits"}` (the bits of
  every double, pure arithmetic and the numbers sbmlsim already takes from
  sbmlsim-core), `{"rule": "ulps", "ulps": 4}` (a transcendental function of
  numpy or of the C library) or `{"rule": "rtol", "rtol": r, "relative_to":
  "value" | "field"}` (relative to the larger of the two numbers, or to the
  largest magnitude of the top-level field, e.g. the coefficients of a least
  squares fit, whose small ones are noise);
- `integrated`, whether its numbers come from a simulation, which another C
  library than glibc gives within the tolerance of `tests/native.py`;
- `generator_dependent`, the fields of the output (dotted paths from
  `output`) which a generator of numpy drew, which the crates replace with the
  streams of sbmlsim-core: they record what sbmlsim 0.56 drew and are no
  part of the comparison;
- `input`, what the case is computed from;
- `output`, what it gives, `null` for an error or a case of its inputs only;
- `error`, `{"type", "message"}` of the error it raises, else `null`.

A double is written in one of two ways, which the header names per file: as
the string `0x` with the 16 hex digits of its IEEE 754 bits (`hex`, every
number of the fields the header lists in `hex`, NaN and the infinities
included, e.g. `"0x3ff0000000000000"` for 1) or as a plain JSON number, the
shortest text which reads back as the same double, a NaN as `null` and an
infinity as `"inf"`/`"-inf"`. Mappings keep the order python built them in,
the files end with a newline and carry no time and no absolute path, so a run
writes the same bytes again.

The models of the cases are the packaged models of sbmlsim and the models of
`tests/data/sampling_fixtures/models`, which were written once from the
antimony of the tests (`pk.xml` the one-compartment model of
`tests.simulator.models.sbml_pk(blowup=True)`, `chain.xml` the chain of
`tests/sensitivity/models.py`, `domains.xml` a power law with domains of every
kind, `domains_no_integer.xml` an integer domain without an integer) and are
inputs of the script, copied into `models/` of `--out` with the packaged ones,
so a case names its model by the name of its file.

The files:

- `distributions.json`: every distribution class, `ppf` on a grid of
  probabilities (and outside the unit interval apart, `u_outside`) and `cdf`
  on a grid of values, with and without a reference (0 and negative ones
  included), truncated (an interval of almost no mass included), empirical
  (repeated values), fixed, with units, and their `to_dict`;
- `distrib.json`: `distrib.parse`, `distrib.support` and
  `distribution_from_formula`, with the errors;
- `domains.json`: the domains of SBML models (`domains`), `Domain.clip` of
  values and of intervals (integer, boolean, value sets, reversed bounds),
  `contains` and the text of a domain;
- `designs.json`: the deterministic designs (`local` with steps and clamps,
  `sobol`, `fast` and `morris` of the samplers of sbmlsim-core,
  `fit_repeats`), their `Dimension.to_dict()`, the values and the unit cube
  as bits; the designs of a fit (`fit_parameters`, `profile_parameters`,
  `posterior_parameters`) with the inputs the host passes the crates (R4 of
  the plan) and their deterministic parts (the covariance, the density of a
  profile and its draws at given probabilities); `lhs`, `random` and
  `population` with their inputs only (their points change with the
  generator) and their errors;
- `references.json`: the references of targets after the pre-initialization
  for the packaged models, read with roadrunner as `references(model, targets,
  simulation)` reads them, and `parameters_of`;
- `chaos.json`: `expansion` and `fit_chaos` on samples (points, outputs) with
  the fitted expansion (degree per element, the corrected leave-one-out error
  of every candidate degree and of the chosen one, the coefficients, S1, ST,
  S2, mean, variance, predictions), a sample which supports no degree and a
  constant element included; every case has a margin of at least `MARGIN`
  relative between the best and the second corrected leave-one-out error of
  every element, which the script checks;
- `local.json`: the local index (`sensitivity.local`) of scans of local
  designs, its inputs the values of the scan by label and its outputs `raw`
  and `normalized`;
- `classification.json`: the classifications of the IPCS and their symbols;
- `uncertain.json`: `Uncertain` of an SD, a CV, a range, an interval and a
  standard error, truncated, with its errors, and the moments of its
  distribution;
- `propagation.json`: replays of propagations on `pk.xml`: the settings, every
  block of draws asked for by scenario, the outputs of every draw (failed
  draws `NaN`), the judgement of every round with the decision of every
  hypothesis, the record, the summary and the report of the hypotheses;
- `covariance.json`: the correlation of the normal scores of covariances
  (linear normal, linear and log-scale log-normal, a correlation, units, two
  covariances, and their errors) with the first draws of a Sobol' design.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import struct
import sys
import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from sbmlsim.result.scan import ScanResult

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
#: the committed record, the frozen fixtures
FIXTURES = ROOT / "tests" / "data" / "sampling_fixtures"
#: the input models of the cases, written once, see the module
MODELS = FIXTURES / "models"
#: the files of the fixtures in the order they are written
FILES: tuple[str, ...] = (
    "distributions.json",
    "distrib.json",
    "domains.json",
    "designs.json",
    "references.json",
    "chaos.json",
    "local.json",
    "classification.json",
    "uncertain.json",
    "propagation.json",
    "covariance.json",
)
#: the format of a file of the fixtures
FORMAT = "sampling-fixtures/1"
#: the smallest margin between the best and the second corrected
#: leave-one-out error of an element of a chaos case, relative to the best
MARGIN = 1e-6
#: the errors a case records; any other error is a bug of the script
ERRORS = (ValueError, TypeError, OverflowError, KeyError)

BITS: dict[str, Any] = {"rule": "bits"}
ULPS: dict[str, Any] = {"rule": "ulps", "ulps": 4}
#: the references of the engine core agree with the ones of roadrunner to
#: this relative difference (R1 of the plan)
REFERENCES_RTOL: dict[str, Any] = {"rule": "rtol", "rtol": 1e-8, "relative_to": "value"}
#: the least squares of the crates agree with the ones of LAPACK to this
#: relative difference of the largest magnitude of a field
CHAOS_RTOL: dict[str, Any] = {"rule": "rtol", "rtol": 1e-10, "relative_to": "field"}
#: the moments of a distribution of quadrature (R7 of the plan)
QUAD_RTOL: dict[str, Any] = {"rule": "rtol", "rtol": 1e-9, "relative_to": "value"}

#: the text of the numbers of every header
NUMBERS = (
    "A field of `hex` holds every double as the string `0x` and the 16 hex "
    "digits of its IEEE 754 bits; every other number is a plain JSON number, "
    "the shortest text of its double, a NaN `null` and an infinity "
    '`"inf"`/`"-inf"`. An integer is an integer.'
)


# --- encoding -----------------------------------------------------------------


def bits(x: float) -> str:
    """Get the bits of a double as `0x` and 16 hex digits."""
    return "0x" + format(struct.unpack("<Q", struct.pack("<d", float(x)))[0], "016x")


def from_bits(text: str) -> float:
    """Get the double of its bits, see `bits`."""
    return float(struct.unpack("<d", struct.pack("<Q", int(text[2:], 16)))[0])


def hexs(values: Any) -> Any:
    """Get the bits of every double of a number or an array, nested as the array."""
    array = np.asarray(_magnitude(values), dtype=float)
    if array.ndim == 0:
        return bits(float(array))
    return [hexs(item) for item in array]


def _magnitude(value: Any) -> Any:
    """Get the magnitude of a quantity, the value of anything else."""
    return getattr(value, "magnitude", value)


def _unit(value: Any) -> str | None:
    """Get the unit of a quantity, `None` for anything else."""
    units = getattr(value, "units", None)
    return None if units is None else str(units)


def plain(value: Any) -> Any:
    """Get a value as JSON types, see the module; a quantity as `{value, unit}`."""
    from sbmlsim.simulator.plans import jsonable

    if hasattr(value, "units") and hasattr(value, "magnitude"):
        return {"value": plain(value.magnitude), "unit": str(value.units)}
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    return jsonable(value)


def dumps(data: Any) -> str:
    """Get the text of a JSON file of the fixtures."""
    return json.dumps(data, indent=1, allow_nan=False, ensure_ascii=False) + "\n"


def case(
    name: str,
    inputs: Mapping[str, Any],
    run: Callable[[], Mapping[str, Any] | None],
    *,
    compare: Mapping[str, Any] | None = None,
    integrated: bool = False,
    generator_dependent: Sequence[str] = (),
) -> dict[str, Any]:
    """Run a case and get its record, see the module.

    Args:
        name: the name of the case.
        inputs: what the case is computed from.
        run: computes the output, `None` for a case of its inputs only.
        compare: the rules of the numbers of the output by its top-level key,
            `{"default": BITS}` by default.
        integrated: whether the numbers come from a simulation.
        generator_dependent: the fields of the output a generator drew.

    Returns:
        The record.
    """
    output: Mapping[str, Any] | None = None
    error: dict[str, str] | None = None
    try:
        # the warnings of numpy and the logs of a case are no part of it, and
        # the warnings are errors under pytest
        with _quiet(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            output = run()
    except ERRORS as err:
        error = {"type": type(err).__name__, "message": str(err)}
    record: dict[str, Any] = {
        "case": name,
        "compare": dict(compare or {"default": BITS}),
        "integrated": integrated,
        "generator_dependent": list(generator_dependent),
        "input": plain(inputs),
        "output": None if output is None else _json(output),
        "error": error,
    }
    return record


def _json(value: Any) -> Any:
    """Get an output as JSON types; strings of bits stay as they are."""
    if isinstance(value, Mapping):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json(v) for v in value]
    return plain(value)


def header(description: str, hex_fields: Sequence[str]) -> dict[str, Any]:
    """Get the header of a file."""
    return {
        "format": FORMAT,
        "description": description,
        "hex": list(hex_fields),
        "numbers": NUMBERS,
    }


@contextmanager
def _quiet() -> Generator[None]:
    """Silence the warnings the cases log on purpose (clamps, failed points)."""
    previous = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        yield
    finally:
        logging.disable(previous)


# --- distributions ------------------------------------------------------------

#: the probabilities of `ppf`
U = [
    0.0,
    1e-300,
    1e-12,
    1e-6,
    0.001,
    0.025,
    0.1,
    0.25,
    1.0 / 3.0,
    0.5,
    0.75,
    0.9,
    0.975,
    0.999,
    1.0 - 1e-12,
    np.nextafter(1.0, 0.0),
    1.0,
]
#: the probabilities outside the unit interval, kept apart
U_OUTSIDE = [-0.25, -1e-12, 1.0 + 1e-12, 1.25]


def _distribution_cases() -> list[dict[str, Any]]:
    """Get the cases of the distributions."""
    from sbmlsim.simulation.sampling import distributions as d
    from sbmlsim.units import ureg

    def q(value: Any, unit: str) -> Any:
        return ureg.Quantity(value, unit)

    nan = math.nan
    #: name, class, arguments, reference, values of `cdf`, rule
    specs: list[tuple[str, str, dict[str, Any], Any, list[float], dict[str, Any]]] = [
        (
            "uniform",
            "Uniform",
            {"lower": 0.0, "upper": 1.0},
            None,
            [-1.0, 0.0, 0.3, 1.0, 2.0, nan],
            BITS,
        ),
        (
            "uniform_negative",
            "Uniform",
            {"lower": -2.0, "upper": 3.0},
            None,
            [-3.0, -2.0, 0.0, 0.5, 3.0, 4.0],
            BITS,
        ),
        (
            "uniform_degenerate",
            "Uniform",
            {"lower": 1.5, "upper": 1.5},
            None,
            [1.0, 1.5, 2.0],
            BITS,
        ),
        (
            "uniform_inverted",
            "Uniform",
            {"lower": 2.0, "upper": 1.0},
            None,
            [1.5],
            BITS,
        ),
        ("uniform_without_bounds", "Uniform", {"lower": 1.0}, None, [1.0], BITS),
        (
            "uniform_bounds_and_relative",
            "Uniform",
            {"lower": 1.0, "upper": 2.0, "relative": 0.1},
            None,
            [1.0],
            BITS,
        ),
        ("uniform_relative_zero_width", "Uniform", {"relative": 0.0}, 2.0, [1.0], BITS),
        (
            "uniform_relative",
            "Uniform",
            {"relative": 0.2},
            2.0,
            [1.0, 1.6, 2.0, 2.4, 3.0],
            BITS,
        ),
        (
            "uniform_relative_reference_zero",
            "Uniform",
            {"relative": 0.2},
            0.0,
            [-1.0, 0.0, 1.0],
            BITS,
        ),
        (
            "uniform_relative_reference_negative",
            "Uniform",
            {"relative": 0.2},
            -3.0,
            [-4.0, -3.6, -3.0, -2.4, 0.0],
            BITS,
        ),
        (
            "uniform_relative_without_reference",
            "Uniform",
            {"relative": 0.2},
            None,
            [1.0],
            BITS,
        ),
        (
            "uniform_relative_reference_quantity",
            "Uniform",
            {"relative": 0.5},
            q(2.0, "mg"),
            [1.0, 2.0, 3.0],
            BITS,
        ),
        (
            "uniform_quantities",
            "Uniform",
            {"lower": q(1.0, "mg"), "upper": q(0.003, "g")},
            None,
            [0.5, 1.0, 2.0, 3.0],
            BITS,
        ),
        (
            "uniform_quantity_mismatch",
            "Uniform",
            {"lower": q(1.0, "mg"), "upper": q(3.0, "s")},
            None,
            [1.0],
            BITS,
        ),
        (
            "loguniform",
            "LogUniform",
            {"lower": 1e-3, "upper": 1e2},
            None,
            [0.0, 1e-4, 1e-3, 0.1, 1.0, 1e2, 1e3, -1.0],
            ULPS,
        ),
        (
            "loguniform_degenerate",
            "LogUniform",
            {"lower": 2.0, "upper": 2.0},
            None,
            [1.0, 2.0, 3.0],
            ULPS,
        ),
        (
            "loguniform_not_positive",
            "LogUniform",
            {"lower": 0.0, "upper": 2.0},
            None,
            [1.0],
            ULPS,
        ),
        (
            "loguniform_factor",
            "LogUniform",
            {"factor": 10.0},
            5.0,
            [0.1, 0.5, 5.0, 50.0, 500.0],
            ULPS,
        ),
        (
            "loguniform_factor_not_above_one",
            "LogUniform",
            {"factor": 1.0},
            5.0,
            [1.0],
            ULPS,
        ),
        (
            "loguniform_factor_reference_zero",
            "LogUniform",
            {"factor": 10.0},
            0.0,
            [1.0],
            ULPS,
        ),
        (
            "loguniform_factor_reference_negative",
            "LogUniform",
            {"factor": 10.0},
            -1.0,
            [1.0],
            ULPS,
        ),
        (
            "loguniform_factor_reference_quantity",
            "LogUniform",
            {"factor": 4.0},
            q(8.0, "mmol/l"),
            [2.0, 8.0, 32.0],
            ULPS,
        ),
        (
            "normal",
            "Normal",
            {"mean": 1.0, "sd": 0.5},
            None,
            [-1.0, 0.0, 0.5, 1.0, 1.5, 3.0, 10.0, nan],
            BITS,
        ),
        (
            "normal_cv",
            "Normal",
            {"mean": -2.0, "cv": 0.3},
            None,
            [-3.0, -2.0, -1.0],
            BITS,
        ),
        (
            "normal_sd_and_cv",
            "Normal",
            {"mean": 1.0, "sd": 0.5, "cv": 0.1},
            None,
            [1.0],
            BITS,
        ),
        (
            "normal_sd_not_positive",
            "Normal",
            {"mean": 1.0, "sd": 0.0},
            None,
            [1.0],
            BITS,
        ),
        ("normal_cv_relative", "Normal", {"cv": 0.2}, 3.0, [2.0, 3.0, 4.0], BITS),
        ("normal_cv_reference_zero", "Normal", {"cv": 0.2}, 0.0, [0.0], BITS),
        (
            "normal_cv_reference_negative",
            "Normal",
            {"cv": 0.2},
            -4.0,
            [-5.0, -4.0, -3.0],
            BITS,
        ),
        (
            "normal_sd_relative_reference_zero",
            "Normal",
            {"sd": 0.5},
            0.0,
            [-0.5, 0.0, 0.5],
            BITS,
        ),
        (
            "normal_sd_relative_reference_quantity",
            "Normal",
            {"sd": q(0.5, "g")},
            q(2000.0, "mg"),
            [1500.0, 2000.0, 2.5],
            BITS,
        ),
        ("normal_cv_without_reference", "Normal", {"cv": 0.2}, None, [0.0], BITS),
        (
            "lognormal",
            "LogNormal",
            {"median": 2.0, "cv": 0.5},
            None,
            [-1.0, 0.0, 0.5, 2.0, 5.0, 100.0],
            ULPS,
        ),
        ("lognormal_relative", "LogNormal", {"cv": 0.3}, 4.0, [1.0, 4.0, 10.0], ULPS),
        (
            "lognormal_relative_reference_zero",
            "LogNormal",
            {"cv": 0.3},
            0.0,
            [1.0],
            ULPS,
        ),
        (
            "lognormal_relative_reference_negative",
            "LogNormal",
            {"cv": 0.3},
            -1.0,
            [1.0],
            ULPS,
        ),
        (
            "lognormal_median_not_positive",
            "LogNormal",
            {"median": -1.0, "cv": 0.3},
            None,
            [1.0],
            ULPS,
        ),
        ("lognormal_without_cv", "LogNormal", {"median": 1.0}, None, [1.0], ULPS),
        (
            "lognormal_quantity",
            "LogNormal",
            {"median": q(70.0, "kg"), "cv": 0.2},
            None,
            [50.0, 70.0, 90.0],
            ULPS,
        ),
        (
            "empirical_repeats",
            "Empirical",
            {"values": [3.0, 1.0, 2.0, 2.0, 2.0, 5.0]},
            None,
            [0.0, 1.0, 1.5, 2.0, 2.5, 5.0, 6.0, nan],
            BITS,
        ),
        (
            "empirical_single",
            "Empirical",
            {"values": [4.0]},
            None,
            [3.0, 4.0, 5.0],
            BITS,
        ),
        (
            "empirical_all_equal",
            "Empirical",
            {"values": [2.0, 2.0, 2.0]},
            None,
            [1.0, 2.0, 3.0],
            BITS,
        ),
        (
            "empirical_quantity",
            "Empirical",
            {"values": q(np.array([30.0, 10.0, 20.0]), "mg")},
            None,
            [5.0, 10.0, 25.0],
            BITS,
        ),
        ("empirical_empty", "Empirical", {"values": []}, None, [1.0], BITS),
        ("fixed", "Fixed", {"value": 3.0}, None, [2.0, 3.0, 4.0], BITS),
        (
            "fixed_quantity",
            "Fixed",
            {"value": q(2.0, "mg")},
            None,
            [1.0, 2.0, 3.0],
            BITS,
        ),
    ]
    truncated: list[tuple[str, Callable[[], Any], Any, list[float], dict[str, Any]]] = [
        (
            "truncated_normal",
            lambda: d.Truncated(d.Normal(0.0, 1.0), -1.0, 2.0),
            None,
            [-2.0, -1.0, 0.0, 2.0, 3.0],
            BITS,
        ),
        (
            "truncated_normal_lower",
            lambda: d.Truncated(d.Normal(0.0, 1.0), lower=0.5),
            None,
            [0.0, 0.5, 1.0, 9.0],
            BITS,
        ),
        (
            "truncated_normal_upper",
            lambda: d.Truncated(d.Normal(0.0, 1.0), upper=-0.5),
            None,
            [-9.0, -1.0, -0.5, 0.0],
            BITS,
        ),
        (
            "truncated_normal_almost_no_mass_upper",
            lambda: d.Truncated(d.Normal(0.0, 1.0), 8.0, 9.0),
            None,
            [7.0, 8.0, 8.5, 9.0, 10.0],
            BITS,
        ),
        (
            "truncated_normal_almost_no_mass_lower",
            lambda: d.Truncated(d.Normal(0.0, 1.0), -9.0, -8.0),
            None,
            [-10.0, -9.0, -8.5, -8.0, -7.0],
            BITS,
        ),
        (
            "truncated_normal_little_mass_upper",
            lambda: d.Truncated(d.Normal(0.0, 1.0), 5.0, 6.5),
            None,
            [4.0, 5.0, 5.5, 6.5, 7.0],
            BITS,
        ),
        (
            "truncated_normal_little_mass_lower",
            lambda: d.Truncated(d.Normal(0.0, 1.0), -6.5, -5.0),
            None,
            [-7.0, -6.5, -5.5, -5.0, -4.0],
            BITS,
        ),
        (
            "truncated_normal_no_mass",
            lambda: d.Truncated(d.Normal(0.0, 1.0), 40.0, 41.0),
            None,
            [40.0],
            BITS,
        ),
        (
            "truncated_uniform",
            lambda: d.Truncated(d.Uniform(0.0, 10.0), 2.0, 5.0),
            None,
            [1.0, 2.0, 3.0, 5.0, 6.0],
            BITS,
        ),
        (
            "truncated_uniform_no_mass",
            lambda: d.Truncated(d.Uniform(0.0, 1.0), 2.0, 3.0),
            None,
            [2.0],
            BITS,
        ),
        (
            "truncated_without_bounds",
            lambda: d.Truncated(d.Normal(0.0, 1.0)),
            None,
            [0.0],
            BITS,
        ),
        (
            "truncated_reversed_bounds",
            lambda: d.Truncated(d.Normal(0.0, 1.0), 2.0, 1.0),
            None,
            [0.0],
            BITS,
        ),
        (
            "truncated_lognormal",
            lambda: d.Truncated(d.LogNormal(1.0, 0.5), 0.5, 3.0),
            None,
            [0.1, 0.5, 1.0, 3.0, 4.0],
            ULPS,
        ),
        (
            "truncated_relative_normal",
            lambda: d.Truncated(d.Normal(cv=0.3), lower=0.0),
            2.0,
            [-1.0, 0.0, 2.0, 4.0],
            BITS,
        ),
        (
            "truncated_relative_reference_zero",
            lambda: d.Truncated(d.Normal(cv=0.3), lower=0.0),
            0.0,
            [0.0],
            BITS,
        ),
        (
            "truncated_empirical",
            lambda: d.Truncated(d.Empirical([1.0, 2.0, 3.0, 4.0]), 1.5, 3.5),
            None,
            [1.0, 2.0, 3.0, 4.0],
            BITS,
        ),
        (
            "truncated_quantity_bounds",
            lambda: d.Truncated(
                d.Normal(q(1.0, "g"), q(0.5, "g")), q(500.0, "mg"), q(2.0, "g")
            ),
            None,
            [0.25, 1.0, 1.5],
            BITS,
        ),
    ]
    cases: list[dict[str, Any]] = []
    for name, cls, arguments, reference, x, rule in specs:
        cases.append(
            _distribution_case(
                name,
                {"class": cls, "arguments": arguments},
                lambda cls=cls, arguments=arguments: getattr(d, cls)(**arguments),
                reference,
                x,
                rule,
            )
        )
    for name, make, reference, x, rule in truncated:
        cases.append(
            _distribution_case(name, {"class": "Truncated"}, make, reference, x, rule)
        )
    cases.append(
        case(
            "from_dict_unknown_type",
            {"to_dict": {"type": "Gamma"}},
            lambda: {"to_dict": d.distribution_from_dict({"type": "Gamma"}).to_dict()},
        )
    )
    return cases


def _distribution_case(
    name: str,
    given: dict[str, Any],
    make: Callable[[], Any],
    reference: Any,
    x: list[float],
    rule: dict[str, Any],
) -> dict[str, Any]:
    """Get a case of a distribution: `to_dict`, `ppf` and `cdf`."""
    from sbmlsim.simulation.sampling.distributions import distribution_from_dict

    inputs: dict[str, Any] = dict(given)
    try:
        distribution = make()
        inputs["to_dict"] = distribution.to_dict()
    except ERRORS:
        distribution = None
    inputs.update({"reference": reference, "u": U, "u_outside": U_OUTSIDE, "x": x})

    def run() -> dict[str, Any]:
        built = make() if distribution is None else distribution
        again = distribution_from_dict(built.to_dict())
        if again.to_dict() != built.to_dict():
            raise AssertionError(f"{name}: to_dict does not round trip")
        values = built.ppf(np.asarray(U), reference)
        outside = built.ppf(np.asarray(U_OUTSIDE), reference)
        return {
            "to_dict": built.to_dict(),
            "is_relative": built.is_relative,
            "unit": _unit(values),
            "ppf": hexs(values),
            "ppf_outside": hexs(outside),
            "cdf": hexs(built.cdf(np.asarray(x), reference)),
        }

    return case(name, inputs, run, compare={"default": rule, "to_dict": BITS})


# --- distrib ------------------------------------------------------------------


def _distrib_cases() -> list[dict[str, Any]]:
    """Get the cases of the distrib grammar."""
    from sbmlsim import distrib
    from sbmlsim.simulation.sampling import distribution_from_formula

    formulas = [
        "normal(0.3, 0.05)",
        "normal(0.3, 0.05, 0.01, 0.6)",
        "lognormal(-1.2, 0.3)",
        "lognormal(0, 1, 0.1, 10)",
        "uniform(1, 2)",
        "  uniform ( 1e-3 , 2E2 )  ",
        "uniform(-inf, inf)",
        "normal(1, nan)",
        "lognormal(0, 25.9)",
        "lognormal(0, 26)",
        "lognormal(0, 30, 1, 2)",
        "normal(1, 2, 3)",
        "uniform(1, 2, 3, 4)",
        "gamma(1, 2)",
        "normal(a, 1)",
        "normal()",
        "normal 1, 2",
        "normal(1, 2)x",
        "Normal(1, 2)",
        "normal(1,, 2)",
        "",
    ]
    cases = []
    for k, formula in enumerate(formulas):

        def parse(formula: str = formula) -> dict[str, Any]:
            parsed = distrib.parse(formula)
            return {
                "name": parsed.name,
                "args": hexs(parsed.args),
                "bounds": None if parsed.bounds is None else hexs(parsed.bounds),
            }

        def support(formula: str = formula) -> dict[str, Any]:
            return {"support": hexs(distrib.support(formula))}

        def distribution(formula: str = formula) -> dict[str, Any]:
            return {"to_dict": distribution_from_formula(formula).to_dict()}

        given = {"formula": formula}
        cases.append(case(f"parse_{k}", given, parse))
        cases.append(case(f"support_{k}", given, support))
        cases.append(
            case(
                f"distribution_{k}",
                given,
                distribution,
                compare={"default": ULPS},
            )
        )
    return cases


# --- domains ------------------------------------------------------------------


def _domain_dict(domain: Any) -> dict[str, Any]:
    """Get a domain as JSON types."""
    return {
        "lower": domain.lower,
        "upper": domain.upper,
        "values": str(domain.values.value),
    }


def _domain_cases() -> list[dict[str, Any]]:
    """Get the cases of the domains."""
    from sbmlsim.domains import Domain, Values, domains

    cases = []
    for model in ("domains.xml", "domains_no_integer.xml", "chain.xml"):
        cases.append(
            case(
                f"domains_of_{Path(model).stem}",
                {"model": model},
                lambda model=model: {
                    "domains": {
                        sid: _domain_dict(domain)
                        for sid, domain in domains(MODELS / model).items()
                    }
                },
            )
        )
    text = "<sbml xmlns='http://www.sbml.org/sbml/level3/version2/core'/>"
    cases.append(
        case(
            "domains_of_no_model",
            {"sbml": text},
            lambda: {"domains": {s: _domain_dict(v) for s, v in domains(text).items()}},
        )
    )
    inf = math.inf
    integer, boolean, continuous = Values.INTEGER, Values.BOOLEAN, Values.CONTINUOUS
    spans: list[tuple[str, float, float, Values]] = [
        ("unit", 0.0, 1.0, continuous),
        ("half_open", 0.0, inf, continuous),
        ("unbounded", -inf, inf, continuous),
        ("integer", 0.0, 3.0, integer),
        ("integer_fractional_bounds", 0.5, 3.5, integer),
        ("integer_unbounded", -inf, inf, integer),
        ("integer_single", 2.0, 2.0, integer),
        ("boolean", 0.0, 1.0, boolean),
        ("integer_without_integer", 0.2, 0.8, integer),
        ("boolean_without_integer", 0.2, 0.8, boolean),
    ]
    values = [
        -inf,
        -2.5,
        -0.5,
        -0.2,
        0.0,
        0.2,
        0.5,
        0.51,
        0.6,
        0.94,
        1.0,
        1.081,
        1.15,
        2.3,
        2.5,
        3.4,
        3.5,
        1e6,
        inf,
    ]
    intervals = [
        (-0.1, 1.2),
        (1.2, -0.1),
        (2.0, 0.5),
        (0.2, 2.6),
        (0.6, 3.2),
        (-inf, 2.2),
        (0.2, 0.7),
        (0.8, 0.2),
        (-inf, inf),
        (0.0, 1.0),
        (1.5, 1.5),
    ]
    for name, lower, upper, kind in spans:
        given = {"lower": lower, "upper": upper, "values": str(kind.value)}

        def run(
            lower: float = lower, upper: float = upper, kind: Values = kind
        ) -> dict[str, Any]:
            with _quiet():
                domain = Domain(lower, upper, kind)
                return {
                    "text": str(domain),
                    "clip": hexs([domain.clip(v) for v in values]),
                    "clip_intervals": hexs([domain.clip(a, b) for a, b in intervals]),
                    "contains": [domain.contains(v) for v in [*values, math.nan]],
                }

        cases.append(
            case(
                f"domain_{name}",
                {**given, "values_clipped": values, "intervals": intervals},
                run,
            )
        )
    cases.append(
        case(
            "clip_nan",
            {"lower": 0.0, "upper": 1.0, "values": "continuous", "value": math.nan},
            lambda: {"clip": hexs(Domain(0.0, 1.0).clip(math.nan))},
        )
    )
    return cases


# --- designs ------------------------------------------------------------------


def _model(name: str) -> Any:
    """Get a loaded model of roadrunner of a model of the fixtures."""
    from sbmlsim.engine import Engine
    from sbmlsim.model.model_sbml import load_model
    from sbmlsim.simulator import Simulator

    path = _model_path(name)
    return load_model(Simulator(engine="roadrunner").load(str(path)), Engine.ROADRUNNER)


def _model_path(name: str) -> Path:
    """Get the path of a model of the fixtures by the name of its file."""
    packaged = _packaged()
    return packaged[name] if name in packaged else MODELS / name


def _packaged() -> dict[str, Path]:
    """Get the packaged models by the name of their file."""
    from sbmlsim import resources

    paths = (
        resources.REPRESSILATOR_SBML,
        resources.DEMO_SBML,
        resources.MIDAZOLAM_SBML,
        resources.HCTZ_SBML,
    )
    return {path.name: path for path in paths}


def _dimension(dimension: Any) -> dict[str, Any]:
    """Get a dimension with its values as bits."""
    return {
        "dimension": dimension.to_dict(),
        "values": {t: hexs(v) for t, v in dimension.values.items()},
        "units": {t: _unit(v) for t, v in dimension.values.items()},
    }


def _references_of(model: Any, distributions: Mapping[str, Any]) -> dict[str, Any]:
    """Get the references the relative distributions of a design read."""
    from sbmlsim.simulation.sampling import references

    relative = [t for t, d in distributions.items() if d.is_relative]
    return references(model, relative) if relative else {}


def _design_cases() -> list[dict[str, Any]]:
    """Get the cases of the designs."""
    from sbmlsim.domains import Domain
    from sbmlsim.simulation.sampling import (
        Empirical,
        LogNormal,
        Normal,
        Truncated,
        Uniform,
        designs,
        fast,
        lhs,
        local,
        morris,
        population,
        random,
        references,
        sobol,
    )

    cases: list[dict[str, Any]] = []
    model = _model("domains.xml")
    stated = designs.model_domains(model)

    def local_case(
        name: str,
        targets: Any,
        delta: float,
        domains: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        given_domains = stated if domains is None else domains
        try:
            refs: Any = references(model, list(dict.fromkeys(targets)))
        except ERRORS:
            refs = None
        inputs = {
            "model": "domains.xml",
            "targets": targets,
            "delta": delta,
            "references": refs,
            "domains": {s: _domain_dict(v) for s, v in given_domains.items()},
        }

        def run() -> dict[str, Any]:
            with _quiet():
                return _dimension(local(targets, delta, model=model, domains=domains))

        return case(name, inputs, run, compare={"default": REFERENCES_RTOL})

    cases += [
        local_case("local", ["a", "b", "c"], 0.1, {}),
        local_case("local_reference_zero_and_negative", ["a", "z", "neg"], 0.05, {}),
        local_case(
            "local_clamped_to_the_domains_of_the_model",
            ["a", "stage", "flag", "frac", "open", "b", "V", "C"],
            0.1,
        ),
        local_case(
            "local_given_domains",
            ["a", "b"],
            0.2,
            {"a": Domain(0.0, 2.2), "b": Domain(2.9, 3.1)},
        ),
        local_case(
            "local_reference_outside_the_domain",
            ["b", "c"],
            0.1,
            {"b": Domain(3.5, 4.0), "c": Domain(0.0, 3.9)},
        ),
        local_case("local_repeated_targets", ["a", "b", "a"], 0.1, {}),
        local_case("local_without_targets", [], 0.1, {}),
        local_case("local_delta_zero", ["a"], 0.0, {}),
        local_case("local_delta_one", ["a"], 1.0, {}),
        local_case("local_unknown_target", ["a", "nope"], 0.1, {}),
        local_case("local_targets_string", "a", 0.1, {}),
    ]

    pk = _model("pk.xml")
    distributions: dict[str, Any] = {
        "ka": Uniform(0.5, 1.5),
        "ke": Normal(cv=0.2),
        "V": LogNormal(cv=0.3),
        "PODOSE": Truncated(Normal(100.0, 30.0), lower=0.0),
        "kb": Empirical([0.0, 0.01, 0.01, 0.02]),
    }
    refs = _references_of(pk, distributions)
    dist_dicts = {t: d.to_dict() for t, d in distributions.items()}

    def global_case(
        name: str,
        method: str,
        arguments: dict[str, Any],
        chosen: Mapping[str, Any] = distributions,
    ) -> dict[str, Any]:
        functions = {"sobol": sobol, "fast": fast, "morris": morris}
        chosen_refs = {t: v for t, v in refs.items() if t in chosen}
        inputs = {
            "model": "pk.xml",
            "method": method,
            "distributions": {t: d.to_dict() for t, d in chosen.items()}
            if isinstance(chosen, Mapping)
            else chosen,
            "arguments": arguments,
            "references": chosen_refs,
        }

        def run() -> dict[str, Any]:
            dimension = functions[method](chosen, **arguments, model=pk)
            out = _dimension(dimension)
            record = dimension.design
            if record is None:
                raise AssertionError(f"{name}: the design has no record")
            out["unit_cube"] = hexs(designs.unit_cube(record, len(chosen)))
            return out

        return case(
            name,
            inputs,
            run,
            compare={
                "default": ULPS,
                "unit_cube": BITS,
            },
        )

    two = {"ka": distributions["ka"], "PODOSE": distributions["PODOSE"]}
    cases += [
        global_case("sobol", "sobol", {"n": 8, "seed": 7}),
        global_case(
            "sobol_second_order",
            "sobol",
            {"n": 4, "seed": 3, "second_order": True},
            two,
        ),
        global_case("fast", "fast", {"n": 65, "m": 4, "seed": 11}, two),
        global_case("fast_m2", "fast", {"n": 17, "m": 2, "seed": 2}),
        global_case("morris", "morris", {"trajectories": 4, "seed": 5}),
        global_case(
            "morris_levels_6",
            "morris",
            {"trajectories": 3, "levels": 6, "seed": 9},
            two,
        ),
        global_case("sobol_n_not_power_of_two", "sobol", {"n": 6, "seed": 1}),
        global_case("sobol_n_one", "sobol", {"n": 1, "seed": 1}),
        global_case("sobol_n_zero", "sobol", {"n": 0, "seed": 1}),
        global_case("sobol_seed_negative", "sobol", {"n": 4, "seed": -1}),
        global_case("sobol_seed_too_large", "sobol", {"n": 4, "seed": 2**64}),
        global_case("sobol_seed_largest", "sobol", {"n": 4, "seed": 2**64 - 1}, two),
        global_case("sobol_seed_bool", "sobol", {"n": 4, "seed": True}),
        global_case("sobol_seed_float", "sobol", {"n": 4, "seed": 1.0}),
        global_case("fast_n_too_small", "fast", {"n": 64, "m": 4, "seed": 1}),
        global_case("fast_m_zero", "fast", {"n": 64, "m": 0, "seed": 1}),
        global_case(
            "morris_one_level", "morris", {"trajectories": 4, "levels": 1, "seed": 1}
        ),
        global_case("morris_no_trajectory", "morris", {"trajectories": 0, "seed": 1}),
        global_case("sobol_no_distribution", "sobol", {"n": 4, "seed": 1}, {}),
    ]
    cases.append(
        case(
            "sobol_distributions_not_a_mapping",
            {"distributions": "ka", "n": 4, "seed": 1},
            lambda: _dimension(sobol("ka", 4, seed=1)),  # ty: ignore[invalid-argument-type]
        )
    )
    cases.append(
        case(
            "sobol_not_a_distribution",
            {"distributions": {"ka": 1.0}, "n": 4, "seed": 1},
            lambda: _dimension(sobol({"ka": 1.0}, 4, seed=1)),  # ty: ignore[invalid-argument-type]
        )
    )
    cases.append(
        case(
            "sobol_relative_without_model",
            {"distributions": {"ke": dist_dicts["ke"]}, "n": 4, "seed": 1},
            lambda: _dimension(sobol({"ke": distributions["ke"]}, 4, seed=1)),
        )
    )

    # the designs of the generators of numpy: their inputs and errors only
    absolute = {
        "a": Uniform(0.0, 1.0),
        "b": Normal(2.0, 0.5),
        "c": LogNormal(1.0, 0.4),
    }
    correlation = [[1.0, 0.5, 0.2], [0.5, 1.0, -0.3], [0.2, -0.3, 1.0]]
    not_definite = [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]
    drawn: list[tuple[str, Callable[..., Any], dict[str, Any], Mapping[str, Any]]] = [
        ("random", random, {"n": 16, "seed": 1}, absolute),
        (
            "random_correlation",
            random,
            {"n": 16, "seed": 1, "correlation": correlation},
            absolute,
        ),
        (
            "random_correlation_not_positive_definite",
            random,
            {"n": 16, "seed": 1, "correlation": not_definite},
            absolute,
        ),
        (
            "random_correlation_not_symmetric",
            random,
            {
                "n": 16,
                "seed": 1,
                "correlation": [[1.0, 0.5, 0.0], [0.4, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
            absolute,
        ),
        (
            "random_correlation_wrong_shape",
            random,
            {"n": 16, "seed": 1, "correlation": [[1.0, 0.5], [0.5, 1.0]]},
            absolute,
        ),
        (
            "random_correlation_diagonal_not_one",
            random,
            {
                "n": 16,
                "seed": 1,
                "correlation": [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
            absolute,
        ),
        ("random_n_zero", random, {"n": 0, "seed": 1}, absolute),
        ("random_relative", random, {"n": 8, "seed": 4}, {"ke": distributions["ke"]}),
        ("lhs", lhs, {"n": 16, "seed": 2}, absolute),
        (
            "lhs_correlation",
            lhs,
            {"n": 32, "seed": 2, "correlation": correlation},
            absolute,
        ),
        (
            "lhs_correlation_n_below_targets",
            lhs,
            {"n": 3, "seed": 2, "correlation": correlation},
            absolute,
        ),
        (
            "lhs_correlation_n_one",
            lhs,
            {"n": 1, "seed": 2, "correlation": correlation},
            absolute,
        ),
        (
            "lhs_correlation_n_targets_plus_one",
            lhs,
            {"n": 4, "seed": 2, "correlation": correlation},
            absolute,
        ),
        (
            "lhs_correlation_not_positive_definite",
            lhs,
            {"n": 16, "seed": 2, "correlation": not_definite},
            absolute,
        ),
        (
            "lhs_one_target_correlation",
            lhs,
            {"n": 1, "seed": 2, "correlation": [[1.0]]},
            {"a": absolute["a"]},
        ),
        ("lhs_seed_negative", lhs, {"n": 4, "seed": -3}, absolute),
    ]
    for name, function, arguments, chosen in drawn:
        inputs = {
            "method": name.split("_")[0],
            "distributions": {t: d.to_dict() for t, d in chosen.items()},
            "arguments": arguments,
            "references": _references_of(pk, chosen),
        }

        def run(
            function: Callable[..., Any] = function,
            arguments: dict[str, Any] = arguments,
            chosen: Mapping[str, Any] = chosen,
        ) -> None:
            function(chosen, **arguments, model=pk)

        cases.append(case(name, inputs, run))

    covariates = {"bw": Normal(70.0, 10.0), "age": Uniform(20.0, 80.0)}
    for name, function, arguments in (
        ("population", clearance_of, {"n": 8, "seed": 3}),
        ("population_lhs", clearance_of, {"n": 8, "seed": 3, "method": "lhs"}),
        (
            "population_unknown_method",
            clearance_of,
            {"n": 8, "seed": 3, "method": "sobol"},
        ),
        ("population_no_mapping", no_mapping, {"n": 8, "seed": 3}),
        ("population_covariate_as_target", covariate_as_target, {"n": 8, "seed": 3}),
        ("population_wrong_length", wrong_length, {"n": 8, "seed": 3}),
    ):
        inputs = {
            "function": f"{function.__module__}:{function.__qualname__}",
            "covariates": {t: d.to_dict() for t, d in covariates.items()},
            "arguments": arguments,
        }

        def run_population(
            function: Callable[..., Any] = function,
            arguments: dict[str, Any] = arguments,
        ) -> None:
            population(function, covariates, **arguments)

        cases.append(case(name, inputs, run_population))

    cases += _fit_design_cases()
    return cases


def clearance_of(covariates: dict[str, Any]) -> dict[str, Any]:
    """Map body weight and age to a clearance, a function of a population."""
    return {
        "ke": 0.2
        * (covariates["bw"] / 70.0) ** 0.75
        * (1.0 - covariates["age"] / 200.0)
    }


def no_mapping(covariates: dict[str, Any]) -> Any:
    """Return no mapping, a function of a population which is refused."""
    return [1.0]


def covariate_as_target(covariates: dict[str, Any]) -> dict[str, Any]:
    """Return a covariate as a target, a function of a population which is refused."""
    return {"bw": covariates["bw"]}


def wrong_length(covariates: dict[str, Any]) -> dict[str, Any]:
    """Return values of another length, a function of a population which is refused."""
    return {"ke": np.ones(3)}


def _fit_design_cases() -> list[dict[str, Any]]:
    """Get the cases of the designs of a fit."""
    from sbmlsim.fit.fisher import FisherInformation
    from sbmlsim.fit.identifiability import (
        IdentifiabilityResult,
        ParameterProfile,
        ProfileSettings,
    )
    from sbmlsim.fit.objects import FitParameter
    from sbmlsim.fit.options import FitSettings, ObjectiveType, ParameterScaleType
    from sbmlsim.fit.parameters import ParameterSet
    from sbmlsim.fit.posterior import ParameterPosterior
    from sbmlsim.simulation.sampling import (
        fit_parameters,
        fit_repeats,
        posterior_parameters,
        profile_parameters,
    )
    from sbmlsim.simulation.sampling.distributions import core_sampling
    from sbmlsim.simulation.sampling.fit import profile_entry

    log10, linear = ParameterScaleType.LOG10, ParameterScaleType.LINEAR
    cases: list[dict[str, Any]] = []

    def fisher(
        matrix: list[list[float]],
        n: int = 102,
        targets: list[str] | None = None,
        scale: ParameterScaleType = log10,
    ) -> FisherInformation:
        return FisherInformation(
            opid="op",
            sid="best",
            pids=["k1", "k2"],
            values=np.array([1.0, 10.0]),
            scale=scale,
            matrix=np.asarray(matrix, dtype=float),
            cost=1.0,
            n=n,
            units=["1/min", None],
            targets=targets or [],
        )

    fisher_specs: list[
        tuple[str, list[list[float]], dict[str, Any], dict[str, Any]]
    ] = [
        ("fit_parameters", [[400.0, 100.0], [100.0, 900.0]], {}, {"n": 6, "seed": 1}),
        (
            "fit_parameters_linear",
            [[400.0, 100.0], [100.0, 900.0]],
            {"scale": linear},
            {"n": 6, "seed": 2},
        ),
        (
            "fit_parameters_rank_deficient",
            [[1.0, 1.0], [1.0, 1.0]],
            {},
            {"n": 6, "seed": 1},
        ),
        (
            "fit_parameters_targets",
            [[100.0, 0.0], [0.0, 100.0]],
            {},
            {"n": 4, "seed": 1, "targets": {"k1": "kcat"}},
        ),
        (
            "fit_parameters_targets_twice",
            [[100.0, 0.0], [0.0, 100.0]],
            {},
            {"n": 4, "seed": 1, "targets": {"k1": "k", "k2": "k"}},
        ),
        (
            "fit_parameters_unknown_target",
            [[100.0, 0.0], [0.0, 100.0]],
            {},
            {"n": 4, "seed": 1, "targets": {"nope": "y"}},
        ),
        (
            "fit_parameters_no_degrees_of_freedom",
            [[100.0, 0.0], [0.0, 100.0]],
            {"n": 2},
            {"n": 4, "seed": 1},
        ),
        (
            "fit_parameters_no_direction",
            [[0.0, 0.0], [0.0, 0.0]],
            {},
            {"n": 4, "seed": 1},
        ),
        (
            "fit_parameters_not_finite",
            [[1e-30, 0.0], [0.0, 1e-30]],
            {"scale": log10},
            {"n": 4, "seed": 1},
        ),
        (
            "fit_parameters_n_zero",
            [[100.0, 0.0], [0.0, 100.0]],
            {},
            {"n": 0, "seed": 1},
        ),
    ]
    for name, matrix, kwargs, arguments in fisher_specs:
        info = fisher(matrix, **kwargs)
        inputs = {
            "pids": info.pids,
            "values": info.values,
            "scales": [s.name for s in info.parameter_scales],
            "matrix": info.matrix,
            "n_data": info.n,
            "units": info.units,
            "targets": info.targets,
            "arguments": arguments,
        }

        def run(
            info: FisherInformation = info,
            arguments: dict[str, Any] = arguments,
        ) -> dict[str, Any]:
            with _quiet():
                dimension = fit_parameters(info, **arguments)
                return {
                    "sigma2": hexs(info.sigma2),
                    "rank": info.rank,
                    "mean": hexs(info.to_scale(info.values)),
                    "covariance": hexs(info.covariance),
                    **_dimension(dimension),
                }

        cases.append(
            case(
                name,
                inputs,
                run,
                compare={"default": ULPS, "dimension": BITS},
                generator_dependent=["output.dimension.values", "output.values"],
            )
        )

    def profile(
        values: np.ndarray,
        costs: np.ndarray,
        lower: float | None,
        upper: float | None,
        converged: np.ndarray | None = None,
    ) -> ParameterProfile:
        return ParameterProfile(
            pid="k1",
            values=values,
            costs=costs,
            paths=values[:, None],
            converged=np.ones(len(values), dtype=bool)
            if converged is None
            else converged,
            index_optimum=int(np.argmin(costs)),
            ci_lower=lower,
            ci_upper=upper,
        )

    x = np.linspace(-0.5, 0.5, 11)
    profiles: list[
        tuple[str, ParameterProfile, tuple[float, float], ParameterScaleType]
    ] = [
        (
            "profile_parameters_closed",
            profile(10.0**x, 0.5 * (x / 0.1) ** 2, 10.0**-0.2, 10.0**0.2),
            (1e-3, 1e3),
            log10,
        ),
        (
            "profile_parameters_coarse_linear",
            profile(np.array([0.0, 1.0, 2.0]), np.array([2.0, 0.0, 2.0]), 0.0, 2.0),
            (0.0, 2.0),
            linear,
        ),
        (
            "profile_parameters_open",
            profile(np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.0, 0.2]), None, None),
            (0.5, 4.0),
            linear,
        ),
        (
            "profile_parameters_open_one_side",
            profile(
                10.0**x, np.where(x < 0, 0.0, 0.5 * (x / 0.1) ** 2), None, 10.0**0.2
            ),
            (1e-2, 1e2),
            log10,
        ),
        (
            "profile_parameters_unconverged_optimum",
            profile(
                np.array([0.0, 1.0, 2.0]),
                np.array([2.0, 0.0, 2.0]),
                0.0,
                2.0,
                np.array([True, False, True]),
            ),
            (0.0, 2.0),
            linear,
        ),
        (
            "profile_parameters_one_point",
            profile(
                np.array([0.0, 1.0, 2.0]),
                np.array([2.0, 0.0, 2.0]),
                0.0,
                2.0,
                np.array([False, True, False]),
            ),
            (0.0, 2.0),
            linear,
        ),
    ]
    u = np.array([0.0, 1e-9, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0 - 1e-9, 1.0])
    for name, prof, bounds, scale in profiles:
        parameter = FitParameter(
            pid="k1", start_value=1.0, lower_bound=bounds[0], upper_bound=bounds[1]
        )
        result = IdentifiabilityResult(
            opid="op",
            parameter_set=ParameterSet(sid="best", values={"k1": 1.0}, cost=0.0),
            parameters=[parameter],
            settings=ProfileSettings(),
            fit_settings=FitSettings(parameter_scale=scale),
            cost=0.0,
            profiles={"k1": prof},
        )
        inputs = {
            "pid": "k1",
            "values": prof.values,
            "costs": prof.costs,
            "converged": prof.converged,
            "index_optimum": prof.index_optimum,
            "ci_lower": prof.ci_lower,
            "ci_upper": prof.ci_upper,
            "bounds": list(bounds),
            "scale": scale.name,
            "u": u,
            "arguments": {"n": 5, "seed": 2},
        }

        def run_profile(
            result: IdentifiabilityResult = result,
            prof: ParameterProfile = prof,
            parameter: FitParameter = parameter,
            scale: ParameterScaleType = scale,
        ) -> dict[str, Any]:
            sampling = core_sampling()
            points, density = sampling.profile_density(
                profile_entry(prof, parameter, scale)
            )
            return {
                "x": hexs(points),
                "density": hexs(density),
                "draws_at_u": hexs(sampling.draw_profile(points, density, u)),
                **_dimension(profile_parameters(result, 5, seed=2)),
            }

        cases.append(
            case(
                name,
                inputs,
                run_profile,
                compare={"default": ULPS, "dimension": BITS},
                generator_dependent=["output.dimension.values", "output.values"],
            )
        )

    for name, covariance, arguments in (
        ("posterior_parameters", [[0.01, 0.002], [0.002, 0.04]], {"n": 6, "seed": 1}),
        (
            "posterior_parameters_singular",
            [[0.01, 0.01], [0.01, 0.01]],
            {"n": 6, "seed": 3},
        ),
        (
            "posterior_parameters_not_finite",
            [[1e6, 0.0], [0.0, 0.04]],
            {"n": 6, "seed": 1},
        ),
    ):
        posterior = ParameterPosterior(
            opid="op",
            sid="best",
            pids=["p1", "p2"],
            values=np.array([1.2, 2.0]),
            scales=[log10, linear],
            covariance=np.asarray(covariance, dtype=float),
            units=["1/hr", None],
            targets=["p1", "p2"],
            lower_bounds=np.array([1e-3, -10.0]),
            upper_bounds=np.array([1e3, 10.0]),
            objective=ObjectiveType.POSTERIOR,
        )
        inputs = {
            "pids": posterior.pids,
            "values": posterior.values,
            "scales": [s.name for s in posterior.scales],
            "covariance": posterior.covariance,
            "units": posterior.units,
            "targets": posterior.targets,
            "arguments": arguments,
        }

        def run_posterior(
            posterior: ParameterPosterior = posterior,
            arguments: dict[str, Any] = arguments,
        ) -> dict[str, Any]:
            return {
                "mean": hexs(posterior.mean),
                **_dimension(posterior_parameters(posterior, **arguments)),
            }

        cases.append(
            case(
                name,
                inputs,
                run_posterior,
                compare={"default": ULPS, "dimension": BITS},
                generator_dependent=["output.dimension.values", "output.values"],
            )
        )

    class Repeats:
        """A stand-in of a result of a fit with three repeats."""

        def __init__(self, sets: int = 3) -> None:
            self.parameters = [
                FitParameter(pid="k1", start_value=1.0, unit="1/min", target="kcat"),
                FitParameter(pid="k2", start_value=1.0, unit="mM"),
            ]
            self.sets = sets

        def parameter_sets(self, size: int = 1) -> list[ParameterSet]:
            sets = [
                ParameterSet(
                    sid=f"run{k}",
                    values={"k1": 1.0 + k / 3.0, "k2": 2.0 * k},
                    units={"k1": "1/min", "k2": None},
                    cost=float(k) / 7.0,
                )
                for k in range(self.sets)
            ]
            return sets[:size]

    for name, repeats, arguments in (
        ("fit_repeats", Repeats(), {"size": 2}),
        ("fit_repeats_all", Repeats(), {"size": 5, "targets": {"k2": "km"}}),
        ("fit_repeats_none", Repeats(0), {"size": 2}),
        ("fit_repeats_size_zero", Repeats(), {"size": 0}),
    ):
        sets = repeats.parameter_sets(size=10)
        inputs = {
            "sets": [
                {"sid": s.sid, "values": s.values, "units": s.units, "cost": s.cost}
                for s in sets
            ],
            "targets_of_parameters": {"k1": "kcat", "k2": "k2"},
            "arguments": arguments,
        }

        def run_repeats(
            repeats: Repeats = repeats, arguments: dict[str, Any] = arguments
        ) -> dict[str, Any]:
            return _dimension(fit_repeats(repeats, **arguments))

        cases.append(case(name, inputs, run_repeats))
    return cases


# --- references ---------------------------------------------------------------


def _reference_cases() -> list[dict[str, Any]]:
    """Get the cases of the references of the packaged models."""
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulation.sampling import parameters_of, references
    from sbmlsim.units import ureg

    q = ureg.Quantity
    specs: list[tuple[str, str, list[str], Simulation | None]] = [
        (
            "repressilator",
            "repressilator.xml",
            ["eff", "n", "KM", "tau_mRNA", "PX", "X", "cell", "ps_a"],
            None,
        ),
        (
            "repressilator_preinit",
            "repressilator.xml",
            ["eff", "PX", "X"],
            Simulation(end=1.0, preinit_changes={"eff": 30.0, "PX": 5.0}),
        ),
        (
            "demo",
            "Koenig_demo_14.xml",
            [
                "Vmax_bA",
                "Km_A",
                "scale_f",
                "c__A",
                "[c__A]",
                "e__A",
                "[e__A]",
                "c",
                "e",
            ],
            None,
        ),
        (
            "demo_preinit",
            "Koenig_demo_14.xml",
            ["Vmax_bA", "[e__A]", "e__A", "e"],
            Simulation(end=1.0, preinit_changes={"Vmax_bA": 7.0, "[e__A]": 3.0}),
        ),
        (
            "midazolam",
            "midazolam_body_flat.xml",
            ["BW", "HEIGHT", "FVli", "Vli", "Vki", "Cli_blood_mid"],
            None,
        ),
        (
            "midazolam_preinit_quantity",
            "midazolam_body_flat.xml",
            ["BW", "Vli", "Vki"],
            Simulation(end=1.0, preinit_changes={"BW": q(100.0, "kg")}),
        ),
        (
            "hctz",
            "hctz_body_flat.xml",
            ["ECF", "Vloop", "na", "[na]", "cl", "k_h2o", "BW", "Vli", "f_ECF"],
            None,
        ),
        (
            "hctz_preinit_initial_assignments",
            "hctz_body_flat.xml",
            ["ECF", "Vloop", "na", "[na]", "k_h2o", "vin_h2o", "BW"],
            Simulation(
                end=1.0, preinit_changes={"BW": 90.0, "na_ref": 150.0, "vin_h2o": 0.002}
            ),
        ),
        (
            "hctz_preinit_rule",
            "hctz_body_flat.xml",
            ["ECF"],
            Simulation(end=1.0, preinit_changes={"ECF_ref": 15.0}),
        ),
        ("pk", "pk.xml", ["ka", "ke", "V", "C", "[C]", "PODOSE", "kb", "B"], None),
        (
            "domains_reference_zero_and_negative",
            "domains.xml",
            ["z", "neg", "a", "y"],
            None,
        ),
        ("unknown_target", "repressilator.xml", ["eff", "nope"], None),
    ]
    cases = []
    for name, model_name, targets, simulation in specs:
        model = _model(model_name)
        inputs = {
            "model": model_name,
            "targets": targets,
            "simulation": None if simulation is None else simulation.to_dict(),
        }

        def run(
            model: Any = model,
            targets: list[str] = targets,
            simulation: Simulation | None = simulation,
        ) -> dict[str, Any]:
            refs = references(model, targets, simulation)
            return {
                "references": {t: hexs(v) for t, v in refs.items()},
                "units": {t: _unit(v) for t, v in refs.items()},
            }

        cases.append(
            case(
                name, inputs, run, compare={"default": REFERENCES_RTOL}, integrated=True
            )
        )
    parameter_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("parameters_of_repressilator", "repressilator.xml", {}),
        ("parameters_of_demo_species", "Koenig_demo_14.xml", {"species": True}),
        ("parameters_of_domains_with_zero", "domains.xml", {"exclude_zero": False}),
        ("parameters_of_domains", "domains.xml", {"exclude": ["a"]}),
    ]
    for name, model_name, arguments in parameter_specs:
        model = _model(model_name)
        cases.append(
            case(
                name,
                {"model": model_name, "arguments": arguments},
                lambda model=model, arguments=arguments: {
                    "parameters": parameters_of(model, **arguments)
                },
                integrated=True,
            )
        )
    return cases


# --- chaos --------------------------------------------------------------------


def _unit_points(d: int, n: int, seed: int) -> np.ndarray:
    """Get points of the unit cube of the generator of sbmlsim-core."""
    from sbmlsim.uncertainty.draws import unit_points

    return np.asarray(unit_points(d, n, design="random", seed=seed), dtype=float)


def _chaos_cases() -> list[dict[str, Any]]:
    """Get the cases of the chaos expansion."""
    from sbmlsim.sensitivity.chaos import (
        _Decomposition,
        _fit_least_squares,
        expansion,
        fit_chaos,
    )

    cases: list[dict[str, Any]] = []
    for d, degree, q, cap in (
        (2, 3, 1.0, None),
        (3, 4, 0.5, None),
        (4, 3, 1.0, 2),
        (3, 5, 0.75, 2),
        (1, 4, 1.0, None),
    ):
        cases.append(
            case(
                f"expansion_d{d}_p{degree}_q{q:g}_cap{cap}",
                {"d": d, "degree": degree, "q": q, "max_interaction": cap},
                lambda d=d, degree=degree, q=q, cap=cap: {
                    "multi_indices": expansion(
                        d, degree, q=q, max_interaction=cap
                    ).tolist()
                },
            )
        )

    def fit_case(
        name: str, u: np.ndarray, y: np.ndarray, **kwargs: Any
    ) -> dict[str, Any]:
        inputs = {"points": u, "values": y, **kwargs}

        def run() -> dict[str, Any]:
            chaos = fit_chaos(u, y, **kwargs)
            basis = _Decomposition.of(
                u,
                degree=kwargs.get("degree", 5),
                q=kwargs.get("q", 1.0),
                max_interaction=kwargs.get("max_interaction"),
            )
            values = np.asarray(y, dtype=float)
            z = basis.q_matrix.T @ values
            candidates = []
            for terms in basis.counts:
                fit = _fit_least_squares(
                    basis.q_matrix, basis.r_matrix, z, values, terms
                )
                if fit is None:
                    break
                candidates.append(fit[1])
            errors = np.asarray(candidates)
            _check_margins(name, errors)
            probe = _unit_points(u.shape[1], 5, seed=99)
            return {
                "multi_indices": chaos.multi_indices.tolist(),
                "counts": list(basis.counts),
                "degree": chaos.degree.tolist(),
                "loo": hexs(chaos.loo),
                "candidate_loo": hexs(errors),
                "coefficients": hexs(chaos.coefficients),
                "first_order": hexs(chaos.first_order()),
                "total_order": hexs(chaos.total_order()),
                "second_order": hexs(chaos.second_order()),
                "mean": hexs(chaos.mean),
                "variance": hexs(chaos.variance),
                "probe": hexs(probe),
                "predict": hexs(chaos.predict(probe)),
            }

        return case(name, inputs, run, compare={"default": CHAOS_RTOL})

    u3 = _unit_points(3, 300, seed=1)
    y3 = np.column_stack(
        [
            1.0 / (1.2 + u3[:, 0] + u3[:, 1] * u3[:, 2]),
            np.sqrt(1.0 + 3.0 * u3[:, 0] * u3[:, 1]) + u3[:, 2],
            1.0 / (1.0 + u3[:, 0] + u3[:, 2] ** 2),
            # a noisy element, whose best degree is below the largest
            u3[:, 0] + 0.2 * _unit_points(1, 300, seed=11)[:, 0],
        ]
    )
    cases.append(fit_case("three_inputs", u3, y3, degree=5))
    u4 = _unit_points(4, 200, seed=2)
    y4 = np.column_stack(
        [
            1.0 / (1.5 - u4[:, 0] * u4[:, 1]) + np.sqrt(u4[:, 2] + u4[:, 3]),
            np.sqrt(1.0 + u4[:, 0] + 2.0 * u4[:, 3]),
        ]
    )
    cases.append(
        fit_case("hyperbolic_truncation", u4, y4, degree=4, q=0.6, max_interaction=2)
    )
    u2 = _unit_points(2, 60, seed=3)
    y2 = np.column_stack(
        [
            1.0 / (1.3 - u2[:, 0] * u2[:, 1]),
            np.full(60, 3.0),
            np.sqrt(1.0 + u2[:, 0] * u2[:, 1]),
        ]
    )
    cases.append(fit_case("constant_element", u2, y2, degree=4))
    u25 = _unit_points(3, 25, seed=4)
    y25 = np.column_stack([1.0 / (2.5 - u25[:, 0] - 0.5 * u25[:, 1] * u25[:, 2])])
    cases.append(fit_case("budget_stops_early", u25, y25, degree=5))
    u1 = _unit_points(1, 40, seed=5)
    cases.append(
        fit_case(
            "one_input",
            u1,
            np.column_stack([1.0 / (1.5 - u1[:, 0])]),
            degree=6,
            parameters=["k"],
        )
    )
    u5 = _unit_points(3, 5, seed=6)
    cases.append(
        fit_case("no_supported_degree", u5, np.column_stack([u5[:, 0]]), degree=3)
    )
    uc = _unit_points(2, 50, seed=7)
    cases.append(
        fit_case("every_element_constant", uc, np.full((50, 2), 1.5), degree=3)
    )
    cases.append(fit_case("degree_zero", uc, np.column_stack([uc[:, 0]]), degree=0))
    cases.append(
        fit_case(
            "points_one_dimensional", uc[:, 0], np.column_stack([uc[:, 0]]), degree=2
        )
    )
    cases.append(fit_case("values_one_dimensional", uc, uc[:, 0], degree=2))
    cases.append(fit_case("rows_differ", uc, np.column_stack([uc[:10, 0]]), degree=2))
    cases.append(
        fit_case(
            "parameters_differ",
            uc,
            np.column_stack([uc[:, 0]]),
            degree=2,
            parameters=["a"],
        )
    )
    return cases


def _check_margins(name: str, errors: np.ndarray) -> None:
    """Check the margin of the best corrected leave-one-out error of every element.

    Raises:
        AssertionError: if the best and the second error of an element with a
            finite error are closer than `MARGIN` relative, a near tie of the
            choice of the degree, which the crates may resolve otherwise.
    """
    for element in range(errors.shape[1]):
        finite = np.sort(errors[:, element][np.isfinite(errors[:, element])])
        if finite.size < 2:
            continue
        best, second = finite[0], finite[1]
        if not (second - best) >= MARGIN * abs(best):
            raise AssertionError(
                f"{name}: element {element} has a near tie of its degree, "
                f"{best} and {second}; change the sample"
            )


# --- local --------------------------------------------------------------------


def _local_inputs(
    result: ScanResult, dim: str, observables: Sequence[str]
) -> dict[str, Any]:
    """Get the inputs of a local index: the record and the values by label."""
    from sbmlsim.sensitivity.indices import _moved, design_of

    _, design = design_of(result, {"local"}, dim)
    values = {}
    for name in observables:
        moved, others = _moved(result, name, dim)
        values[name] = {
            "dims": others,
            "unit": result.units.get(name, ""),
            "values": moved,
        }
    return {
        "record": design.to_dict(),
        "labels": [str(label) for label in result.ds[dim].values.tolist()],
        "observables": values,
    }


def _local_cases() -> list[dict[str, Any]]:
    """Get the cases of the local index."""
    import xarray as xr

    from sbmlsim import sensitivity
    from sbmlsim.domains import Domain
    from sbmlsim.result.scan import ScanResult
    from sbmlsim.simulation import Formula, Scan, Simulation, sampling
    from sbmlsim.simulation.sampling.designs import model_domains
    from sbmlsim.simulator import Simulator

    simulator = Simulator(n_workers=1)
    cases = []

    def local_case(
        name: str, result: ScanResult, observables: list[str]
    ) -> dict[str, Any]:
        inputs = _local_inputs(result, "local", observables)

        def run() -> dict[str, Any]:
            with _quiet():
                s = sensitivity.local(result, dim="local", observables=observables)
            return {
                "parameters": s.parameters,
                **{
                    name: {
                        "raw": hexs(s[f"{name}.raw"].values),
                        "normalized": hexs(s[f"{name}.normalized"].values),
                        "raw_unit": s.units[f"{name}.raw"],
                        "normalized_unit": s.units[f"{name}.normalized"],
                    }
                    for name in observables
                },
            }

        return case(name, inputs, run, compare={"default": ULPS}, integrated=True)

    power = simulator.load(str(MODELS / "domains.xml"))
    with _quiet():
        design = sampling.local(
            ["a", "b", "c", "z", "neg"], 0.01, model=power, domains={}
        )
    observables = [Formula("y_max", "max(y)"), Formula("c_end", "at([C], 1)")]
    res = simulator.run(power, Scan(Simulation(end=1, steps=2), [design]), observables)
    cases.append(
        local_case("scalars_reference_zero_and_negative", res, ["y_max", "c_end"])
    )

    with _quiet():
        design = sampling.local(
            ["a", "stage", "flag", "frac", "open", "V"],
            0.1,
            model=power,
            domains={**model_domains(power), "open": Domain(1.0, 5.2)},
        )
    res = simulator.run(power, Scan(Simulation(end=1, steps=2), [design]), observables)
    cases.append(local_case("clamped_steps", res, ["y_max", "c_end"]))

    chain = simulator.load(str(MODELS / "chain.xml"))
    design = sampling.local(["k1", "k2"], 0.05, model=chain)
    res = simulator.run(
        chain,
        Scan(Simulation(end=5, steps=10), [design]),
        keep=["[S1]", "[S2]"],
        time=np.linspace(0.0, 5.0, 6),
    )
    cases.append(local_case("timecourses", res, ["[S1]", "[S2]"]))

    ds = res.ds.copy(deep=True)
    values = ds["[S2]"].values
    values[1, 3] = np.nan
    values[0, 5] = np.nan
    ds["[S2]"] = (ds["[S2]"].dims, values)
    failed = ScanResult(ds)
    cases.append(local_case("failed_points", failed, ["[S1]", "[S2]"]))

    cut = ScanResult(res.ds.isel(local=[0, 1, 2]))
    cases.append(local_case("cut_result", cut, ["[S1]"]))
    del xr
    return cases


# --- classification -----------------------------------------------------------


def _classification_cases() -> list[dict[str, Any]]:
    """Get the cases of the classifications of the IPCS."""
    from sbmlsim.sensitivity.classification import (
        sensitivity_classification,
        sensitivity_classification_symbol,
        uncertainty_classification,
        uncertainty_classification_symbol,
    )

    below = float(np.nextafter(0.1, 0.0))
    sensitivities = [
        0.0,
        -0.0,
        0.05,
        below,
        0.1,
        0.15,
        0.2,
        0.4999,
        0.5,
        2.0,
        -0.05,
        -0.15,
        -0.3,
        -0.5,
        -7.0,
        math.nan,
        math.inf,
        -math.inf,
    ]
    uncertainties = [
        0.0,
        0.1,
        0.29,
        float(np.nextafter(0.3, 0.0)),
        0.3,
        1.99,
        2.0,
        5.0,
        -0.1,
        -0.5,
        -2.5,
        math.nan,
        math.inf,
        -math.inf,
    ]

    def value(c: Any) -> str | None:
        return None if c is None else str(c.value)

    return [
        case(
            "sensitivity",
            {"values": sensitivities},
            lambda: {
                "classes": [
                    value(sensitivity_classification(s)) for s in sensitivities
                ],
                "symbols": [
                    sensitivity_classification_symbol(s) for s in sensitivities
                ],
            },
        ),
        case(
            "uncertainty",
            {"values": uncertainties},
            lambda: {
                "classes": [
                    value(uncertainty_classification(u)) for u in uncertainties
                ],
                "symbols": [
                    uncertainty_classification_symbol(u) for u in uncertainties
                ],
            },
        ),
    ]


# --- uncertain ----------------------------------------------------------------


def _uncertain_cases() -> list[dict[str, Any]]:
    """Get the cases of the uncertain values."""
    from sbmlsim.simulation.sampling import Uniform
    from sbmlsim.uncertainty import Uncertain
    from sbmlsim.units import ureg

    q = ureg.Quantity
    #: name, constructor, arguments, rule of the moments
    specs: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = [
        ("cv_positive", "Uncertain", {"value": 100.0, "cv": 0.1}, ULPS),
        ("sd_positive", "Uncertain", {"value": 2.0, "sd": 0.5}, ULPS),
        ("sd_negative_value", "Uncertain", {"value": -5.0, "sd": 1.0}, BITS),
        ("cv_negative_value", "Uncertain", {"value": -5.0, "cv": 0.2}, BITS),
        ("sd_normal", "Uncertain", {"value": 5.0, "sd": 1.0, "shape": "normal"}, BITS),
        ("sd_zero_value", "Uncertain", {"value": 0.0, "sd": 1.0}, BITS),
        ("quantity", "Uncertain", {"value": q(100.0, "mg"), "sd": q(0.01, "g")}, ULPS),
        (
            "quantity_cv",
            "Uncertain",
            {"value": q(70.0, "kg"), "cv": 0.2, "kind": "variability", "name": "bw"},
            ULPS,
        ),
        (
            "truncated_both",
            "Uncertain",
            {"value": 1.0, "cv": 0.5, "low": 0.5, "high": 2.0},
            QUAD_RTOL,
        ),
        (
            "truncated_low",
            "Uncertain",
            {"value": 1.0, "cv": 0.5, "low": 0.8},
            QUAD_RTOL,
        ),
        (
            "truncated_high",
            "Uncertain",
            {"value": 1.0, "cv": 0.5, "high": 1.2},
            QUAD_RTOL,
        ),
        (
            "truncated_normal_at_zero",
            "Uncertain",
            {"value": 1.0, "cv": 0.8, "shape": "normal", "low": 0.0},
            QUAD_RTOL,
        ),
        (
            "truncated_quantity",
            "Uncertain",
            {"value": q(10.0, "mg"), "sd": q(2.0, "mg"), "low": q(0.008, "g")},
            QUAD_RTOL,
        ),
        (
            "given_distribution",
            "Uncertain",
            {"value": 0.5, "distribution": Uniform(0.0, 1.0)},
            QUAD_RTOL,
        ),
        ("range", "range", {"low": 1.0, "high": 3.0}, QUAD_RTOL),
        ("range_log", "range", {"low": 1.0, "high": 100.0, "log": True}, QUAD_RTOL),
        (
            "range_quantity",
            "range",
            {"low": q(1.0, "mg"), "high": q(0.004, "g")},
            QUAD_RTOL,
        ),
        ("interval_lognormal", "interval", {"low": 2.0, "high": 8.0}, ULPS),
        ("interval_normal", "interval", {"low": -1.0, "high": 3.0}, BITS),
        (
            "interval_level",
            "interval",
            {"low": 2.0, "high": 8.0, "level": 0.9, "shape": "normal"},
            BITS,
        ),
        ("se", "se", {"mean": 10.0, "se": 1.0, "n": 25}, ULPS),
        ("error_two_spreads", "Uncertain", {"value": 1.0, "sd": 0.1, "cv": 0.1}, BITS),
        ("error_no_spread", "Uncertain", {"value": 1.0}, BITS),
        ("error_zero_spread", "Uncertain", {"value": 1.0, "cv": 0.0}, BITS),
        (
            "error_lognormal_not_positive",
            "Uncertain",
            {"value": -1.0, "sd": 0.1, "shape": "log-normal"},
            BITS,
        ),
        ("error_shape", "Uncertain", {"value": 1.0, "sd": 0.1, "shape": "gamma"}, BITS),
        ("error_kind", "Uncertain", {"value": 1.0, "sd": 0.1, "kind": "noise"}, BITS),
        ("error_unit", "Uncertain", {"value": q(1.0, "mg"), "sd": q(1.0, "s")}, BITS),
        (
            "error_unit_of_a_number",
            "Uncertain",
            {"value": 1.0, "sd": q(1.0, "mg")},
            BITS,
        ),
        ("error_range_empty", "range", {"low": 3.0, "high": 1.0}, BITS),
        (
            "error_range_log_not_positive",
            "range",
            {"low": 0.0, "high": 1.0, "log": True},
            BITS,
        ),
        (
            "error_interval_level",
            "interval",
            {"low": 1.0, "high": 2.0, "level": 1.0},
            BITS,
        ),
        ("error_interval_empty", "interval", {"low": 2.0, "high": 2.0}, BITS),
        (
            "error_interval_lognormal_not_positive",
            "interval",
            {"low": -1.0, "high": 2.0, "shape": "log-normal"},
            BITS,
        ),
        ("error_se_count", "se", {"mean": 10.0, "se": 1.0, "n": 0}, BITS),
    ]
    cases = []
    for name, constructor, arguments, rule in specs:

        def run(
            name: str = name,
            constructor: str = constructor,
            arguments: dict[str, Any] = arguments,
        ) -> dict[str, Any]:
            if constructor == "Uncertain":
                kwargs = dict(arguments)
                value = Uncertain(kwargs.pop("value"), **kwargs)
            else:
                value = getattr(Uncertain, constructor)(**arguments)
            again = Uncertain.from_dict(value.to_dict())
            if again.to_dict() != value.to_dict():
                raise AssertionError(f"{name}: to_dict does not round trip")
            return {
                "to_dict": value.to_dict(),
                "unit": value.unit,
                "mean": hexs(value.mean()),
                "sd": hexs(value.sd()),
            }

        given = {
            k: (v.to_dict() if hasattr(v, "to_dict") else v)
            for k, v in arguments.items()
        }
        cases.append(
            case(
                name,
                {"constructor": constructor, "arguments": given},
                run,
                compare={"default": rule, "to_dict": ULPS},
            )
        )
    return cases


# --- propagation --------------------------------------------------------------


def _propagation_cases() -> list[dict[str, Any]]:
    """Get the replays of propagations on the one-compartment model."""
    from sbmlsim.simulation import Change, Formula, Simulation
    from sbmlsim.simulation.sampling import Empirical, Normal, Truncated, Uniform
    from sbmlsim.simulator import Simulator
    from sbmlsim.uncertainty import Hypothesis, Uncertain, UncertaintyModel

    def scenario(dose: float) -> Simulation:
        return Simulation(
            end=48.0,
            steps=48,
            changes=[
                Change(
                    0.0,
                    {"PODOSE": Uncertain(dose, cv=0.1, shape="normal", name="dose")},
                )
            ],
        )

    scenarios = {"low": scenario(100.0), "high": scenario(200.0)}
    uq = UncertaintyModel(
        parameters={
            "ke": Uniform(0.1, 0.3),
            "kb": Uniform(0.0, 0.03),
            "ka": Truncated(Normal(1.0, 0.4), lower=0.2),
            "V": Empirical([8.0, 10.0, 10.0, 12.0]),
        }
    )
    observables = [Formula("cmax", "max([C])"), Formula("c24", "at([C], 24)")]
    hypotheses = [
        Hypothesis("cmax", scenario="high", greater=12.0, at_least=0.5),
        Hypothesis("cmax", contrast=("high", "low"), less=2.1, at_least=0.9),
        Hypothesis("c24", scenario="low", less=1.0),
    ]
    replays: list[tuple[str, dict[str, Any]]] = [
        (
            "sobol_adaptive",
            {
                "design": "sobol",
                "outputs": ["cmax", "c24"],
                "rel_tol": 0.6,
                "n_start": 32,
                "n_max": 1024,
                "seed": 3,
            },
        ),
        (
            "sobol_adaptive_n_max",
            {
                "design": "sobol",
                "outputs": ["cmax"],
                "rel_tol": 0.25,
                "n_start": 32,
                "n_max": 96,
                "seed": 4,
            },
        ),
        (
            "sobol_blocks",
            {
                "design": "sobol",
                "outputs": ["cmax", "c24"],
                "n": 40,
                "block_size": 16,
                "seed": 5,
            },
        ),
        (
            "random_hypotheses",
            {
                "design": "random",
                "hypotheses": hypotheses,
                "rel_tol": 0.3,
                "n_start": 32,
                "n_max": 512,
                "seed": 7,
            },
        ),
        (
            "lhs_blocks",
            {
                "design": "lhs",
                "outputs": ["cmax"],
                "hypotheses": hypotheses[:2],
                "n": 64,
                "block_size": 16,
                "seed": 11,
            },
        ),
    ]
    model = str(MODELS / "pk.xml")
    cases = []
    for name, settings in replays:
        inputs = {
            "model": "pk.xml",
            "scenarios": {k: s.to_dict() for k, s in scenarios.items()},
            "parameters": {k: v.to_dict() for k, v in uq.parameters.items()},
            "observables": [o.to_dict() for o in observables],
            "settings": {
                k: ([h.to_dict() for h in v] if k == "hypotheses" else v)
                for k, v in settings.items()
            },
        }

        def run(settings: dict[str, Any] = settings) -> dict[str, Any]:
            return _replay(
                model, scenarios, uq, observables, settings, Simulator(n_workers=1)
            )

        cases.append(
            case(
                name,
                inputs,
                run,
                compare={"default": ULPS, "blocks": BITS},
                integrated=True,
            )
        )
    return cases


def _replay(
    model: str,
    scenarios: Mapping[str, Any],
    uq: Any,
    observables: Sequence[Any],
    settings: Mapping[str, Any],
    simulator: Any,
) -> dict[str, Any]:
    """Run a propagation and record what it asked for, was told and decided."""
    from sbmlsim.uncertainty import propagation as module
    from sbmlsim.uncertainty.testing import family_level

    hypotheses = list(settings.get("hypotheses", ()))
    propagation = module.Propagation(
        model, dict(scenarios), uq, observables, simulator=simulator, **settings
    )
    rounds: list[dict[str, Any]] = []
    judge = propagation._judge

    def recording(results: dict[str, Any], total: int) -> dict[str, Any]:
        entry = judge(results, total)
        result = module.UncertaintyResult(results)
        names = settings.get("outputs") or ([] if hypotheses else result.outputs())
        checks = []
        for scenario, scenario_result in results.items():
            for output in names:
                values = module._per_draw(scenario_result.ds[output])
                ok, precision = module._precise(values, propagation._rel_tol)
                checks.append(
                    {
                        "scenario": scenario,
                        "output": output,
                        "precise": bool(ok),
                        "precision": hexs(precision),
                    }
                )
        m = sum(h.at_least is not None for h in hypotheses)
        decisions = []
        for h in hypotheses:
            level = (
                family_level(h.level, m, "bonferroni")
                if h.at_least is not None
                else h.level
            )
            test = h.evaluate(result.hypothesis_values(h), level)
            decisions.append(
                {
                    "hypothesis": test.hypothesis,
                    "decision": test.decision,
                    "k": test.k,
                    "n": test.n,
                    "n_failed": test.n_failed,
                    "level": hexs(level),
                }
            )
        rounds.append(
            {
                "n": total,
                "converged": bool(entry["converged"]),
                "precision": None
                if "precision" not in entry
                else hexs(entry["precision"]),
                "undecided": entry.get("undecided"),
                "checks": checks,
                "decisions": decisions,
            }
        )
        return entry

    propagation._judge = recording
    with _quiet():
        result = propagation.run()
    n = result.record["n"]
    if propagation.n is not None:
        asked = propagation.blocks()
    else:
        asked, start = [], 0
        for entry in rounds:
            asked.append(range(start, entry["n"]))
            start = entry["n"]
    blocks = []
    for block in asked:
        for scenario in propagation.scenarios:
            draws = propagation._draws(block, scenario)
            blocks.append(
                {
                    "scenario": scenario,
                    "start": block.start,
                    "stop": block.stop,
                    "draws": {k: hexs(v) for k, v in draws.items()},
                    "units": {k: _unit(v) for k, v in draws.items()},
                }
            )
    outputs = settings.get("outputs") or result.outputs()
    told = {
        scenario: {
            output: hexs(module._per_draw(result.values(output, scenario)))
            for output in outputs
        }
        for scenario in propagation.scenarios
    }
    summary = result.summary(outputs)
    report = result.test(hypotheses).table() if hypotheses else None
    return {
        "variables": [module._variable_dict(v) for v in propagation.variables],
        "n": n,
        "blocks": blocks,
        "outputs": told,
        "rounds": rounds,
        "record": result.record,
        "summary": _rows(summary),
        "report": None if report is None else _rows(report),
    }


def _rows(frame: Any) -> list[dict[str, Any]]:
    """Get the rows of a table, every float as bits."""
    rows = []
    for record in frame.to_dict(orient="records"):
        row = {}
        for key, value in record.items():
            if isinstance(value, float | np.floating) and not isinstance(value, bool):
                row[str(key)] = hexs(float(value))
            elif isinstance(value, np.integer):
                row[str(key)] = int(value)
            else:
                row[str(key)] = value
        rows.append(row)
    return rows


# --- covariance of the draws --------------------------------------------------


def _covariance_cases() -> list[dict[str, Any]]:
    """Get the correlations of the normal scores of covariances and their draws."""
    from sbmlsim.simulation.sampling import LogNormal, Normal, Uniform
    from sbmlsim.uncertainty.covariance import Covariance
    from sbmlsim.uncertainty.draws import draw, normal_score_correlation
    from sbmlsim.uncertainty.sources import Variable
    from sbmlsim.units import ureg

    q = ureg.Quantity

    def variable(key: str, distribution: Any) -> Variable:
        return Variable(key, (key,), distribution, "uncertainty", "parameter")

    def log_normal_sd(median: float, cv: float) -> float:
        """The SD of a log-normal on the linear scale, as the marginal defines it."""
        sigma = math.sqrt(math.log1p(cv**2))
        mean = median * math.exp(sigma**2 / 2.0)
        return mean * math.sqrt(math.expm1(sigma**2))

    def log_sigma(cv: float) -> float:
        return math.sqrt(math.log1p(cv**2))

    normal_a, normal_b = Normal(mean=1.0, sd=0.5), Normal(mean=2.0, sd=1.0)
    log_a, log_b = LogNormal(median=1.0, cv=0.3), LogNormal(median=2.0, cv=0.5)
    sd_a, sd_b = log_normal_sd(1.0, 0.3), log_normal_sd(2.0, 0.5)
    s_a, s_b = log_sigma(0.3), log_sigma(0.5)
    #: name, the variables, the covariances (as their arguments)
    specs: list[tuple[str, list[tuple[str, Any]], list[dict[str, Any]]]] = [
        (
            "linear_normal",
            [("a", normal_a), ("b", normal_b)],
            [{"targets": ["a", "b"], "matrix": [[0.25, 0.4], [0.4, 1.0]]}],
        ),
        (
            "linear_lognormal",
            [("a", log_a), ("b", log_b)],
            [
                {
                    "targets": ["a", "b"],
                    "matrix": [
                        [sd_a**2, 0.5 * sd_a * sd_b],
                        [0.5 * sd_a * sd_b, sd_b**2],
                    ],
                }
            ],
        ),
        (
            "log_scale_lognormal",
            [("a", log_a), ("b", log_b)],
            [
                {
                    "targets": ["a", "b"],
                    "matrix": [[s_a**2, 0.6 * s_a * s_b], [0.6 * s_a * s_b, s_b**2]],
                    "scale": "log",
                }
            ],
        ),
        (
            "correlation",
            [("a", Uniform(0.0, 1.0)), ("b", normal_b), ("c", log_b)],
            [
                {
                    "targets": ["c", "a"],
                    "matrix": [[1.0, -0.7], [-0.7, 1.0]],
                    "kind": "correlation",
                }
            ],
        ),
        (
            "units",
            [
                ("a", Normal(mean=q(1.0, "mg"), sd=q(0.5, "mg"))),
                ("b", Normal(mean=q(4.0, "mg"), sd=q(1.0, "mg"))),
            ],
            [
                {
                    "targets": ["a", "b"],
                    "matrix": [[0.25e-6, -0.3e-6], [-0.3e-6, 1.0e-6]],
                    "units": ["g", "g"],
                }
            ],
        ),
        (
            "two_covariances",
            [("a", normal_a), ("b", normal_b), ("c", log_a), ("d", log_b)],
            [
                {"targets": ["b", "a"], "matrix": [[1.0, 0.2], [0.2, 0.25]]},
                {
                    "targets": ["c", "d"],
                    "matrix": [[s_a**2, -0.4 * s_a * s_b], [-0.4 * s_a * s_b, s_b**2]],
                    "scale": "log",
                },
            ],
        ),
        (
            "error_variance",
            [("a", normal_a), ("b", normal_b)],
            [{"targets": ["a", "b"], "matrix": [[0.3, 0.4], [0.4, 1.0]]}],
        ),
        (
            "error_families",
            [("a", normal_a), ("b", log_b)],
            [{"targets": ["a", "b"], "matrix": [[0.25, 0.1], [0.1, sd_b**2]]}],
        ),
        (
            "error_log_scale_normal",
            [("a", normal_a), ("b", normal_b)],
            [
                {
                    "targets": ["a", "b"],
                    "matrix": [[0.25, 0.4], [0.4, 1.0]],
                    "scale": "log",
                }
            ],
        ),
        (
            "error_relative",
            [("a", Normal(cv=0.2)), ("b", normal_b)],
            [{"targets": ["a", "b"], "matrix": [[0.25, 0.4], [0.4, 1.0]]}],
        ),
        (
            "error_unknown_target",
            [("a", normal_a), ("b", normal_b)],
            [{"targets": ["a", "x"], "matrix": [[0.25, 0.4], [0.4, 1.0]]}],
        ),
        (
            "error_twice",
            [("a", normal_a), ("b", normal_b), ("c", normal_b)],
            [
                {"targets": ["a", "b"], "matrix": [[0.25, 0.4], [0.4, 1.0]]},
                {"targets": ["b", "c"], "matrix": [[1.0, 0.1], [0.1, 1.0]]},
            ],
        ),
        (
            "error_not_psd",
            [("a", Uniform(0.0, 1.0)), ("b", normal_b), ("c", normal_a)],
            [
                {
                    "targets": ["a", "b", "c"],
                    "matrix": [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]],
                    "kind": "correlation",
                }
            ],
        ),
    ]
    cases = []
    for name, given, covariances in specs:
        variables = [variable(key, d) for key, d in given]
        inputs = {
            "variables": [
                {"key": key, "distribution": d.to_dict()} for key, d in given
            ],
            "covariance": covariances,
            "n": 16,
            "design": "sobol",
            "seed": 7,
        }

        def run(
            variables: list[Variable] = variables,
            covariances: list[dict[str, Any]] = covariances,
        ) -> dict[str, Any]:
            built = [Covariance(**c) for c in covariances]
            correlation = normal_score_correlation(variables, built)
            draws = draw(variables, built, 16, design="sobol", seed=7, start=0)
            return {
                "covariance": [c.to_dict() for c in built],
                "correlation": hexs(correlation),
                "draws": {key: hexs(values) for key, values in draws.items()},
                "units": {key: _unit(values) for key, values in draws.items()},
            }

        cases.append(case(name, inputs, run, compare={"default": ULPS}))
    return cases


# --- writing ------------------------------------------------------------------

#: the description and the fields of bits of every file
HEADERS: dict[str, tuple[str, list[str]]] = {
    "distributions.json": (
        "The distributions of the sampler: to_dict, ppf on the grid `u` and "
        "outside the unit interval `u_outside`, cdf on the grid `x`, with the "
        "reference of a relative distribution.",
        ["output.ppf", "output.ppf_outside", "output.cdf"],
    ),
    "distrib.json": (
        "The grammar of distrib: parse, support and the distribution of a formula.",
        ["output.args", "output.bounds", "output.support"],
    ),
    "domains.json": (
        "The domains of SBML models and Domain.clip, contains and str.",
        ["output.clip", "output.clip_intervals"],
    ),
    "designs.json": (
        "The designs of a scan: Dimension.to_dict(), the values of every target "
        "and the unit cube; the designs of the generators of numpy with their "
        "inputs and errors only.",
        [
            "output.values",
            "output.unit_cube",
            "output.sigma2",
            "output.mean",
            "output.covariance",
            "output.x",
            "output.density",
            "output.draws_at_u",
        ],
    ),
    "references.json": (
        "The references of targets after the pre-initialization, read with "
        "roadrunner, and parameters_of.",
        ["output.references"],
    ),
    "chaos.json": (
        "The expansion and the fit of a polynomial chaos expansion; "
        "`candidate_loo` is the corrected leave-one-out error of every "
        "candidate degree (a row per degree from 1, a column per element) up "
        "to the first the points do not support.",
        [
            "output.loo",
            "output.candidate_loo",
            "output.coefficients",
            "output.first_order",
            "output.total_order",
            "output.second_order",
            "output.mean",
            "output.variance",
            "output.probe",
            "output.predict",
        ],
    ),
    "local.json": (
        "The local index of a scan of a local design: the values of every "
        "observable with the axis of the labels first, raw and normalized.",
        ["output.<observable>.raw", "output.<observable>.normalized"],
    ),
    "classification.json": (
        "The classifications of the IPCS of sensitivities and uncertainties.",
        [],
    ),
    "uncertain.json": (
        "Uncertain values: to_dict, the unit and the moments of the distribution.",
        ["output.mean", "output.sd"],
    ),
    "propagation.json": (
        "Replays of propagations: the settings, every block of draws asked for "
        "by scenario (`blocks`, the draws of every variable by its key), the "
        "outputs told for every draw by scenario (`outputs`, a failed draw NaN), "
        "every round of the adaptive number of draws with the precision of "
        "every output and the decision of every hypothesis (`rounds`), the "
        "record, the summary and the report of the hypotheses.",
        [
            "output.blocks.draws",
            "output.outputs",
            "output.rounds.precision",
            "output.rounds.checks.precision",
            "output.rounds.decisions.level",
            "output.summary (every float)",
            "output.report (every float)",
        ],
    ),
    "covariance.json": (
        "The correlations of the normal scores of covariances and correlations of "
        "the variables of a propagation (`normal_score_correlation`, of the "
        "covariances given as the arguments of `Covariance`) and the first 16 "
        "draws of a Sobol' design of seed 7 (`draw`) with their units.",
        ["output.correlation", "output.draws"],
    ),
}

#: the functions of the cases of every file
CASES: dict[str, Callable[[], list[dict[str, Any]]]] = {
    "distributions.json": _distribution_cases,
    "distrib.json": _distrib_cases,
    "domains.json": _domain_cases,
    "designs.json": _design_cases,
    "references.json": _reference_cases,
    "chaos.json": _chaos_cases,
    "local.json": _local_cases,
    "classification.json": _classification_cases,
    "uncertain.json": _uncertain_cases,
    "propagation.json": _propagation_cases,
    "covariance.json": _covariance_cases,
}


def write(
    out: Path, names: Sequence[str] | None = None, core_testdata: Path | None = None
) -> list[Path]:
    """Write the fixtures, see the module.

    Args:
        out: the directory of the fixtures.
        names: the files, every one of `FILES` by default.
        core_testdata: where to copy the fixtures and the models,
            `testdata/sampling` of sbmlsim-core; nothing is copied without.

    Returns:
        The written files.
    """
    out.mkdir(parents=True, exist_ok=True)
    models = out / "models"
    models.mkdir(exist_ok=True)
    written = []
    for path in [*_packaged().values(), *sorted(MODELS.glob("*.xml"))]:
        target = models / path.name
        if path.resolve() != target.resolve():
            shutil.copyfile(path, target)
        written.append(target)
    for name in names or FILES:
        description, hex_fields = HEADERS[name]
        with _quiet():
            cases = CASES[name]()
        data = {"header": header(description, hex_fields), "cases": cases}
        path = out / name
        path.write_text(dumps(data), encoding="utf-8")
        written.append(path)
    if core_testdata is not None:
        (core_testdata / "models").mkdir(parents=True, exist_ok=True)
        for path in written:
            relative = path.relative_to(out)
            shutil.copyfile(path, core_testdata / relative)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Write the fixtures, see the module.

    Args:
        argv: the arguments, the ones of the command line by default.

    Returns:
        The exit code.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-testdata", type=Path, default=None)
    parser.add_argument("files", nargs="*", help="the files, every file without")
    args = parser.parse_args(argv)
    core = None if args.core_testdata is None else args.core_testdata.expanduser()
    for path in write(args.out, args.files or None, core):
        print(f"{path.stat().st_size:>9}  {path}")
    return 0


if __name__ == "__main__":
    # the functions of the populations are named by their module, which is
    # `scripts.sampling_fixtures` and not `__main__` however the script runs
    sys.path.insert(0, str(ROOT))
    from scripts import sampling_fixtures

    sys.exit(sampling_fixtures.main())
