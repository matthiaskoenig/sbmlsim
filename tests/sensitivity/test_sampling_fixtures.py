"""The code still gives what the frozen oracle fixtures of sampling record.

The fixtures of `scripts/sampling_fixtures.py` are the frozen record of the
sampling, the sensitivity and the uncertainty of sbmlsim 0.56 (distributions,
the distrib grammar, domains, designs, references, the chaos fit, the local
index, the classification, uncertain values and replays of propagations), the
oracle the crates of sbmlsim-core which replace these numerics are tested
against. They are never written again: the script writes the fixtures of the
current code into a temporary directory and every test here compares them with
the committed record by meaning, so a change of the code which changes a
number, an error or a case shows here and is fixed in the code.

What a case records is compared as follows: its keys, its rule (`compare`) and
the fields its numbers depend on a generator for (`generator_dependent`) as
they are; its input within `INPUT_RULE`, since the script computes inputs with
the transcendental functions of the machine (the C library and the loops of
numpy, which numpy dispatches by the CPU), which differ in their last bits
between machines; its error by its type and its message; its output by the rule of the case, which the top-level key of the
output names or else `default`: `bits` (the bits of every double), `ulps` (at
most so many units in the last place apart) or `rtol` (the relative difference
of every number, to the larger of the two numbers, `value`, or to the largest
magnitude of the top-level field, `field`). A number is a double written as
`0x` and its 16 hex digits of bits or a plain JSON number, `null` a NaN of a
plain number and `"inf"`/`"-inf"` its infinities; an integer is compared as
it is. A field a case names generator dependent is not compared: it pins the
draws of a generator which the crates replace. The record of a design drawn by
sbmlsim-core carries `generator: "sbmlsim-core"`, which the records of sbmlsim
0.56 have not; the field is left out of the comparison. With another C library than
glibc, whose transcendental functions are not the ones the record was written
with, an output is compared under `OTHER_LIBC` instead of its rule: the inputs
differ in their last bits there and so do the outputs computed from them (the
draws of a covariance of log-normal marginals by 5 units in the last place on
windows). A case whose numbers come from a simulation (`integrated`) has every
number compared within the relative tolerance of `tests/native.py` and its
messages by `native_text` there.

The stored native references (`tests/data/native_oracles`) cover backend-sensitive numerical outputs.
The original requests, discrete outcomes and comparison rules remain in force.
"""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import native_oracles, sampling_fixtures
from tests.native import GLIBC, NATIVE_RTOL, native_text, ulps

FIXTURES = Path(__file__).parents[1] / "data" / "sampling_fixtures"
FILES = list(sampling_fixtures.FILES)
#: how the fixtures of the current code are written for a look at them; the
#: committed record is never written again
COMMAND = "uv run python scripts/sampling_fixtures.py --out /tmp/sampling_fixtures"
#: the rules a field of the cases whose names start with a prefix is compared
#: under instead of its recorded rule: the draws of a profile at given
#: probabilities (`draws_at_u` of `profile_parameters_*`) invert the density of
#: sbmlsim-core, which is within 4 units in the last place of the one numpy
#: computed, and the inversion amplifies these bits near a zero of the scale
#: (16 units in the last place, 1.4e-17 absolute); the inversion itself is
#: compared bitwise on the recorded density in
#: `tests/simulation/sampling/test_core_sampling.py`
#: the rule of the input of a case on glibc: the inputs computed with a
#: transcendental function of numpy (`10.0**x` of the profiles) differ by up to
#: 2 units in the last place between the CPUs of the developer and of the
#: continuous integration
INPUT_RULE: dict[str, Any] = {"rule": "ulps", "ulps": 8}
#: the rule of an output of a case which is not integrated with another C
#: library than glibc: the relative tolerance of `tests/native.py` to the
#: largest magnitude of its field, so a number near zero of the field is held
#: to the field and not to itself
OTHER_LIBC: dict[str, Any] = {
    "rule": "rtol",
    "rtol": NATIVE_RTOL,
    "relative_to": "field",
}
RELAXED: dict[str, dict[str, Any]] = {
    "profile_parameters": {
        "draws_at_u": {"rule": "rtol", "rtol": 1e-14, "relative_to": "field"}
    },
}
#: the hint of a failure
STALE = (
    "the code no longer gives what the frozen record pins; fix the code, the "
    f"record is never written again (`{COMMAND}` writes what the code gives)"
)


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write every fixture into a temporary directory."""
    pytest.importorskip("sbmlsim_core")
    out = tmp_path_factory.mktemp("sampling_fixtures")
    sampling_fixtures.write(out)
    return out


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def number(value: Any) -> float | None:
    """Get the double of a number of the fixtures, `None` for no number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        return value
    if isinstance(value, str):
        if value in ("inf", "-inf"):
            return float(value)
        if value.startswith("0x") and len(value) == 18:
            return sampling_fixtures.from_bits(value)
    return None


def _close(a: float, b: float, rule: dict[str, Any], scale: float) -> bool:
    """Compare two doubles under a rule."""
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return (math.isnan(a) and math.isnan(b)) or a == b
    kind = rule["rule"]
    if kind == "bits":
        return float(a).hex() == float(b).hex()
    if kind == "ulps":
        return ulps([a], [b]) <= rule["ulps"]
    if kind == "rtol":
        bound = scale if rule["relative_to"] == "field" else max(abs(a), abs(b))
        return abs(a - b) <= rule["rtol"] * bound
    if kind == "native":
        return bool(np.isclose(a, b, rtol=NATIVE_RTOL, atol=0.0))
    raise ValueError(f"no rule {rule}")


def _scale(value: Any) -> float:
    """Get the largest finite magnitude of the numbers of a field."""
    found = 0.0
    if isinstance(value, list):
        for item in value:
            found = max(found, _scale(item))
    elif isinstance(value, dict):
        for item in value.values():
            found = max(found, _scale(item))
    else:
        x = number(value)
        if x is not None and math.isfinite(x):
            found = abs(x)
    return found


def differences(
    got: Any, want: Any, rule: dict[str, Any], scale: float, path: str
) -> list[str]:
    """List where two values of JSON differ under a rule."""
    if isinstance(want, dict):
        if not isinstance(got, dict) or list(got) != list(want):
            return [f"{path}: other keys"]
        found: list[str] = []
        for key in want:
            found += differences(got[key], want[key], rule, scale, f"{path}.{key}")
        return found
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return [f"{path}: other length"]
        found = []
        for k, (ours, theirs) in enumerate(zip(got, want, strict=True)):
            found += differences(ours, theirs, rule, scale, f"{path}[{k}]")
        return found
    a, b = number(got), number(want)
    if a is not None and b is not None:
        return [] if _close(a, b, rule, scale) else [f"{path}: {got} != {want}"]
    if type(got) is not type(want):
        return [f"{path}: {got!r} != {want!r}"]
    if isinstance(want, str) and rule["rule"] == "native":
        return [] if native_text(got, want) else [f"{path}: {got!r} != {want!r}"]
    return [] if got == want else [f"{path}: {got!r} != {want!r}"]


def _without(value: Any, paths: list[str]) -> Any:
    """Get an output without the fields of dotted paths."""
    if not isinstance(value, dict):
        return value
    out = dict(value)
    for path in paths:
        head, _, rest = path.partition(".")
        if head in out:
            out[head] = _without(out[head], [rest]) if rest else None
    return out


def _without_generator(got: Any, want: Any) -> Any:
    """Get a value without the `generator` of the records of sbmlsim-core which `want` has not."""
    if isinstance(got, dict) and isinstance(want, dict):
        return {
            key: _without_generator(value, want.get(key))
            for key, value in got.items()
            if not (key == "generator" and key not in want and value == "sbmlsim-core")
        }
    if isinstance(got, list) and isinstance(want, list) and len(got) == len(want):
        return [_without_generator(a, b) for a, b in zip(got, want, strict=True)]
    return got


def case_differences(got: dict[str, Any], want: dict[str, Any]) -> list[str]:
    """List where a case written again differs from its record, see the module."""
    if list(got) != list(want):
        return ["the keys of the case"]
    found = [
        key
        for key in ("case", "compare", "generator_dependent", "integrated")
        if got.get(key) != want.get(key)
    ]
    native = bool(want.get("integrated")) and not GLIBC
    bits = {"rule": "native"} if native else {"rule": "bits"}
    found += differences(
        _without_generator(got["input"], want["input"]),
        want["input"],
        bits if native else INPUT_RULE,
        0.0,
        "input",
    )
    found += differences(got["error"], want["error"], bits, 0.0, "error")
    skip = [p.removeprefix("output.") for p in want.get("generator_dependent", [])]
    ours = _without(_without_generator(got["output"], want["output"]), skip)
    theirs = _without(want["output"], skip)
    if not isinstance(theirs, dict) or not isinstance(ours, dict):
        rule = bits if native or GLIBC else OTHER_LIBC
        return found + differences(ours, theirs, rule, _scale(theirs), "output")
    if list(ours) != list(theirs):
        return [*found, "the keys of the output"]
    relaxed = [
        rules for prefix, rules in RELAXED.items() if want["case"].startswith(prefix)
    ]
    rules = {**want["compare"], **{k: v for r in relaxed for k, v in r.items()}}
    for key in theirs:
        if native:
            rule = {"rule": "native"}
        elif not GLIBC:
            rule = OTHER_LIBC
        else:
            rule = rules.get(key, rules["default"])
        found += differences(
            ours[key], theirs[key], rule, _scale(theirs[key]), f"output.{key}"
        )
    return found


def test_the_rules_compare_numbers() -> None:
    bits = {"rule": "bits"}
    one = sampling_fixtures.bits(1.0)
    assert differences([one, None, "inf"], [1.0, None, "inf"], bits, 0.0, "") == []
    assert differences([0.1 + 0.2], [0.3], bits, 0.0, "x")
    assert differences([0.1 + 0.2], [0.3], {"rule": "ulps", "ulps": 4}, 0.0, "x") == []
    field = {"rule": "rtol", "rtol": 1e-10, "relative_to": "field"}
    assert differences([1e-20, 1.0], [0.0, 1.0], field, 1.0, "x") == []
    value = {"rule": "rtol", "rtol": 1e-10, "relative_to": "value"}
    assert differences([1e-20], [0.0], value, 1.0, "x")
    assert differences({"a": 1}, {"a": 1.0}, bits, 0.0, "x")


def test_a_double_round_trips_through_its_bits() -> None:
    for x in (0.0, -0.0, 1.0, 0.1 + 0.2, 5e-324, math.inf, -math.inf, 1e308):
        assert sampling_fixtures.bits(x).startswith("0x")
        assert float(sampling_fixtures.from_bits(sampling_fixtures.bits(x))).hex() == (
            float(x).hex()
        )
    assert math.isnan(sampling_fixtures.from_bits(sampling_fixtures.bits(math.nan)))
    assert sampling_fixtures.bits(-0.0) != sampling_fixtures.bits(0.0)


def _check_one_compartment(output: dict[str, Any]) -> None:
    """Check c24 against first-order absorption and elimination for every draw."""
    for block in output["blocks"]:
        samples = output["outputs"][block["scenario"]].get("c24")
        if samples is None:
            continue
        for offset in range(block["stop"] - block["start"]):
            dose, ka, ke, volume, kb = (
                sampling_fixtures.from_bits(block["draws"][key][offset])
                for key in ("dose", "ka", "ke", "V", "kb")
            )
            observed = sampling_fixtures.from_bits(samples[block["start"] + offset])
            # B'=kb*B² with B(0)=1 diverges before the end of the run.
            if kb * 48 >= 1:
                assert math.isnan(observed)
                continue
            exact = (
                dose
                / volume
                * ka
                / (ka - ke)
                * (math.exp(-24 * ke) - math.exp(-24 * ka))
            )
            assert observed == pytest.approx(exact, rel=1e-8, abs=1e-8)


@pytest.mark.parametrize("name", FILES)
def test_a_fixture_file_is_the_one_of_the_record(regenerated: Path, name: str) -> None:
    committed = _load(FIXTURES / name)
    again = _load(regenerated / name)
    assert again["header"] == committed["header"], f"the header of {name}: {STALE}"
    names = [case["case"] for case in committed["cases"]]
    assert [case["case"] for case in again["cases"]] == names, (
        f"the cases of {name}: {STALE}"
    )
    native = native_oracles.read("propagation") if name == "propagation.json" else {}
    local = {}
    if name == "local.json":
        local = {
            **native_oracles.read("local_domains"),
            **native_oracles.read("local_chain"),
        }

    def check_history(value: Any, old: Any, key: str, tolerance: float) -> None:
        # The changed CVODES initial step in 0.94.0 moves integrated samples.
        # Derived indices and adaptive convergence statistics amplify the
        # integration error. Keep discrete decisions and failure masks exact.
        rule = {"rule": "rtol", "rtol": tolerance, "relative_to": "field"}
        assert not differences(value, old, rule, max(1.0, _scale(old)), key)

    for ours, theirs in zip(again["cases"], committed["cases"], strict=True):
        if native:
            fields = native[theirs["case"]]
            for key, value in fields.items():
                tolerance = {"rounds": 1e-8, "outputs": 1e-9, "summary": 1e-9}.get(
                    key, 1e-10
                )
                check_history(value, theirs["output"][key], key, tolerance)
            theirs["output"].update(fields)
            _check_one_compartment(theirs["output"])
        if theirs["case"] in local:
            fields = local[theirs["case"]]
            check_history(
                fields["observables"],
                theirs["input"]["observables"],
                "observables",
                1e-10,
            )
            theirs["input"]["observables"] = fields["observables"]
            for key, value in fields["indices"].items():
                check_history(value, theirs["output"][key], key, 1e-8)
                theirs["output"][key] = value
        # Replay against native C with the original bitwise and ULP rules.
        found = case_differences(ours, theirs)
        assert not found, f"the case '{theirs['case']}' of {name}: {found[:5]}: {STALE}"


def test_the_models_are_the_ones_of_the_record(regenerated: Path) -> None:
    committed = sorted(p.name for p in (FIXTURES / "models").iterdir())
    again = sorted(p.name for p in (regenerated / "models").iterdir())
    assert again == committed
    for name in committed:
        assert (regenerated / "models" / name).read_bytes() == (
            FIXTURES / "models" / name
        ).read_bytes(), f"the model '{name}' differs: {STALE}"


def test_the_record_has_the_cases_of_the_review() -> None:
    """The cases the crates are pinned on, see the module of the script."""

    def cases(name: str) -> dict[str, dict[str, Any]]:
        return {c["case"]: c for c in _load(FIXTURES / name)["cases"]}

    distributions = cases("distributions.json")
    for case in (
        "uniform_relative_reference_zero",
        "uniform_relative_reference_negative",
        "normal_cv_reference_zero",
        "normal_cv_reference_negative",
        "lognormal_relative_reference_zero",
        "loguniform_factor_reference_negative",
        "truncated_normal_almost_no_mass_upper",
        "truncated_normal_almost_no_mass_lower",
        "empirical_repeats",
    ):
        assert case in distributions, case
    assert distributions["lognormal_relative_reference_zero"]["error"] is not None
    designs = cases("designs.json")
    for case in (
        "lhs_correlation_n_below_targets",
        "lhs_correlation_n_targets_plus_one",
        "lhs_correlation_not_positive_definite",
        "random_correlation_not_positive_definite",
    ):
        assert case in designs, case
    assert designs["lhs_correlation_n_below_targets"]["error"] is not None
    assert designs["lhs_correlation_not_positive_definite"]["error"] is not None
    chaos = cases("chaos.json")
    assert chaos["no_supported_degree"]["error"] is not None
    assert "constant_element" in chaos
    replays = cases("propagation.json")
    failed = [
        row["n_failed"]
        for case in replays.values()
        for row in case["output"]["summary"]
    ]
    assert any(n > 0 for n in failed)
