"""The sampling of sbmlsim runs in sbmlsim-core and gives what the oracle fixtures record.

Every public function of the distributions, the distrib grammar, the domains,
the designs and the references is called with the inputs of the frozen
fixtures of `scripts/sampling_fixtures.py` (the record of sbmlsim 0.56) and
compared with their output under the rule of the case. The designs carry the
generator of sbmlsim-core in their record, a record of `random` or `lhs`
without it is refused when its unit cube is created again, and the references
are computed by the engine core, whatever the engine of the model.
"""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim import distrib
from sbmlsim.domains import Domain, Values, domains
from sbmlsim.engine import Engine, core_module
from sbmlsim.model import RoadrunnerSBMLModel
from sbmlsim.model.model_sbml import load_model
from sbmlsim.simulation.definition import Simulation
from sbmlsim.simulation.sampling import (
    Empirical,
    LogNormal,
    LogUniform,
    Normal,
    Truncated,
    Uniform,
    distribution_from_formula,
    fast,
    lhs,
    local,
    morris,
    random,
    references,
    sobol,
)
from sbmlsim.simulation.sampling.designs import unit_cube
from sbmlsim.simulation.sampling.distributions import (
    distribution_from_dict,
)
from sbmlsim.simulation.scan import Design
from sbmlsim.units import ureg
from scripts.sampling_fixtures import bits, from_bits
from tests.sensitivity.test_sampling_fixtures import differences

FIXTURES = Path(__file__).parents[2] / "data" / "sampling_fixtures"
MODELS = FIXTURES / "models"
GENERATOR = "sbmlsim-core"


def _cases(name: str) -> list[dict[str, Any]]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))["cases"]


def _hex(values: Any) -> Any:
    """Get numbers as the fixtures write them, `0x` and the 16 hex digits of their bits."""
    array = np.asarray(getattr(values, "magnitude", values), dtype=float)
    if array.ndim == 0:
        return bits(float(array))
    return [_hex(v) for v in array]


def _rule(case: dict[str, Any], key: str) -> dict[str, Any]:
    return case["compare"].get(key, case["compare"]["default"])


def _compare(case: dict[str, Any], key: str, got: Any) -> None:
    want = case["output"][key]
    found = differences(got, want, _rule(case, key), 0.0, f"{case['case']}.{key}")
    assert not found, found[:5]


def _raises(case: dict[str, Any], call: Any) -> None:
    error = case["error"]
    with pytest.raises((ValueError, TypeError, OverflowError)) as raised:
        call()
    assert type(raised.value).__name__ == error["type"]
    assert str(raised.value) == error["message"]


def _quantity(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {"value", "unit"}:
        return ureg.Quantity(value["value"], value["unit"])
    return value


DISTRIBUTIONS = _cases("distributions.json")
#: the distributions of the error cases of `Truncated`, which the record
#: names only
TRUNCATED_ERRORS: dict[str, Any] = {
    "truncated_normal_no_mass": lambda: Truncated(Normal(0.0, 1.0), 40.0, 41.0),
    "truncated_uniform_no_mass": lambda: Truncated(Uniform(0.0, 1.0), 2.0, 3.0),
    "truncated_without_bounds": lambda: Truncated(Normal(0.0, 1.0)),
    "truncated_reversed_bounds": lambda: Truncated(Normal(0.0, 1.0), 2.0, 1.0),
}


def _made(given: dict[str, Any]) -> Any:
    """Create the distribution of a case from its class and its arguments."""
    arguments = {k: _quantity(v) for k, v in given["arguments"].items()}
    classes = {
        "Uniform": Uniform,
        "LogUniform": LogUniform,
        "Normal": Normal,
        "LogNormal": LogNormal,
        "Empirical": Empirical,
    }
    return classes[given["class"]](**arguments)


@pytest.mark.parametrize("case", DISTRIBUTIONS, ids=[c["case"] for c in DISTRIBUTIONS])
def test_a_distribution_gives_the_values_of_the_record(case: dict[str, Any]) -> None:
    given = case["input"]
    if case["case"] in TRUNCATED_ERRORS:
        _raises(case, TRUNCATED_ERRORS[case["case"]])
        return
    if "to_dict" not in given:
        _raises(case, lambda: _made(given))
        return
    if case["error"] is not None and "reference" not in given:
        _raises(case, lambda: distribution_from_dict(given["to_dict"]))
        return
    distribution = distribution_from_dict(given["to_dict"])
    reference = _quantity(given["reference"])
    if case["error"] is not None:
        _raises(case, lambda: distribution.ppf(np.asarray(given["u"]), reference))
        return
    assert distribution.to_dict() == case["output"]["to_dict"]
    assert distribution.is_relative == case["output"]["is_relative"]
    values = distribution.ppf(np.asarray(given["u"]), reference)
    unit = str(values.units) if hasattr(values, "units") else None
    assert unit == case["output"]["unit"]
    _compare(case, "ppf", _hex(values))
    _compare(case, "ppf_outside", _hex(distribution.ppf(given["u_outside"], reference)))
    x = np.asarray([math.nan if v is None else v for v in given["x"]], dtype=float)
    _compare(case, "cdf", _hex(distribution.cdf(x, reference)))


DISTRIB = _cases("distrib.json")


@pytest.mark.parametrize("case", DISTRIB, ids=[c["case"] for c in DISTRIB])
def test_a_distrib_formula_reads_as_the_record(case: dict[str, Any]) -> None:
    formula = case["input"]["formula"]
    kind = case["case"].split("_")[0]
    if kind == "parse":
        if case["error"] is not None:
            _raises(case, lambda: distrib.parse(formula))
            return
        parsed = distrib.parse(formula)
        assert parsed.name == case["output"]["name"]
        _compare(case, "args", _hex(parsed.args))
        bounds = parsed.bounds
        assert (bounds is None) == (case["output"]["bounds"] is None)
        if bounds is not None:
            _compare(case, "bounds", _hex(bounds))
    elif kind == "support":
        _compare(case, "support", _hex(distrib.support(formula)))
    else:
        if case["error"] is not None:
            _raises(case, lambda: distribution_from_formula(formula))
            return
        _compare(case, "to_dict", distribution_from_formula(formula).to_dict())


DOMAINS = _cases("domains.json")


@pytest.mark.parametrize("case", DOMAINS, ids=[c["case"] for c in DOMAINS])
def test_a_domain_clips_as_the_record(case: dict[str, Any]) -> None:
    given = case["input"]
    if case["case"].startswith("domains_of"):
        sbml = given.get("sbml") or MODELS / given["model"]
        if case["error"] is not None:
            _raises(case, lambda: domains(sbml))
            return
        found = {
            sid: {"lower": d.lower, "upper": d.upper, "values": d.values.value}
            for sid, d in domains(sbml).items()
        }
        _compare(case, "domains", found)
        return
    if case["case"] == "clip_nan":
        _raises(case, lambda: Domain(0.0, 1.0).clip(math.nan))
        return
    values = Values(given["values"])
    if case["error"] is not None:
        _raises(
            case,
            lambda: Domain(_number(given["lower"]), _number(given["upper"]), values),
        )
        return
    domain = Domain(_number(given["lower"]), _number(given["upper"]), values)
    assert str(domain) == case["output"]["text"]
    _compare(
        case, "clip", _hex([domain.clip(_number(v)) for v in given["values_clipped"]])
    )
    intervals = [domain.clip(_number(a), _number(b)) for a, b in given["intervals"]]
    _compare(case, "clip_intervals", _hex(intervals))
    contains = [domain.contains(_number(v)) for v in [*given["values_clipped"], None]]
    assert contains == case["output"]["contains"]


def _number(value: Any) -> float:
    """Get a number of the input of a fixture, `None` a NaN and `"inf"` an infinity."""
    if value is None:
        return math.nan
    return float(value)


DESIGNS = _cases("designs.json")
DETERMINISTIC = [
    c
    for c in DESIGNS
    if c["case"].startswith(("local", "sobol", "fast", "morris"))
    and "model" in c["input"]
]


def _distributions(given: dict[str, Any]) -> dict[str, Any]:
    return {t: distribution_from_dict(d) for t, d in given["distributions"].items()}


def _design(case: dict[str, Any]) -> Any:
    given = case["input"]
    model = load_model(MODELS / given["model"], Engine.CORE)
    if case["case"].startswith("local"):
        domains_given = {
            t: Domain(_number(d["lower"]), _number(d["upper"]), Values(d["values"]))
            for t, d in given["domains"].items()
        }
        stated = case["case"] == "local_clamped_to_the_domains_of_the_model"
        return local(
            given["targets"],
            given["delta"],
            model=model,
            domains=None if stated else domains_given,
        )
    designs = {"sobol": sobol, "fast": fast, "morris": morris}
    arguments = dict(given["arguments"])
    first = arguments.pop("n", arguments.pop("trajectories", None))
    return designs[given["method"]](
        _distributions(given), first, model=model, **arguments
    )


@pytest.mark.parametrize("case", DETERMINISTIC, ids=[c["case"] for c in DETERMINISTIC])
def test_a_design_gives_the_values_and_the_record_of_sbmlsim_core(
    case: dict[str, Any],
) -> None:
    if case["error"] is not None:
        _raises(case, lambda: _design(case))
        return
    dimension = _design(case)
    record = dimension.design.to_dict()
    assert record == {**case["output"]["dimension"]["design"], "generator": GENERATOR}
    for target, want in case["output"]["values"].items():
        found = differences(
            _hex(dimension.values[target]),
            want,
            _rule(case, "values"),
            0.0,
            f"{case['case']}.{target}",
        )
        assert not found, found[:5]
    assert dimension.labels.tolist() == case["output"]["dimension"]["labels"]
    if "unit_cube" in case["output"]:
        _compare(
            case, "unit_cube", _hex(unit_cube(dimension.design, len(dimension.values)))
        )


@pytest.mark.parametrize("method", ["random", "lhs"])
def test_an_old_record_of_numpy_is_refused_when_its_cube_is_created(
    method: str,
) -> None:
    old = Design(
        method=method,
        distributions={"a": Uniform(0.0, 1.0).to_dict()},
        options={"n": 8, "seed": 3, "correlation": None},
    )
    with pytest.raises(ValueError) as raised:
        unit_cube(old, 1)
    assert str(raised.value) == (
        f"The record of the design '{method}' was written by sbmlsim 0.56 or earlier, "
        f"whose points of the unit cube come from the generators of numpy and scipy; "
        f"read it with sbmlsim 0.56 to recreate them."
    )


def test_an_old_record_of_a_sobol_design_still_gives_its_cube() -> None:
    case = next(c for c in DESIGNS if c["case"] == "sobol")
    old = Design.from_dict(case["output"]["dimension"]["design"])
    assert old.generator is None
    _compare(case, "unit_cube", _hex(unit_cube(old, len(old.distributions))))


@pytest.mark.parametrize("design", [random, lhs])
def test_a_random_design_is_drawn_by_sbmlsim_core(design: Any) -> None:
    distributions = {"a": Uniform(0.0, 1.0), "b": Normal(0.0, 1.0)}
    dimension = design(distributions, 64, seed=11)
    record = dimension.design
    assert record.generator == GENERATOR
    cube = unit_cube(record, 2)
    assert cube.shape == (64, 2)
    np.testing.assert_array_equal(dimension.values["a"], cube[:, 0])
    again = design(distributions, 64, seed=11)
    np.testing.assert_array_equal(again.values["b"], dimension.values["b"])
    if design is lhs:
        # one point in every stratum of every target
        for k in range(2):
            strata = np.floor(cube[:, k] * 64).astype(int)
            assert sorted(strata.tolist()) == list(range(64))


REFERENCES = [c for c in _cases("references.json") if "targets" in c["input"]]


@pytest.mark.parametrize("case", REFERENCES, ids=[c["case"] for c in REFERENCES])
def test_the_references_are_the_ones_of_the_record(case: dict[str, Any]) -> None:
    given = case["input"]
    model = load_model(MODELS / given["model"], Engine.CORE)
    simulation = (
        None
        if given["simulation"] is None
        else Simulation.from_dict(given["simulation"])
    )
    if case["error"] is not None:
        _raises(case, lambda: references(model, given["targets"], simulation))
        return
    found = references(model, given["targets"], simulation)
    assert list(found) == list(case["output"]["references"])
    _compare(case, "references", {t: _hex(v) for t, v in found.items()})
    units = {
        t: (str(v.units) if hasattr(v, "units") else None) for t, v in found.items()
    }
    assert units == case["output"]["units"]


def test_the_references_of_a_model_of_roadrunner_come_from_the_engine_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model of roadrunner is not asked for its references (R1)."""
    model = RoadrunnerSBMLModel(source=MODELS / "pk.xml")

    def refused(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("roadrunner was asked for a reference")

    monkeypatch.setattr(RoadrunnerSBMLModel, "initialize", refused)
    monkeypatch.setattr(RoadrunnerSBMLModel, "reset", refused)
    found = references(model, ["ke", "V"])
    assert found["ke"] == ureg.Quantity(0.2, "1/hr")
    assert found["V"] == ureg.Quantity(10.0, "liter")


def test_the_inversion_of_a_profile_is_the_one_of_the_record() -> None:
    """The draws at given probabilities of a recorded density, bitwise."""
    for case in (c for c in DESIGNS if c["case"].startswith("profile")):
        if case["error"] is not None:
            continue
        x, density = (
            np.array([from_bits(b) for b in case["output"][key]])
            for key in ("x", "density")
        )
        draws = core_module("sampling").draw_profile(x, density, case["input"]["u"])
        assert _hex(draws) == case["output"]["draws_at_u"], case["case"]
