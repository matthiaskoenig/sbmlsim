"""The code still gives what the frozen oracle fixtures of the scans record.

The fixtures of `scripts/scan_fixtures.py` are the frozen record of the python
path of the engine core which the planner of sbmlsim-core replaced, the oracle
the planner and the JavaScript package are tested against. They are never
written again: the script writes the fixtures of the current code into a
temporary directory and every test here compares them with the committed
record by meaning, so a change of the code which changes a request, a result,
an error or a round of the engine shows here and is fixed in the code.

What a fixture records is compared as follows: the request, the result, the
error, the `repr` of the result and the texts of a case as their JSON text,
every number by its bits; the rounds of the engine as requests of
`simulation/1`, every number by its bits and a field at its default the same
as no field (the old python path wrote other defaults than the planner, which
carry no meaning); the version of sbmlsim-core which wrote a fixture and the
description of its model, which the compiler writes, are no part of the
record. With another C library than glibc what an integration gives (the
result, the error, the `repr`, the texts and the rounds of the engine after the
first, whose values the engine folded) is compared under the rule of
`tests/native.py`, every number within a relative tolerance. The units corpus of the record has the unit expressions of the
descriptions of an older compiler as well, so the corpus written again is a
part of it, every expression with the same factor and dimensions.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from sbmlsim.simulation import PK
from scripts import native_hctz_controls, native_oracles, scan_fixtures
from tests.native import GLIBC, native_json
from tests.simulator import hctz_controls

FIXTURES = Path(__file__).parents[1] / "data" / "scan_fixtures"
CASES = [case.name for case in scan_fixtures.cases()]
#: how the fixtures of the current code are written for a look at them; the
#: committed record is never written again
COMMAND = "uv run python scripts/scan_fixtures.py --out /tmp/scan_fixtures"
#: the hint of a failure
STALE = (
    "the code no longer gives what the frozen record pins; fix the code, the "
    f"record is never written again (`{COMMAND}` writes what the code gives)"
)
#: the keys of a fixture which are no part of the record
UNRECORDED = ("core_version", "description", "engine_rounds")
#: the keys of a fixture which an integration gives, see the module
INTEGRATED = ("result", "error", "repr", "pandas")
#: the fields of `simulation/1` (of a request, of a change and of the settings
#: of the integrator) with a default, which a request may leave out
DEFAULTS: dict[str, Any] = {
    "steady_state_after": None,
    "before_events": False,
    "seed": 1,
    "sensitivities": [],
    "linear_sensitivities": [],
    "local_errors": False,
    "increments": [],
    "forms": [],
    # the settings of the integrator with a default (`IntegratorSettings`)
    "maximum_bdf_order": 0,
    "maximum_adams_order": 0,
    "minimum_time_step": 0.0,
    "maximum_error_test_failures": 0,
    "maximum_nonlinear_iterations": 0,
    "maximum_convergence_failures": 0,
    "nonlinear_convergence_coefficient": 0.0,
    "stability_limit_detection": False,
    "suppress_algebraic": False,
}


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write every fixture and the units corpus into a temporary directory."""
    pytest.importorskip("sbmlsim_core")
    out = tmp_path_factory.mktemp("scan_fixtures")
    # Run the documented command with a fresh unit registry. Other tests can
    # register units, e.g. IU_insulin in the executable units guide.
    subprocess.run([sys.executable, scan_fixtures.__file__, "--out", out], check=True)
    return out


def without_defaults(value: Any) -> Any:
    """Get a request of `simulation/1` without its fields at their default.

    Every number is a double, an integer of the text of JSON included.
    """
    if isinstance(value, bool | str) or value is None:
        return value
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, list):
        return [without_defaults(item) for item in value]
    if isinstance(value, dict):
        return {
            key: without_defaults(item)
            for key, item in value.items()
            if not (key in DEFAULTS and item == DEFAULTS[key])
        }
    raise TypeError(f"no value of JSON: {value!r}")


def meaning(value: Any) -> Any:
    """Get what a request of `simulation/1` means, see the module.

    A number is the hex of its double, so two numbers are equal by their bits,
    and a field at its default is left out.
    """

    def bits(item: Any) -> Any:
        if isinstance(item, bool) or item is None or isinstance(item, str):
            return item
        if isinstance(item, int | float):
            return float(item).hex()
        if isinstance(item, list):
            return [bits(i) for i in item]
        return {key: bits(i) for key, i in item.items()}

    return bits(without_defaults(value))


def test_the_meaning_of_a_request() -> None:
    assert meaning({"seed": 1, "end": 10, "before_events": False}) == {
        "end": float(10).hex()
    }
    assert meaning({"changes": [{"time": 1.0, "increments": []}]}) == meaning(
        {"changes": [{"time": 1}]}
    )
    assert meaning([0.1 + 0.2]) != meaning([0.3])
    assert meaning([-0.0]) != meaning([0.0])
    assert meaning({"seed": 2}) == {"seed": float(2).hex()}


def _fixture(directory: Path, case: str) -> dict[str, Any]:
    return json.loads((directory / f"{case}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES)
def test_a_fixture_is_the_one_of_the_record(regenerated: Path, case: str) -> None:
    committed = native_oracles.native_scan_reference(_fixture(FIXTURES, case))
    again = _fixture(regenerated, case)
    if case == "failing_point_raise":
        [committed["error"]["message"]] = native_oracles.read(case)
    assert [k for k in again if k not in UNRECORDED] == [
        k for k in committed if k not in UNRECORDED
    ], f"the fixture '{case}' has other keys: {STALE}"
    for key in committed:
        if key in UNRECORDED:
            continue
        if not GLIBC and case == "time_unit_hr_quantities" and key == "result":
            hctz_controls.prescribed(again[key], committed)
            continue
        if not GLIBC and case in native_hctz_controls.CASES:
            if key == "result":
                hctz_controls.adaptive(again[key], committed)
                continue
            if key == "pandas":
                import pandas as pd

                result = again["result"]
                table = pd.DataFrame(
                    hctz_controls.array(result["variables"]["pk.cmax"]),
                    index=pd.Index(result["coords"]["dose"]["values"], name="dose"),
                    columns=pd.Index(result["coords"]["renal"]["values"], name="renal"),
                )
                assert again[key] == {"pk.cmax": str(table.round(1))}
                continue
            if key == "repr":
                count = dict(again["result"]["sizes"])["_point"]
                original_count = dict(committed["result"]["sizes"])["_point"]
                assert again[key] == committed[key].replace(
                    f"_point: {original_count}", f"_point: {count}"
                )
                continue
        if key in INTEGRATED and not GLIBC:
            same = native_json(again[key], committed[key])
        else:
            same = scan_fixtures.dumps(again[key]) == scan_fixtures.dumps(
                committed[key]
            )
        assert same, f"the {key} of the fixture '{case}' differs: {STALE}"


def _resumes(rounds: list[list[dict[str, Any]]]) -> bool:
    """Whether the last round of a fold resumes, the chain of its fold."""
    return len(rounds) > 1 and any(
        r["start"] != first["start"]
        for r, first in zip(rounds[-1], rounds[0], strict=True)
    )


def chained(
    committed: list[list[dict[str, Any]]], again: list[list[dict[str, Any]]]
) -> list[list[dict[str, Any]]]:
    """Get the rounds of the chain of a fold from the recorded rounds before it.

    The planner of sbmlsim-core folds a plan of a model which resumes exactly
    as a chain (sbmlsim-core#231): every segment selects the columns of the
    result first, then the symbols it read which they lack, and the last
    request resumes from the state after the last formula and runs the rest
    of the plan. The state at that change is no part of the record: it is the
    one the planner asked, whose last values (the folded formula) must be the
    recorded ones. The result of the chain is the recorded one bitwise
    (`test_a_fixture_is_the_one_of_the_record`).

    Args:
        committed: the recorded rounds, the last the requests of the plans.
        again: the rounds the planner asked.

    Returns:
        The rounds the chain of the recorded fold asks.
    """
    *segments, plans = committed
    chain = []
    for round_ in segments:
        chain.append(
            [
                {
                    **segment,
                    "selections": [
                        *plan["selections"],
                        *sorted(
                            s
                            for s in segment["selections"]
                            if s not in plan["selections"]
                        ),
                    ],
                }
                for segment, plan in zip(round_, plans, strict=True)
            ]
        )
    ends = []
    for plan, asked in zip(plans, again[-1], strict=True):
        folded = plan["changes"][-1]
        at = folded["time"]
        state = asked["changes"][0]["values"]
        n = len(folded["values"])
        assert meaning(state[len(state) - n :]) == meaning(folded["values"]), (
            f"the state the end resumes from at {at} does not end with the folded "
            "values"
        )
        steady = plan.get("steady_state")
        output = plan["output"]
        ends.append(
            {
                **plan,
                "start": at,
                "output": (
                    {"times": [t for t in output["times"] if t >= at]}
                    if isinstance(output, dict)
                    else output
                ),
                "preinit": [*plan["preinit"], *(steady["preinit"] if steady else [])],
                "steady_state": None,
                "changes": [
                    {"time": at, "values": state},
                    *(c for c in plan["changes"] if c["time"] > at),
                ],
            }
        )
    return [*chain, ends]


@pytest.mark.parametrize("case", CASES)
def test_the_rounds_of_the_engine_are_the_ones_of_the_record(
    regenerated: Path, case: str
) -> None:
    """The rounds the planner asks are the recorded ones, or their chain.

    The record was written before the fold of the planner was a chain, which
    a planner with the chain asks instead, see `chained`.
    """
    committed = _fixture(FIXTURES, case)["engine_rounds"]
    again = _fixture(regenerated, case)["engine_rounds"]
    if case == "events_times":
        # The second round carries a rate derived from the first trajectory.
        rate = committed[1][0]["changes"][1]["values"][0]
        assert rate[0] == "k"
        native = native_oracles.read("events_fold")
        assert native == pytest.approx(rate[1], abs=1e-10)
        rate[1] = native
    if case == "fold_linear_form" and len(again) == 1:
        # The planner can send these expressions in one request. Preserve the
        # independent reference for every other field of the final request.
        committed = [committed[-1]]
        for change in committed[0][0]["changes"]:
            change["forms"] = [
                {
                    "target": name,
                    "constant": 1.0 if name == "Vmax_bA" else 0.0,
                    "terms": [[name, {"Vmax_bA": 1.0, "[e__A]": 2.0}[name]]],
                }
                for name, _ in change["values"]
            ]
            change["values"] = []
    if _resumes(again) and not _resumes(committed):
        committed = chained(committed, again)
    assert [len(r) for r in again] == [len(r) for r in committed], (
        f"the rounds of the engine of the fixture '{case}' differ: {STALE}"
    )
    for k, (ours, theirs) in enumerate(zip(again, committed, strict=True)):
        # the first round is planned from the request alone, a later one may
        # carry the values the engine folded in the rounds before it
        if k > 0 and not GLIBC:
            same = native_json(
                without_defaults(ours), without_defaults(theirs), ordered=False
            )
        else:
            same = meaning(ours) == meaning(theirs)
        assert same, (
            f"the round {k} of the engine of the fixture '{case}' differs: {STALE}"
        )


def test_the_models_are_current(regenerated: Path) -> None:
    committed = sorted(p.name for p in (FIXTURES / "models").iterdir())
    again = sorted(p.name for p in (regenerated / "models").iterdir())
    assert again == committed
    for name in committed:
        assert (regenerated / "models" / name).read_bytes() == (
            FIXTURES / "models" / name
        ).read_bytes(), f"the model '{name}' differs: {STALE}"


def test_the_units_corpus_is_a_part_of_the_record(regenerated: Path) -> None:
    def by_expression(path: Path) -> dict[str, Any]:
        corpus = json.loads(path.read_text(encoding="utf-8"))
        return {entry["expression"]: entry for entry in corpus}

    committed = by_expression(FIXTURES.parent / "units_corpus.json")
    again = by_expression(regenerated / "units_corpus.json")
    missing = sorted(set(again) - set(committed))
    assert not missing, f"the units corpus has new expressions {missing}: {STALE}"
    for expression, entry in again.items():
        recorded = committed[expression]
        assert entry["dimensions"] == recorded["dimensions"], expression
        assert entry["factor_to_root"] == recorded["factor_to_root"], (
            f"the factor of '{expression}' differs: {STALE}"
        )


#: the name of a unit with a factor of a model as the record has it, the id of
#: its unit definition or `<id>_<n>`, which depended on the units the registry
#: had before, and as the code gives it, `<id>_<hash>`, a function of the unit
#: definition alone (`UnitsInformation._define`)
RECORDED_NAME = re.compile(r"(?P<id>[A-Za-z_]\w*?)(_\d+)?")
HASHED_NAME = re.compile(r"(?P<id>[A-Za-z_]\w*)_[0-9a-f]{8}")


def same_unit_name(recorded: str, current: str) -> bool:
    """Check whether a unit of the record is the one the code names otherwise."""
    if recorded == current:
        return True
    hashed = HASHED_NAME.fullmatch(current)
    named = RECORDED_NAME.fullmatch(recorded)
    return bool(hashed and named and hashed["id"] == named["id"])


def test_the_model_units_are_current(regenerated: Path) -> None:
    committed_dir = FIXTURES.parent / "model_units"
    committed = sorted(p.name for p in committed_dir.iterdir())
    again = sorted(p.name for p in (regenerated / "model_units").iterdir())
    assert again == committed, f"the model units differ: {STALE}"
    for name in committed:
        current = json.loads(
            (regenerated / "model_units" / name).read_text(encoding="utf-8")
        )
        recorded = json.loads((committed_dir / name).read_text(encoding="utf-8"))
        # the entities of a model in the order of its SBML, the flattened SBML
        # of a hierarchical one in the order sbmlsim-core flattens it (the order
        # of the document, where libsbml's flattening reordered the
        # compartments of Koenig_demo_14, which the record has)
        assert set(current) == set(recorded), f"the model units '{name}': {STALE}"
        if name != "Koenig_demo_14.json":
            assert list(current) == list(recorded), f"the model units '{name}': {STALE}"
        changed = {
            sid: (unit, current[sid])
            for sid, unit in recorded.items()
            if not same_unit_name(unit, current[sid])
        }
        assert not changed, f"the model units '{name}' differ {changed}: {STALE}"


def test_a_fixture_round_trips_every_float() -> None:
    assert scan_fixtures.jsonable([float("nan"), float("inf"), -float("inf")]) == [
        None,
        "inf",
        "-inf",
    ]
    value = 0.1 + 0.2
    assert json.loads(scan_fixtures.dumps([value]))[0] == value


def test_a_fixture_keeps_the_order_of_the_mappings_of_its_request() -> None:
    def request(case: str) -> dict:
        text = (FIXTURES / f"{case}.json").read_text(encoding="utf-8")
        return json.loads(text)["request"]

    simulation = request("preinit")["scan"]["simulation"]
    assert list(simulation["preinit_changes"]) == [
        "Vmax_bA",
        "Vmax_bB",
        "Km_A",
        "[e__A]",
    ]
    dimension = request("scan_simulations")["scan"]["dimensions"][0]
    assert list(dimension["simulations"]) == ["short", "long"]
    assert list(request("tutorial_scan")["observables"][1]) == list(
        PK("pk", "cp", dose="PODOSE_hctz", route="oral").to_dict()
    )
