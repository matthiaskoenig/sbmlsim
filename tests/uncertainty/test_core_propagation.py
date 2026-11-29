"""The propagation of sbmlsim is driven by sbmlsim-core against the frozen replays.

The replays of `tests/data/sampling_fixtures/propagation.json` are run through
`sbmlsim.uncertainty.Propagation` with the outputs sbmlsim 0.56 simulated for
their draws (a simulation of a block is replaced by its recorded outputs), so
what is compared is the driver of sbmlsim-core as sbmlsim drives it: the blocks
it asks for, their draws (the bits of a Sobol' and a random design; a Latin
hypercube draws from the streams of sbmlsim-core and is held to its decisions
only), the history of the rounds, the record, the summary and the report of the
hypotheses within 4 units in the last place, with the failed draws counted.
The moments of `uncertain.json` are those of `Uncertain` under their rules.
"""

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from sbmlsim.result.scan import ScanResult
from sbmlsim.simulation.definition import Simulation
from sbmlsim.simulation.observables import Observable
from sbmlsim.simulation.sampling.distributions import distribution_from_dict
from sbmlsim.simulator import Simulator
from sbmlsim.uncertainty import (
    Hypothesis,
    Propagation,
    Uncertain,
    UncertaintyModel,
)
from tests.native import ulps

FIXTURES = Path(__file__).parents[1] / "data" / "sampling_fixtures"
#: the unit of the outputs of the replays
UNIT = "milligram / liter"


def _cases(name: str) -> list[dict[str, Any]]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))["cases"]


def _bits(text: str) -> float:
    return float(np.array([int(text, 16)], dtype=np.uint64).view(np.float64)[0])


def _number(value: Any) -> Any:
    """Get a recorded number as a float: bits, infinities and `None` as NaN."""
    if isinstance(value, str) and value.startswith("0x"):
        return _bits(value)
    if value in ("inf", "-inf"):
        return float(value)
    if value is None:
        return math.nan
    return value


def _same(found: Any, expected: Any, path: str, failures: list[str]) -> None:
    """Compare a value with the record: numbers within 4 ulps, `None` as NaN."""
    expected, found = _number(expected), _number(found)
    if isinstance(expected, dict):
        if not isinstance(found, dict) or set(found) != set(expected):
            failures.append(f"{path}: {found!r} instead of {expected!r}")
            return
        for key in expected:
            _same(found[key], expected[key], f"{path}.{key}", failures)
    elif isinstance(expected, list):
        if not isinstance(found, list) or len(found) != len(expected):
            failures.append(f"{path}: {found!r} instead of {expected!r}")
            return
        for k, (a, b) in enumerate(zip(found, expected, strict=True)):
            _same(a, b, f"{path}[{k}]", failures)
    elif isinstance(expected, float | int) and not isinstance(expected, bool):
        if not isinstance(found, float | int) or ulps(found, expected) > 4:
            failures.append(f"{path}: {found!r} instead of {expected!r}")
    elif found != expected:
        failures.append(f"{path}: {found!r} instead of {expected!r}")


def _rows(frame: Any) -> list[dict[str, Any]]:
    """Get the rows of a table with plain numbers."""
    return [
        {str(k): (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _hypothesis(d: dict[str, Any]) -> Hypothesis:
    between, contrast = d["between"], d["contrast"]
    return Hypothesis(
        d["output"],
        greater=d["greater"],
        less=d["less"],
        between=None if between is None else (between[0], between[1]),
        at_least=d["at_least"],
        scenario=d["scenario"],
        contrast=None if contrast is None else (contrast[0], contrast[1]),
        kind=d["kind"],
        margin=d["margin"],
        level=d["level"],
    )


def _arguments(case: dict[str, Any]) -> dict[str, Any]:
    """Get the arguments of the propagation of a replay."""
    inputs = case["input"]
    settings = dict(inputs["settings"])
    settings["hypotheses"] = [_hypothesis(h) for h in settings.get("hypotheses", [])]
    return {
        "model": str(FIXTURES / "models" / inputs["model"]),
        "simulation": {
            k: Simulation.from_dict(d) for k, d in inputs["scenarios"].items()
        },
        "uq": UncertaintyModel(
            parameters={
                k: distribution_from_dict(d) for k, d in inputs["parameters"].items()
            }
        ),
        "observables": [Observable.from_dict(o) for o in inputs["observables"]],
        "simulator": Simulator(n_workers=1),
        **settings,
    }


class Replay:
    """The recorded outputs of the blocks of a replay instead of their simulations."""

    def __init__(self, case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        self.outputs = case["output"]["outputs"]
        self.simulated: list[tuple[str, int, int]] = []
        replay = self

        def simulate(self: Propagation, block: range, name: str) -> ScanResult:
            replay.simulated.append((name, block.start, block.stop))
            data = {
                output: (
                    ("draw",),
                    np.array([_bits(v) for v in values[block.start : block.stop]]),
                )
                for output, values in replay.outputs[name].items()
            }
            ds = xr.Dataset(
                data,
                coords={"draw": np.arange(block.start, block.stop)},
                attrs={
                    "units": dict.fromkeys(replay.outputs[name], UNIT),
                    "scan": self._scan(block, name).to_dict(),
                },
            )
            return ScanResult(ds)

        monkeypatch.setattr(Propagation, "_simulate", simulate)


@pytest.fixture
def asks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int, int]]:
    """Record the blocks the driver of sbmlsim-core asks for."""
    from sbmlsim_core import uncertainty

    asked: list[tuple[str, int, int]] = []
    ask = uncertainty.Propagation.ask

    def recording(self: Any) -> dict[str, Any]:
        answer = ask(self)
        if answer["kind"] == "draws":
            asked.append((answer["scenario"], answer["start"], answer["stop"]))
        return answer

    monkeypatch.setattr(uncertainty.Propagation, "ask", recording)
    return asked


@pytest.mark.parametrize("case", _cases("propagation.json"), ids=lambda c: c["case"])
def test_a_replay_asks_and_decides_as_sbmlsim(
    case: dict[str, Any],
    asks: list[tuple[str, int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Replay(case, monkeypatch)
    arguments = _arguments(case)
    propagation = Propagation(**arguments)
    result = propagation.run()
    output = case["output"]
    expected = [(b["scenario"], b["start"], b["stop"]) for b in output["blocks"]]
    assert asks == expected
    if case["input"]["settings"]["design"] != "lhs":
        for block in output["blocks"]:
            draws = propagation._draws(
                range(block["start"], block["stop"]), block["scenario"]
            )
            for key, values in block["draws"].items():
                assert np.asarray(draws[key]).tolist() == [_bits(v) for v in values]
    failures: list[str] = []
    _same(result.record, output["record"], "record", failures)
    outputs = case["input"]["settings"].get("outputs") or result.outputs()
    _same(_rows(result.summary(outputs)), output["summary"], "summary", failures)
    hypotheses = arguments["hypotheses"]
    report = _rows(result.test(hypotheses).table()) if hypotheses else None
    _same(report, output["report"], "report", failures)
    rounds = propagation._driver.rounds()
    _same(rounds, output["rounds"], "rounds", failures)
    assert failures == []
    assert result.record["n"] == output["n"]


def test_a_resumed_propagation_asks_the_blocks_of_a_fresh_one(
    tmp_path: Path,
    asks: list[tuple[str, int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (case,) = [c for c in _cases("propagation.json") if c["case"] == "sobol_adaptive"]
    replay = Replay(case, monkeypatch)
    arguments: dict[str, Any] = {**_arguments(case), "checkpoint": tmp_path}
    fresh = Propagation(**arguments).run()
    fresh_asks, fresh_simulated = list(asks), list(replay.simulated)
    assert fresh_simulated == fresh_asks
    # the last round of one scenario is lost: the round runs again in every
    # scenario, the others are read
    (tmp_path / "high" / "draws-256-512.nc").unlink()
    asks.clear()
    replay.simulated.clear()
    resumed = Propagation(**arguments).run()
    assert asks == fresh_asks
    assert replay.simulated == [("low", 256, 512), ("high", 256, 512)]
    assert resumed.record == fresh.record
    for name in fresh.scenarios:
        xr.testing.assert_identical(resumed.results[name].ds, fresh.results[name].ds)


def test_a_propagation_at_n_max_logs_the_warning_of_the_driver(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (case,) = [
        c for c in _cases("propagation.json") if c["case"] == "sobol_adaptive_n_max"
    ]
    Replay(case, monkeypatch)
    with caplog.at_level(logging.WARNING, logger="sbmlsim.uncertainty.propagation"):
        Propagation(**_arguments(case)).run()
    (record,) = [
        r for r in caplog.records if r.name == "sbmlsim.uncertainty.propagation"
    ]
    assert "reached 96 draws" in record.getMessage()


@pytest.mark.parametrize(
    "case",
    [c for c in _cases("uncertain.json") if c["output"]],
    ids=lambda c: c["case"],
)
def test_the_moments_of_an_uncertain_value_are_the_recorded_ones(
    case: dict[str, Any],
) -> None:
    output = case["output"]
    value = Uncertain.from_dict(output["to_dict"])
    rule = case["compare"]["default"]
    for found, recorded in ((value.mean(), output["mean"]), (value.sd(), output["sd"])):
        found = float(getattr(found, "magnitude", found))
        wanted = _bits(recorded)
        if rule["rule"] == "rtol":
            assert abs(found - wanted) <= rule["rtol"] * abs(wanted)
        else:
            assert ulps(found, wanted) <= rule.get("ulps", 0)


def test_the_moments_are_those_of_sbmlsim_core(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A truncated value is integrated by sbmlsim-core, its warnings logged by sbmlsim."""
    from sbmlsim_core import uncertainty

    calls: list[dict[str, Any]] = []

    def moments(distribution: Any, unit: Any = None, **kwargs: Any) -> Any:
        calls.append(distribution)
        log = kwargs.get("log")
        assert log is not None
        log.warning("%s", "the integral did not converge")
        return 1.0, 0.5

    monkeypatch.setattr(uncertainty, "uncertain_moments", moments)
    value = Uncertain(1.0, cv=0.5, low=0.8)
    with caplog.at_level(logging.WARNING, logger="sbmlsim.uncertainty.quantity"):
        assert value.mean() == 1.0
        assert value.sd() == 0.5
    assert calls == [value.distribution.to_dict()] * 2
    assert [r.name for r in caplog.records] == ["sbmlsim.uncertainty.quantity"] * 2
