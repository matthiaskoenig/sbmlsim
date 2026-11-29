"""The sensitivity analysis of sbmlsim runs in sbmlsim-core and gives what the oracle fixtures record.

The chaos fit, the local index and the classification of `sbmlsim.sensitivity`
are called with the inputs of the frozen fixtures of
`scripts/sampling_fixtures.py` (the record of sbmlsim 0.56) and compared with
their output under the rule of the case. Their numbers are the ones of
sbmlsim-core (`sbmlsim_core.chaos.fit`, `sbmlsim_core.sampling.local_index`,
`sbmlsim_core.sensitivity.classify`), which the tests check by calling the core
next to them, and the quantiles of the band of a scan over draws are the ones
of `sbmlsim_core.stats.bands`.
"""

import importlib
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import xarray as xr

from sbmlsim import sensitivity
from sbmlsim.engine import import_core
from sbmlsim.result import ScanResult
from sbmlsim.result.scan import nan_quantiles
from sbmlsim.sensitivity import chaos
from sbmlsim.sensitivity.classification import (
    SensitivityClassification,
    UncertaintyClassification,
    sensitivity_classification,
    sensitivity_classification_symbol,
    uncertainty_classification,
    uncertainty_classification_symbol,
)
from sbmlsim.sensitivity.result import SensitivityResult
from scripts.sampling_fixtures import bits, from_bits
from tests.sensitivity.test_sampling_fixtures import _scale, differences

pytest.importorskip("sbmlsim_core")

FIXTURES = Path(__file__).parents[1] / "data" / "sampling_fixtures"


def _core(name: str) -> ModuleType:
    return importlib.import_module(f"{import_core().__name__}.{name}")


def _cases(name: str) -> list[dict[str, Any]]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))["cases"]


def _hex(values: Any) -> Any:
    """Get numbers as the fixtures write them, `0x` and the 16 hex digits of their bits."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        return bits(float(array))
    return [_hex(v) for v in array]


def _array(values: Any) -> np.ndarray:
    """Get the doubles of numbers of the fixtures (bits, plain numbers, `null`)."""
    if isinstance(values, list):
        return np.asarray([_array(v) for v in values], dtype=float)
    if values is None:
        return np.asarray(math.nan)
    if isinstance(values, str):
        return np.asarray(
            from_bits(values) if values.startswith("0x") else float(values)
        )
    return np.asarray(float(values))


def _compare(case: dict[str, Any], key: str, got: Any, want: Any = None) -> None:
    want = case["output"][key] if want is None else want
    rule = case["compare"].get(key, case["compare"]["default"])
    found = differences(got, want, rule, _scale(want), f"{case['case']}.{key}")
    assert not found, found[:5]


def _raises(case: dict[str, Any], call: Any) -> None:
    error = case["error"]
    with pytest.raises((ValueError, TypeError)) as raised:
        call()
    assert type(raised.value).__name__ == error["type"]
    assert str(raised.value) == error["message"]


def _spy(monkeypatch: pytest.MonkeyPatch, module: ModuleType, name: str) -> list[Any]:
    """Count the calls of a function of sbmlsim-core, which still runs."""
    calls: list[Any] = []
    original = getattr(module, name)

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


# --- chaos --------------------------------------------------------------------

CHAOS = _cases("chaos.json")
FITS = [c for c in CHAOS if not c["case"].startswith("expansion")]
EXPANSIONS = [c for c in CHAOS if c["case"].startswith("expansion")]
#: the options of `fit_chaos` among the inputs of a case
FIT_OPTIONS = ("degree", "q", "max_interaction", "parameters")


@pytest.mark.parametrize("case", EXPANSIONS, ids=[c["case"] for c in EXPANSIONS])
def test_an_expansion_has_the_terms_of_the_record(case: dict[str, Any]) -> None:
    given = case["input"]
    terms = chaos.expansion(
        given["d"],
        given["degree"],
        q=given["q"],
        max_interaction=given["max_interaction"],
    )
    assert terms.tolist() == case["output"]["multi_indices"]


def _fit_arguments(case: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    given = case["input"]
    options = {key: given[key] for key in FIT_OPTIONS if key in given}
    return given["points"], given["values"], options


@pytest.mark.parametrize("case", FITS, ids=[c["case"] for c in FITS])
def test_a_chaos_fit_gives_the_numbers_of_the_record(case: dict[str, Any]) -> None:
    points, values, options = _fit_arguments(case)
    if case["error"] is not None:
        _raises(case, lambda: chaos.fit_chaos(points, values, **options))
        return
    fitted = chaos.fit_chaos(np.asarray(points), np.asarray(values), **options)
    assert fitted.multi_indices.tolist() == case["output"]["multi_indices"]
    assert fitted.degree.tolist() == case["output"]["degree"]
    _compare(case, "loo", _hex(fitted.loo))
    _compare(case, "coefficients", _hex(fitted.coefficients))
    _compare(case, "first_order", _hex(fitted.first_order()))
    _compare(case, "total_order", _hex(fitted.total_order()))
    _compare(case, "second_order", _hex(fitted.second_order()))
    _compare(case, "mean", _hex(fitted.mean))
    _compare(case, "variance", _hex(fitted.variance))
    probe = _array(case["output"]["probe"])
    _compare(case, "predict", _hex(fitted.predict(probe)))


@pytest.mark.parametrize("case", FITS[:5], ids=[c["case"] for c in FITS[:5]])
def test_a_chaos_fit_is_the_one_of_sbmlsim_core(case: dict[str, Any]) -> None:
    """The fit of sbmlsim is the fit of sbmlsim-core, bit for bit."""
    points, values, options = _fit_arguments(case)
    fitted = chaos.fit_chaos(np.asarray(points), np.asarray(values), **options)
    core = _core("chaos").fit(np.asarray(points), np.asarray(values), **options)
    assert fitted.parameters == tuple(core["parameters"])
    for key in ("coefficients", "loo", "degree", "multi_indices"):
        assert _hex(getattr(fitted, key)) == _hex(core[key]), key
    for key in ("first_order", "total_order", "second_order"):
        assert _hex(getattr(fitted, key)()) == _hex(core[key]), key
    for key in ("mean", "variance"):
        assert _hex(getattr(fitted, key)) == _hex(core[key]), key
    probe = _array(case["output"]["probe"])
    assert _hex(fitted.predict(probe)) == _hex(
        _core("chaos").predict(probe, core["multi_indices"], core["coefficients"])
    )


def test_the_basis_is_the_one_of_sbmlsim_core() -> None:
    u = np.random.default_rng(1).random((30, 3))
    terms = chaos.expansion(3, 4, q=0.75)
    assert terms.tolist() == _core("chaos").expansion(3, 4, q=0.75).tolist()
    assert _hex(chaos.design_matrix(u, terms)) == _hex(
        _core("chaos").design_matrix(u, terms)
    )


def test_the_constants_of_a_fit_are_the_ones_of_sbmlsim_core() -> None:
    assert chaos.POINTS_PER_TERM == _core("chaos").POINTS_PER_TERM
    assert chaos.MAX_TERMS == _core("chaos").MAX_TERMS


def test_the_numerics_of_the_fit_are_gone_from_sbmlsim() -> None:
    """The least squares and the leave-one-out error are the ones of sbmlsim-core."""
    for name in (
        "legendre_values",
        "_fit_least_squares",
        "_Decomposition",
        "RANK_TOLERANCE",
    ):
        assert not hasattr(chaos, name), name


# --- local --------------------------------------------------------------------

LOCAL = _cases("local.json")


def _local_result(given: dict[str, Any]) -> ScanResult:
    """Get the scan of the inputs of a case of the local index."""
    data = {}
    units = {}
    for name, observable in given["observables"].items():
        data[name] = (["local", *observable["dims"]], _array(observable["values"]))
        units[name] = observable["unit"]
    ds = xr.Dataset(
        data,
        coords={"local": given["labels"]},
        attrs={
            "units": units,
            "scan": {"dimensions": [{"id": "local", "design": given["record"]}]},
        },
    )
    return ScanResult(ds)


@pytest.mark.parametrize("case", LOCAL, ids=[c["case"] for c in LOCAL])
def test_the_local_index_gives_the_numbers_of_the_record(
    case: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _local_result(case["input"])
    names = list(case["input"]["observables"])
    calls = _spy(monkeypatch, _core("sampling"), "local_index")
    if case["error"] is not None:
        _raises(case, lambda: sensitivity.local(result, dim="local", observables=names))
        assert calls
        return
    s = sensitivity.local(result, dim="local", observables=names)
    assert calls, "the local index is the one of sbmlsim-core"
    assert s.parameters == case["output"]["parameters"]
    for name in names:
        want = case["output"][name]
        _compare(case, name, _hex(s[f"{name}.raw"].values), want["raw"])
        _compare(case, name, _hex(s[f"{name}.normalized"].values), want["normalized"])
        assert s.units[f"{name}.raw"] == want["raw_unit"]
        assert s.units[f"{name}.normalized"] == want["normalized_unit"]


def test_the_failed_points_of_a_local_index_are_counted_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    (case,) = [c for c in LOCAL if c["case"] == "failed_points"]
    sensitivity.local(_local_result(case["input"]), dim="local")
    assert caplog.text.count("contain a failed simulation") == 1


# --- classification -----------------------------------------------------------

CLASSIFICATION = _cases("classification.json")


@pytest.mark.parametrize(
    "case", CLASSIFICATION, ids=[c["case"] for c in CLASSIFICATION]
)
def test_a_classification_gives_the_classes_of_the_record(
    case: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    values = [float(v) for v in _array(case["input"]["values"])]
    calls = _spy(monkeypatch, _core("sensitivity"), "classify")
    if case["case"] == "sensitivity":
        classify, symbol = sensitivity_classification, sensitivity_classification_symbol
        kind: type = SensitivityClassification
    else:
        classify, symbol = uncertainty_classification, uncertainty_classification_symbol
        kind = UncertaintyClassification
    classes = [classify(v) for v in values]
    assert calls, "the classification is the one of sbmlsim-core"
    assert all(c is None or isinstance(c, kind) for c in classes)
    assert [None if c is None else c.value for c in classes] == case["output"][
        "classes"
    ]
    assert [symbol(v) for v in values] == case["output"]["symbols"]


def test_the_classes_of_a_result_are_the_ones_of_sbmlsim_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (case,) = [c for c in CLASSIFICATION if c["case"] == "sensitivity"]
    values = _array(case["input"]["values"]).reshape(2, 9)
    result = SensitivityResult(
        xr.Dataset(
            {"y.normalized": (["parameter", "time"], values)},
            coords={"parameter": ["a", "b"]},
            attrs={"units": {"y.normalized": "dimensionless"}},
        )
    )
    calls = _spy(monkeypatch, _core("sensitivity"), "classify")
    classes = result.classify("y.normalized")
    assert len(calls) == 1
    want = ["" if c is None else c for c in case["output"]["classes"]]
    assert classes.values.ravel().tolist() == want
    assert classes.dims == ("parameter", "time")


# --- bands --------------------------------------------------------------------


def test_the_quantiles_of_a_band_are_the_ones_of_sbmlsim_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`stats.bands` gives numpy's linear quantiles of the finite values, bitwise."""
    rng = np.random.default_rng(1)
    table = rng.lognormal(size=(200, 300))
    table[rng.random(table.shape) < 0.05] = np.nan
    table[:, 0] = np.nan
    qs = [0.05, 0.5, 0.95]
    calls = _spy(monkeypatch, _core("stats"), "bands")
    found = nan_quantiles(table, qs)
    assert len(calls) == 1
    with np.errstate(all="ignore"):
        expected = np.nanquantile(table[:, 1:], qs, axis=0)
    assert _hex(found[:, 1:]) == _hex(expected)
    assert np.isnan(found[:, 0]).all()
    # no draws: no quantile
    assert np.isnan(nan_quantiles(np.empty((0, 4)), qs)).all()
    assert nan_quantiles(np.empty((0, 4)), qs).shape == (3, 4)


def test_an_infinite_draw_is_left_out_of_a_band() -> None:
    """A band is of the finite values of the draws, as `stats.bands` takes them."""
    table = np.array([[1.0, np.inf], [2.0, 3.0], [3.0, 5.0]])
    found = nan_quantiles(table, [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(found, [[1.0, 3.0], [2.0, 4.0], [3.0, 5.0]])
