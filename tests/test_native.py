"""The rule of the values of the native engine across platforms."""

import pytest

from tests import native
from tests.native import native_close, native_json, native_text


@pytest.mark.parametrize("glibc", [True, False])
def test_the_rule_of_the_platform(monkeypatch: pytest.MonkeyPatch, glibc: bool) -> None:
    monkeypatch.setattr(native, "GLIBC", glibc)
    assert native_close([1.0, float("nan")], [1.0, float("nan")])
    assert native_close([1.0 + 2e-16], [1.0]) is not glibc
    assert native_close([1.0 + 2e-16], [1.0], allowed_ulps=4.0)
    assert not native_close([1.0 + 1e-6], [1.0])
    assert not native_close([1.0, 2.0], [1.0])
    assert native_text("at t = 0.5, 20 steps", "at t = 0.5, 20 steps")
    assert native_text("t = 0.5000000000000001", "t = 0.5") is not glibc
    assert not native_text("t = 0.5 s", "t = 0.5 h")
    assert not native_text("t = 0.6", "t = 0.5")
    assert native_json({"a": [1, 2.5, None, "x"]}, {"a": [1, 2.5, None, "x"]})
    assert not native_json({"a": 1, "b": 2}, {"b": 2, "a": 1})
    assert native_json([0.1 + 0.2], [0.3]) is not glibc
    assert not native_json([1], [1.0])
    assert native_json({"a": 1, "b": 2}, {"b": 2, "a": 1}, ordered=False)
