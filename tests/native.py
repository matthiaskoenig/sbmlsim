"""The rule of the values of the native engine of sbmlsim-core across platforms.

The python bindings of sbmlsim-core simulate on its native engine, whose CVODE
takes the `pow` of the C library of the host for its step sizes. The frozen
records of the tests (`tests/data/scan_fixtures`) were written on linux, so a
value of an integration is its bits where the C library is glibc; with another
C library (macOS, windows) a step size may differ in its last bit and the
values after it within the tolerances of the integration, here within the
relative `NATIVE_RTOL`. That is the rule of the tests of sbmlsim-core
(`python/tests/test_scan.py`). What involves no integration, a request or a
plan, is compared by its bits everywhere and does not use this module.
"""

import json
import platform
import re
from typing import Any

import numpy as np

#: whether the C library is the one the records were written with, so a value
#: of an integration is its bits
GLIBC = platform.libc_ver()[0] == "glibc"
#: the relative difference of a value of an integration with another C library
NATIVE_RTOL = 1e-7
#: a number in a text, e.g. the time of a failed integration in its message
_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def ulps(a: Any, b: Any) -> float:
    """Get the largest distance of two arrays in units in the last place.

    Two `NaN` are equal, an infinity is equal only to itself.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    assert a.shape == b.shape
    same = (a.view(np.uint64) == b.view(np.uint64)) | (np.isnan(a) & np.isnan(b))
    with np.errstate(invalid="ignore", over="ignore"):
        larger = np.maximum(np.abs(a), np.abs(b))
        d = np.abs(a - b) / np.spacing(larger)
    d[~(np.isfinite(a) & np.isfinite(b))] = np.inf
    d[same] = 0.0
    return float(d.max(initial=0.0))


def native_close(got: Any, want: Any, allowed_ulps: float = 0.0) -> bool:
    """Get whether the values of an integration are the recorded ones.

    Args:
        got: the values.
        want: the recorded values.
        allowed_ulps: the units in the last place a value may differ by with
            glibc, 0 for a native value and more for a value derived from
            native values (a grid, an observable).

    Returns:
        Whether every value is within `allowed_ulps` with glibc and within
        `NATIVE_RTOL` relative otherwise, `NaN` equal to `NaN`.
    """
    a = np.asarray(got, dtype=np.float64).ravel()
    b = np.asarray(want, dtype=np.float64).ravel()
    if a.shape != b.shape:
        return False
    if GLIBC:
        return ulps(a, b) <= allowed_ulps
    return bool(np.allclose(a, b, rtol=NATIVE_RTOL, atol=0.0, equal_nan=True))


def native_text(got: str, want: str) -> bool:
    """Get whether a text of an integration is the recorded one.

    The text with glibc, otherwise the text between its numbers and every
    number by `native_close`, e.g. the time of a failed integration in the
    message of its error.
    """
    if GLIBC:
        return got == want
    if _NUMBER.split(got) != _NUMBER.split(want):
        return False
    ours = [float(n) for n in _NUMBER.findall(got)]
    theirs = [float(n) for n in _NUMBER.findall(want)]
    return native_close(ours, theirs)


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def native_json(got: Any, want: Any, ordered: bool = True) -> bool:
    """Get whether a value of JSON of an integration is the recorded one.

    Args:
        got: the value.
        want: the recorded value.
        ordered: whether the keys of a mapping are in the same order.

    Returns:
        Whether it is the same JSON text with glibc (every number by its bits,
        the keys in their order or sorted), otherwise the same structure, every
        number by `native_close` and every text by `native_text`.
    """
    if GLIBC:
        keys = not ordered
        return json.dumps(got, sort_keys=keys) == json.dumps(want, sort_keys=keys)
    if _number(got) and _number(want):
        return type(got) is type(want) and native_close(got, want)
    if isinstance(got, str) and isinstance(want, str):
        return native_text(got, want)
    if isinstance(got, list) and isinstance(want, list):
        return len(got) == len(want) and all(
            native_json(a, b, ordered) for a, b in zip(got, want, strict=True)
        )
    if isinstance(got, dict) and isinstance(want, dict):
        same = list(got) == list(want) if ordered else sorted(got) == sorted(want)
        return same and all(native_json(got[key], want[key], ordered) for key in got)
    return type(got) is type(want) and got == want
