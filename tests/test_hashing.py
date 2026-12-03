"""The hashes which are persisted and compared across runs never change.

The values were computed with the serialization of every site before it
moved to `sbmlsim.hashing`: a changed value invalidates the runs, scans and
records written before.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sbmlsim.fit.provenance import file_checksums
from sbmlsim.hashing import (
    canonical_json_sha256,
    file_sha256,
    sbml_content_sha256,
    without_history_dates,
)
from sbmlsim.project import same_sbml
from sbmlsim.run.context import spec_hash
from sbmlsim.run.kinds import SplitSpec
from sbmlsim.run.scan_kinds import _digest


class _Spec(SplitSpec):
    name: str
    values: list[float]
    path: Path | None = None


#: a record with a numpy array, numpy scalars, a text which is not ASCII,
#: `None` and keys out of order
RECORD = {
    "b": np.arange(3),
    "a": [np.float64(0.1), "µ", None],
    "c": {"z": 1, "y": np.int64(2)},
}


def test_spec_hash() -> None:
    """The hash of a spec, and without an excluded field.

    A path is written with the separator of the platform, so the hash of a
    spec with a path differs between windows and POSIX; the pinned values have
    none or exclude it.
    """
    spec = _Spec(name="Dose µg", values=[1.0, 0.5, float("inf")], units=4)
    assert spec_hash(spec) == (
        "3048932043f72d3b3a6ef46bf396630daef6851c2025b19c683039be55c97f38"
    )
    with_path = _Spec(
        name="Dose µg", values=[1.0, 0.5, float("inf")], path=Path("a/b"), units=4
    )
    assert spec_hash(with_path, exclude={"path"}) == (
        "4953979633bd8feaf08d50557768e1fb309b294514662384b5aa6d593efc3f8f"
    )


def test_digest_of_a_scan_record() -> None:
    """The digest of the record of a scan, whose numpy values are lists."""
    assert _digest(RECORD) == (
        "15fafe92d598eb4491307dbace6b3c7303a01a3055193f4ed2953b52cc59a0de"
    )


def test_canonical_json_sha256() -> None:
    """Sorted keys, no whitespace, ASCII escapes and `NaN` as written by json."""
    assert canonical_json_sha256({"b": [1, float("nan")], "a": "µ"}) == (
        "570ef2ebb49bfceb5cfd077e1dc1836489adcba169658ba7d4e03e76fde37e02"
    )


def test_file_sha256(tmp_path: Path) -> None:
    """The sha256 of the bytes of a file, also as a checksum of a provenance."""
    path = tmp_path / "model.xml"
    path.write_bytes(b"<sbml>\r\n\xc2\xb5</sbml>\n")
    digest = "e656baeefb9b3007691b3f5899d8a09eb41870164fba5d15df503de964db701e"
    assert file_sha256(path) == digest
    assert file_checksums([path], root=tmp_path) == {"model.xml": digest}


def _history(date: str, pretty: bool) -> str:
    """Write a model history of a date, indented or on one line."""
    nl, ind = ("\n", "  ") if pretty else ("", "")
    return (
        f'<annotation>{nl}{ind}<rdf:RDF xmlns:rdf="r" xmlns:dcterms="d">{nl}'
        f'{ind}<dcterms:created rdf:parseType="Resource">{nl}{ind}{ind}'
        f"<dcterms:W3CDTF>{date}</dcterms:W3CDTF>{nl}{ind}</dcterms:created>{nl}"
        f'{ind}<dcterms:modified rdf:parseType="Resource">{nl}{ind}{ind}'
        f"<dcterms:W3CDTF>{date}</dcterms:W3CDTF>{nl}{ind}</dcterms:modified>{nl}"
        f"{ind}</rdf:RDF>{nl}</annotation>"
    )


def _model(date: str, pretty: bool, value: str = "1.0") -> str:
    """Write an SBML of a history and a parameter, in a layout."""
    nl = "\n" if pretty else ""
    return (
        f'<sbml><model id="m">{nl}{_history(date, pretty)}{nl}'
        f'<parameter id="p" value="{value}"/>{nl}</model></sbml>'
    )


def test_the_content_hash_ignores_the_dates_whatever_the_layout() -> None:
    """Dates never matter, a layout is one key, a content change is another."""
    keys = {}
    for pretty in (False, True):
        a = sbml_content_sha256(_model("2026-12-01T10:00:00Z", pretty))
        b = sbml_content_sha256(_model("2026-12-02T11:30:00Z", pretty))
        assert a == b
        assert sbml_content_sha256(_model("2026-12-01T10:00:00Z", pretty, "2.0")) != a
        keys[pretty] = a
    assert len(set(keys.values())) == 2


def test_same_sbml_ignores_the_dates_whatever_the_layout() -> None:
    """Two texts of one layout which differ in dates are the same SBML."""
    for pretty in (False, True):
        assert same_sbml(
            _model("2026-12-01T10:00:00Z", pretty),
            _model("2027-01-01T00:00:00Z", pretty),
        )
        assert not same_sbml(
            _model("2026-12-01T10:00:00Z", pretty),
            _model("2026-12-01T10:00:00Z", pretty, "2"),
        )


def test_an_sbml_without_a_history_passes_through() -> None:
    """A text without the elements of a history is returned as it is."""
    text = (
        '<sbml>\n <model id="m">\n  <parameter id="p" value="1"/>\n </model>\n</sbml>\n'
    )
    assert without_history_dates(text) == text
