"""The manifests of the task types of sbmlsim, `scripts/simrun_manifests.py`."""

import json
from pathlib import Path

import pytest

pytest.importorskip("simrun", reason="the manifests are written by simrun")

from scripts.simrun_manifests import (
    MANIFESTS,
    SPLIT_OPS,
    WHOLE_OPS,
    check,
    manifests,
    text_of,
    write,
)


def _committed() -> dict[str, dict]:
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(MANIFESTS.glob("sbmlsim.*.json"))
    }


def test_the_committed_manifests_are_current() -> None:
    """A manifest never falls behind the spec of its kind (#739).

    The settings of a manifest are the JSON Schema of the spec of its kind, so
    a field which is added, removed or renamed changes it.
    """
    assert check(MANIFESTS) == [], (
        "run `uv run python scripts/simrun_manifests.py` to write them again"
    )


def test_every_task_type_of_sbmlsim_has_a_manifest() -> None:
    """The task types of the entry points and the manifests are the same set."""
    from simrun.plugins import load_task_types

    import sbmlsim.simrun  # noqa: F401

    types = {name for name in load_task_types() if name.startswith("sbmlsim.")}
    assert types == set(_committed())
    assert len(types) == 13


def test_a_manifest_is_written_the_same_way_twice(tmp_path: Path) -> None:
    """The manifests are data: writing them again writes the same bytes."""
    written = write(tmp_path)

    assert {path.name for path in written} == {f"{name}.json" for name in _committed()}
    for path in written:
        assert path.read_text(encoding="utf-8") == (MANIFESTS / path.name).read_text(
            encoding="utf-8"
        )


@pytest.mark.parametrize("name", sorted(_committed()))
def test_the_carriers_of_a_manifest(name: str) -> None:
    """Serve first, then the commands of the run layer, then the python plugin."""
    manifest = _committed()[name]
    kind = name.split(".", 1)[1]
    by_kind = {i["kind"]: i for i in manifest["implementations"]}

    assert [i["kind"] for i in manifest["implementations"]] == [
        "serve",
        "command",
        "python",
    ]
    assert by_kind["serve"]["argv"] == ["python", "-m", "sbmlsim.run", "serve", kind]
    ops = SPLIT_OPS if manifest["splittable"] else WHOLE_OPS
    assert by_kind["serve"]["ops"] == list(ops)
    command = by_kind["command"]
    assert command["plan"] == [
        "python",
        "-m",
        "sbmlsim.run",
        "plan",
        kind,
        "{settings}",
    ]
    if manifest["splittable"]:
        assert command["count_units"] == {"setting": "units"}
        assert command["unit"][:5] == ["python", "-m", "sbmlsim.run", "unit", kind]
        assert "{index}" in command["unit"]
        assert command["merge"][:5] == ["python", "-m", "sbmlsim.run", "merge", kind]
    else:
        assert command["run"][:4] == ["python", "-m", "sbmlsim.run", kind]
        assert "--resume" in command["run"]


def test_the_settings_of_a_manifest_are_the_schema_of_its_kind() -> None:
    """A host validates the settings of a task against the manifest."""
    from sbmlsim.run import get_kind

    for name, manifest in _committed().items():
        kind = get_kind(name.split(".", 1)[1])
        assert manifest["settings"] == kind.spec.model_json_schema()
        assert manifest["format"] == "simrun.task-type/1"


def test_the_text_of_a_manifest_ends_with_a_newline() -> None:
    for name, manifest in manifests().items():
        assert text_of(manifest).endswith("}\n")
        assert (MANIFESTS / f"{name}.json").read_text(encoding="utf-8") == text_of(
            manifest
        )
