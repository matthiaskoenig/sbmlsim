"""The build of the assets the PEtab app is served with."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sbmlsim.petab_app.examples import EXAMPLES
from scripts.petab_app import (
    GENERATED,
    WEB_SOURCE,
    asset_names,
    check_assets,
    write_assets,
)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The assets written once into a directory of their own."""
    out = tmp_path_factory.mktemp("petab_app")
    write_assets(out)
    return out


def test_the_build_writes_every_asset_it_declares(built: Path) -> None:
    """Every name of `asset_names` is a file of the out, and nothing is missing."""
    for name in asset_names():
        assert (built / name).is_file(), name
    assert set(GENERATED) <= set(asset_names())


def test_the_host_carries_the_entry_points_the_app_calls(built: Path) -> None:
    """A release of sbmlsim-core which drops one fails here, not in the page."""
    host = (built / "host.js").read_text(encoding="utf-8")
    for name in ("openPetab", "createPool", "createCompiler", "createRuntime"):
        assert f"{name}:" in host, f"the inline host does not export {name}"


def test_every_example_is_written_with_its_files_and_its_reference(built: Path) -> None:
    """An example asset carries the problem's files and what the app shows of it."""
    for example in EXAMPLES:
        content = json.loads(
            (built / "examples" / f"{example.id}.json").read_text(encoding="utf-8")
        )
        assert content["id"] == example.id
        assert content["title"] == example.title
        assert content["reference"] == example.reference
        assert content["reference_kind"] == example.reference_kind
        files = content["files"]
        assert "problem.yaml" in files, example.id
        assert any(name.endswith(".xml") for name in files), example.id
        assert any(name.endswith(".tsv") for name in files), example.id
        assert all(isinstance(text, str) and text for text in files.values()), (
            example.id
        )


def test_the_index_of_the_examples_is_the_list_the_page_offers(built: Path) -> None:
    """The dropdown is filled from one small file, and the problems load when they are chosen."""
    index = json.loads((built / "examples" / "index.json").read_text(encoding="utf-8"))
    assert [entry["id"] for entry in index] == [example.id for example in EXAMPLES]
    for entry, example in zip(index, EXAMPLES, strict=True):
        assert entry["title"] == example.title
        assert entry["citation"] == example.citation
        assert entry["reference_kind"] == example.reference_kind
        assert "files" not in entry, "the index carries no problem, only the choices"


def test_the_wasm_of_the_runtime_is_written_whole(built: Path) -> None:
    """The three modules of the runtime are the bytes of the installed engine."""
    from sbmlsim.engine import import_core

    runtime = import_core().runtime_wasm()
    for key, name in (
        ("engine", "engine.wasm"),
        ("mathlib", "mathlib.wasm"),
        ("compiler", "compiler.wasm"),
    ):
        assert (built / name).read_bytes() == bytes(runtime[key]), name


def test_the_renderer_is_written_so_the_app_draws_the_figures_of_the_house(
    built: Path,
) -> None:
    """The figures of the app are drawn by the renderer of sbmlsim-core, as every other one."""
    from sbmlsim.engine import import_core

    assert (built / "plot.wasm").read_bytes() == bytes(import_core().plot_wasm())


def test_the_version_names_the_engine_and_the_digest_of_every_file(built: Path) -> None:
    """`VERSION.json` is what `--check` compares the files with."""
    from sbmlsim.engine import import_core

    version = json.loads((built / "VERSION.json").read_text(encoding="utf-8"))
    assert version["sbmlsim_core"] == import_core().__version__
    assert set(version["files"]) == set(asset_names())


def test_a_fresh_build_is_not_stale(built: Path) -> None:
    """`check_assets` reports nothing right after a write."""
    assert check_assets(built) == []


def test_a_truncated_asset_is_reported_as_stale(built: Path, tmp_path: Path) -> None:
    """A file which changed under the build is named by `--check`."""
    other = tmp_path / "copy"
    write_assets(other)
    (other / "host.js").write_text("", encoding="utf-8")
    assert any("host.js" in problem for problem in check_assets(other))


def test_a_missing_asset_is_reported(built: Path, tmp_path: Path) -> None:
    """A file which is gone is named too, so a half build is not taken for done."""
    other = tmp_path / "gone"
    write_assets(other)
    (other / "engine.wasm").unlink()
    assert any("engine.wasm" in problem for problem in check_assets(other))


def test_the_sources_of_the_app_are_copied_beside_the_generated_files(
    built: Path,
) -> None:
    """Every hand written file of the app is served, and none is left behind."""
    sources = sorted(path.name for path in WEB_SOURCE.iterdir() if path.is_file())
    for name in sources:
        assert (built / name).is_file(), name
        assert (built / name).read_text(encoding="utf-8") == (
            WEB_SOURCE / name
        ).read_text(encoding="utf-8")
    assert set(sources) <= set(asset_names())
