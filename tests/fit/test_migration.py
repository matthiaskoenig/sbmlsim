"""The migration of the stored records of fits of an older version.

The record of `tests/data/migration` was written by sbmlsim 0.14 (see its
README); the readers of this version refuse it, `migrate` rewrites a copy of
it once, keeping its numbers, and the readers read the copy.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from sbmlsim.fit.fisher import FisherInformation
from sbmlsim.fit.identifiability import IdentifiabilityResult, ProfileSettings
from sbmlsim.fit.options import RUN_IN_PYTHON, CountWeightingType, FitSettings
from sbmlsim.fit.provenance import FitProvenance
from sbmlsim.fit.records import AdoptedRecord, MigrationError, migrate
from sbmlsim.fit.result import OptimizationResult
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.run.cli import main

#: the record of sbmlsim 0.14, see the README of its directory
STORED = Path(__file__).parents[1] / "data" / "migration" / "PK_20261031_131420__650bf"

#: the files of the record which a migration rewrites
REWRITTEN = ("fisher.json", "identifiability.json", "optimization_result.json")


@pytest.fixture
def record(tmp_path: Path) -> Path:
    """Get a copy of the stored record, named by its fit id."""
    copied = tmp_path / STORED.name
    shutil.copytree(STORED, copied)
    return copied


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_readers_refuse_the_record_of_an_older_version(record: Path) -> None:
    """Every field an older version did not write is named, with the migration."""
    result = _read(record / "optimization_result.json")
    with pytest.raises(ValueError, match=r"lacks \['optimizer_of'\].*migrate"):
        OptimizationResult.from_json(record / "optimization_result.json")
    with pytest.raises(ValueError, match=r"'objective', 'count_weighting'.*migrate"):
        FitSettings.from_dict(result["settings"])
    with pytest.raises(KeyError, match="sources"):
        FitProvenance.from_dict(result["provenance"])
    with pytest.raises(ValueError, match=r"'jacobian_of'.*migrate"):
        FisherInformation.from_dict(_read(record / "fisher.json"))
    identifiability = _read(record / "identifiability.json")
    with pytest.raises(ValueError, match=r"lack \['timeout'\].*migrate"):
        ProfileSettings.from_dict(identifiability["settings"])
    with pytest.raises(ValueError):
        IdentifiabilityResult.from_dict(identifiability)
    with pytest.raises((KeyError, ValueError)):
        AdoptedRecord.load(record)


def test_the_migration_writes_every_field_and_keeps_the_numbers(record: Path) -> None:
    """The settings, the place of the optimizer and the decomposition are written."""
    before = {name: _read(record / name) for name in REWRITTEN}
    migrated = migrate(record)
    assert sorted(path.name for path in migrated.changed) == sorted(REWRITTEN)
    assert [path.name for path in migrated.unchanged] == []

    result = _read(record / "optimization_result.json")
    settings = result["settings"]
    assert settings["count_weighting"] == "smallest"
    assert settings["objective"] == "least_squares"
    assert list(settings) == list(FitSettings().to_dict())
    assert result["optimizer_of"] == RUN_IN_PYTHON
    assert result["provenance"]["fixed_values"] == {}
    # the numbers of the record are the ones it had
    old = before["optimization_result.json"]
    assert result["fits"] == old["fits"]
    assert result["parameters"] == old["parameters"]
    assert result["trajectories"] == old["trajectories"]
    for key, value in old["settings"].items():
        if key != "absolute_tolerance":
            assert settings[key] == value
    tolerance = settings["absolute_tolerance"]
    assert {k: tolerance[k] for k in old["settings"]["absolute_tolerance"]} == old[
        "settings"
    ]["absolute_tolerance"]

    fisher = _read(record / "fisher.json")
    assert fisher["matrix"] == before["fisher.json"]["matrix"]
    assert fisher["jacobian_of"] == "central_differences"
    assert fisher["objective"] == "least_squares"
    information = FisherInformation.from_dict(fisher)
    # the decomposition is the one the readers of sbmlsim 0.61 computed
    unmigrated = dataclasses.replace(information, inverse=None, spectrum=None)
    assert np.array_equal(information.standard_errors, unmigrated.standard_errors)

    profiles = IdentifiabilityResult.from_dict(_read(record / "identifiability.json"))
    assert profiles.profiles_of == RUN_IN_PYTHON
    assert profiles.incomplete == {}
    assert profiles.settings.timeout is None
    assert profiles.fit_settings.count_weighting is CountWeightingType.SMALLEST

    loaded = OptimizationResult.from_json(record / "optimization_result.json")
    assert loaded.optimizer_of == RUN_IN_PYTHON
    adopted = AdoptedRecord.load(record)
    assert set(adopted.parameters) == set(result["units"])


def test_a_migration_which_runs_again_changes_nothing(record: Path) -> None:
    migrate(record)
    texts = {name: (record / name).read_text(encoding="utf-8") for name in REWRITTEN}
    again = migrate(record)
    assert again.changed == ()
    assert len(again.unchanged) == len(REWRITTEN)
    for name, text in texts.items():
        assert (record / name).read_text(encoding="utf-8") == text


def test_a_dry_run_writes_nothing(record: Path) -> None:
    text = (record / "optimization_result.json").read_text(encoding="utf-8")
    result = migrate(record, dry_run=True)
    assert len(result.changed) == len(REWRITTEN)
    assert (record / "optimization_result.json").read_text(encoding="utf-8") == text


def test_the_count_weighting_of_a_record_without_one_is_given(record: Path) -> None:
    """A fit which weighted every row with its count, e.g. machine_perfusion."""
    migrate(record, count_weighting="row")
    result = OptimizationResult.from_json(record / "optimization_result.json")
    assert result.settings is not None
    assert result.settings.count_weighting is CountWeightingType.ROW
    # a record which names its rule is refused another one, and nothing is written
    text = (record / "optimization_result.json").read_text(encoding="utf-8")
    with pytest.raises(MigrationError, match="name the count weighting 'row'"):
        migrate(record, count_weighting=CountWeightingType.SMALLEST)
    assert (record / "optimization_result.json").read_text(encoding="utf-8") == text


def test_a_record_which_cannot_be_migrated_is_refused(record: Path) -> None:
    """Nothing is written when one file cannot be migrated."""
    path = record / "optimization_result.json"
    result = _read(path)
    del result["settings"]["parameter_scale"]
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    fisher = (record / "fisher.json").read_text(encoding="utf-8")
    with pytest.raises(MigrationError, match=r"lack \['parameter_scale'\]"):
        migrate(record)
    assert (record / "fisher.json").read_text(encoding="utf-8") == fisher

    identifiability = record / "identifiability.json"
    data = _read(identifiability)
    data["settings"]["scan_timeout"] = 60.0
    identifiability.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(MigrationError, match=r"scan_timeout 60\.0"):
        migrate(identifiability)

    with pytest.raises(FileNotFoundError):
        migrate(record / "missing")


def test_the_absolute_tolerance_of_a_number_is_one_of_every_kind() -> None:
    """The settings of sbmlsim 0.8.4 and earlier stored a number."""
    with pytest.raises(TypeError, match=r"0\.8\.4"):
        AbsoluteTolerance.from_dict(1e-8)  # ty: ignore[invalid-argument-type]


def test_the_command_migrates_and_refuses(
    record: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["migrate", str(record), "--dry-run"]) == 0
    assert "3 to rewrite, 0 current" in capsys.readouterr().out
    assert main(["migrate", str(record), "--count-weighting", "row"]) == 0
    out = capsys.readouterr().out
    assert "rewrote" in out and "3 rewritten" in out
    assert main(["migrate", str(record), "--count-weighting", "smallest"]) == 4
    assert "name the count weighting 'row'" in capsys.readouterr().err
