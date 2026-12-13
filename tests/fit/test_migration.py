"""The migration of the stored records of fits of an older version.

The record of `tests/data/migration` was written by sbmlsim 0.14 (see its
README); the readers of this version refuse it, `migrate` rewrites a copy of
it once, keeping its numbers, and the readers read the copy.
"""

import dataclasses
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim.fit.fisher import FisherInformation
from sbmlsim.fit.identifiability import IdentifiabilityResult, ProfileSettings
from sbmlsim.fit.options import (
    RUN_IN_PYTHON,
    SETTING_NAMES,
    CountWeightingType,
    FitSettings,
)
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
    with pytest.raises(
        ValueError, match=r"lacks \['optimizer_of', 'error_groups'\].*migrate"
    ):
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
    assert [path.name for path in migrated.unchanged] == ["parameters.json"]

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
    # `variable_step_size`, a setting of roadrunner, is left out
    assert "variable_step_size" in old["settings"]
    assert "variable_step_size" not in settings
    for key, value in old["settings"].items():
        if key not in ("absolute_tolerance", "variable_step_size"):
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
    # a fit without noise parameters estimated no error group
    assert result["error_groups"] == []
    assert loaded.error_groups == []
    adopted = AdoptedRecord.load(record)
    assert set(adopted.parameters) == set(result["units"])


def test_a_migration_which_runs_again_changes_nothing(record: Path) -> None:
    migrate(record)
    texts = {name: (record / name).read_text(encoding="utf-8") for name in REWRITTEN}
    again = migrate(record)
    assert again.changed == ()
    assert len(again.unchanged) == len(REWRITTEN) + 1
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


def test_a_result_with_noise_parameters_without_error_groups_is_refused(
    record: Path,
) -> None:
    """The observables of an error group of sbmlsim 0.74 and earlier cannot be inferred."""
    path = record / "optimization_result.json"
    result = _read(path)
    result["parameters"].append(
        {
            "pid": "sigma_s__A",
            "start_value": 0.1,
            "lower_bound": 1e-3,
            "upper_bound": 10.0,
            "unit": "dimensionless",
            "group": "A",
            "role": "s",
        }
    )
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with pytest.raises(MigrationError, match=r"\['sigma_s__A'\].*'error_groups'"):
        migrate(record)


def test_the_absolute_tolerance_of_a_number_is_one_of_every_kind() -> None:
    """The settings of sbmlsim 0.8.4 and earlier stored a number."""
    with pytest.raises(TypeError, match=r"0\.8\.4"):
        AbsoluteTolerance.from_dict(1e-8)  # ty: ignore[invalid-argument-type]


def test_the_command_migrates_and_refuses(
    record: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["migrate", str(record), "--dry-run"]) == 0
    assert "3 to rewrite, 1 current" in capsys.readouterr().out
    assert main(["migrate", str(record), "--count-weighting", "row"]) == 0
    out = capsys.readouterr().out
    assert "rewrote" in out and "3 rewritten" in out
    assert main(["migrate", str(record), "--count-weighting", "smallest"]) == 4
    assert "name the count weighting 'row'" in capsys.readouterr().err


#: the record of a fit of the engine core whose runs name their engine, see the README
ENGINE_RECORD = STORED.parent / "PK_20261125_173251__e3e47"


@pytest.fixture
def engine_record(tmp_path: Path) -> Path:
    """Get a copy of the stored record of a fit of the engine core."""
    copied = tmp_path / ENGINE_RECORD.name
    shutil.copytree(ENGINE_RECORD, copied)
    return copied


def test_the_engine_of_a_record_is_dropped(engine_record: Path) -> None:
    """The record has no field naming an engine after the migration, the rest is kept."""
    before = _read(engine_record / "optimization_result.json")
    assert {fit["optimizer_kwargs"]["engine"] for fit in before["fits"]} == {"core"}
    assert "engine_fit" in before["provenance"]["arguments"]
    assert "scan_timeout" in _read(engine_record / "identifiability.json")["settings"]

    migrate(engine_record)

    result = _read(engine_record / "optimization_result.json")
    for old, new in zip(before["fits"], result["fits"], strict=True):
        assert "engine" not in new["optimizer_kwargs"]
        kept = {k: v for k, v in old["optimizer_kwargs"].items() if k != "engine"}
        assert new["optimizer_kwargs"] == kept
        assert new["x"] == old["x"]
    arguments = result["provenance"]["arguments"]
    assert not {"engine", "engine_fit", "engine_profiles", "jit_optimization"} & set(
        arguments
    )
    assert result["settings"]["count_weighting"] == "smallest"
    assert result["optimizer_of"] == "engine"
    assert (
        "scan_timeout" not in _read(engine_record / "identifiability.json")["settings"]
    )
    assert OptimizationResult.from_json(engine_record / "optimization_result.json")
    assert AdoptedRecord.load(engine_record).parameters
    assert migrate(engine_record).changed == ()


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"fits": "roadrunner"}, "engine 'roadrunner', not on the engine core"),
        ({"engine": "copasi"}, "engine='copasi'"),
        ({"engine_fit": False}, "engine_fit=False"),
    ],
)
def test_a_record_of_another_engine_is_refused(
    engine_record: Path, change: dict[str, Any], refusal: str
) -> None:
    """An engine other than the engine core never fitted a record of this version."""
    path = engine_record / "optimization_result.json"
    data = _read(path)
    for name, value in change.items():
        if name == "fits":
            data["fits"][0]["optimizer_kwargs"]["engine"] = value
        else:
            data["provenance"]["arguments"][name] = value
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    with pytest.raises(MigrationError, match=re.escape(refusal)):
        migrate(engine_record)
    assert path.read_text(encoding="utf-8") == text


def test_the_level_of_roadrunner_of_a_provenance_is_dropped(record: Path) -> None:
    path = record / "optimization_result.json"
    data = _read(path)
    data["provenance"]["arguments"]["jit_optimization"] = "O2"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    migrate(record)
    assert "jit_optimization" not in _read(path)["provenance"]["arguments"]


def test_the_directory_of_the_repository_becomes_its_remote(record: Path) -> None:
    """sbmlsim 0.78 recorded the directory of the repository, a path of the machine."""
    path = record / "optimization_result.json"
    assert "root" in _read(path)["provenance"]["git"]
    with pytest.raises(MigrationError, match="no URL of a remote"):
        migrate(record, repository="/home/user/git/pkdb_models")
    migrate(record, repository="https://github.com/owner/pkdb_models")
    git = _read(path)["provenance"]["git"]
    assert "root" not in git
    assert git["repository"] == "https://github.com/owner/pkdb_models"
    assert FitProvenance.from_dict(_read(path)["provenance"]).git is not None


def test_the_start_of_a_fit_is_named_without_its_path(record: Path) -> None:
    """sbmlsim 0.79 recorded the start of a fit as it was given, often a path."""
    path = record / "optimization_result.json"
    data = _read(path)
    data["provenance"]["arguments"]["start"] = "/home/user/results/fit/PK_1"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    migrate(record)
    assert _read(path)["provenance"]["arguments"]["start"] == "PK_1"


def test_a_repository_without_a_given_remote_has_none(record: Path) -> None:
    migrate(record)
    git = _read(record / "optimization_result.json")["provenance"]["git"]
    assert git["repository"] is None and "root" not in git


def test_the_settings_refuse_the_variable_step_size() -> None:
    """`variable_step_size` set nothing in sbmlsim-core and is no setting any more."""
    with pytest.raises(TypeError, match="variable_step_size"):
        FitSettings(variable_step_size=True)  # ty: ignore[unknown-argument]
    stored = FitSettings().to_dict() | {"variable_step_size": True}
    with pytest.raises(
        ValueError, match=r"have no settings \['variable_step_size'\].*migrate"
    ):
        FitSettings.from_dict(stored)


def _repository_json() -> list[Path]:
    """Get the JSON files of `tests/data` and `examples`, not the inputs of the migration."""
    data = Path(__file__).parents[1] / "data"
    examples = Path(__file__).parents[2] / "examples"
    files = [*sorted(data.rglob("*.json")), *sorted(examples.rglob("*.json"))]
    inputs = data / "migration"
    return [f for f in files if not f.is_relative_to(inputs)]


def test_every_frozen_record_of_the_repository_is_current() -> None:
    """A dry run over the JSON files of `tests/data` and `examples` rewrites nothing.

    The inputs of the migration (`tests/data/migration`) are the one exception.
    """
    changed: list[Path] = []
    unchanged: list[Path] = []
    for file in _repository_json():
        result = migrate(file, dry_run=True)
        changed.extend(result.changed)
        unchanged.extend(result.unchanged)
    assert changed == []
    data = Path(__file__).parents[1] / "data"
    assert data / "sbmlsim_0_59" / "fit" / "optimization_result.json" in unchanged


def _nested_problems(value: Any, path: str) -> list[str]:
    """Get the records nested in a value which are not in the current schema."""
    from sbmlsim.fit.migration import _migrated, _same_json

    problems: list[str] = []
    if isinstance(value, dict):
        if path:
            migrated = _migrated(value, None)
            if migrated is not None:
                # the fixtures of the fits leave out the wall clock of a
                # profile likelihood, `scripts/fit_fixtures.py`
                kept = {
                    k: v for k, v in migrated.items() if k in value or k != "duration"
                }
                if not _same_json(kept, value):
                    problems.append(f"{path}: a record of an older schema")
        if {"residual", "weighting_points"} <= set(value):
            if "count_weighting" in value:
                if FitSettings.from_dict(value).to_dict() != value:
                    problems.append(f"{path}: settings not as `to_dict` writes them")
            elif set(value) != set(SETTING_NAMES) - {"count_weighting", "error_model"}:
                # the settings of a document `fitproblem/1.<minor>`,
                # `document_settings`, without `variable_step_size`, which
                # sbmlsim-core refuses
                problems.append(f"{path}: settings of a document of another schema")
        kwargs = value.get("optimizer_kwargs")
        if isinstance(kwargs, dict) and "engine" in kwargs:
            problems.append(f"{path}/optimizer_kwargs: names an engine")
        for key, item in value.items():
            problems.extend(_nested_problems(item, f"{path}/{key}"))
    elif isinstance(value, list):
        for k, item in enumerate(value):
            problems.extend(_nested_problems(item, f"{path}[{k}]"))
    return problems


def test_every_record_nested_in_a_file_of_the_repository_is_current() -> None:
    """The records inside other files, e.g. the fits of `tests/data/fit_fixtures`.

    Every nested record which the migration recognizes is in the current
    schema, every nested settings of a fit read as `FitSettings.to_dict`
    writes them (the settings of a document `fitproblem/1.<minor>` the fields of
    the contract), and no arguments of an optimizer name an engine.
    """
    problems = []
    for file in _repository_json():
        data = json.loads(file.read_text(encoding="utf-8"))
        problems.extend(f"{file}{p}" for p in _nested_problems(data, ""))
    assert problems == []


def test_a_posterior_of_an_older_version_gets_its_defaults(record: Path) -> None:
    """`posterior.json` without `method`, `n`, `sigma2`, `step` and `problems` reads."""
    from sbmlsim.fit.posterior import ParameterPosterior

    stored = {
        "opid": "PK",
        "sid": "PK",
        "objective": "least_squares",
        "pids": ["k"],
        "targets": ["k"],
        "values": [1.0],
        "units": ["1/hr"],
        "scales": ["LOG10"],
        "covariance": [[0.01]],
        "lower_bounds": [0.1],
        "upper_bounds": [10.0],
    }
    path = record / "posterior.json"
    path.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(KeyError):
        ParameterPosterior.from_dict(stored)
    assert path in migrate(record).changed
    posterior = ParameterPosterior.from_dict(_read(path))
    assert (posterior.method, posterior.n, posterior.sigma2, posterior.step) == (
        "laplace",
        0,
        1.0,
        0.0,
    )
    assert list(posterior.problems) == []
    assert posterior.covariance.tolist() == [[0.01]]
    assert path in migrate(record).unchanged


def test_the_runs_of_a_fit_are_migrated(engine_record: Path) -> None:
    """A run of `runs/`, a result of one fit, loses its engine and gets its settings."""
    result = _read(engine_record / "optimization_result.json")
    runs = engine_record / "runs"
    runs.mkdir()
    for k, fit in enumerate(result["fits"]):
        run = {**result, "fits": [fit]}
        assert "count_weighting" not in run["settings"]
        text = json.dumps(run, indent=2) + "\n"
        (runs / f"PK_run_{k}.json").write_text(text, encoding="utf-8")
    migrated = migrate(engine_record, count_weighting="row")
    for k in range(len(result["fits"])):
        path = runs / f"PK_run_{k}.json"
        assert path in migrated.changed
        run = _read(path)
        assert "engine" not in run["fits"][0]["optimizer_kwargs"]
        assert run["settings"]["count_weighting"] == "row"
        assert "variable_step_size" not in run["settings"]
        assert OptimizationResult.from_json(path).fits[0].x is not None


def test_the_migration_keeps_the_layout_of_a_file(record: Path) -> None:
    """The indentation, the characters which are not ASCII and the newline are kept."""
    path = record / "optimization_result.json"
    data = _read(path)
    data["sid"] = "PK_µ"
    path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")
    migrate(record)
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[1].startswith('    "') and not text.endswith("\n")
    assert '"PK_µ"' in text
    path.write_text(json.dumps(data) + "\n", encoding="ascii")
    migrate(record)
    text = path.read_text(encoding="utf-8")
    assert text.count("\n") == 1 and "\\u00b5" in text


def test_a_parameter_set_without_its_units_cost_and_provenance_is_migrated(
    record: Path,
) -> None:
    """`ParameterSet.from_dict` requires every field, the migration writes them."""
    from sbmlsim.fit.parameters import ParameterSet, ParameterSets

    path = record / "parameters.json"
    data = _read(path)
    for parameter_set in data["sets"]:
        for key in ("units", "cost", "provenance"):
            del parameter_set[key]
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"lacks \['units', 'cost', 'provenance'\]"):
        ParameterSet.from_dict(data["sets"][0])
    assert path in migrate(record).changed
    sets = ParameterSets.from_json(path)
    assert set(sets.sets[0].units.values()) <= {None}
    assert sets.sets[0].cost is None
    assert path in migrate(record).unchanged


def _compact_trajectories(record: Path, last: bool) -> tuple[Path, list[list[float]]]:
    """Write the result of the record with long trajectories, every one on a line.

    The layout of the records of pkdb_models with the trajectories of a
    differential evolution (sbmlsim 0.9): the file is indented by two spaces
    and every trajectory is one compact line, or, with `last`, the trajectories
    are the last field and one line.
    """
    path = record / "optimization_result.json"
    data = _read(path)
    rng = np.random.default_rng(1)
    trajectories = [
        [float(f"{c:.6g}") for c in rng.lognormal(7.0, 1.5, size=n)]
        for n in (400, 500, 600)
    ]
    data["trajectories"] = "TRAJECTORIES"
    if last:
        data["trajectories"] = data.pop("trajectories")
        compact = json.dumps(trajectories, separators=(",", ":"))
    else:
        rows = [json.dumps(t, separators=(",", ":")) for t in trajectories]
        compact = "[\n    " + ",\n    ".join(rows) + "\n  ]"
    text = json.dumps(data, indent=2).replace('"TRAJECTORIES"', compact) + "\n"
    path.write_text(text, encoding="utf-8")
    return path, trajectories


@pytest.mark.parametrize("last", [False, True])
def test_the_migration_keeps_the_text_of_the_fields_it_does_not_change(
    record: Path, last: bool
) -> None:
    """Compact trajectories stay compact, the file does not grow, a rerun is a no-op."""
    path, trajectories = _compact_trajectories(record, last)
    before = path.read_text(encoding="utf-8")
    original = _read(path)
    assert path in migrate(record).changed
    after = path.read_text(encoding="utf-8")
    # the trajectories keep their text and are written as they were
    lines = after.splitlines()
    for trajectory in trajectories:
        assert json.dumps(trajectory, separators=(",", ":")) in after
    assert len(after) < 1.1 * len(before)
    assert len(lines) < before.count("\n") + 200
    # the numbers are the ones of the record, the result reads
    migrated = _read(path)
    assert migrated["trajectories"] == trajectories
    assert migrated["fits"] == original["fits"]
    assert migrated["parameters"] == original["parameters"]
    assert OptimizationResult.from_json(path).trajectories == trajectories
    # the keys keep their order, the added ones follow them
    keys = list(json.loads(after))
    assert keys[: len(original)] == list(original)
    assert keys[-2:] == ["optimizer_of", "error_groups"]
    # the fields the migration wrote are indented as the file is
    assert '\n  "optimizer_of": "python"' in after
    assert '\n    "count_weighting": "smallest"' in after
    # a second migration changes nothing, byte for byte
    assert path in migrate(record).unchanged
    assert path.read_text(encoding="utf-8") == after


def test_a_compact_array_of_a_run_whose_engine_is_dropped_stays_compact(
    engine_record: Path,
) -> None:
    """The runs are rewritten element by element, a compact `x` keeps its text."""
    path = engine_record / "optimization_result.json"
    data = _read(path)
    compact = [json.dumps(fit["x"], separators=(",", ":")) for fit in data["fits"]]
    for k, fit in enumerate(data["fits"]):
        fit["x"] = f"X{k}"
    text = json.dumps(data, indent=2) + "\n"
    for k, row in enumerate(compact):
        text = text.replace(f'"X{k}"', row)
    path.write_text(text, encoding="utf-8")
    migrate(engine_record)
    after = path.read_text(encoding="utf-8")
    assert all(f'"x": {row},' in after for row in compact)
    assert '"engine": "core"' not in after
    assert [fit["x"] for fit in _read(path)["fits"]] == [json.loads(r) for r in compact]
    assert path in migrate(engine_record).unchanged


def test_a_changed_value_of_one_line_stays_on_one_line(engine_record: Path) -> None:
    """The optimizer arguments of a run on one line lose their engine on that line."""
    path = engine_record / "optimization_result.json"
    data = _read(path)
    compact = [
        json.dumps(fit["optimizer_kwargs"], separators=(",", ":"))
        for fit in data["fits"]
    ]
    for k, fit in enumerate(data["fits"]):
        fit["optimizer_kwargs"] = f"K{k}"
    text = json.dumps(data, indent=2) + "\n"
    for k, row in enumerate(compact):
        text = text.replace(f'"K{k}"', row)
    path.write_text(text, encoding="utf-8")
    migrate(engine_record)
    after = path.read_text(encoding="utf-8")
    for row in compact:
        kwargs = json.loads(row)
        del kwargs["engine"]
        assert (
            f'"optimizer_kwargs": {json.dumps(kwargs, separators=(",", ":"))}' in after
        )
    assert path in migrate(engine_record).unchanged


def test_an_object_with_a_key_twice_is_written_again_as_a_whole(record: Path) -> None:
    """The text of an object with a duplicate key is not spliced, the last key wins."""
    path = record / "optimization_result.json"
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    doubled = text.replace(
        '"settings": {', '"settings": {\n    "residual": "ignored",', 1
    )
    assert json.loads(doubled) == data
    path.write_text(doubled, encoding="utf-8")
    migrate(record)
    after = path.read_text(encoding="utf-8")
    assert '"ignored"' not in after
    assert _read(path)["settings"]["residual"] == data["settings"]["residual"]
    assert path in migrate(record).unchanged


def test_a_text_which_does_not_read_back_is_refused(
    record: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fault of the splice raises naming the file and writes nothing."""
    from sbmlsim.fit import migration

    before = {f.name: f.read_bytes() for f in record.glob("*.json")}
    for wrong in ('{"sid": "wrong"}', '{"sid": '):
        monkeypatch.setattr(migration, "_spliced", lambda *args, text=wrong: text)
        with pytest.raises(MigrationError, match=r"fisher\.json'.*does not read back"):
            migrate(record)
        assert {f.name: f.read_bytes() for f in record.glob("*.json")} == before


# ----------------------------------------------------------------------------
# a profile likelihood of a fit which did not converge (#946)
# ----------------------------------------------------------------------------
def _collapsed_record(path: Path) -> Path:
    """Write a profile likelihood as sbmlsim 0.74 wrote one above a better optimum.

    The profile of `p` found the cost -2 at `p = 2`, below the cost 1 of the fit
    by more than the threshold: sbmlsim 0.74 took the threshold from the lowest
    cost, so every profile crossed it at the fitted value, and classified the
    collapsed intervals as identifiable.
    """
    from sbmlsim.fit import ParameterSet
    from sbmlsim.fit.identifiability import ParameterProfile
    from sbmlsim.fit.objects import FitParameter

    p = np.array([0.5, 1.0, 2.0, 4.0])
    q = np.array([0.1, 1.0, 10.0])
    result = IdentifiabilityResult(
        opid="better",
        parameter_set=ParameterSet(sid="fit", values={"p": 1.0, "q": 1.0}),
        parameters=[
            FitParameter("p", 1.0, 0.01, 100.0, "1/min"),
            FitParameter("q", 1.0, 0.01, 100.0, "1/min"),
        ],
        settings=ProfileSettings(),
        fit_settings=FitSettings(),
        cost=1.0,
        profiles={
            "p": ParameterProfile(
                pid="p",
                values=p,
                costs=np.array([8.0, 1.0, -2.0, 12.0]),
                paths=np.column_stack([p, np.array([1.0, 1.0, 1.5, 2.0])]),
                converged=np.ones(4, dtype=bool),
                index_optimum=1,
            ),
            "q": ParameterProfile(
                pid="q",
                values=q,
                costs=np.array([9.0, 1.0, 9.0]),
                paths=np.column_stack([np.ones(3), q]),
                converged=np.ones(3, dtype=bool),
                index_optimum=1,
            ),
        },
    )
    data = result.to_dict()
    for profile in data["profiles"].values():
        profile.update(ci_lower=1.0, ci_upper=1.0, identifiability="identifiable")
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def test_a_profile_likelihood_of_a_fit_which_did_not_converge_is_migrated(
    tmp_path: Path,
) -> None:
    """The collapsed intervals of sbmlsim 0.74 become `not_converged`."""
    path = _collapsed_record(tmp_path / "identifiability.json")
    dry = migrate(path, dry_run=True)
    assert dry.changed == (path,)
    assert dry.not_converged == (path,)
    assert _read(path)["profiles"]["p"]["identifiability"] == "identifiable"
    result = migrate(path)
    assert result.changed == (path,)
    assert result.not_converged == (path,)
    for profile in _read(path)["profiles"].values():
        assert profile["identifiability"] == "not_converged"
        assert profile["ci_lower"] is None
        assert profile["ci_upper"] is None
        # the numbers of the profile are kept
        assert len(profile["costs"]) in (3, 4)
    again = migrate(path)
    assert again.changed == ()
    assert again.unchanged == (path,)
    # a record which did not converge is reported every time
    assert again.not_converged == (path,)


def test_the_command_reports_a_fit_which_did_not_converge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _collapsed_record(tmp_path / "identifiability.json")
    assert main(["migrate", str(path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"would rewrite {path}" in out
    assert f"did not converge: {path}" in out
