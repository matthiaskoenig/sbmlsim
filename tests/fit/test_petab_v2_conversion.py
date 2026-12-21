"""Converting v1 tables with the native PEtab reader and writer."""

import math
from pathlib import Path

import pytest
import yaml
from sbmlsim_core.petab import read_table

from sbmlsim.fit.petab_v2.conversion import convert_simulations, convert_v1
from tests.fit.petab_v1 import write_v1_problem


def test_conditions_and_reference_simulations(tmp_path: Path) -> None:
    source = tmp_path / "v1"
    output = tmp_path / "v2"
    manifest = write_v1_problem(source)
    (source / "_conditions.tsv").write_text(
        "conditionId\tA\tk\nsteady\t1\t0.4\nc0\tNaN\t0.1\n", encoding="utf-8"
    )
    for table in ("measurements", "simulations"):
        path = source / f"_{table}.tsv"
        rows = path.read_text(encoding="utf-8").splitlines()
        path.write_text(
            rows[0]
            + "\tpreequilibrationConditionId\n"
            + "".join(row + "\tsteady\n" for row in rows[1:]),
            encoding="utf-8",
        )
    files = [source / "_simulations.tsv"]
    result = convert_v1(manifest, output, files)
    assert result == output / "simulations.tsv"
    periods = read_table(
        "experiments.tsv", (output / "experiments.tsv").read_text(encoding="utf-8")
    )
    assert [(r["time"], r["conditionId"]) for r in periods] == [
        ("-inf", "steady"),
        ("0", "c0"),
    ]
    rows = read_table(
        "conditions.tsv", (output / "conditions.tsv").read_text(encoding="utf-8")
    )
    assert [(r["conditionId"], r["targetId"]) for r in rows] == [
        ("steady", "A"),
        ("steady", "k"),
        ("c0", "k"),
    ]
    experiments = convert_simulations(manifest, files)["experimentId"].tolist()
    assert experiments == [periods[0]["experimentId"]] * 2
    for path in (result, output / "measurements.tsv"):
        assert [
            r["experimentId"]
            for r in read_table(path.name, path.read_text(encoding="utf-8"))
        ] == experiments


def test_log10_noise_and_prior(tmp_path: Path) -> None:
    source = tmp_path / "v1"
    output = tmp_path / "v2"
    manifest = write_v1_problem(source)
    (source / "_observables.tsv").write_text(
        "observableId\tobservableFormula\tnoiseFormula\tobservableTransformation\n"
        "obs_a\tA\t0.5\tlog10\n",
        encoding="utf-8",
    )
    (source / "_parameters.tsv").write_text(
        "parameterId\tparameterScale\tlowerBound\tupperBound\tnominalValue\testimate\tobjectivePriorType\tobjectivePriorParameters\n"
        "k\tlog10\t0.01\t1\t0.1\t1\tparameterScaleNormal\t-1;2\n",
        encoding="utf-8",
    )
    assert convert_v1(manifest, output) is None
    (observable,) = read_table(
        "observables.tsv", (output / "observables.tsv").read_text(encoding="utf-8")
    )
    assert observable["noiseDistribution"] == "log-normal"
    assert observable["noiseFormula"] == "log(10) * (0.5)"
    (parameter,) = read_table(
        "parameters.tsv", (output / "parameters.tsv").read_text(encoding="utf-8")
    )
    assert parameter["priorDistribution"] == "log-normal"
    assert list(map(float, parameter["priorParameters"].split(";"))) == pytest.approx(
        [-math.log(10), 2 * math.log(10)]
    )


@pytest.mark.parametrize("unsupported", ["models", "extensions", "transformation"])
def test_unsupported_v1_input_leaves_no_output(
    tmp_path: Path, unsupported: str
) -> None:
    source = tmp_path / "v1"
    output = tmp_path / "v2"
    manifest = write_v1_problem(source)
    config = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    if unsupported == "models":
        config["problems"][0]["sbml_files"].append("another.xml")
    elif unsupported == "extensions":
        config["extensions"] = {"unknown": {}}
    else:
        (source / "_observables.tsv").write_text(
            "observableId\tobservableFormula\tnoiseFormula\tobservableTransformation\n"
            "obs_a\tA\t0.5\tunknown\n",
            encoding="utf-8",
        )
    manifest.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match=r"single SBML|Unsupported"):
        convert_v1(manifest, output)
    assert not output.exists()
