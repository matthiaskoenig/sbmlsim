"""Tests of the reader on a small problem: its observables and experiments.

The problem is the model of Lotka and Volterra of `tests/data/models` with
tables which are written here, so that a test controls every row.
"""

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from sbmlsim.fit import FitSettings
from sbmlsim.fit.options import ParameterScaleType
from sbmlsim.fit.petab_v2.extension import EXTENSION_VERSION
from sbmlsim.fit.petab_v2.reader import PetabReader

MODEL_PATH = Path(__file__).parent.parent / "data" / "models" / "lotka_volterra.xml"

SETTINGS = FitSettings(
    parameter_scale=ParameterScaleType.LINEAR,
    variable_step_size=False,
    absolute_tolerance=1e-12,
    relative_tolerance=1e-12,
)

#: the species at the times 1 to 10, simulated with the model
PREY = [0.1996, 0.4843, 1.6064, 5.4941, 3.0782, 0.1952, 0.2965, 0.9041, 3.1091, 8.8516]


def write_problem(
    directory: Path,
    observables: dict[str, str],
    experiments: dict[str, str | None],
    conditions: Sequence[tuple[str, str, str]] = (),
    measured: Mapping[str, Sequence[str]] | None = None,
    noise_parameters: Callable[[str, int], str] | None = None,
) -> Path:
    """Write a PEtab problem of the model with the observables and experiments.

    Every observable is measured in the experiments of `measured`, in every
    experiment by default, at the times `1` to `10`, with the values of
    `prey`. With `noise_parameters` the noise formula of the observables is
    the placeholder `sd`, and the function gives the noise parameter of the
    measurement of an experiment at the index of its time.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "lv.xml").write_bytes(MODEL_PATH.read_bytes())

    def table(name: str, rows: list[dict[str, Any]]) -> None:
        pd.DataFrame(rows).to_csv(directory / f"{name}.tsv", sep="\t", index=False)

    table(
        "observables",
        [
            {
                "observableId": sid,
                "observableFormula": formula,
                "noiseFormula": 0.05 if noise_parameters is None else "sd",
                "noisePlaceholders": "" if noise_parameters is None else "sd",
                "noiseDistribution": "normal",
            }
            for sid, formula in observables.items()
        ],
    )
    table(
        "measurements",
        [
            {
                "observableId": sid,
                "experimentId": experiment_id,
                "measurement": value,
                "time": float(k + 1),
                "noiseParameters": ""
                if noise_parameters is None
                else noise_parameters(experiment_id, k),
            }
            for sid in observables
            for experiment_id in (measured[sid] if measured else experiments)
            for k, value in enumerate(PREY)
        ],
    )
    table(
        "experiments",
        [
            {"experimentId": sid, "time": 0.0, "conditionId": condition or ""}
            for sid, condition in experiments.items()
        ],
    )
    table(
        "parameters",
        [
            {
                "parameterId": sid,
                "lowerBound": 0.0,
                "upperBound": 15.0,
                "nominalValue": value,
                "estimate": True,
            }
            for sid, value in [("alpha", 1.3), ("beta", 0.9)]
        ],
    )
    config: dict[str, Any] = {
        "format_version": "2.0.0",
        "model_files": {"lv": {"location": "lv.xml", "language": "sbml"}},
        "measurement_files": ["measurements.tsv"],
        "observable_files": ["observables.tsv"],
        "experiment_files": ["experiments.tsv"],
        "parameter_files": ["parameters.tsv"],
    }
    if conditions:
        table(
            "conditions",
            [
                {"conditionId": condition, "targetId": target, "targetValue": value}
                for condition, target, value in conditions
            ],
        )
        config["condition_files"] = ["conditions.tsv"]
    path = directory / "problem.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def test_an_observable_measured_in_several_experiments(tmp_path: Path) -> None:
    """One fit mapping per observable and experiment, named after both."""
    path = write_problem(
        tmp_path,
        observables={"prey_o": "prey", "predator_o": "predator"},
        experiments={"e1": "cond1", "e2": "cond2"},
        conditions=[("cond1", "delta", "1.8"), ("cond2", "delta", "3.6")],
    )
    reader = PetabReader.from_yaml(path)
    problem = reader.to_optimization_problem()
    assert [c.sid for c in problem.mapping_collections] == ["e1", "e2"]
    assert problem.mapping_collections[0].mappings == ["prey_o_e1", "predator_o_e1"]
    assert problem.mapping_collections[1].mappings == ["prey_o_e2", "predator_o_e2"]
    assert reader.observable_id("prey_o_e2") == "prey_o"
    with pytest.raises(ValueError, match="no fit mapping 'prey_o'"):
        reader.observable_id("prey_o")

    problem.initialize(SETTINGS)
    assert problem.simulation_keys == ["e1", "e1", "e2", "e2"]
    for k in problem.indices():
        assert len(problem.y_references[k]) == 10
    x = np.asarray(problem.x0, dtype=float)
    predictions = problem.predictions(x, indices=problem.indices())
    # the experiments differ in their condition
    assert not np.allclose(predictions[0], predictions[2])
    assert len(problem.noise_models) == 4
    assert all(noise is not None for noise in problem.noise_models)


def test_an_observable_measured_in_one_experiment_keeps_its_id(
    tmp_path: Path,
) -> None:
    """A problem with one experiment per observable reads as before."""
    path = write_problem(
        tmp_path,
        observables={"prey_o": "prey", "predator_o": "predator"},
        experiments={"e1": None},
    )
    problem = PetabReader.from_yaml(path).to_optimization_problem()
    assert problem.mapping_collections[0].mappings == ["prey_o", "predator_o"]


def test_a_mapping_named_like_an_observable(tmp_path: Path) -> None:
    """The key of a mapping is not the id of another observable."""
    path = write_problem(
        tmp_path,
        observables={"prey_o": "prey", "prey_o_e1": "predator"},
        experiments={"e1": None, "e2": None},
    )
    with pytest.raises(ValueError, match="'prey_o_e1', which is the id of another"):
        PetabReader.from_yaml(path)


def _add_sbmlsim_block(path: Path, parameters: dict[str, dict[str, Any]]) -> None:
    """Add a block of the `sbmlsim` extension with the info of the parameters."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["extensions"] = {
        "sbmlsim": {
            "version": EXTENSION_VERSION,
            "required": True,
            "parameters": parameters,
        }
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def test_the_scale_of_a_parameter_of_the_extension(tmp_path: Path) -> None:
    """The `sbmlsim` block carries the scale of a parameter by its name."""
    path = write_problem(
        tmp_path,
        observables={"prey_o": "prey", "predator_o": "predator"},
        experiments={"e1": None},
    )
    _add_sbmlsim_block(path, {"alpha": {"scale": "LOG"}, "beta": {"unit": None}})
    by_id = {p.pid: p for p in PetabReader.from_yaml(path).fit_parameters()}
    assert by_id["alpha"].scale is ParameterScaleType.LOG
    # a parameter without a scale whose lower bound is not positive is searched
    # on the linear scale
    assert by_id["beta"].scale is ParameterScaleType.LINEAR
    # a parameter without a scale has the scale of the settings
    parameters = pd.read_csv(path.parent / "parameters.tsv", sep="\t")
    parameters.loc[parameters["parameterId"] == "beta", "lowerBound"] = 0.1
    parameters.to_csv(path.parent / "parameters.tsv", sep="\t", index=False)
    by_id = {p.pid: p for p in PetabReader.from_yaml(path).fit_parameters()}
    assert by_id["beta"].scale is None


def test_a_scale_of_the_extension_which_is_not_one(tmp_path: Path) -> None:
    """The error names the parameter and the scales."""
    path = write_problem(
        tmp_path,
        observables={"prey_o": "prey"},
        experiments={"e1": None},
    )
    _add_sbmlsim_block(path, {"alpha": {"scale": "lin"}})
    with pytest.raises(ValueError, match=r"'alpha'.*'lin'.*\['LINEAR', 'LOG', 'LOG10'"):
        PetabReader.from_yaml(path).fit_parameters()


def test_the_math_of_an_observable_is_translated(tmp_path: Path) -> None:
    """`log` of PEtab is the natural logarithm, `log` of SBML the decadic one."""
    path = write_problem(
        tmp_path,
        observables={
            "log_prey": "log(prey)",
            "log10_prey": "log10(prey)",
            "square": "prey^2",
            "prey_o": "prey",
        },
        experiments={"e1": None},
    )
    reader = PetabReader.from_yaml(path)
    reader.derived_dir = tmp_path / "derived"
    problem = reader.to_optimization_problem()
    problem.initialize(SETTINGS)
    predictions = problem.predictions(np.asarray(problem.x0, dtype=float))
    keys = problem.mapping_keys
    prey = predictions[keys.index("prey_o")]
    np.testing.assert_allclose(predictions[keys.index("log_prey")], np.log(prey))
    np.testing.assert_allclose(predictions[keys.index("log10_prey")], np.log10(prey))
    np.testing.assert_allclose(predictions[keys.index("square")], prey**2)


def test_derived_keys_do_not_collide(tmp_path: Path) -> None:
    """Two observables in two experiments which give one key are refused."""
    path = write_problem(
        tmp_path,
        observables={"a": "prey", "a_b": "predator"},
        experiments={"b_c": None, "x": None, "c": None, "y": None},
        measured={"a": ["b_c", "x"], "a_b": ["c", "y"]},
    )
    with pytest.raises(ValueError, match=r"'a_b_c'.*\('a', 'b_c'\).*\('a_b', 'c'\)"):
        PetabReader.from_yaml(path)


def test_the_noise_model_of_a_key_which_is_no_mapping(tmp_path: Path) -> None:
    """The observable of a multi-experiment problem is not a fit mapping."""
    path = write_problem(
        tmp_path,
        observables={"prey_o": "prey"},
        experiments={"e1": None, "e2": None},
    )
    reader = PetabReader.from_yaml(path)
    with pytest.raises(ValueError, match="no fit mapping 'prey_o'"):
        reader.noise_model("prey_o")
    with pytest.raises(ValueError, match="no fit mapping 'nothing'"):
        reader.noise_model("nothing")


def test_the_noise_parameters_follow_the_experiment(tmp_path: Path) -> None:
    """The placeholder values of a fit mapping are the ones of its experiment."""
    path = write_problem(
        tmp_path,
        observables={"prey_o": "prey"},
        experiments={"e1": None, "e2": None},
        noise_parameters=lambda experiment_id, k: str(
            (0.1 if experiment_id == "e1" else 0.2) + 0.01 * k
        ),
    )
    reader = PetabReader.from_yaml(path)
    for key, offset in [("prey_o_e1", 0.1), ("prey_o_e2", 0.2)]:
        noise = reader.noise_model(key)
        assert noise.placeholders == ("sd",)
        values = np.array(noise.placeholder_values, dtype=float)
        np.testing.assert_allclose(values, [[offset + 0.01 * k] for k in range(10)])


def test_a_formula_observable_is_an_observable_model(tmp_path: Path) -> None:
    """A formula is evaluated on the simulation, the model is not rewritten."""
    path = write_problem(
        tmp_path,
        observables={"total": "prey + predator", "prey_o": "prey"},
        experiments={"e1": None},
    )
    reader = PetabReader.from_yaml(path)
    assert reader.model_source().name == "lv.xml"
    problem = reader.to_optimization_problem()
    problem.initialize(SETTINGS)
    total = problem.observable_models[problem.mapping_keys.index("total")]
    assert total is not None
    assert total.symbols == ("predator", "prey")
    assert problem.observable_models[problem.mapping_keys.index("prey_o")] is None
    assert problem.yid_observable[problem.mapping_keys.index("total")] == "total"


def _with_observable_parameters(
    directory: Path, placeholders: str, values: Callable[[int], str]
) -> None:
    """Give the observables placeholders and the measurements their values."""
    observables = pd.read_csv(directory / "observables.tsv", sep="\t")
    observables["observablePlaceholders"] = placeholders
    observables.to_csv(directory / "observables.tsv", sep="\t", index=False)
    measurements = pd.read_csv(directory / "measurements.tsv", sep="\t")
    measurements["observableParameters"] = [values(k) for k in range(len(measurements))]
    measurements.to_csv(directory / "measurements.tsv", sep="\t", index=False)


def test_the_placeholders_of_an_observable_per_measurement(tmp_path: Path) -> None:
    """Every measurement has its own values of the placeholders (case 0006).

    A value is a number or a parameter, here `alpha`, which the fit estimates.
    """
    reference = PetabReader.from_yaml(
        write_problem(tmp_path / "reference", {"prey_o": "prey"}, {"e1": None})
    ).to_optimization_problem()
    reference.initialize(SETTINGS)

    path = write_problem(
        tmp_path / "placeholders",
        observables={"prey_o": "scale_prey * prey + offset_prey"},
        experiments={"e1": None},
    )
    _with_observable_parameters(
        tmp_path / "placeholders",
        "scale_prey;offset_prey",
        lambda k: f"{2.0 if k < 5 else 3.0};{'alpha' if k % 2 else 0.5}",
    )
    problem = PetabReader.from_yaml(path).to_optimization_problem()
    problem.initialize(SETTINGS)

    x = np.asarray(problem.x0, dtype=float)
    alpha = x[problem.pids.index("alpha")]
    prey = reference.predictions(x)[0]
    k = np.arange(prey.size)
    expected = np.where(k < 5, 2.0, 3.0) * prey + np.where(k % 2, alpha, 0.5)
    np.testing.assert_allclose(problem.predictions(x)[0], expected, rtol=1e-8)


def test_the_model_source(tmp_path: Path) -> None:
    """The model of the fit is the model of the problem."""
    path = write_problem(
        tmp_path / "entities",
        observables={"prey_o": "prey"},
        experiments={"e1": None},
    )
    reader = PetabReader.from_yaml(path)
    assert reader.model_source() == reader.model_source("lv")
    assert reader.model_source().name == "lv.xml"
    with pytest.raises(ValueError, match="no model 'other'"):
        reader.model_source("other")


def _with_priors(directory: Path) -> Path:
    """Write a problem whose `alpha` has a prior and `sigma` is estimated."""
    path = write_problem(directory, {"prey_o": "prey"}, {"e1": None})
    table = directory / "parameters.tsv"
    parameters = pd.read_csv(table, sep="\t")
    # sigma is estimated but is no entity of the model
    sigma = parameters.iloc[[0]].copy()
    sigma["parameterId"] = "sigma"
    parameters = pd.concat([parameters, sigma], ignore_index=True)
    parameters["priorDistribution"] = ["normal", "", "normal"]
    parameters["priorParameters"] = ["1.0;0.5", "", "1.0;0.5"]
    parameters.to_csv(table, sep="\t", index=False)
    return path


def test_the_prior_of_a_parameter_is_kept(tmp_path: Path) -> None:
    """The prior of a parameter of the fit is the prior of its `FitParameter`."""
    from sbmlsim.fit.objects import Prior, PriorDistribution

    fit_parameters = PetabReader.from_yaml(
        _with_priors(tmp_path / "problem")
    ).fit_parameters()
    by_id = {p.pid: p for p in fit_parameters}
    assert by_id["alpha"].prior == Prior(PriorDistribution.NORMAL, (1.0, 0.5))
    assert by_id["beta"].prior is None
    # a parameter which is not an entity of the model is one of the model the
    # fit simulates, see `PetabReader.models`
    assert by_id["sigma"].prior == Prior(PriorDistribution.NORMAL, (1.0, 0.5))


def test_the_log_prior_of_a_problem(tmp_path: Path) -> None:
    """The log prior of every parameter of the fit, uniform without a prior."""
    from sbmlsim.fit.objects import Prior, PriorDistribution
    from sbmlsim.fit.petab_v2.likelihood import (
        log_likelihood,
        log_prior,
        nominal_parameters,
        unnorm_log_posterior,
    )

    problem = PetabReader.from_yaml(
        _with_priors(tmp_path / "problem")
    ).to_optimization_problem()
    problem.initialize(SETTINGS)
    nominal = nominal_parameters(problem)
    priors = log_prior(problem)
    assert priors["alpha"] == pytest.approx(
        Prior(PriorDistribution.NORMAL, (1.0, 0.5)).log_density(1.3, 0.0, 15.0)
    )
    assert priors["beta"] == pytest.approx(-np.log(15.0))
    assert unnorm_log_posterior(problem, nominal) == pytest.approx(
        log_likelihood(problem, nominal) + sum(priors.values())
    )


def _read_with_base_path(tmp_path: Path, base_path: str) -> PetabReader:
    """Read the problem with `petab` and give its configuration `base_path`."""
    from petab.v2 import Problem as PetabProblem
    from pydantic import AnyUrl

    path = write_problem(
        tmp_path, observables={"prey_o": "prey"}, experiments={"e1": None}
    )
    petab_problem = PetabProblem.from_yaml(path)
    # the URL `petab` makes of a location which is not a path of this machine
    petab_problem.config.base_path = AnyUrl(base_path)
    return PetabReader(petab_problem)


def test_the_base_path_of_the_configuration_as_a_file_url(tmp_path: Path) -> None:
    """`petab` keeps a `file` URL as a URL, the reader reads the directory of it."""
    reader = _read_with_base_path(tmp_path, tmp_path.as_uri())
    assert reader.base_path == tmp_path
    assert reader.to_optimization_problem().mapping_collections


def test_the_base_path_of_the_configuration_with_a_drive() -> None:
    """`petab` parses a path of windows as a URL whose scheme is the drive."""
    from petab.v2.core import ProblemConfig
    from pydantic import AnyUrl

    from sbmlsim.fit.petab_v2.reader import _local_path

    config = ProblemConfig(base_path="C:\\Users\\runner\\problem")
    assert isinstance(config.base_path, AnyUrl)
    assert _local_path(config.base_path) == Path("c:\\Users\\runner\\problem")


def test_the_base_path_of_the_configuration_on_a_server(tmp_path: Path) -> None:
    """The files of a problem are read from a directory, not from a server."""
    with pytest.raises(ValueError, match=re.escape("'https://example.org/problem'")):
        _read_with_base_path(tmp_path, "https://example.org/problem")


def test_a_noise_parameter_set_by_a_condition(tmp_path: Path) -> None:
    """The noise reads the value the condition of its experiment gives a parameter.

    `sigma` is a parameter of the parameter table, i.e. of the model, which the
    condition of `e2` sets to `0.25`; the noise of `e1` is its nominal `0.5`.
    """
    from sbmlsim.fit.petab_v2.likelihood import log_density, log_likelihood

    directory = tmp_path / "problem"
    path = write_problem(
        directory,
        observables={"prey_o": "prey"},
        experiments={"e1": None, "e2": "c2"},
        conditions=[("c2", "sigma", "0.25")],
    )
    observables = pd.read_csv(directory / "observables.tsv", sep="\t")
    observables["noiseFormula"] = "sigma"
    observables.to_csv(directory / "observables.tsv", sep="\t", index=False)
    parameters = pd.read_csv(directory / "parameters.tsv", sep="\t")
    sigma = parameters.iloc[[0]].copy()
    sigma["parameterId"] = "sigma"
    sigma["nominalValue"] = 0.5
    sigma["estimate"] = False
    pd.concat([parameters, sigma], ignore_index=True).to_csv(
        directory / "parameters.tsv", sep="\t", index=False
    )

    problem = PetabReader.from_yaml(path).to_optimization_problem()
    problem.initialize(SETTINGS)
    x = np.asarray(problem.x0, dtype=float)
    predictions = problem.predictions(x)
    expected = 0.0
    for k, key in enumerate(problem.mapping_keys):
        scale = 0.25 if key.endswith("e2") else 0.5
        expected += float(
            np.sum(
                log_density(
                    np.asarray(problem.y_references[k]),
                    predictions[k],
                    np.full(len(predictions[k]), scale),
                )
            )
        )
    assert log_likelihood(problem) == pytest.approx(expected, rel=1e-12)


def test_the_noise_formula_in_the_selections(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A concentration based species of a noise formula is its concentration.

    The species `A` of the probe model is concentration based in the compartment
    `C = 2`, so its identifier in the math of PEtab is the concentration `[A]`
    and not the amount `A` roadrunner selects.
    """
    from tests.simulator.models import sbml

    (tmp_path / "probe.xml").write_text(sbml(), encoding="utf-8")

    def table(name: str, rows: list[dict[str, Any]]) -> None:
        pd.DataFrame(rows).to_csv(tmp_path / f"{name}.tsv", sep="\t", index=False)

    table(
        "observables",
        [
            {
                "observableId": "a_o",
                "observableFormula": "A",
                "noiseFormula": "0.1 * A",
                "noiseDistribution": "normal",
            }
        ],
    )
    table(
        "measurements",
        [
            {"observableId": "a_o", "experimentId": "e1", "measurement": 0.5, "time": t}
            for t in [0.5, 1.0]
        ],
    )
    table("experiments", [{"experimentId": "e1", "time": 0.0, "conditionId": ""}])
    table(
        "parameters",
        [
            {
                "parameterId": "k1",
                "lowerBound": 0.1,
                "upperBound": 2.0,
                "nominalValue": 0.8,
                "estimate": True,
            }
        ],
    )
    path = tmp_path / "problem.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "format_version": "2.0.0",
                "model_files": {"probe": {"location": "probe.xml", "language": "sbml"}},
                "measurement_files": ["measurements.tsv"],
                "observable_files": ["observables.tsv"],
                "experiment_files": ["experiments.tsv"],
                "parameter_files": ["parameters.tsv"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    reader = PetabReader.from_yaml(path)
    with caplog.at_level(logging.WARNING, logger="sbmlsim.fit.petab_v2.reader"):
        noise = reader.noise_model("a_o")
    assert noise.symbols == ("[A]",)

    from sbmlsim.fit.petab_v2.likelihood import log_density, log_likelihood

    problem = reader.to_optimization_problem()
    problem.initialize(SETTINGS)
    (prediction,) = problem.predictions(np.asarray(problem.x0, dtype=float)).values()
    expected = log_density(np.array([0.5, 0.5]), prediction, 0.1 * prediction)
    assert log_likelihood(problem) == pytest.approx(float(np.sum(expected)))
    assert not [r for r in caplog.records if "cannot be calculated" in r.getMessage()]

    from petab import v2 as petab_v2

    from sbmlsim.fit.petab_v2 import to_petab

    exported = petab_v2.Problem.from_yaml(to_petab(problem, tmp_path / "export"))
    (observable,) = exported.observables
    assert str(observable.noise_formula) == "0.1*A"


def test_a_nominal_value_outside_of_the_bounds(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The start value is in the bounds, the nominal value is the one of PEtab.

    PEtab evaluates a problem at the nominal values, which may be outside of
    the bounds of an estimated parameter (case 0026); an optimizer starts in
    the bounds.
    """
    path = write_problem(tmp_path / "problem", {"prey_o": "prey"}, {"e1": None})
    table = tmp_path / "problem" / "parameters.tsv"
    parameters = pd.read_csv(table, sep="\t")
    parameters.loc[parameters["parameterId"] == "alpha", "nominalValue"] = 20.0
    parameters.to_csv(table, sep="\t", index=False)

    reader = PetabReader.from_yaml(path)
    with caplog.at_level(logging.WARNING, logger="sbmlsim.fit.petab_v2.reader"):
        by_id = {p.pid: p for p in reader.fit_parameters()}
    assert by_id["alpha"].start_value == 15.0
    assert any("'alpha'" in r.getMessage() for r in caplog.records)

    problem = reader.to_optimization_problem()
    problem.initialize(SETTINGS)
    nominal = reader.nominal_parameters(problem)
    assert nominal.values == {"alpha": 20.0, "beta": 0.9}


def test_the_rows_of_the_measurement_table(tmp_path: Path) -> None:
    """Every measurement is a data point of a fit mapping, sorted by time."""
    path = write_problem(tmp_path, {"prey_o": "prey"}, {"e1": None, "e2": None})
    table = pd.read_csv(tmp_path / "measurements.tsv", sep="\t")
    # the measurements of e1 in reverse order of the time
    table = pd.concat(
        [
            table[table["experimentId"] == "e1"].iloc[::-1],
            table[table["experimentId"] == "e2"],
        ],
        ignore_index=True,
    )
    table.to_csv(tmp_path / "measurements.tsv", sep="\t", index=False)
    rows = PetabReader.from_yaml(path).measurement_rows()
    assert rows[:3] == [("prey_o_e1", 9), ("prey_o_e1", 8), ("prey_o_e1", 7)]
    assert rows[10:12] == [("prey_o_e2", 0), ("prey_o_e2", 1)]
    assert len(rows) == 20


def test_a_parameter_which_a_condition_assigns_to_several_targets(
    tmp_path: Path,
) -> None:
    """The conditions read the parameter, every target gets its value.

    A version estimates one entity, `theta` is the value of `alpha` and of
    `beta` (`Bruno_JExpBot2016`), so it is a parameter which the conditions
    read like a formula.
    """

    def theta_problem(directory: Path, value: str) -> Path:
        path = write_problem(
            directory,
            {"prey_o": "prey"},
            {"e1": "c1"},
            conditions=[("c1", "alpha", value), ("c1", "beta", value)],
        )
        table = directory / "parameters.tsv"
        parameters = pd.read_csv(table, sep="\t")
        theta = parameters.iloc[[0]].copy()
        theta["parameterId"] = "theta"
        theta["nominalValue"] = 0.7
        parameters = pd.concat([parameters, theta], ignore_index=True)
        # alpha and beta are set by the condition
        parameters["estimate"] = [False, False, True]
        parameters.to_csv(table, sep="\t", index=False)
        return path

    reference = PetabReader.from_yaml(theta_problem(tmp_path / "reference", "0.7"))
    reference_problem = reference.to_optimization_problem()
    reference_problem.initialize(SETTINGS)
    reader = PetabReader.from_yaml(theta_problem(tmp_path / "theta", "theta"))
    by_id = {p.pid: p for p in reader.fit_parameters()}
    assert by_id["theta"].target is None
    problem = reader.to_optimization_problem()
    problem.initialize(SETTINGS)
    np.testing.assert_allclose(
        problem.predictions(np.array([0.7]))[0],
        reference_problem.predictions(np.array([0.7]))[0],
        rtol=1e-10,
    )


def test_a_noise_formula_with_an_observable_placeholder(tmp_path: Path) -> None:
    """The noise reads the observable parameters of its measurement.

    `Raia_CancerResearch2011` scales the noise with the scale of its
    observable, a placeholder of the observable.
    """
    from sbmlsim.fit.petab_v2.likelihood import log_density, log_likelihood

    path = write_problem(
        tmp_path, observables={"prey_o": "scale_prey * prey"}, experiments={"e1": None}
    )
    observables = pd.read_csv(tmp_path / "observables.tsv", sep="\t")
    observables["observablePlaceholders"] = "scale_prey"
    observables["noiseFormula"] = "0.1 * scale_prey"
    observables.to_csv(tmp_path / "observables.tsv", sep="\t", index=False)
    measurements = pd.read_csv(tmp_path / "measurements.tsv", sep="\t")
    measurements["observableParameters"] = [
        2.0 if k < 5 else 3.0 for k in range(len(measurements))
    ]
    measurements.to_csv(tmp_path / "measurements.tsv", sep="\t", index=False)

    problem = PetabReader.from_yaml(path).to_optimization_problem()
    problem.initialize(SETTINGS)
    (prediction,) = problem.predictions(np.asarray(problem.x0, dtype=float)).values()
    scale = np.where(np.arange(10) < 5, 2.0, 3.0)
    expected = log_density(np.asarray(problem.y_references[0]), prediction, 0.1 * scale)
    assert log_likelihood(problem) == pytest.approx(float(np.sum(expected)))


def test_the_data_of_a_concentration_is_in_the_unit_of_the_concentration(
    tmp_path: Path,
) -> None:
    """A measurement of a concentration species is in its concentration unit.

    PEtab measures in the units of the model, and the formula `prey` of a
    species which is no amount is its concentration, `[prey]`: its data has the
    unit of the concentration and not the one of the amount.
    """
    import libsbml

    path = write_problem(
        tmp_path, observables={"prey_o": "prey"}, experiments={"e1": None}
    )
    doc = libsbml.readSBMLFromFile(str(tmp_path / "lv.xml"))
    model = doc.getModel()
    model.getCompartment("default").setUnits("litre")
    for species in model.getListOfSpecies():
        species.setSubstanceUnits("mole")
        # a concentration species, in a compartment of size 1
        species.setHasOnlySubstanceUnits(False)
    libsbml.writeSBMLToFile(doc, str(tmp_path / "lv.xml"))

    reader = PetabReader.from_yaml(path)
    (dataset,) = reader.datasets().values()
    assert dataset.uinfo["value"] == "mole/litre"
    problem = reader.to_optimization_problem()
    problem.initialize(SETTINGS)


def test_a_problem_of_petab_v1_is_refused(tmp_path: Path) -> None:
    """sbmlsim reads PEtab v2, a problem of PEtab v1 is converted first."""
    from sbmlsim.fit.petab_v2.reader import PetabReader

    yaml_file = tmp_path / "problem.yaml"
    yaml_file.write_text(
        "format_version: 1\nparameter_file: parameters.tsv\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="petab1to2"):
        PetabReader.from_yaml(yaml_file)
