"""The document `fitproblem/1` of an initialized optimization problem.

`sbmlsim.fit.problem_contract.fit_problem` writes what `initialize` resolved;
the text of the contract is `tests/data/fit_fixtures/README.md`. These tests
hold the document to the problem it is written from: its order, its kinds,
its units and its simulations.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from sbmlsim.fit import FitMappingCollection, FitParameter, FitSettings
from sbmlsim.fit.objects import MappingKind
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import ObjectiveType
from sbmlsim.fit.problem_contract import CONTRACT, fit_problem
from sbmlsim.simulation import Scan
from sbmlsim.simulator.plans import jsonable
from scripts import fit_fixtures

CASES = {case.name: case for case in fit_fixtures.CASES}


def _initialized(name: str, path: Path) -> OptimizationProblem:
    problem, settings = CASES[name].build(path)
    problem.initialize(settings)
    return problem


@pytest.fixture
def hctz_pk(op_hctz_pk: OptimizationProblem) -> OptimizationProblem:
    """The HCTZ problem of the pharmacokinetics data, initialized."""
    from examples.hctz_fitting.fitting.fitting import FIT_SETTINGS

    op_hctz_pk.initialize(FIT_SETTINGS)
    return op_hctz_pk


def test_the_document_is_json_of_the_contract(hctz_pk: OptimizationProblem) -> None:
    """The document is JSON without NaN and names its contract and its models."""
    document = fit_problem(hctz_pk)

    assert document["contract"] == CONTRACT == "fitproblem/1.2"
    assert document["id"] == hctz_pk.opid
    assert document["models"] == ["model"]
    assert json.loads(json.dumps(document, allow_nan=False)) == document


def test_the_mappings_are_in_the_order_of_the_residuals(
    hctz_pk: OptimizationProblem,
) -> None:
    """The mappings and their data are the ones of the problem, in its order."""
    mappings = fit_problem(hctz_pk)["mappings"]

    assert [m["mapping"] for m in mappings] == hctz_pk.mapping_keys
    for k, mapping in enumerate(mappings):
        assert mapping["data"]["y"] == hctz_pk.y_references[k].tolist()
        assert mapping["y"]["unit"] == hctz_pk.y_units[k]
        assert mapping["x"]["unit"] == hctz_pk.x_units[k]
    training = sum(len(m["data"]["y"]) for m in mappings if m["kind"] == "training")
    x = hctz_pk.to_scale(np.asarray(hctz_pk.xmodel))
    assert training == np.asarray(hctz_pk.residuals(x)).size


def test_the_kinds_of_the_data_are_the_evaluated_ones(
    hctz_pk: OptimizationProblem,
) -> None:
    """Training, validation and outlier data are mappings, excluded data is none."""
    kinds = [m["kind"] for m in fit_problem(hctz_pk)["mappings"]]

    assert set(kinds) == {"training", "validation", "outlier"}
    assert kinds == [kind.value for kind in hctz_pk.mapping_kinds]
    assert MappingKind.EXCLUDED.value not in kinds


def test_a_group_is_its_mappings_and_the_simulation_of_its_task(
    hctz_pk: OptimizationProblem,
) -> None:
    """The request `scan/1` of a group is its simulation with the changes of its model."""
    groups = fit_problem(hctz_pk)["groups"]

    assert [g["mappings"] for g in groups] == hctz_pk.mapping_groups
    for group, mappings in zip(groups, hctz_pk.mapping_groups, strict=True):
        request = group["scan"]
        assert request["contract"] == "scan/1"
        assert "changes" not in request
        simulation = hctz_pk.simulations[mappings[0]]
        assert request["scan"] == jsonable(Scan.of(simulation).to_dict())
        selections = {s for k in mappings for s in hctz_pk.selections[k]}
        assert set(request["keep"]) >= selections
        assert [t["parameter"] for t in group["targets"]] == hctz_pk.pids


def test_a_parameter_names_its_units_its_scale_and_its_groups(
    hctz_pk: OptimizationProblem,
) -> None:
    """The units as given and resolved, the scale of the optimizer, every group."""
    parameters = fit_problem(hctz_pk)["parameters"]

    assert [p["id"] for p in parameters] == hctz_pk.pids
    for k, parameter in enumerate(parameters):
        assert parameter["unit"] == hctz_pk.parameters[k].unit
        assert parameter["scale"] == "log10"
        assert parameter["start"] == float(hctz_pk.xmodel[k])
        assert parameter["groups"] == list(range(len(hctz_pk.mapping_groups)))


def test_the_points_of_a_scan_are_flat_indices(tmp_path: Path) -> None:
    """A group of a scan names the points its mappings read, in C order."""
    problem = _initialized("scan_doses", tmp_path)

    document = fit_problem(problem)

    group = document["groups"][0]
    assert group["points"] == [0, 1, 2]
    assert len(group["scan"]["scan"]["dimensions"]) == 1
    mapping = document["mappings"][0]
    assert mapping["observation"] == "dimension"
    assert mapping["x"]["dimension"] == group["scan"]["scan"]["dimensions"][0]["id"]
    values = problem._dimension_values[0]
    assert values is not None
    assert mapping["dimension_values"] == values.tolist()
    assert mapping["source"] == "observable"
    assert group["scan"]["observables"][0]["type"] == "PK"


def test_a_validation_mapping_is_in_the_document(tmp_path: Path) -> None:
    """A mapping of the validation data is resolved with its own data."""
    from tests.fit.test_data_at_change import MODEL_FILE, UrineStudy
    from tests.simulator.models import sbml_pk

    (tmp_path / MODEL_FILE).write_text(sbml_pk(urine=True), encoding="utf-8")
    problem = OptimizationProblem(
        "validated",
        [
            FitMappingCollection(experiment=UrineStudy, mappings=["fm_urine"]),
            FitMappingCollection(
                experiment=UrineStudy,
                mappings=["fm_late"],
                kind=MappingKind.VALIDATION,
            ),
        ],
        [
            FitParameter(
                pid="ke",
                lower_bound=0.01,
                upper_bound=1.0,
                start_value=0.5,
                unit="1/hr",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
    )
    problem.initialize(FitSettings())

    mappings = fit_problem(problem)["mappings"]

    assert [(m["mapping"], m["kind"]) for m in mappings] == [
        ("fm_urine", "training"),
        ("fm_late", "validation"),
    ]


def test_a_missing_measurement_is_no_measurement(tmp_path: Path) -> None:
    """A NaN measurement is removed with its error, a missing error is filled."""
    data = fit_problem(_initialized("nan_data", tmp_path))["mappings"][0]["data"]

    assert data["x"] == [12.0, 24.0, 48.0]
    assert data["error"] == "SD"
    assert data["measured"] == [True, False, True]
    assert data["sd"] == [0.5, 1.0, 1.0]


def test_the_noise_of_a_likelihood_is_the_one_it_evaluates(tmp_path: Path) -> None:
    """A declared noise model, and the default of the errors without one."""
    declared = fit_problem(_initialized("likelihood_noise_parameter", tmp_path))
    (tmp_path / "toy").mkdir()
    default = fit_problem(_initialized("toy_decay", tmp_path / "toy"))

    noise = declared["mappings"][0]["noise"]
    assert noise["declared"] is True
    assert noise["formula"] == "sigma"
    assert declared["settings"]["objective"] == ObjectiveType.LIKELIHOOD.value
    mapping = default["mappings"][0]
    assert mapping["noise"]["declared"] is False
    # data without errors has the noise of the scale of its values (#920)
    assert mapping["data"]["sd"] is None
    assert mapping["noise"]["formula"] == "sd"
    scale = float(np.mean(np.abs(mapping["data"]["y"])))
    assert mapping["noise"]["placeholder_values"] == [[scale]] * len(
        mapping["data"]["y"]
    )


def test_the_priors_and_their_correlation(tmp_path: Path) -> None:
    """The prior of every parameter and the correlation of their scores."""
    document = fit_problem(_initialized("posterior_correlated", tmp_path))

    assert [p["prior"]["distribution"] for p in document["parameters"]] == [
        "normal",
        "normal",
    ]
    correlation = document["prior_correlation"]
    assert correlation["targets"] == ["p1", "p2"]
    assert correlation["kind"] == "correlation"


def test_a_problem_with_a_gap_has_a_document(tmp_path: Path) -> None:
    """A gap of sbmlsim 0.57 is no gap of the document, which carries the problem.

    The change of a formula which is no linear form, `Aurine * Aurine`, was
    fitted in python, and sbmlsim-core evaluates it from the document.
    """
    problem = _initialized("gap_change_value", tmp_path)

    document = fit_problem(problem)

    changes = document["groups"][0]["scan"]["scan"]["simulation"]["changes"]
    assert any("Aurine * Aurine" in json.dumps(change) for change in changes)


def test_a_problem_which_is_not_initialized_has_no_document(
    op_hctz_pk: OptimizationProblem,
) -> None:
    with pytest.raises(ValueError, match="not initialized"):
        fit_problem(op_hctz_pk)


def test_a_problem_of_another_engine_is_refused() -> None:
    """A fit evaluates in the engine core, a problem takes no engine."""
    from tests.project_toy.fitting import FIT_DEFINITIONS

    definition = FIT_DEFINITIONS["DECAY"]
    with pytest.raises(TypeError, match="engine"):
        OptimizationProblem(
            "roadrunner",
            definition.collections(),
            definition.parameters,
            base_path=definition.base_path,
            data_path=definition.data_path,
            engine="roadrunner",  # ty: ignore[unknown-argument]
        )


def test_the_settings_of_the_document_have_no_variable_step_size() -> None:
    """sbmlsim-core 0.59.0 refuses `variable_step_size` as an unknown field.

    The settings of the document are the ones of `FitSettings.to_dict` in
    their order, without `count_weighting`, which the weights carry, and
    without `error_model`, which the noise of the mappings carries.
    """
    from sbmlsim.fit.problem_contract import document_settings

    settings = FitSettings()
    expected = {
        k: v
        for k, v in settings.to_dict().items()
        if k not in {"count_weighting", "error_model"}
    }
    document = document_settings(settings)
    assert "variable_step_size" not in document
    assert list(document) == list(expected)
