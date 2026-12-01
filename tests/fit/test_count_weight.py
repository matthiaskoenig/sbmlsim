"""The weight of a count which differs per row (sbmlsim 0.60.0) and its warning (0.59.8).

A count column whose rows differ, e.g. the number of subjects of every point of
a flow rate, is the count of every point in the report and the document of the
problem, while the weight of a mapping without one is the smallest count. The
count of a `FitData` warned whenever it was not unique, also for a mapping with
a weight of its own and for a fit whose weighting never reads the weight of a
mapping, and the only way to silence it was a fixed count, which dropped the
count of every row. It warns now where the smallest count is the weight of a
mapping: `use_mapping_weights` of its collection, the curve weighting `MAPPING`
and no `weight` of the mapping. The results are the ones of sbmlsim 0.59.7.

Since 0.60.0 such a mapping weights every data point with the count of its
row (`CountWeightingType.ROW`, the default) and the smallest count as the
weight of the curve is the setting `count_weighting="smallest"`, which the
stored settings of a fit without the setting are read with.
"""

import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.optimize import OptimizeResult

from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit.cli import FitRecords, settings_of
from sbmlsim.fit.methods import ReportContext, methods_section
from sbmlsim.fit.objects import FitData, FitMapping, FitMappingCollection, FitParameter
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import (
    CountWeightingType,
    FitSettings,
    ObjectiveType,
    ParameterScaleType,
    WeightingCurvesType,
    WeightingPointsType,
)
from sbmlsim.fit.petab_v2 import PetabReader, from_petab, to_petab
from sbmlsim.fit.result import OptimizationResult, stored_count_weighting
from sbmlsim.model import AbstractModel
from sbmlsim.report.document import Document
from sbmlsim.report.render import HTMLRenderer
from sbmlsim.simulation import Simulation
from sbmlsim.task import Task
from tests.engines import require_core_fit
from tests.simulator.models import sbml

DECAY = """
model decay
  k = 0.2
  A = 10
  A' = -k * A
end
"""

TIMES = np.array([0.0, 1.0, 2.0, 4.0])

#: the number of subjects of every point, which differs per row
COUNTS = [6, 8, 8, 10]

#: the error of every row of the data
ERRORS = np.array([0.5, 0.4, 0.5, 0.6])

#: the file of the model in the base path of a problem which is exported
MODEL_FILE = "decay.xml"

#: what the warning says
NOT_UNIQUE = "is not unique"


class CountExperiment(SimulationExperiment):
    """The decay with a count per row; `WEIGHT` is the weight of the mapping."""

    WEIGHT: float | None = None
    #: the count of every row
    ROW_COUNTS: tuple[float, ...] = tuple(COUNTS)
    #: the factor of the data of every row, a little off the model, so that
    #: every point has a residual; `NaN` is a row without a value
    FACTORS: tuple[float, ...] = (1.0, 1.05, 0.9, 1.1)
    #: the error of the data, a standard deviation `sd` or a standard error `se`
    ERROR = "sd"

    def datasets(self) -> dict[str, DataSet]:
        data = {
            "time": TIMES,
            "time_unit": "s",
            "A": 10.0 * np.exp(-0.2 * TIMES) * np.array(self.FACTORS),
            f"A_{self.ERROR}": ERRORS,
            "A_unit": "dimensionless",
            "count": list(self.ROW_COUNTS),
        }
        return {"d": DataSet.from_df(pd.DataFrame(data), ureg=self.ureg)}

    def models(self) -> dict[str, AbstractModel | Path]:
        # a file in the base path, which a PEtab export writes, else the SBML
        path = Path(self.base_path or ".") / MODEL_FILE
        return {"m": AbstractModel(source=path if path.exists() else sbml(DECAY))}

    def simulations(self) -> dict[str, Simulation]:
        return {"s": Simulation(end=4)}

    def tasks(self) -> dict[str, Task]:
        return {"t": Task(model="m", simulation="s")}

    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            "fm": FitMapping(
                self,
                reference=FitData(
                    self,
                    dataset="d",
                    xid="time",
                    yid="A",
                    yid_sd="A_sd" if self.ERROR == "sd" else None,
                    yid_se="A_se" if self.ERROR == "se" else None,
                    count="count",
                ),
                observable=FitData(self, task="t", xid="time", yid="A"),
                weight=self.WEIGHT,
            )
        }


class WeightedCountExperiment(CountExperiment):
    """The decay with a count per row and a weight of the mapping."""

    WEIGHT = 2.0


class ConstantCountExperiment(CountExperiment):
    """The decay with the same count in every row."""

    ROW_COUNTS = (8, 8, 8, 8)


class MissingCountExperiment(CountExperiment):
    """The decay whose count column has no count in a row."""

    ROW_COUNTS = (6, 8, float("nan"), 10)


def _problem(
    experiment: type[CountExperiment],
    use_mapping_weights: bool,
    weighting: tuple[WeightingCurvesType, ...],
    count_weighting: CountWeightingType = CountWeightingType.ROW,
    weighting_points: WeightingPointsType = WeightingPointsType.NO_WEIGHTING,
    base_path: Path | None = None,
    objective: ObjectiveType = ObjectiveType.LEAST_SQUARES,
) -> OptimizationProblem:
    """Get the initialized problem of the decay, its model a file in `base_path`."""
    require_core_fit()
    if base_path is not None:
        (base_path / MODEL_FILE).write_text(sbml(DECAY), encoding="utf-8")
    problem = OptimizationProblem(
        base_path=base_path,
        data_path=base_path,
        opid="count",
        mapping_collections=[
            FitMappingCollection(
                experiment=experiment,
                mappings=["fm"],
                use_mapping_weights=use_mapping_weights,
            )
        ],
        fit_parameters=[
            FitParameter(
                pid="k",
                lower_bound=0.01,
                upper_bound=1.0,
                start_value=0.5,
                unit="dimensionless",
            )
        ],
    )
    problem.initialize(
        FitSettings(
            parameter_scale=ParameterScaleType.LINEAR,
            weighting_curves=weighting,
            weighting_points=weighting_points,
            count_weighting=count_weighting,
            objective=objective,
        )
    )
    return problem


def _warned(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if NOT_UNIQUE in r.getMessage()]


@pytest.mark.parametrize(
    ("experiment", "use_mapping_weights", "weighting", "weight"),
    [
        # the mapping has a weight of its own
        (WeightedCountExperiment, True, (WeightingCurvesType.MAPPING,), 2.0),
        # the weighting reads no weight of a mapping
        (CountExperiment, False, (), 1.0),
        (CountExperiment, True, (), 1.0),
        # the weights of the collection, 1.0 without
        (CountExperiment, False, (WeightingCurvesType.MAPPING,), 1.0),
    ],
)
def test_a_count_which_is_no_weight_is_not_warned_of(
    caplog: pytest.LogCaptureFixture,
    experiment: type[CountExperiment],
    use_mapping_weights: bool,
    weighting: tuple[WeightingCurvesType, ...],
    weight: float,
) -> None:
    with caplog.at_level(logging.WARNING):
        problem = _problem(experiment, use_mapping_weights, weighting)
    assert _warned(caplog) == []
    assert problem.weights_curves == [weight]
    # the count of every row is the count of its point
    counts = problem.y_counts[0]
    assert counts is not None
    assert counts.tolist() == COUNTS


def test_the_smallest_count_as_the_weight_of_a_mapping_is_warned_of(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        problem = _problem(
            CountExperiment,
            True,
            (WeightingCurvesType.MAPPING,),
            count_weighting=CountWeightingType.SMALLEST,
        )
    (warning,) = _warned(caplog)
    assert "count_weighting='row'" in warning
    assert "[6, 8, 10]" in warning
    assert "its smallest count, 6" in warning
    assert "'weight'" in warning
    # the weight of sbmlsim 0.59.7, the smallest count, and the count of
    # every row for its point
    assert problem.weights_curves == [6.0]
    counts = problem.y_counts[0]
    assert counts is not None
    assert counts.tolist() == COUNTS


@pytest.mark.parametrize(
    "weighting_points",
    [WeightingPointsType.NO_WEIGHTING, WeightingPointsType.ERROR_WEIGHTING],
)
@pytest.mark.parametrize(
    ("weighting", "curve"),
    [
        ((WeightingCurvesType.MAPPING,), 1.0),
        ((WeightingCurvesType.MAPPING, WeightingCurvesType.POINTS), 1.0 / 4),
    ],
)
def test_every_row_is_weighted_with_its_count(
    caplog: pytest.LogCaptureFixture,
    weighting: tuple[WeightingCurvesType, ...],
    curve: float,
    weighting_points: WeightingPointsType,
) -> None:
    """The default: the weight of a point is the count of its row."""
    with caplog.at_level(logging.WARNING):
        problem = _problem(
            CountExperiment, True, weighting, weighting_points=weighting_points
        )
    assert _warned(caplog) == []
    assert problem.count_weighted_mappings == [0]
    # the count moves from the curve to the points
    assert problem.weights_curves == [curve]
    counts = problem.weights_counts[0]
    assert counts is not None
    assert counts.tolist() == COUNTS
    points = problem.weights_points[0]
    np.testing.assert_array_equal(problem.weights[0], curve * points * counts)
    # the document carries the weight of every point with its count
    (mapping,) = problem.document["mappings"]
    assert mapping["weights"]["curve"] == curve
    assert mapping["weights"]["points"] == (points * counts).tolist()
    assert "count_weighting" not in problem.document["settings"]
    # the cost is the one of the weights of the rows: 0.5 * sum(w r^2)
    x = np.array([0.3])
    (evaluation,) = problem.core.evaluate(x)
    predictions = np.asarray(evaluation["predictions"], dtype=float)
    residuals = predictions - problem.y_references[0]
    expected = 0.5 * float(np.sum(problem.weights[0] * residuals**2))
    assert problem.cost_least_square(x) == pytest.approx(expected, rel=1e-12)


def test_the_weights_of_the_rows_change_the_cost_of_the_smallest_count() -> None:
    """The rows of more subjects than the smallest count weigh more."""
    weighting = (WeightingCurvesType.MAPPING,)
    row = _problem(CountExperiment, True, weighting)
    smallest = _problem(
        CountExperiment, True, weighting, count_weighting=CountWeightingType.SMALLEST
    )
    x = np.array([0.3])
    (rows,) = row.core.evaluate(x)
    (curve,) = smallest.core.evaluate(x)
    np.testing.assert_allclose(
        np.asarray(rows["weighted"]) ** 2,
        np.asarray(curve["weighted"]) ** 2 * np.array(COUNTS) / min(COUNTS),
        rtol=1e-12,
    )
    assert row.cost_least_square(x) > smallest.cost_least_square(x)


@pytest.mark.parametrize(
    "weighting",
    [
        (WeightingCurvesType.MAPPING,),
        (WeightingCurvesType.MAPPING, WeightingCurvesType.POINTS),
    ],
)
def test_a_count_of_every_row_is_bitwise_the_weight_of_the_curve(
    weighting: tuple[WeightingCurvesType, ...],
) -> None:
    """A count which is the same in every row is the weight of the curve, as before."""
    row = _problem(
        ConstantCountExperiment,
        True,
        weighting,
        weighting_points=WeightingPointsType.ERROR_WEIGHTING,
    )
    smallest = _problem(
        ConstantCountExperiment,
        True,
        weighting,
        count_weighting=CountWeightingType.SMALLEST,
        weighting_points=WeightingPointsType.ERROR_WEIGHTING,
    )
    assert row.count_weighted_mappings == []
    assert row.weights_counts == [None]
    assert row.weights_curves == smallest.weights_curves
    assert row.weights_curves[0] == 8.0 / (
        4 if WeightingCurvesType.POINTS in weighting else 1
    )
    assert row.weights[0].tobytes() == smallest.weights[0].tobytes()
    assert row.document["mappings"] == smallest.document["mappings"]
    x = np.array([0.3])
    rows = np.asarray(row.residuals(x))
    curve = np.asarray(smallest.residuals(x))
    assert rows.tobytes() == curve.tobytes()


def test_a_row_without_a_count_is_refused() -> None:
    with pytest.raises(ValueError, match=r"data points \[2\] have the counts \[nan\]"):
        _problem(MissingCountExperiment, True, (WeightingCurvesType.MAPPING,))
    # the smallest count of the rows which have one, as before
    problem = _problem(
        MissingCountExperiment,
        True,
        (WeightingCurvesType.MAPPING,),
        count_weighting=CountWeightingType.SMALLEST,
    )
    assert problem.weights_curves == [6.0]


def test_the_count_weighting_of_stored_settings() -> None:
    """Settings without the setting are the ones of a fit of 0.59, the smallest count."""
    settings = FitSettings()
    assert settings.count_weighting is CountWeightingType.ROW
    stored = settings.to_dict()
    assert stored["count_weighting"] == "row"
    assert FitSettings.from_dict(stored) == settings
    del stored["count_weighting"]
    assert FitSettings.from_dict(stored).count_weighting is CountWeightingType.SMALLEST
    assert FitSettings(count_weighting="smallest").count_weighting is (  # ty: ignore[invalid-argument-type]
        CountWeightingType.SMALLEST
    )
    with pytest.raises(ValueError, match="'count_weighting' is one of"):
        FitSettings(count_weighting="largest")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "weighting",
    [
        (WeightingCurvesType.MAPPING,),
        (WeightingCurvesType.MAPPING, WeightingCurvesType.POINTS),
    ],
)
def test_the_petab_round_trip_keeps_the_counts_of_the_rows(
    tmp_path: Path, weighting: tuple[WeightingCurvesType, ...]
) -> None:
    """The extension carries the count of every measurement, the read problem weights them."""
    problem = _problem(CountExperiment, True, weighting, base_path=tmp_path)
    yaml_file = to_petab(
        problem, tmp_path / "petab", settings=problem.settings_initialized
    )
    config = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    (observable,) = config["extensions"]["sbmlsim"]["observables"].values()
    assert observable["counts"] == [float(n) for n in COUNTS]
    read, settings = from_petab(yaml_file, opid="read")
    assert settings == problem.settings_initialized
    read.initialize(settings)
    assert read.count_weighted_mappings == [0]
    assert read.weights_curves == problem.weights_curves
    np.testing.assert_array_equal(read.weights[0], problem.weights[0])
    x = np.array([0.3])
    assert read.cost_least_square(x) == pytest.approx(
        problem.cost_least_square(x), rel=1e-9
    )


def test_the_petab_export_of_a_count_of_every_row_has_no_counts(tmp_path: Path) -> None:
    problem = _problem(
        ConstantCountExperiment,
        True,
        (WeightingCurvesType.MAPPING,),
        base_path=tmp_path,
    )
    yaml_file = to_petab(
        problem, tmp_path / "petab", settings=problem.settings_initialized
    )
    config = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    (observable,) = config["extensions"]["sbmlsim"]["observables"].values()
    assert "counts" not in observable
    assert observable["weight_mapping"] == 8.0


@pytest.mark.parametrize(
    ("count_weighting", "text"),
    [
        (CountWeightingType.ROW, "with the number of subjects of its own row"),
        (CountWeightingType.SMALLEST, "with the smallest number of subjects"),
    ],
)
def test_the_methods_name_the_weight_of_the_counts_of_the_rows(
    count_weighting: CountWeightingType, text: str
) -> None:
    problem = _problem(
        CountExperiment,
        True,
        (WeightingCurvesType.MAPPING,),
        count_weighting=count_weighting,
    )
    html = _methods(problem)
    assert "1 fit mapping of the training data has a different number" in html
    assert text in html
    constant = _problem(ConstantCountExperiment, True, (WeightingCurvesType.MAPPING,))
    assert "different number of subjects" not in _methods(constant)


def _methods(problem: OptimizationProblem) -> str:
    section = methods_section(
        problem=problem,
        settings=problem.settings_initialized,
        result=None,
        identifiability=None,
        fisher=None,
        context=ReportContext(),
    )
    return HTMLRenderer().render(Document("t", (section,)))


@pytest.mark.parametrize(
    "objective", [ObjectiveType.LIKELIHOOD, ObjectiveType.POSTERIOR]
)
def test_a_likelihood_is_the_one_of_0_59_whatever_the_counts(
    caplog: pytest.LogCaptureFixture, objective: ObjectiveType
) -> None:
    """Only the weighted least squares reads the weights, a missing count included."""
    weighting = (WeightingCurvesType.MAPPING,)
    x = np.array([0.3])
    for experiment in (CountExperiment, MissingCountExperiment):
        with caplog.at_level(logging.WARNING):
            row = _problem(experiment, True, weighting, objective=objective)
        smallest = _problem(
            experiment,
            True,
            weighting,
            count_weighting=CountWeightingType.SMALLEST,
            objective=objective,
        )
        assert _warned(caplog) == []
        assert row.weights_counts == [None]
        assert row.counts_differ == [False]
        assert row.weights_curves == smallest.weights_curves == [6.0]
        assert row.document == smallest.document
        assert row.cost_least_square(x) == smallest.cost_least_square(x)


class DroppedCountExperiment(CountExperiment):
    """Counts which differ only in a row without a value."""

    ROW_COUNTS = (8, 8, 6, 8)
    FACTORS = (1.0, 1.05, float("nan"), 1.1)


class DroppedConstantExperiment(CountExperiment):
    """The same data with the same count in every row."""

    ROW_COUNTS = (8, 8, 8, 8)
    FACTORS = (1.0, 1.05, float("nan"), 1.1)


def test_counts_which_differ_only_in_a_row_without_a_value_are_one_count() -> None:
    weighting = (WeightingCurvesType.MAPPING, WeightingCurvesType.POINTS)
    dropped = _problem(
        DroppedCountExperiment,
        True,
        weighting,
        weighting_points=WeightingPointsType.ERROR_WEIGHTING,
    )
    constant = _problem(
        DroppedConstantExperiment,
        True,
        weighting,
        weighting_points=WeightingPointsType.ERROR_WEIGHTING,
    )
    assert dropped.weights_counts == [None]
    assert dropped.counts_differ == [False]
    assert dropped.weights_curves == constant.weights_curves == [8.0 / 3]
    assert dropped.weights[0].tobytes() == constant.weights[0].tobytes()
    (rows_mapping,) = dropped.document["mappings"]
    (curve_mapping,) = constant.document["mappings"]
    assert rows_mapping["weights"] == curve_mapping["weights"]
    assert rows_mapping["data"] == curve_mapping["data"]
    x = np.array([0.3])
    rows = np.asarray(dropped.residuals(x))
    curve = np.asarray(constant.residuals(x))
    assert rows.tobytes() == curve.tobytes()


class StandardErrorExperiment(CountExperiment):
    """The decay with standard errors and a count per row."""

    ERROR = "se"


def test_the_counts_of_the_rows_with_standard_errors() -> None:
    """The SD of a row is its SE times the root of its count, its weight its count."""
    problem = _problem(
        StandardErrorExperiment,
        True,
        (WeightingCurvesType.MAPPING,),
        weighting_points=WeightingPointsType.ERROR_WEIGHTING,
    )
    counts = np.array(COUNTS, dtype=float)
    sd = ERRORS * np.sqrt(counts)
    np.testing.assert_allclose(problem.y_errors[0], sd, rtol=1e-15)
    y = problem.y_references[0]
    np.testing.assert_allclose(problem.weights_points[0], np.abs(y / sd), rtol=1e-15)
    np.testing.assert_allclose(problem.weights[0], np.abs(y / sd) * counts, rtol=1e-15)


def test_old_records_do_not_warn_of_their_settings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A record of 0.59 reads as `smallest`, the problem warns per affected mapping."""
    stored = FitSettings(weighting_curves=(WeightingCurvesType.MAPPING,)).to_dict()
    del stored["count_weighting"]
    records = FitRecords(opt_result=_result(stored))
    definition = SimpleNamespace(
        settings=FitSettings(weighting_curves=(WeightingCurvesType.MAPPING,))
    )
    with caplog.at_level(logging.WARNING):
        settings = settings_of(definition, records)  # ty: ignore[invalid-argument-type]
    assert settings.count_weighting is CountWeightingType.SMALLEST
    assert not [
        r for r in caplog.records if "differ from the settings" in r.getMessage()
    ]
    # another difference is still warned of
    other = SimpleNamespace(
        settings=FitSettings(
            weighting_curves=(WeightingCurvesType.MAPPING,), relative_tolerance=1e-8
        )
    )
    with caplog.at_level(logging.WARNING):
        settings_of(other, records)  # ty: ignore[invalid-argument-type]
    (warning,) = [
        r.getMessage()
        for r in caplog.records
        if "differ from the settings" in r.getMessage()
    ]
    assert "relative_tolerance" in warning
    assert "count_weighting" not in warning
    # a record which names its count weighting is compared as every setting
    caplog.clear()
    recorded = FitRecords(
        opt_result=_result(
            replace(settings, count_weighting=CountWeightingType.SMALLEST)
        )
    )
    with caplog.at_level(logging.WARNING):
        assert settings_of(definition, recorded).count_weighting is (  # ty: ignore[invalid-argument-type]
            CountWeightingType.SMALLEST
        )
    (warning,) = [
        r.getMessage()
        for r in caplog.records
        if "differ from the settings" in r.getMessage()
    ]
    assert "count_weighting" in warning
    # the problem of the record warns of each mapping whose weight the rule changes
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _problem(
            ConstantCountExperiment,
            True,
            (WeightingCurvesType.MAPPING,),
            settings.count_weighting,
        )
    assert _warned(caplog) == []
    with caplog.at_level(logging.WARNING):
        _problem(
            CountExperiment,
            True,
            (WeightingCurvesType.MAPPING,),
            settings.count_weighting,
        )
    assert len(_warned(caplog)) == 1


def _result(settings: FitSettings | dict[str, Any]) -> OptimizationResult:
    parameter = FitParameter(
        pid="k",
        lower_bound=0.01,
        upper_bound=1.0,
        start_value=0.5,
        unit="dimensionless",
    )
    fit = OptimizeResult(
        x=np.array([0.3]), x0=np.array([0.5]), cost=1.0, success=True, duration=0.1
    )
    return OptimizationResult(
        parameters=[parameter],
        fits=[fit],
        trajectories=[[1.0]],
        sid="f",
        settings=settings,
    )


def test_the_runs_of_a_fit_have_one_rule() -> None:
    """The runs of 0.59 have no count weighting and are the ones of `smallest`."""
    current = FitSettings(weighting_curves=(WeightingCurvesType.MAPPING,))
    smallest = replace(current, count_weighting=CountWeightingType.SMALLEST)
    stored = current.to_dict()
    del stored["count_weighting"]
    combined = OptimizationResult.combine([_result(stored), _result(smallest)])
    assert combined.size == 2
    assert combined.settings == smallest
    with pytest.raises(ValueError, match="incompatible settings"):
        OptimizationResult.combine([_result(stored), _result(current)])
    with pytest.raises(ValueError, match="incompatible settings"):
        OptimizationResult.combine([_result(smallest), _result(current)])


def test_the_stored_count_weighting_of_the_repeats(tmp_path: Path) -> None:
    assert stored_count_weighting(tmp_path, "f") is None
    current = FitSettings(weighting_curves=(WeightingCurvesType.MAPPING,))
    stored = current.to_dict()
    del stored["count_weighting"]
    _result(stored).to_json(tmp_path / "f_run_0.json")
    assert stored_count_weighting(tmp_path, "f") is CountWeightingType.SMALLEST
    _result(current).to_json(tmp_path / "f_run_1.json")
    with pytest.raises(ValueError, match=r"\['row', 'smallest'\]"):
        stored_count_weighting(tmp_path, "f")


def test_an_extension_before_0_7_0_weights_the_smallest_count(tmp_path: Path) -> None:
    problem = _problem(
        CountExperiment, True, (WeightingCurvesType.MAPPING,), base_path=tmp_path
    )
    yaml_file = to_petab(
        problem, tmp_path / "petab", settings=problem.settings_initialized
    )
    config = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    block = config["extensions"]["sbmlsim"]
    block["version"] = "0.6.0"
    del block["settings"]["count_weighting"]
    for observable in block["observables"].values():
        observable.pop("counts", None)
    yaml_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    assert PetabReader.from_yaml(yaml_file).settings.count_weighting is (
        CountWeightingType.SMALLEST
    )


def test_the_reader_refuses_counts_of_other_measurements(tmp_path: Path) -> None:
    problem = _problem(
        CountExperiment, True, (WeightingCurvesType.MAPPING,), base_path=tmp_path
    )
    yaml_file = to_petab(
        problem, tmp_path / "petab", settings=problem.settings_initialized
    )
    config = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    (observable,) = config["extensions"]["sbmlsim"]["observables"].values()
    observable["counts"] = observable["counts"][:-1]
    yaml_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    read, settings = from_petab(yaml_file, opid="read")
    with pytest.raises(ValueError, match="4 measurements and 3 counts"):
        read.initialize(settings)
