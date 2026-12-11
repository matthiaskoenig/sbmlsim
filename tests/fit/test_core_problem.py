"""The problem of a fit in sbmlsim-core, built once from its document.

Every evaluation of an `OptimizationProblem` runs in sbmlsim-core, on the
problem `initialize` builds from the document `fitproblem/1` of the problem
(`sbmlsim.fit.core_problem`): a fit evaluates in the engine core only, a
problem the engine does not fit is refused when it is initialized, and the
derived values of the hybridizations are answered by the host.
"""

import dataclasses
import pickle
from pathlib import Path
from typing import Any, override

import numpy as np
import pytest

from sbmlsim.fit import (
    FitData,
    FitMapping,
    FitMappingCollection,
    FitParameter,
    FitSettings,
)
from sbmlsim.fit.core_problem import CoreProblemError, derive_of, observe_of
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import ParameterScaleType
from sbmlsim.fit.problem_contract import fit_problem, group_customs
from sbmlsim.simulation.observables import Custom, Formula, Observable
from sbmlsim.simulator import Simulator
from tests.fit.core_studies import mapping_weighting, zero_problem
from tests.fit.hooks import Squared, derived_answers
from tests.fit.test_scalar_mappings import CustomStudy
from tests.project_toy.fitting import FIT_DEFINITIONS


def _toy(**kwargs: object) -> OptimizationProblem:
    """Get the problem of the decay of the toy project."""
    definition = FIT_DEFINITIONS["DECAY"]
    return OptimizationProblem(
        "decay",
        definition.collections(),
        definition.parameters,
        base_path=definition.base_path,
        data_path=definition.data_path,
        **kwargs,  # ty: ignore[invalid-argument-type]
    )


@pytest.mark.parametrize("name", ["engine", "jit_optimization"])
def test_a_problem_has_no_engine_and_no_level(name: str) -> None:
    """A fit evaluates in the engine core, `engine` and `jit_optimization` are gone."""
    with pytest.raises(TypeError, match=name):
        _toy(**{name: "core"})


def test_the_simulator_of_the_experiments_runs_on_the_engine_core() -> None:
    """The simulator of the experiments of a fit is one of the engine core."""
    problem = _toy()
    problem.initialize(FitSettings())

    problem.set_simulator(Simulator(n_workers=1))
    simulator = problem.runner_initialized.simulator
    assert simulator is not None
    assert simulator.engine == "core"


def test_a_problem_the_engine_does_not_fit_is_refused_when_it_is_initialized(
    tmp_path: Path,
) -> None:
    """The refusal names the gaps and keeps the document and the resolved problem."""
    problem = zero_problem(tmp_path, "fm_urine", weights=float("inf"))

    with pytest.raises(CoreProblemError) as raised:
        problem.initialize(mapping_weighting())

    refusal = raised.value
    assert refusal.kind == "gap"
    assert [code for code, _ in refusal.gaps] == ["weights"]
    assert "'inf'" in str(refusal)
    assert refusal.document is not None
    assert refusal.document["contract"] == "fitproblem/1.1"
    assert refusal.problem is not None
    assert not problem.is_initialized


def test_the_problem_of_the_engine_is_built_by_initialize() -> None:
    """`core` is the problem of sbmlsim-core, which a pickled problem builds again."""
    problem = _toy()
    with pytest.raises(ValueError, match="must be initialized"):
        _ = problem.core
    problem.initialize(FitSettings())
    x = problem.to_scale(problem.xmodel)
    residuals = np.asarray(problem.residuals(x))
    assert problem.core.n_residuals == residuals.size

    restored = pickle.loads(pickle.dumps(problem))
    assert restored._core is None
    restored.initialize(FitSettings())
    np.testing.assert_array_equal(np.asarray(restored.residuals(x)), residuals)


def test_a_problem_without_hosts_asks_none() -> None:
    """A problem without `Custom` observables and hybridizations answers nothing."""
    problem = _toy()
    problem.initialize(FitSettings())

    assert observe_of(problem) is None
    assert derive_of(problem) is None


def test_the_complete_data_has_every_mapping() -> None:
    """The complete data of an evaluation has a value of every key per mapping."""
    problem = _toy()
    problem.initialize(FitSettings())

    data = problem.residuals(problem.to_scale(problem.xmodel), complete_data=True)

    assert isinstance(data, dict)
    n = len(problem.mapping_keys)
    assert set(data) == {
        "x_obs",
        "y_obs",
        "y_obsip",
        "residuals",
        "weights_curve",
        "residuals_weighted",
        "res_abs",
        "res_norm",
        "cost",
    }
    assert all(len(values) == n for values in data.values())
    for k in range(n):
        assert len(data["y_obsip"][k]) == len(problem.y_references[k])
    # the curve of a report is the output of the simulation, not the data
    assert len(data["x_obs"][0]) > len(problem.x_references[0])


def _derived(tmp_path: Path) -> OptimizationProblem:
    """Get the problem whose rate is a function of python of an external parameter."""
    from scripts import fit_fixtures

    case = next(c for c in fit_fixtures.CASES if c.name == "gap_derived")
    problem, settings = case.build(tmp_path)
    problem.initialize(settings)
    return problem


def test_the_derived_values_are_answered_by_the_host(tmp_path: Path) -> None:
    """The engine asks the hook for the rate, which reads the external parameter."""
    problem = _derived(tmp_path)
    (hook,) = problem.hybridizations
    assert isinstance(hook, Squared)
    theta = 1.3

    asked = derived_answers(problem, np.array([theta]))

    assert asked
    for point in asked:
        assert point["values"][hook.factor] == pytest.approx(theta)
        assert set(point["derived"]) == set(hook.targets())


def test_a_problem_of_derived_values_has_the_differences_as_its_jacobian(
    tmp_path: Path,
) -> None:
    """The sensitivities of a host are no derivatives: they are refused by name."""
    problem = _derived(tmp_path)
    x = problem.to_scale(problem.xmodel)

    assert "the host derives" in (problem.refused_jacobian or "")
    jacobian, of, step = problem.jacobian(x)
    assert of == "central_differences"
    assert step > 0.0
    assert jacobian.shape == (len(problem.y_references[0]), 1)
    with pytest.raises(ValueError, match="the host derives"):
        problem.jacobian(x, of="sensitivities")


def test_the_optimizer_jacobian_is_one_of_the_whole_vector() -> None:
    """The jacobian an optimizer steps with has a row per residual."""
    problem = _toy()
    problem.initialize(FitSettings(parameter_scale=ParameterScaleType.LOG10))
    x = problem.to_scale(problem.xmodel)

    jacobian = problem.optimizer_jacobian(x)

    assert jacobian.shape == (len(problem.residuals(x)), len(problem.pids))
    assert np.all(np.isfinite(jacobian))


def doubled_peak(time: np.ndarray, values: dict[str, Any]) -> float:
    """Twice the peak of [C], another function of the id `peak`."""
    return 2.0 * float(np.max(values["[C]"]))


class DoubledPeakStudy(CustomStudy):
    """`CustomStudy` whose `Custom` observable of the id `peak` is twice its peak.

    It reads the observable by a `Formula` of its own, `half_peak`, and defines
    an observable `peak__0`, the name a renamed `peak` of the first group would
    take.
    """

    @override
    def observables(self) -> dict[str, Observable]:
        peak = Custom("peak", doubled_peak, "mg/l", symbols=["[C]", "V"])
        half = Formula("half_peak", "peak / 2", unit="mg/l")
        taken = Formula("peak__0", "[C]", unit="mg/l")
        return {
            **super().observables(),
            "peak": peak,
            "half_peak": half,
            "peak__0": taken,
        }

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        half = FitMapping(
            self,
            reference=FitData(
                self, dataset="tab", xid=None, yid="cmax", yid_sd="cmax_sd"
            ),
            observable=FitData(self, task="task_single", xid=None, yid="half_peak"),
        )
        return {**super().fit_mappings(), "fm_half": half}


def _peaks(tmp_path: Path, doubled: list[str]) -> OptimizationProblem:
    """Get the problem of the peaks of `CustomStudy` and of `DoubledPeakStudy`."""
    return OptimizationProblem(
        "two_peaks",
        [
            FitMappingCollection(experiment=CustomStudy, mappings=["fm_peak"]),
            FitMappingCollection(experiment=DoubledPeakStudy, mappings=doubled),
        ],
        [
            FitParameter(
                pid="V", lower_bound=1.0, upper_bound=19.0, start_value=10.0, unit="l"
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
    )


def test_two_experiments_define_a_custom_observable_of_one_id_alike_or_not(
    tmp_path: Path,
) -> None:
    """Every group is answered with the `Custom` observable of its own experiment.

    The two experiments define `peak` differently, so the observable of each
    is the one of its group in the document: `peak__1` in the second one and,
    since the second experiment defines an observable `peak__0`, `peak__0_` in
    the first one. The ids are computed once per problem.
    """
    problem = _peaks(tmp_path, ["fm_peak"])
    problem.initialize(FitSettings(parameter_scale=ParameterScaleType.LINEAR))
    assert group_customs(problem) is group_customs(problem)
    document = fit_problem(problem)
    keys = [(m["experiment"], m["mapping"], m["y"]["id"]) for m in document["mappings"]]
    assert keys == [
        ("CustomStudy", "fm_peak", "peak__0_"),
        ("DoubledPeakStudy", "fm_peak", "peak__1"),
    ]
    predictions = problem.predictions(np.array([10.0]), problem.indices())
    single, doubled = (predictions[k] for k in problem.indices())
    np.testing.assert_allclose(doubled, 2.0 * single, rtol=1e-12)


def test_a_renamed_custom_observable_takes_no_name_of_an_entity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A renamed `peak` skips the name of an entity of a model, e.g. a parameter `peak__1`."""
    problem = _peaks(tmp_path, ["fm_peak"])
    problem.initialize(FitSettings(parameter_scale=ParameterScaleType.LINEAR))
    for model in {id(m): m for m in problem.models}.values():
        symbols = model.symbols
        taken = dataclasses.replace(
            symbols,
            parameters=type(symbols.parameters)([*symbols.parameters, "peak__1"]),
        )
        monkeypatch.setattr(model, "symbols", taken)
    problem.__dict__.pop("_group_customs", None)
    ids = [m["y"]["id"] for m in fit_problem(problem)["mappings"]]
    assert ids == ["peak__0_", "peak__1_"]


def test_a_formula_reads_a_renamed_custom_observable_by_its_new_id(
    tmp_path: Path,
) -> None:
    """The `Formula` `half_peak` of the second experiment reads its `peak` as `peak__1`.

    A formula which reads a `Custom` observable is no observable sbmlsim-core
    reads (the gap `observable`), so the problem is refused; the document of
    the refusal is the one sbmlsim writes, with the formula of the new id.
    """
    problem = _peaks(tmp_path, ["fm_peak", "fm_half"])
    with pytest.raises(CoreProblemError, match="peak__1") as raised:
        problem.initialize(FitSettings(parameter_scale=ParameterScaleType.LINEAR))
    document = raised.value.document
    assert document is not None
    (formula,) = [
        o
        for g in document["groups"]
        for o in g["scan"]["observables"]
        if o.get("id") == "half_peak"
    ]
    assert formula["formula"] == "peak__1 / 2"


def test_the_predictions_are_the_ones_of_the_complete_data() -> None:
    """`evaluations` are the evaluation of sbmlsim-core, the bits of a report."""
    problem = _toy()
    problem.initialize(FitSettings())
    x = problem.xmodel
    data = problem.residuals(problem.to_scale(x), complete_data=True)
    assert isinstance(data, dict)

    predictions = problem.predictions(x, problem.indices())

    for k in problem.indices():
        np.testing.assert_array_equal(predictions[k], np.asarray(data["y_obsip"][k]))


class _RefusingCurves:
    """The problem of the engine of a problem whose curves sbmlsim-core refuses."""

    def __init__(self, core: Any) -> None:
        self.core = core

    def __getattr__(self, name: str) -> Any:
        return getattr(self.core, name)

    def curves(self, x: Any) -> list[dict[str, Any]]:
        return [
            {**curve, "refused": "the own output reaches what the model carries not"}
            for curve in self.core.curves(x)
        ]


def test_a_mapping_whose_curve_is_refused_has_none_and_the_reason_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No curve of the data instead of the curve of the simulation, the reason logged."""
    problem = _toy()
    problem.initialize(FitSettings())
    problem._core = _RefusingCurves(problem.core)

    with caplog.at_level("WARNING", logger="sbmlsim.fit.optimization"):
        data = problem.residuals(problem.to_scale(problem.xmodel), complete_data=True)

    assert isinstance(data, dict)
    for k in problem.indices():
        assert data["x_obs"][k].size == 0
        assert data["y_obs"][k].size == 0
        assert len(data["y_obsip"][k]) == len(problem.y_references[k])
    assert "has no curve of its simulation" in caplog.text
    assert "carries not" in caplog.text


def test_a_problem_of_equal_bounds_evaluates_and_refuses_an_optimization(
    tmp_path: Path,
) -> None:
    """Equal bounds hold a parameter at its value: a report evaluates it, a fit refuses it."""
    from sbmlsim.fit.options import OptimizationAlgorithmType
    from sbmlsim.fit.runner import run_optimization
    from scripts import fit_fixtures

    case = next(c for c in fit_fixtures.CASES if c.name == "gap_parameter_equal_bounds")
    problem, settings = case.build(tmp_path)
    problem.initialize(settings)
    x = problem.to_scale(problem.xmodel)
    assert np.all(np.isfinite(np.asarray(problem.residuals(x))))

    with pytest.raises(ValueError, match="equal bounds"):
        run_optimization(
            problem, settings, size=1, algorithm=OptimizationAlgorithmType.LEAST_SQUARE
        )


def test_fit_recompiles_edited_models_with_their_actual_backend() -> None:
    """Cost and evaluation models use the loaded model's backend."""
    from sbmlsim.fit import core_problem
    from sbmlsim.model import model_core

    problem = _toy()
    problem.initialize(FitSettings())
    point = problem.to_scale(problem.xmodel)
    expected, _ = problem.core.residuals(point)
    for model in {id(m): m for m in problem.models}.values():
        model.loaded = model_core.runtime("native-c").load_sbml(model.engine_sbml())
    assert core_problem.model_runtime(problem).backend == "native-c"
    handle = core_problem.document_problem(problem)
    actual, _ = handle.residuals(point)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-12)

    from types import SimpleNamespace

    problem.models.append(
        SimpleNamespace(loaded=SimpleNamespace(backend="wasmtime-jit"))
    )
    with pytest.raises(ValueError, match="mixed model backends"):
        core_problem.model_runtime(problem)
    assert core_problem.model_runtime(problem, "native-c").backend == "native-c"
