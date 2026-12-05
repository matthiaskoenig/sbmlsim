"""A PEtab problem read, simulated and evaluated in sbmlsim-core.

The values of the core are the ones of the python reader at tight tolerances
of the integrator, where the two integrators agree.
"""

from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from sbmlsim.fit.options import DataAtChangeType, FitSettings, ParameterScaleType
from sbmlsim.fit.parameters import ParameterSet
from sbmlsim.fit.petab_v2 import (
    chi2,
    core,
    log_likelihood,
    log_prior,
    unnorm_log_posterior,
)
from sbmlsim.fit.petab_v2.reader import PetabReader
from tests.fit.test_petab_v2_reader import write_problem

#: the integrator of a comparison of the core with python, where both agree
TIGHT = FitSettings(
    parameter_scale=ParameterScaleType.LINEAR,
    absolute_tolerance=1e-12,
    relative_tolerance=1e-10,
    data_at_change=DataAtChangeType.AFTER,
)

#: the relative difference of a value of the core and of python at `TIGHT`
RTOL = 1e-8


def _problem(directory: Path) -> Path:
    """Write a problem of two experiments, one of them of a condition."""
    return write_problem(
        directory,
        observables={"prey_o": "prey", "predator_o": "predator"},
        experiments={"e1": "cond1", "e2": None},
        conditions=[("cond1", "delta", "1.8")],
    )


def _python(path: Path, values: dict[str, float] | None = None) -> dict[str, float]:
    """Get the values of a problem read with `PetabReader`, at `TIGHT`."""
    reader = PetabReader.from_yaml(path)
    problem = reader.to_optimization_problem()
    problem.initialize(TIGHT)
    pset = reader.nominal_parameters(problem)
    if values is not None:
        pset = ParameterSet(
            pset.sid, {**pset.values, **values}, pset.units, provenance="test"
        )
    return {
        "llh": log_likelihood(problem, pset),
        "chi2": chi2(problem, pset),
        "log_prior": float(sum(log_prior(problem, pset).values())),
        "unnorm_log_posterior": unnorm_log_posterior(problem, pset),
    }


def test_the_core_evaluates_a_problem_as_python(tmp_path: Path) -> None:
    """llh, chi2, the priors and the posterior of the core are the ones of python."""
    path = _problem(tmp_path)
    expected = _python(path)

    evaluation = core.evaluate(path, settings=TIGHT)

    assert evaluation.failures == []
    assert evaluation.parameters == {"alpha": 1.3, "beta": 0.9}
    for name, value in expected.items():
        assert getattr(evaluation, name) == pytest.approx(value, rel=RTOL), name
    assert evaluation.log_priors == pytest.approx(
        {"alpha": -np.log(15.0), "beta": -np.log(15.0)}
    )
    measurements = pd.read_csv(tmp_path / "measurements.tsv", sep="\t")
    table = evaluation.simulations
    assert list(table.columns) == ["observableId", "experimentId", "time", "simulation"]
    assert table["observableId"].tolist() == measurements["observableId"].tolist()
    assert table["experimentId"].tolist() == measurements["experimentId"].tolist()
    assert evaluation.sigma == pytest.approx(np.full(len(measurements), 0.05))


def test_the_functions_of_a_file_evaluate_it_in_the_core(tmp_path: Path) -> None:
    """`log_likelihood` and its siblings take the YAML file of a problem."""
    path = _problem(tmp_path)
    evaluation = core.evaluate(path)

    assert log_likelihood(path) == evaluation.llh
    assert log_likelihood(str(path)) == evaluation.llh
    assert chi2(path) == evaluation.chi2
    assert log_prior(path) == evaluation.log_priors
    assert unnorm_log_posterior(path) == evaluation.unnorm_log_posterior


def test_the_core_evaluates_at_the_parameters(tmp_path: Path) -> None:
    """A set gives the estimated parameters, the others keep their nominal value."""
    path = _problem(tmp_path)
    expected = _python(path, {"alpha": 1.5})
    pset = ParameterSet("x", {"alpha": 1.5}, {"alpha": "dimensionless"})

    evaluation = core.evaluate(path, pset, settings=TIGHT)

    assert evaluation.parameters == {"alpha": 1.5, "beta": 0.9}
    assert evaluation.llh == pytest.approx(expected["llh"], rel=RTOL)
    assert evaluation.llh != pytest.approx(core.evaluate(path, settings=TIGHT).llh)
    assert core.evaluate(path, {"alpha": 1.5}).llh == log_likelihood(path, pset)


def test_a_problem_is_read_once_for_many_points(tmp_path: Path) -> None:
    path = _problem(tmp_path)
    problem = core.read_problem(path, TIGHT)

    first = core.evaluate(problem, {"alpha": 1.4})

    assert first.llh == core.evaluate(path, {"alpha": 1.4}, settings=TIGHT).llh
    with pytest.raises(ValueError, match="read_problem"):
        core.evaluate(problem, settings=TIGHT)


def test_a_parameter_the_problem_does_not_estimate_is_refused(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="gamma"):
        core.evaluate(_problem(tmp_path), {"gamma": 1.0})


def test_legacy_and_structured_simulation_tables_agree() -> None:
    """Both core APIs preserve identifiers, missing times and measurement order."""

    class LegacyProblem:
        nominal = (float(np.nextafter(1.0, 2.0)),)
        parameters = ("rate",)

        def evaluate(self, point: list[float]) -> dict:
            return {
                "llh": 0.0,
                "chi2": 0.0,
                "log_prior": 0.0,
                "log_priors": {},
                "unnorm_log_posterior": 0.0,
                "sigma": [1.0, 1.0],
                "failures": [],
                "simulation_table": (
                    "modelId\tobservableId\texperimentId\ttime\tsimulation\n"
                    f"002\t007\t\tNaN\t{point[0]}\n001\tNA\t001\t0.5\tNaN\n"
                ),
            }

    class StructuredProblem(LegacyProblem):
        simulation_metadata: ClassVar = {
            "modelId": ("002", "001"),
            "observableId": ("007", "NA"),
            "experimentId": ("", "001"),
            "time": (np.nan, 0.5),
        }

        def evaluate(
            self, point: list[float], *, simulation_table: bool = True
        ) -> dict:
            assert not simulation_table
            result = super().evaluate(point)
            del result["simulation_table"]
            result["simulated"] = np.array([point[0], np.nan])
            return result

    problem = StructuredProblem()
    first = core.evaluate(problem)
    expected = core.evaluate(LegacyProblem())
    pd.testing.assert_frame_equal(
        first.simulations, expected.simulations, check_exact=False, rtol=1e-15, atol=0
    )
    # The structured path keeps the original float without a decimal round trip.
    np.testing.assert_array_equal(
        first.simulations["simulation"], [problem.nominal[0], np.nan]
    )
    second = core.evaluate(problem, {"rate": 2.0})
    assert second.simulations.loc[0, "simulation"] == 2.0
    assert first.simulations.loc[0, "simulation"] == problem.nominal[0]


def test_native_c_evaluates_edited_petab_model(tmp_path: Path) -> None:
    """A condition edit compiles into the selected native backend."""
    path = _problem(tmp_path)
    loaded = core.read_problem(path, TIGHT, backend="native-c")
    assert loaded.model_provenance
    for provenance in loaded.model_provenance.values():
        assert provenance["backend"] == "native-c"
        assert Path(provenance["native_c"]["library_path"]).is_file()
    expected = core.evaluate(path, settings=TIGHT)
    for result in (
        core.evaluate(loaded),
        core.evaluate(path, settings=TIGHT, backend="native-c"),
    ):
        assert result.llh == pytest.approx(expected.llh, rel=RTOL)
        np.testing.assert_allclose(
            result.simulations["simulation"],
            expected.simulations["simulation"],
            rtol=RTOL,
        )
    with pytest.raises(ValueError, match="when loading"):
        core.evaluate(loaded, backend="wasmtime-jit")
