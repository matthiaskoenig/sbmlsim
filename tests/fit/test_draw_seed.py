"""A fit of a model with draws of distrib draws them from its `draw_seed`."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit.core_problem import CoreProblemError
from sbmlsim.fit.objects import (
    FitData,
    FitMapping,
    FitMappingCollection,
    FitParameter,
    MappingKind,
)
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import FitSettings, ParameterScaleType
from sbmlsim.fit.parameters import ParameterSet
from sbmlsim.fit.petab_v2 import core, from_petab, to_petab, to_petab_problems
from sbmlsim.fit.petab_v2.gaps import GapKind, gaps_of_problem
from sbmlsim.fit.petab_v2.likelihood import log_likelihood, nominal_parameters
from sbmlsim.fit.runner import run_optimization
from sbmlsim.model import AbstractModel
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator
from sbmlsim.task import Task
from tests.simulator.models import DRAWS, sbml

#: the file of the model with a draw, written by the fixture
MODEL_PATH: dict[str, Path] = {}

#: the times and the data of the decay of `x`
TIMES = [0.0, 0.5, 1.0]
DATA = [2.0, 1.2, 0.75]

SETTINGS = FitSettings(parameter_scale=ParameterScaleType.LINEAR)


class DrawsExperiment(SimulationExperiment):
    """The decay of `x` at the drawn rate `k`, without a seed of its own."""

    def models(self) -> dict[str, AbstractModel | Path]:
        return {"m": AbstractModel(source=MODEL_PATH["path"])}

    def datasets(self) -> dict[str, DataSet]:
        df = pd.DataFrame(
            {"time": TIMES, "time_unit": "s", "x": DATA, "x_unit": "dimensionless"}
        )
        return {"d": DataSet.from_df(df, ureg=self.ureg)}

    def simulations(self) -> dict[str, Simulation]:
        return {"s": Simulation(end=1.0)}

    def tasks(self) -> dict[str, Task]:
        return {"t": Task(model="m", simulation="s")}

    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            "fm": FitMapping(
                self,
                reference=FitData(self, dataset="d", xid="time", yid="x"),
                observable=FitData(self, task="t", xid="time", yid="x"),
            )
        }


@pytest.fixture(autouse=True)
def model_path(tmp_path: Path) -> Path:
    """Write the model with the draw of `k`."""
    MODEL_PATH["path"] = tmp_path / "draws.xml"
    MODEL_PATH["path"].write_text(sbml(DRAWS), encoding="utf-8")
    return MODEL_PATH["path"]


def _problem(tmp_path: Path, draw_seed: int | None) -> OptimizationProblem:
    """Get the problem which fits `x0` of the model with a draw."""
    return OptimizationProblem(
        opid="draws",
        mapping_collections=[
            FitMappingCollection(experiment=DrawsExperiment, mappings=["fm"])
        ],
        fit_parameters=[
            FitParameter(
                pid="x0",
                lower_bound=0.1,
                upper_bound=10.0,
                start_value=1.0,
                unit="dimensionless",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
        draw_seed=draw_seed,
    )


def _residuals(problem: OptimizationProblem, x0: float) -> np.ndarray:
    """Get the residuals of the problem at a value of `x0`."""
    return np.asarray(problem.residuals(np.array([x0])), dtype=float)


def test_a_fit_with_a_draw_seed_is_reproducible(tmp_path: Path) -> None:
    """The same draw seed gives the same residuals and the same fit."""
    fits = []
    for _ in range(2):
        problem = _problem(tmp_path, 7)
        problem.initialize(SETTINGS)
        result = run_optimization(
            problem, settings=SETTINGS, size=2, seed=1, show_progress=False
        )
        fits.append((_residuals(problem, 2.0), result.xopt, result.df_fits.cost))
    np.testing.assert_array_equal(fits[0][0], fits[1][0])
    np.testing.assert_array_equal(fits[0][1], fits[1][1])
    np.testing.assert_array_equal(fits[0][2], fits[1][2])


def test_the_draws_of_a_fit_are_the_ones_of_its_draw_seed(tmp_path: Path) -> None:
    """The condition 0 draws from the draw seed itself, as a simulation of the seed."""
    problem = _problem(tmp_path, 7)
    problem.initialize(SETTINGS)
    other = _problem(tmp_path, 8)
    other.initialize(SETTINGS)
    assert not np.array_equal(_residuals(problem, 2.0), _residuals(other, 2.0))

    def residuals_of(seed: int) -> np.ndarray:
        """Get the residuals of a simulation of the seed, of other tolerances."""
        simulated = Simulator().simulate(
            MODEL_PATH["path"],
            Simulation(end=1.0, times=TIMES, preinit_changes={"x0": 2.0}, seed=seed),
        )
        return np.abs(simulated.values[:, simulated.columns.index("x")] - DATA)

    # the tolerances of the fit are not the ones of the simulator, a draw of
    # another seed moves the residuals by a hundred times more
    fitted = np.abs(_residuals(problem, 2.0))
    np.testing.assert_allclose(fitted, residuals_of(7), rtol=1e-4, atol=1e-12)
    assert np.max(np.abs(fitted - residuals_of(8))) > 1e-2


def test_the_draw_seed_is_pickled_with_the_problem(tmp_path: Path) -> None:
    """A problem in a worker draws what the problem draws."""
    problem = _problem(tmp_path, 2**63 + 5)
    assert pickle.loads(pickle.dumps(problem)).draw_seed == 2**63 + 5


def test_without_a_draw_seed_the_fit_is_refused(tmp_path: Path) -> None:
    """A problem of a model with draws names the draws and the draw seed to give."""
    problem = _problem(tmp_path, None)
    with pytest.raises(CoreProblemError, match=r"k__0.*draw_seed"):
        problem.initialize(SETTINGS)


def test_a_draw_seed_is_an_integer_of_64_bits(tmp_path: Path) -> None:
    """A draw seed is checked as the seed of a simulation."""
    with pytest.raises(ValueError, match=r"\[0, 2\^64\)"):
        _problem(tmp_path, -1)


class TwoSimulationsExperiment(DrawsExperiment):
    """Two simulations of the data, the first with a seed of its own."""

    def simulations(self) -> dict[str, Simulation]:
        return {"s1": Simulation(end=1.0, seed=99), "s2": Simulation(end=1.0)}

    def tasks(self) -> dict[str, Task]:
        return {
            "t1": Task(model="m", simulation="s1"),
            "t2": Task(model="m", simulation="s2"),
        }

    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            f"fm{i}": FitMapping(
                self,
                reference=FitData(self, dataset="d", xid="time", yid="x"),
                observable=FitData(self, task=f"t{i}", xid="time", yid="x"),
            )
            for i in (1, 2)
        }


def test_every_simulation_of_a_fit_draws_from_its_child_seed(tmp_path: Path) -> None:
    """Simulation `i` draws from `child_seed(draw_seed, i)`, not from a seed of its own."""
    from sbmlsim.simulation.definition import child_seed

    problem = _problem(tmp_path, 7)
    problem.mapping_collections = [
        FitMappingCollection(
            experiment=TwoSimulationsExperiment, mappings=["fm1", "fm2"]
        )
    ]
    problem.initialize(SETTINGS)
    fitted = np.abs(_residuals(problem, 2.0)).reshape(2, len(TIMES))

    def residuals_of(seed: int) -> np.ndarray:
        simulated = Simulator().simulate(
            MODEL_PATH["path"],
            Simulation(end=1.0, times=TIMES, preinit_changes={"x0": 2.0}, seed=seed),
        )
        return np.abs(simulated.values[:, simulated.columns.index("x")] - DATA)

    np.testing.assert_allclose(fitted[0], residuals_of(7), rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(
        fitted[1], residuals_of(child_seed(7, 1)), rtol=1e-4, atol=1e-12
    )
    assert np.max(np.abs(fitted[0] - residuals_of(99))) > 1e-2


def test_the_draw_seed_is_recorded_with_the_fit() -> None:
    """The provenance of a fit keeps its draw seed."""
    from sbmlsim.fit.provenance import FitProvenance, create_provenance

    provenance = create_provenance(
        arguments={},
        seed=1,
        run_seeds=[None],
        base_path=Path(),
        files=[],
        start_values={},
        sources=[],
        draw_seed=2**64 - 1,
    )
    assert FitProvenance.from_dict(provenance.to_dict()).draw_seed == 2**64 - 1


# --- PEtab ---


def _two_simulations(tmp_path: Path, draw_seed: int | None) -> OptimizationProblem:
    """Get the initialized problem of two simulations of the model with a draw."""
    problem = _problem(tmp_path, draw_seed)
    problem.mapping_collections = [
        FitMappingCollection(
            experiment=TwoSimulationsExperiment, mappings=["fm1", "fm2"]
        )
    ]
    problem.initialize(SETTINGS)
    return problem


def _without_draw_seed(yaml_file: Path) -> None:
    """Remove the draw seed from the extension `sbmlsim` of a problem."""
    config = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    del config["extensions"]["sbmlsim"]["draw_seed"]
    yaml_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def test_the_petab_export_carries_the_draw_seed(tmp_path: Path) -> None:
    """The extension `sbmlsim` holds the draw seed, the problem read back has it."""
    problem = _two_simulations(tmp_path, 2**63 + 5)
    yaml_file = to_petab(problem, tmp_path / "petab", settings=SETTINGS)

    config = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    assert config["extensions"]["sbmlsim"]["draw_seed"] == 2**63 + 5
    read, _ = from_petab(yaml_file)
    assert read.draw_seed == 2**63 + 5


def test_a_petab_round_trip_of_draws_keeps_the_log_likelihood(tmp_path: Path) -> None:
    """The problem, its export in sbmlsim-core and the problem read back agree to 1e-9."""
    problem = _two_simulations(tmp_path, 7)
    yaml_file = to_petab(problem, tmp_path / "petab", settings=SETTINGS)
    read, read_settings = from_petab(yaml_file, opid="read")
    read.initialize(read_settings)

    nominal = nominal_parameters(problem)
    shifted = ParameterSet(sid="shifted", values={"x0": 2.0})
    for pset in [nominal, shifted]:
        expected = log_likelihood(problem, pset)
        assert log_likelihood(yaml_file, pset) == pytest.approx(expected, rel=1e-9)
        assert log_likelihood(read, pset) == pytest.approx(expected, rel=1e-9)
    # the draws move the log-likelihood: another draw seed gives another one
    other = _two_simulations(tmp_path, 8)
    assert log_likelihood(other, shifted) != pytest.approx(
        log_likelihood(problem, shifted), rel=1e-6
    )


def test_the_experiment_i_of_petab_draws_from_its_child_seed(tmp_path: Path) -> None:
    """sbmlsim-core simulates the experiment `i` of the export with `child_seed(draw_seed, i)`."""
    from sbmlsim.simulation.definition import child_seed

    problem = _two_simulations(tmp_path, 7)
    yaml_file = to_petab(problem, tmp_path / "petab", settings=SETTINGS)
    table = core.evaluate(yaml_file, {"x0": 2.0}).simulations

    def simulated(seed: int) -> np.ndarray:
        """Get `x` of a simulation of the seed, of other tolerances."""
        result = Simulator().simulate(
            MODEL_PATH["path"],
            Simulation(end=1.0, times=TIMES, preinit_changes={"x0": 2.0}, seed=seed),
        )
        return result.values[:, result.columns.index("x")]

    experiments = list(dict.fromkeys(table["experimentId"]))
    assert len(experiments) == 2
    for i, experiment in enumerate(experiments):
        values = table.loc[table["experimentId"] == experiment, "simulation"]
        np.testing.assert_allclose(
            values.to_numpy(), simulated(child_seed(7, i)), rtol=1e-4, atol=1e-12
        )
    # the seed of the simulation of an experiment draws nothing in a fit
    first = table.loc[table["experimentId"] == experiments[0], "simulation"]
    assert np.max(np.abs(first.to_numpy() - simulated(99))) > 1e-2


def test_a_petab_problem_of_draws_without_a_draw_seed_is_refused(
    tmp_path: Path,
) -> None:
    """Without the draw seed of the extension the draws are named, nothing is drawn."""
    problem = _two_simulations(tmp_path, 7)
    yaml_file = to_petab(problem, tmp_path / "petab", settings=SETTINGS)
    _without_draw_seed(yaml_file)

    with pytest.raises(ValueError, match=r"k__0.*seed"):
        log_likelihood(yaml_file)
    read, read_settings = from_petab(yaml_file)
    assert read.draw_seed is None
    with pytest.raises(CoreProblemError, match=r"k__0.*draw_seed"):
        read.initialize(read_settings)


def test_the_draw_seed_is_a_gap_of_the_extension(tmp_path: Path) -> None:
    """PEtab has no seed: the export of a problem with draws names the gap."""
    gaps = {gap.id: gap for gap in gaps_of_problem(_two_simulations(tmp_path, 7))}
    assert gaps["draw-seed"].kind == GapKind.EXTENSION
    assert "draw-order" not in gaps


def test_a_problem_of_other_experiments_draws_other_draws(tmp_path: Path) -> None:
    """A training problem without the first simulation of the fit names the gap."""
    problem = _problem(tmp_path, 7)
    problem.mapping_collections = [
        FitMappingCollection(
            experiment=TwoSimulationsExperiment,
            mappings=["fm1"],
            kind=MappingKind.VALIDATION,
        ),
        FitMappingCollection(experiment=TwoSimulationsExperiment, mappings=["fm2"]),
    ]
    problem.initialize(SETTINGS)
    assert "draw-order" not in {gap.id for gap in gaps_of_problem(problem)}

    exporters = to_petab_problems(problem, tmp_path / "petab", settings=SETTINGS)

    training = {gap.id: gap for gap in exporters["training"].gaps}
    assert training["draw-order"].kind == GapKind.LOSSY
    # the validation problem has the simulation 0 of the fit alone
    assert "draw-order" not in {gap.id for gap in exporters["validation"].gaps}


# --- the targets of the parameters ---

#: a model whose draw reads a parameter, the mean `mu`, and whose rate `kd`
#: follows the draw
MEAN = """
model mean
  mu = 1
  k = normal(mu, 0.1)
  kd = 2 * k
  x0 = 1
  x = x0
  x' = -kd * x
end
"""


def _fit_of(
    tmp_path: Path, pid: str, start_value: float | None, draw_seed: int = 7
) -> OptimizationProblem:
    """Get the problem which fits a parameter of the model `MEAN`."""
    MODEL_PATH["path"] = tmp_path / "mean.xml"
    MODEL_PATH["path"].write_text(sbml(MEAN), encoding="utf-8")
    return OptimizationProblem(
        opid="mean",
        mapping_collections=[
            FitMappingCollection(experiment=DrawsExperiment, mappings=["fm"])
        ],
        fit_parameters=[
            FitParameter(
                pid=pid,
                lower_bound=0.1,
                upper_bound=10.0,
                start_value=start_value,
                unit="dimensionless",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
        draw_seed=draw_seed,
    )


def test_a_parameter_the_draw_reads_is_fitted(tmp_path: Path) -> None:
    """A fit of the mean of `normal(mu, 0.1)` draws `k` around the fitted mean."""
    problem = _fit_of(tmp_path, "mu", None)
    problem.initialize(SETTINGS)
    assert problem.xmodel.tolist() == [1.0]

    def residuals_of(mu: float) -> np.ndarray:
        simulated = Simulator().simulate(
            MODEL_PATH["path"],
            Simulation(end=1.0, times=TIMES, preinit_changes={"mu": mu}, seed=7),
        )
        return np.abs(simulated.values[:, simulated.columns.index("x")] - DATA)

    for mu in (1.0, 1.5):
        np.testing.assert_allclose(
            np.abs(_residuals(problem, mu)), residuals_of(mu), rtol=1e-4, atol=1e-12
        )
    assert np.max(np.abs(residuals_of(1.5) - residuals_of(1.0))) > 1e-2


def test_a_parameter_of_a_drawn_value_is_refused(tmp_path: Path) -> None:
    """The drawn value itself is no parameter of a fit, its mean is."""
    problem = _fit_of(tmp_path, "k", 1.0)
    with pytest.raises(ValueError, match=r"'k'.*k__0.*reads instead, 'mu'") as info:
        problem.initialize(SETTINGS)
    assert "has no value as loaded" not in str(info.value)


def test_a_parameter_of_a_value_the_draws_move_starts_at_its_start(
    tmp_path: Path,
) -> None:
    """`kd = 2 k` is fitted as any initial assignment: its value replaces the draw's."""
    problem = _fit_of(tmp_path, "kd", 2.0)
    problem.initialize(SETTINGS)
    assert problem.xmodel.tolist() == [2.0]
    other = _fit_of(tmp_path, "kd", 2.0, draw_seed=8)
    other.initialize(SETTINGS)
    # the fitted `kd` does not depend on the draw of `k`
    np.testing.assert_array_equal(_residuals(problem, 2.5), _residuals(other, 2.5))

    without = _fit_of(tmp_path, "kd", None)
    with pytest.raises(ValueError, match=r"'kd'.*k__0.*start_value"):
        without.initialize(SETTINGS)


def test_a_fixed_value_of_a_value_the_draws_move_is_set(tmp_path: Path) -> None:
    """A fixed value of `kd`, e.g. of an adopted fit, replaces the draw's."""
    residuals = []
    for draw_seed in (7, 8):
        problem = _fit_of(tmp_path, "x0", None, draw_seed=draw_seed)
        problem.fixed_values = {"kd": 2.5}
        problem.initialize(SETTINGS)
        residuals.append(_residuals(problem, 2.0))
    np.testing.assert_array_equal(residuals[0], residuals[1])


def test_a_fixed_value_of_a_drawn_value_is_refused(tmp_path: Path) -> None:
    """A fixed value of `k` would replace the draw, as a parameter of it would."""
    problem = _fit_of(tmp_path, "x0", None)
    problem.fixed_values = {"k": 1.2}
    with pytest.raises(ValueError, match=r"fixed value of 'k'.*k__0.*'mu'"):
        problem.initialize(SETTINGS)


#: a model whose initial amount of `S` is drawn, at which `x` decays
DRAWN_SPECIES = """
model drawn_species
  compartment V = 2;
  species S in V;
  S = normal(1, 0.1);
  x0 = 1
  x = x0
  x' = -S * x
end
"""


def test_a_parameter_of_the_concentration_of_a_drawn_species_is_refused(
    tmp_path: Path,
) -> None:
    """`[S]` of a drawn `S` is the drawn value as well."""
    MODEL_PATH["path"] = tmp_path / "species.xml"
    MODEL_PATH["path"].write_text(sbml(DRAWN_SPECIES), encoding="utf-8")
    problem = OptimizationProblem(
        opid="species",
        mapping_collections=[
            FitMappingCollection(experiment=DrawsExperiment, mappings=["fm"])
        ],
        fit_parameters=[
            FitParameter(
                pid="cS",
                target="[S]",
                lower_bound=0.1,
                upper_bound=10.0,
                start_value=0.5,
                unit="dimensionless",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
        draw_seed=7,
    )
    with pytest.raises(ValueError, match=r"'cS' writes '\[S\]'.*S__0"):
        problem.initialize(SETTINGS)


def test_a_petab_round_trip_of_a_value_the_draws_move(tmp_path: Path) -> None:
    """The parameter of `kd` replaces the initial assignment in sbmlsim-core's PEtab too."""
    problem = _fit_of(tmp_path, "kd", 2.0)
    problem.initialize(SETTINGS)
    yaml_file = to_petab(problem, tmp_path / "petab", settings=SETTINGS)
    read, read_settings = from_petab(yaml_file, opid="read")
    read.initialize(read_settings)
    for kd in (2.0, 2.5):
        pset = ParameterSet(sid="kd", values={"kd": kd})
        expected = log_likelihood(problem, pset)
        assert log_likelihood(yaml_file, pset) == pytest.approx(expected, rel=1e-9)
        assert log_likelihood(read, pset) == pytest.approx(expected, rel=1e-9)
