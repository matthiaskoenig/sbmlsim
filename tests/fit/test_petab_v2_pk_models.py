"""The PEtab export of problems shaped like the PK models of pkdb_models.

The studies of the module are a one-compartment model with a urine
compartment as an SBML file, which the export writes, with what the
experiments of pkdb_models use and the export once refused or wrote wrong:
an id of a `StrEnum` as the y of a fit mapping and numpy numbers in the
changes of a simulation (#916), a condition which sets a parameter of the
fit (#917), an observable of the experiment (#918), a second model (#919)
and data without errors (#920).
"""

from enum import StrEnum
from pathlib import Path
from typing import ClassVar, cast

import numpy as np
import pandas as pd
import petab.v2 as petab_v2
import pytest
import sympy as sp
import yaml

from sbmlsim import Q
from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit import FitData, FitMapping, FitMappingCollection, FitParameter
from sbmlsim.fit.objects import MappingKind, NoiseModel, NoiseParameter
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import FitSettings
from sbmlsim.fit.petab_v2 import (
    PetabExporter,
    core,
    from_petab,
    log_likelihood,
    to_petab,
    to_petab_problems,
)
from sbmlsim.fit.petab_v2.export import YAML_FILE
from sbmlsim.fit.petab_v2.extension import SbmlsimExtension, extension_of, plain
from sbmlsim.fit.petab_v2.likelihood import NOISE_PLACEHOLDER, noise_model_of
from sbmlsim.fit.petab_v2.reader import PetabReader
from sbmlsim.fit.petab_v2.readme import README_FILE
from sbmlsim.model import AbstractModel
from sbmlsim.simulation import Change, Formula, Observable, Scan, Simulation
from sbmlsim.task import Task
from tests.simulator.models import sbml_pk

#: the times of the data, in hours
TIMES = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
#: the number of subjects of every point of the data with standard errors
COUNTS = np.array([4, 4, 9, 9, 16, 16, 25])


class Sids(StrEnum):
    """The selections of the model, as the experiments of pkdb_models name them."""

    C = "[C]"
    AURINE = "Aurine"


class PKFileStudy(SimulationExperiment):
    """A dose of 100 mg of the one-compartment model of a file.

    The concentration is data without errors, the urine is data with
    standard deviations of an observable of the experiment, in grams.
    """

    #: the file of the model, see `models`
    MODEL: ClassVar[Path | None] = None

    def models(self) -> dict[str, AbstractModel | Path]:
        assert self.MODEL is not None
        return {"m": AbstractModel(source=self.MODEL)}

    def datasets(self) -> dict[str, DataSet]:
        conc = pd.DataFrame({"time": TIMES, "C": 8.0 * np.exp(-0.2 * TIMES)})
        urine = 0.08 * (1.0 - np.exp(-0.2 * TIMES))
        aurine = pd.DataFrame(
            {"time": TIMES, "urine": urine, "urine_sd": 0.1 * urine + 0.001}
        )
        conc_se = conc.assign(C_se=0.05 * conc["C"], n=COUNTS)
        return {
            "conc_se": DataSet.from_df(
                conc_se, udict={"time": "hr", "C": "mg/l"}, ureg=self.ureg
            ),
            "conc": DataSet.from_df(
                conc, udict={"time": "hr", "C": "mg/l"}, ureg=self.ureg
            ),
            "urine": DataSet.from_df(
                aurine, udict={"time": "hr", "urine": "g"}, ureg=self.ureg
            ),
        }

    def simulations(self) -> dict[str, Simulation | Scan]:
        return {
            "po": Simulation(
                end=24,
                steps=240,
                # a numpy number, as the experiments of pkdb_models compute them
                preinit_changes={"ka": Q(np.float64(1.5), "1/hr")},
                changes=[Change(0, {"PODOSE": Q(np.float64(100.0), "mg")})],
            )
        }

    def observables(self) -> dict[str, Observable]:
        return {
            "urine_twice": Formula("urine_twice", "2 * Aurine"),
            # an observable of an observable, converted from mg into g
            "urine_g": Formula("urine_g", "urine_twice / 2", unit="g"),
        }

    def tasks(self) -> dict[str, Task]:
        return {"task_po": Task(model="m", simulation="po")}

    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            "fm_conc": FitMapping(
                self,
                reference=FitData(self, dataset="conc", xid="time", yid="C"),
                observable=FitData(self, task="task_po", xid="time", yid=Sids.C),
            ),
            "fm_conc_se": FitMapping(
                self,
                reference=FitData(
                    self,
                    dataset="conc_se",
                    xid="time",
                    yid="C",
                    yid_se="C_se",
                    count="n",
                ),
                observable=FitData(self, task="task_po", xid="time", yid=Sids.C),
            ),
            "fm_urine": FitMapping(
                self,
                reference=FitData(
                    self, dataset="urine", xid="time", yid="urine", yid_sd="urine_sd"
                ),
                observable=FitData(self, task="task_po", xid="time", yid="urine_g"),
            ),
        }


class OtherModelStudy(PKFileStudy):
    """The study of a second model of the problem, e.g. of the female body."""

    MODEL: ClassVar[Path | None] = None


class SetsTheFitParameterStudy(PKFileStudy):
    """A study whose simulation sets the parameter `ke` the fit estimates."""

    def simulations(self) -> dict[str, Simulation | Scan]:
        return {
            "po": Simulation(
                end=24,
                steps=240,
                preinit_changes={"ke": Q(0.3, "1/hr")},
                changes=[Change(0, {"PODOSE": Q(100.0, "mg")})],
            )
        }


class ShareStudy(PKFileStudy):
    """The urine as the share of its largest value, a reduction over the time."""

    def observables(self) -> dict[str, Observable]:
        return {
            **super().observables(),
            "urine_share": Formula("urine_share", "Aurine / max(Aurine)"),
        }

    def fit_mappings(self) -> dict[str, FitMapping]:
        mappings = super().fit_mappings()
        mappings["fm_share"] = FitMapping(
            self,
            reference=FitData(self, dataset="share", xid="time", yid="share"),
            observable=FitData(self, task="task_po", xid="time", yid="urine_share"),
        )
        return mappings

    def datasets(self) -> dict[str, DataSet]:
        share = pd.DataFrame({"time": TIMES, "share": 1.0 - np.exp(-0.2 * TIMES)})
        return {
            **super().datasets(),
            "share": DataSet.from_df(
                share, udict={"time": "hr", "share": "dimensionless"}, ureg=self.ureg
            ),
        }


class ValidationStudy(PKFileStudy):
    """`PKFileStudy` as validation data."""


def _write_models(tmp_path: Path) -> None:
    """Write the two models of the studies."""
    PKFileStudy.MODEL = tmp_path / "pk.xml"
    PKFileStudy.MODEL.write_text(sbml_pk(urine=True), encoding="utf-8")
    OtherModelStudy.MODEL = tmp_path / "pk_female.xml"
    OtherModelStudy.MODEL.write_text(sbml_pk(ke=0.25, urine=True), encoding="utf-8")


def _problem(
    tmp_path: Path, collections: list[FitMappingCollection]
) -> OptimizationProblem:
    """Get the initialized problem of `ke` of the studies."""
    _write_models(tmp_path)
    problem = OptimizationProblem(
        "pk_models",
        collections,
        [
            FitParameter(
                pid="ke",
                lower_bound=0.01,
                upper_bound=1.0,
                start_value=0.2,
                unit="1/hr",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
    )
    # tolerances at which the integrators of sbmlsim and of PEtab agree
    problem.initialize(FitSettings(relative_tolerance=1e-10, absolute_tolerance=1e-12))
    return problem


def _core_agrees(problem: OptimizationProblem, yaml_file: Path) -> None:
    """Check the log-likelihood of an exported problem in sbmlsim and in PEtab.

    The log-likelihood of the problem, which sbmlsim evaluates with the
    observables of its experiments, is the one sbmlsim-core evaluates from
    the tables of PEtab, and the one of the problem read back.
    """
    evaluation = core.evaluate(yaml_file)
    assert evaluation.failures == []
    native = log_likelihood(problem)
    assert evaluation.llh == pytest.approx(native, rel=1e-8)
    read, settings = from_petab(yaml_file)
    read.initialize(settings)
    nominal = PetabReader.from_yaml(yaml_file).nominal_parameters(read)
    assert log_likelihood(read, nominal) == pytest.approx(native, rel=1e-8)


def _study_problem(tmp_path: Path) -> OptimizationProblem:
    return _problem(
        tmp_path,
        [FitMappingCollection(experiment=PKFileStudy, mappings=["fm_conc"])],
    )


def test_an_enum_and_numpy_numbers_are_written_as_plain_values(
    tmp_path: Path,
) -> None:
    """The YAML of the problem has the value of an enum and plain numbers (#916)."""
    problem = _study_problem(tmp_path)
    yaml_file = to_petab(problem, tmp_path / "petab")
    config = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    extension = config["extensions"]["sbmlsim"]
    (info,) = extension["observables"].values()
    assert info["yid_observable"] == "[C]"
    assert type(info["yid_observable"]) is str
    (experiment,) = extension["experiments"].values()
    simulation = experiment["simulation"]
    assert simulation["preinit_changes"]["ka"]["value"] == 1.5
    assert type(simulation["preinit_changes"]["ka"]["value"]) is float
    assert simulation["changes"][0]["values"]["PODOSE"]["value"] == 100.0


def test_the_extension_is_built_of_plain_values(tmp_path: Path) -> None:
    """The extension holds no enum and no numpy number before it is dumped (#916)."""
    problem = _study_problem(tmp_path)
    extension = extension_of(PetabExporter(problem).to_problem().config)
    assert extension is not None
    (info,) = extension.observables.values()
    assert type(info["yid_observable"]) is str
    (experiment,) = extension.experiments.values()
    value = experiment["simulation"]["preinit_changes"]["ka"]["value"]
    assert type(value) is float


def test_plain_converts_enums_numpy_and_tuples() -> None:
    """A value of the extension is of the types the safe dumper of YAML writes."""
    value = plain(
        {Sids.C: (np.int64(1), np.array([0.5, 1.0]), np.bool_(True), np.float32(2))}
    )
    assert value == {"[C]": [1, [0.5, 1.0], True, 2.0]}
    assert type(next(iter(value))) is str
    assert [type(v) for v in value["[C]"]] == [int, list, bool, float]
    extension = SbmlsimExtension(observables={"o": {"yid": Sids.AURINE}})
    assert type(extension.observables["o"]["yid"]) is str
    with pytest.raises(TypeError, match="plain values"):
        plain(object())


def _conflict_problem(tmp_path: Path) -> OptimizationProblem:
    """Get a problem whose validation data has a simulation which sets `ke`."""
    return _problem(
        tmp_path,
        [
            FitMappingCollection(experiment=PKFileStudy, mappings=["fm_conc"]),
            FitMappingCollection(
                experiment=SetsTheFitParameterStudy,
                mappings=["fm_conc"],
                kind=MappingKind.VALIDATION,
            ),
            FitMappingCollection(
                experiment=ValidationStudy,
                mappings=["fm_conc"],
                kind=MappingKind.VALIDATION,
            ),
        ],
    )


def test_a_condition_of_a_parameter_of_the_fit_raises(tmp_path: Path) -> None:
    """`unsupported="raise"` refuses the parameter in both tables (#917)."""
    problem = _conflict_problem(tmp_path)
    with pytest.raises(ValueError, match="condition-parameter") as error:
        to_petab_problems(problem, tmp_path / "petab")
    message = str(error.value)
    assert "SetsTheFitParameterStudy.fm_conc" in message
    assert "ke" in message


def test_skip_leaves_out_a_condition_of_a_parameter_of_the_fit(
    tmp_path: Path,
) -> None:
    """`unsupported="skip"` writes the problem without the experiment (#917)."""
    problem = _conflict_problem(tmp_path)
    exporters = to_petab_problems(problem, tmp_path / "petab", unsupported="skip")
    assert list(exporters) == ["training", "validation"]
    assert exporters["training"].skipped == {}
    skipped = {"condition-parameter": ["SetsTheFitParameterStudy.fm_conc"]}
    assert exporters["validation"].skipped == skipped

    directory = tmp_path / "petab" / "validation"
    read = petab_v2.Problem.from_yaml(directory / YAML_FILE)
    extension = extension_of(read.config)
    assert extension is not None
    assert extension.skipped == skipped
    experiments = {m.experiment_id for m in read.measurements}
    assert [str(e).split("_")[0] for e in experiments] == ["ValidationStudy"]
    readme = (directory / README_FILE).read_text(encoding="utf-8")
    assert "### `condition-parameter`, 1 fit mapping" in readme
    assert "- `SetsTheFitParameterStudy`: `fm_conc`" in readme


def test_an_observable_of_the_experiment_is_written_as_its_formula(
    tmp_path: Path,
) -> None:
    """The formula of an observable of the experiment in its unit (#918).

    `urine_g` is `urine_twice / 2` converted from mg into g, and `urine_twice`
    is `2 * Aurine`: the observable of PEtab is `Aurine` in grams.
    """
    problem = _problem(
        tmp_path,
        [FitMappingCollection(experiment=PKFileStudy, mappings=["fm_urine"])],
    )
    yaml_file = to_petab(problem, tmp_path / "petab")
    read = petab_v2.Problem.from_yaml(yaml_file)
    (observable,) = read.observables
    aurine = sp.Symbol("Aurine", real=True)
    assert sp.simplify(observable.formula - aurine / 1000) == 0
    extension = extension_of(read.config)
    assert extension is not None
    (info,) = extension.observables.values()
    assert info["y_unit"] == "gram"
    assert info["yid_observable"] is None
    _core_agrees(problem, yaml_file)


def test_an_observable_which_reduces_over_the_time_is_a_gap(tmp_path: Path) -> None:
    """PEtab has no formula of a reduction over the time (#918)."""
    problem = _problem(
        tmp_path,
        [FitMappingCollection(experiment=ShareStudy, mappings=["fm_conc", "fm_share"])],
    )
    with pytest.raises(ValueError, match="experiment-observable") as error:
        PetabExporter(problem).check()
    assert "ShareStudy.fm_share" in str(error.value)
    exporter = PetabExporter(problem, unsupported="skip")
    assert exporter.skipped == {"experiment-observable": ["ShareStudy.fm_share"]}
    assert [problem.mapping_keys[k] for k in exporter.indices] == ["fm_conc"]


class NoisyShareStudy(ShareStudy):
    """The share has a noise of the parameter `ka`, which `PKFileStudy` sets."""

    def fit_mappings(self) -> dict[str, FitMapping]:
        mappings = super().fit_mappings()
        mappings["fm_share"].noise = NoiseModel(
            formula="ka", parameters=(NoiseParameter(pid="ka", value=0.1),)
        )
        return mappings


def test_the_noise_of_a_mapping_left_out_is_no_row(tmp_path: Path) -> None:
    """A mapping another gap leaves out adds no parameter of its noise (#917).

    The noise parameter `ka` of the share, which PEtab cannot express, is no
    row of the table, so the simulation of `PKFileStudy`, which sets `ka`,
    is written.
    """
    problem = _problem(
        tmp_path,
        [
            FitMappingCollection(experiment=NoisyShareStudy, mappings=["fm_share"]),
            FitMappingCollection(experiment=PKFileStudy, mappings=["fm_conc"]),
        ],
    )
    exporter = PetabExporter(problem, unsupported="skip")
    assert exporter.skipped == {"experiment-observable": ["NoisyShareStudy.fm_share"]}
    assert [problem.experiment_keys[k] for k in exporter.indices] == ["PKFileStudy"]


def test_every_measurement_names_its_model(tmp_path: Path) -> None:
    """The measurements of a problem of two models name their model (#919)."""
    problem = _problem(
        tmp_path,
        [
            FitMappingCollection(
                experiment=PKFileStudy, mappings=["fm_conc", "fm_urine"]
            ),
            FitMappingCollection(experiment=OtherModelStudy, mappings=["fm_urine"]),
        ],
    )
    yaml_file = to_petab(problem, tmp_path / "petab")
    read = petab_v2.Problem.from_yaml(yaml_file)
    assert read.config is not None
    assert read.config.model_files is not None
    files = {
        model_id: Path(str(model.location)).name
        for model_id, model in read.config.model_files.items()
    }
    assert sorted(files.values()) == ["pk.xml", "pk_female.xml"]
    observables = {o.id: o.name for o in read.observables}
    for measurement in read.measurements:
        experiment = str(observables[measurement.observable_id]).split(".")[0]
        expected = "pk_female.xml" if experiment == "OtherModelStudy" else "pk.xml"
        assert files[str(measurement.model_id)] == expected
    _core_agrees(problem, yaml_file)


def test_the_measurements_of_one_model_name_it(tmp_path: Path) -> None:
    """The model id is written for a problem of one model, too (#919)."""
    yaml_file = to_petab(_study_problem(tmp_path), tmp_path / "petab")
    read = petab_v2.Problem.from_yaml(yaml_file)
    (model,) = read.models
    assert {m.model_id for m in read.measurements} == {model.model_id}


def test_data_without_errors_has_the_noise_of_its_scale(tmp_path: Path) -> None:
    """The noise of data without errors is the mean of its absolute values (#920).

    It is a noise parameter of every measurement, as for data with errors,
    and the log-likelihood of sbmlsim and of PEtab agree.
    """
    problem = _study_problem(tmp_path)
    (k,) = range(len(problem.mapping_keys))
    sigma = float(np.mean(np.abs(problem.y_references[k])))
    noise = noise_model_of(problem, k)
    assert noise.placeholders == (NOISE_PLACEHOLDER,)
    assert noise.placeholder_values == ((sigma,),) * len(TIMES)

    yaml_file = to_petab(problem, tmp_path / "petab")
    read = petab_v2.Problem.from_yaml(yaml_file)
    (observable,) = read.observables
    assert str(observable.noise_formula) == NOISE_PLACEHOLDER
    values = [float(cast(sp.Float, m.noise_parameters[0])) for m in read.measurements]
    assert values == pytest.approx([sigma] * len(TIMES), rel=1e-12)
    _core_agrees(problem, yaml_file)


def test_the_noise_of_standard_errors_is_their_standard_deviation(
    tmp_path: Path,
) -> None:
    """A standard error is the noise `SE * sqrt(count)` of its row.

    In the log-likelihood of sbmlsim and in the noise parameters of the
    export alike.
    """
    problem = _problem(
        tmp_path,
        [FitMappingCollection(experiment=PKFileStudy, mappings=["fm_conc_se"])],
    )
    (k,) = range(len(problem.mapping_keys))
    se = 0.05 * 8.0 * np.exp(-0.2 * TIMES)
    sd = se * np.sqrt(COUNTS)
    noise = noise_model_of(problem, k)
    values = [value for (value,) in noise.placeholder_values]
    assert values == pytest.approx(sd.tolist(), rel=1e-12)

    yaml_file = to_petab(problem, tmp_path / "petab")
    read = petab_v2.Problem.from_yaml(yaml_file)
    written = sorted(
        (m.time, float(cast(sp.Float, m.noise_parameters[0])))
        for m in read.measurements
    )
    assert [value for _, value in written] == pytest.approx(sd.tolist(), rel=1e-12)
    _core_agrees(problem, yaml_file)
