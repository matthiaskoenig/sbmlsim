"""The simulation experiments over the draws of the fitted parameters of a project.

The draws are those of the toy project's model whose rate is the value of the
adopted fit of the toy project with its uncertainty (`tests.project_toy.records`).
"""

import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, override
from unittest.mock import patch

import libsbml
import numpy as np
import pytest
import xarray as xr
from pydantic import ValidationError
from sbmlutils.factory import Parameter, Reaction, create_model
from scipy.stats import spearmanr

from sbmlsim import Q, run
from sbmlsim.data import Data
from sbmlsim.distrib import UNCERTAINTY_DIMENSION
from sbmlsim.experiment import ExperimentRunError, ExperimentRunner
from sbmlsim.experiment.draws import (
    UncertaintyRun,
    UncertaintySettings,
    _over_draws,
    check_fit_parameters,
    correlations,
)
from sbmlsim.fit.error_model import FittedNoise, ObservationNoise
from sbmlsim.fit.records import AdoptedRecord, AdoptedRecords
from sbmlsim.model import AbstractModel
from sbmlsim.plot import BandStyle, Curve, Figure
from sbmlsim.plot.plotting import Band
from sbmlsim.plot.resolve import figure_chart
from sbmlsim.project import FIGURES_DIR, Project, write_adopted
from sbmlsim.result import ScanResult
from sbmlsim.result.scan import point_timecourse
from sbmlsim.run.kinds import ConfigurationError
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulation.sampling import uncertainty_dimension
from sbmlsim.simulator import Simulator
from sbmlsim.uncertainty import Covariance
from tests.project_toy import PROJECT, TOY_PATH
from tests.project_toy.experiments import (
    ToyDecay,
    ToyDecayHalf,
    ToyExperiment,
)
from tests.project_toy.factory import U, toy_model
from tests.project_toy.records import adopt_toy_fit, toy_model_file


@pytest.fixture(scope="module")
def toy_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Get the out of the adopted fit of the toy project."""
    out = tmp_path_factory.mktemp("toy") / "out"
    adopt_toy_fit(out)
    return out


@pytest.fixture(scope="module")
def records(toy_out: Path) -> AdoptedRecords:
    """Get the records of the adopted fit."""
    (fit_id,) = json.loads((toy_out / "adopted.json").read_text(encoding="utf-8"))[
        "fits"
    ].values()
    return AdoptedRecords(toy_out / "fits", [fit_id])


@pytest.fixture(scope="module")
def toy_with_uncertainty(
    records: AdoptedRecords, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Create the toy model whose rate is the value of the fit with its uncertainty."""
    return toy_model_file(tmp_path_factory.mktemp("model") / "toy.xml", records)


def adopted(toy_out: Path, variants: dict[str, Path]) -> Project:
    """Get the toy project with the adopted fit and other variants."""
    return PROJECT.replace(
        fits_dir=toy_out / "fits",
        adopted=toy_out / "adopted.json",
        variants=variants,
        factory_dir=PROJECT.factory_dir,
    )


# ----------------------------------------------------------------------------
# the check of the fitted parameters of the variants
# ----------------------------------------------------------------------------
def test_the_check_of_the_fit_parameters(
    toy_out: Path, toy_with_uncertainty: Path, tmp_path: Path
) -> None:
    # the toy project has no adopted fits
    assert check_fit_parameters(PROJECT) == []
    project = adopted(toy_out, {"default": toy_with_uncertainty})
    assert check_fit_parameters(project) == []
    # the model of the factory has neither the value nor the distribution
    problems = check_fit_parameters(project.replace(variants=PROJECT.variants))
    assert any("has no distribution" in p for p in problems)
    assert any("take it from the record" in p for p in problems)
    # an adopted fit without a record
    file = tmp_path / "adopted.json"
    write_adopted(file, {"DECAY": "DECAY_20260101_000000__abcde"})
    (problem,) = check_fit_parameters(project.replace(adopted=file))
    assert "DECAY_20260101_000000__abcde" in problem


def test_the_check_of_the_fit_parameters_sees_every_variant(
    toy_out: Path,
    records: AdoptedRecords,
    toy_with_uncertainty: Path,
    tmp_path: Path,
) -> None:
    """Every variant has the fitted values and the distributions of the default one."""
    project = adopted(
        toy_out,
        {
            "default": toy_with_uncertainty,
            "other": toy_model_file(tmp_path / "other.xml", records, sid="other"),
        },
    )
    assert check_fit_parameters(project) == []
    stale = project.replace(
        variants={
            **project.variants,
            "other": toy_model_file(tmp_path / "stale.xml", None),
        }
    )
    problems = check_fit_parameters(stale)
    assert problems
    assert all("variant 'other', stale.xml" in p for p in problems)
    assert any("has no distribution" in p for p in problems)
    assert any("take it from the record" in p for p in problems)
    wider = project.replace(
        variants={
            **project.variants,
            "other": toy_model_file(tmp_path / "wider.xml", records, upper=5.0),
        }
    )
    (problem,) = check_fit_parameters(wider)
    assert "differs from the default variant" in problem
    missing = project.replace(
        variants={**project.variants, "other": tmp_path / "missing.xml"}
    )
    assert check_fit_parameters(missing) == [
        f"the variant 'other' {tmp_path / 'missing.xml'} does not exist"
    ]


# ----------------------------------------------------------------------------
# the settings and the draws
# ----------------------------------------------------------------------------
def test_the_settings_of_a_run() -> None:
    assert UncertaintySettings().quantiles == (0.05, 0.95)
    with pytest.raises(ValueError, match="two draws"):
        UncertaintySettings(draws=1)
    with pytest.raises(ValueError, match="quantiles"):
        UncertaintySettings(quantiles=(0.9, 0.1))


def test_the_draws_are_those_of_a_variant(
    toy_out: Path, records: AdoptedRecords, toy_with_uncertainty: Path, tmp_path: Path
) -> None:
    project = adopted(
        toy_out,
        {
            "default": toy_with_uncertainty,
            "plain": toy_model_file(tmp_path / "plain.xml", None),
        },
    )
    settings = UncertaintySettings(draws=4, seed=3)
    run_ = UncertaintyRun.create(project, settings)
    assert run_.id == UNCERTAINTY_DIMENSION
    assert run_.quantiles == (0.05, 0.95)
    expected = uncertainty_dimension(toy_with_uncertainty, 4, seed=3)
    assert np.array_equal(
        np.asarray(run_.dimension.values["k"]), np.asarray(expected.values["k"])
    )
    with pytest.raises(ValueError, match="No parameter"):
        UncertaintyRun.create(project, settings, variant="plain")


def two_parameter_model(path: Path, source: Path) -> Path:
    """Write the toy model with a second fitted parameter `k2`, a copy of `k`."""
    document = libsbml.readSBMLFromFile(str(source))
    model = document.getModel()
    copy = model.getParameter("k").clone()
    copy.setId("k2")
    assert model.addParameter(copy) == libsbml.LIBSBML_OPERATION_SUCCESS
    libsbml.writeSBMLToFile(document, str(path))
    return path


def test_the_record_has_the_posterior(records: AdoptedRecords) -> None:
    (record,) = records.records.values()
    assert record.posterior is not None
    assert record.fisher is not None
    assert record.posterior.pids == ["k"]
    assert record.correlation().source == "nothing to correlate"
    with pytest.raises(KeyError, match="does not fit"):
        record.correlation(["k", "other"])


def test_a_posterior_of_other_values_is_refused(toy_out: Path, tmp_path: Path) -> None:
    (fit_id,) = json.loads((toy_out / "adopted.json").read_text(encoding="utf-8"))[
        "fits"
    ].values()
    directory = tmp_path / fit_id
    shutil.copytree(toy_out / "fits" / fit_id, directory)
    path = directory / "posterior.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content["values"] = [2.0 * v for v in content["values"]]
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="another parameter set"):
        AdoptedRecord.load(directory)


def test_the_draws_of_correlated_parameters(
    toy_with_uncertainty: Path, tmp_path: Path
) -> None:
    path = two_parameter_model(tmp_path / "two.xml", toy_with_uncertainty)
    correlation = Covariance.correlation({("k", "k2"): 0.8})
    dimension = uncertainty_dimension(path, 400, seed=1, correlation=[correlation])
    values = np.column_stack(
        [np.asarray(dimension.values[pid], dtype=float) for pid in ("k", "k2")]
    )
    # the rank correlation of the normal scores of 0.8, `6 / π asin(0.4)`
    rho = spearmanr(values[:, 0], values[:, 1]).statistic
    assert rho == pytest.approx(6.0 / np.pi * np.arcsin(0.4), abs=0.02)
    # the marginals are the ones of the model
    independent = uncertainty_dimension(path, 400, seed=1)
    assert np.allclose(
        np.sort(values[:, 0]), np.sort(np.asarray(independent.values["k"]))
    )
    # the sample rank correlation of 400 independent draws has a standard
    # deviation of 1 / sqrt(399) = 0.05, the bound is three of them
    assert spearmanr(
        independent.values["k"], independent.values["k2"]
    ).statistic == pytest.approx(0.0, abs=0.15)
    with pytest.raises(ValueError, match="two correlations"):
        uncertainty_dimension(path, 400, seed=1, correlation=[correlation] * 2)
    covariance = Covariance(["k", "k2"], [[1.0, 0.5], [0.5, 1.0]])
    with pytest.raises(ValueError, match="is a covariance"):
        uncertainty_dimension(path, 400, seed=1, correlation=[covariance])


def test_a_run_draws_the_correlation_of_the_records(
    toy_out: Path,
    toy_with_uncertainty: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # the toy fit has one parameter, nothing to correlate
    project = adopted(toy_out, {"default": toy_with_uncertainty})
    assert correlations(project, {"k"}) == []
    assert correlations(PROJECT, {"k"}) == []

    path = two_parameter_model(tmp_path / "two.xml", toy_with_uncertainty)
    project = adopted(toy_out, {"default": path})
    correlation = Covariance.correlation({("k", "k2"): 0.8})
    monkeypatch.setattr(
        "sbmlsim.experiment.draws.correlations", lambda project, pids: [correlation]
    )
    run_ = UncertaintyRun.create(project, UncertaintySettings(draws=200, seed=2))
    rho = spearmanr(run_.dimension.values["k"], run_.dimension.values["k2"])
    assert rho.statistic > 0.7
    assert run_.dimension.design is not None
    # too few draws for a correlated hypercube are drawn independently
    with caplog.at_level(logging.WARNING):
        few = UncertaintyRun.create(project, UncertaintySettings(draws=2, seed=2))
    assert "drawn independently" in caplog.text
    assert len(few.dimension.labels) == 2


def draws_run(path: Path, draws: int = 3) -> UncertaintyRun:
    """Get a run over the draws of a model."""
    settings = UncertaintySettings(draws=draws)
    return UncertaintyRun(settings, uncertainty_dimension(path, draws, seed=1))


def initialized(
    experiment: type[ToyExperiment], run_: UncertaintyRun | None
) -> ToyExperiment:
    """Initialize an experiment, over the draws if given, as a run does."""
    settings: dict[str, Any] = {} if run_ is None else {"uncertainty": run_}
    runner = ExperimentRunner(
        experiment_classes=[experiment],
        base_path=TOY_PATH,
        simulator=None,
        on_error="raise",
        **settings,
    )
    (exp,) = runner.experiments.values()
    assert isinstance(exp, ToyExperiment)
    return exp


# ----------------------------------------------------------------------------
# the experiments over the draws
# ----------------------------------------------------------------------------
def test_an_experiment_runs_over_the_draws(toy_with_uncertainty: Path) -> None:
    run_ = draws_run(toy_with_uncertainty)
    exp = initialized(ToyDecay, run_)
    assert exp.uncertainty is run_
    assert exp.across() == UNCERTAINTY_DIMENSION
    simulation = exp._simulations["decay"]
    assert isinstance(simulation, Scan)
    assert [d.id for d in simulation.dimensions] == [UNCERTAINTY_DIMENSION]
    (plot,) = exp._figures["fig_decay"].get_plots()
    assert not [c for c in plot.curves if c.y.task_id is not None]
    (band,) = plot.bands
    assert isinstance(band, Band)
    assert band.across == UNCERTAINTY_DIMENSION
    assert band.name == "A"


@pytest.mark.parametrize(
    ("draws", "report", "save", "keep", "limited"),
    [
        (True, True, False, False, True),
        (True, True, True, False, False),
        (True, True, False, True, False),
        (True, False, False, False, False),
        (False, True, False, False, False),
    ],
)
def test_only_a_discarded_uncertainty_report_can_limit_history(
    toy_with_uncertainty: Path,
    tmp_path: Path,
    draws: bool,
    report: bool,
    save: bool,
    keep: bool,
    limited: bool,
) -> None:
    class WindowedDecay(ToyDecay):
        uncertainty_report_start = (0.25, "s")

    exp = initialized(WindowedDecay, draws_run(toy_with_uncertainty) if draws else None)
    simulator = Simulator(n_workers=1)
    with patch.object(simulator, "run", wraps=simulator.run) as simulate:
        exp.run(
            simulator,
            output_path=tmp_path if report else None,
            figure_formats=["png"],
            keep_results=keep,
            save_results=save,
        )
    expected = WindowedDecay.uncertainty_report_start if limited else None
    assert simulate.call_args_list
    assert all(c.kwargs.get("retain_from") == expected for c in simulate.call_args_list)


def test_a_curve_of_a_fitted_error_model_draws_its_prediction_band(
    toy_with_uncertainty: Path,
) -> None:
    """The band of a curve whose observable has a fitted error model carries its noise.

    The static figure draws the prediction band of the observations beneath
    the band of the draws, see `sbmlsim.plot.resolve`.
    """
    noise = ObservationNoise(kind="log", s=0.2, group="A", fit="fit_1")
    other = ObservationNoise(kind="log", s=0.5, group="A", fit="fit_1")
    run_ = UncertaintyRun(
        UncertaintySettings(draws=3),
        uncertainty_dimension(toy_with_uncertainty, 3, seed=1),
        noise=FittedNoise(
            entries=(("ToyDecay", "[A]", noise), ("ToyDecayHalf", "[A]", other))
        ),
    )
    runner = ExperimentRunner(
        experiment_classes=[ToyDecay],
        base_path=TOY_PATH,
        simulator=Simulator(n_workers=1),
        on_error="raise",
        uncertainty=run_,
    )
    (exp,) = runner.experiments.values()
    (band,) = exp._figures["fig_decay"].get_plots()[0].bands
    # the group of the experiment of the curve
    assert band.noise is noise
    exp.run(runner.simulator, output_path=None)
    spec = figure_chart(exp, exp._figures["fig_decay"]).spec()
    prediction, confidence = (
        e for e in spec["plots"][0]["elements"] if e["kind"] == "band"
    )
    assert prediction["label"] == "A, observations (5-95 %)"
    assert confidence["label"] == "A (5-95 %)"
    assert np.all(np.asarray(prediction["low"]) < np.asarray(confidence["low"]))
    # without an error model of the curve the band of the draws alone
    plain = draws_run(toy_with_uncertainty)
    (band,) = initialized(ToyDecay, plain)._figures["fig_decay"].get_plots()[0].bands
    assert band.noise is None


def test_the_settings_may_leave_out_the_prediction_bands(
    toy_out: Path, toy_with_uncertainty: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitted = FittedNoise(entries=(("ToyDecay", "[A]", ObservationNoise("log", s=0.2)),))
    monkeypatch.setattr(Project, "fitted_noise", lambda self: fitted)
    project = adopted(toy_out, {"default": toy_with_uncertainty})
    settings = UncertaintySettings(draws=3)
    assert UncertaintyRun.create(project, settings).noise is fitted
    left_out = UncertaintySettings(draws=3, prediction=False)
    assert not UncertaintyRun.create(project, left_out).noise


@pytest.mark.parametrize("mode", ["nominal", "draws", "observations"])
def test_a_derived_readout_is_drawn_in_axis_units(
    toy_with_uncertainty: Path, mode: str
) -> None:
    class DerivedDecay(ToyDecay):
        @override
        def figures(self) -> dict[str, Figure]:
            figures = super().figures()
            (plot,) = figures["fig_decay"].get_plots()
            plot.curves.clear()
            assert plot.yaxis is not None
            plot.yaxis.unit = "uM"
            plot.curve(
                x=Data("time", task="task_decay"),
                y=Data("[A]", task="task_decay"),
                name="signed A",
                readout="-y",
            )
            return figures

    noise = ObservationNoise("log", s=0.3)
    settings = UncertaintySettings(draws=50, prediction=mode == "observations")
    run_ = UncertaintyRun(
        settings,
        uncertainty_dimension(toy_with_uncertainty, settings.draws, seed=1),
        FittedNoise(entries=(("DerivedDecay", "[A]", noise),))
        if settings.prediction
        else FittedNoise(),
    )
    exp = initialized(DerivedDecay, None if mode == "nominal" else run_)
    exp.run(Simulator(n_workers=1), output_path=None)
    figure = exp._figures["fig_decay"]
    elements = figure_chart(exp, figure).spec()["plots"][0]["elements"]
    if mode == "nominal":
        (line,) = elements
        assert line["y"][0] == pytest.approx(-1000)
        return
    assert len(elements) == (2 if settings.prediction else 1)
    confidence = elements[-1]
    assert confidence["low"][0] == confidence["high"][0] == pytest.approx(-1000)
    if settings.prediction:
        prediction = elements[0]
        assert prediction["low"][0] < -1000 < prediction["high"][0] < 0
        assert prediction["z"] < confidence["z"]
        assert figure_chart(exp, figure).spec()["plots"][0]["elements"] == elements


def test_a_parameter_which_a_simulation_sets_is_not_drawn(
    toy_with_uncertainty: Path,
) -> None:
    exp = initialized(ToyDecayHalf, draws_run(toy_with_uncertainty))
    # the half rate sets the rate itself, nothing is left to draw: it runs
    # once and keeps its curve
    assert isinstance(exp._simulations["decay"], Simulation)
    (plot,) = exp._figures["fig_decay"].get_plots()
    assert len(plot.curves) == 1
    assert not plot.bands


def test_without_draws_the_experiment_is_unchanged() -> None:
    exp = initialized(ToyPhase, None)
    assert exp.uncertainty is None
    assert exp.across() is None
    assert isinstance(exp._simulations["decay"], Simulation)
    assert set(exp._simulations) == {"decay"}
    assert set(exp._tasks) == {"task_decay"}
    (plot,) = exp._figures["fig_decay"].get_plots()
    assert not plot.bands
    # the curves of the definition, as the experiment defines them
    (defined,) = ToyPhase(base_path=TOY_PATH).figures()["fig_decay"].get_plots()

    def lines(curves: list[Curve]) -> list[tuple[Any, ...]]:
        return [(c.name, c.x.index, c.y.index, c.y.task_id, c.y.sel) for c in curves]

    assert lines(plot.curves) == lines(defined.curves)
    assert len(plot.curves) == 2


def test_a_wrong_setting_raises() -> None:
    with pytest.raises(TypeError, match="no UncertaintyRun"):
        ExperimentRunner(
            experiment_classes=[ToyDecay],
            base_path=TOY_PATH,
            simulator=None,
            on_error="raise",
            uncertainty=3,
        )


def test_a_scan_gets_the_draws_appended(toy_with_uncertainty: Path) -> None:
    run_ = draws_run(toy_with_uncertainty)
    scan = Scan(
        Simulation(end=10, steps=10),
        [Dimension("dim_volume", values={"Vc": np.array([1.0, 2.0])})],
    )
    over = _over_draws(scan, run_.dimension, "scan", "exp")
    assert isinstance(over, Scan)
    assert [d.id for d in over.dimensions] == ["dim_volume", UNCERTAINTY_DIMENSION]
    clash = Scan(Simulation(end=10, steps=10), [run_.dimension])
    with pytest.raises(ValueError, match="id of the draws"):
        _over_draws(clash, run_.dimension, "scan", "exp")


def test_a_parameter_which_the_model_has_not_is_not_drawn(
    toy_with_uncertainty: Path,
) -> None:
    run_ = draws_run(toy_with_uncertainty)
    dimension = Dimension(
        UNCERTAINTY_DIMENSION,
        values={**run_.dimension.values, "missing": np.ones(3)},
    )
    over = _over_draws(Simulation(end=1, steps=1), dimension, "s", "e", {"k"})
    assert isinstance(over, Scan)
    assert set(over.dimensions[0].values) == {"k"}
    # a model with none of the drawn parameters runs the simulation once
    simulation = Simulation(end=1, steps=1)
    assert _over_draws(simulation, dimension, "s", "e", {"x"}) is simulation


class ToyPhase(ToyDecay):
    """The decay with a curve of A over A, whose x is not the time."""

    @override
    def figures(self) -> dict[str, Figure]:
        figures = super().figures()
        (plot,) = figures["fig_decay"].get_plots()
        # added with an order, as `Plot.curve` and `Plot.add_data` add a curve
        plot.add_curve(
            Curve(
                x=Data(index="[A]", task="task_decay"),
                y=Data(index="[A]", task="task_decay"),
                name="A over A",
            )
        )
        return figures


class ToyBandStyle(ToyDecay):
    """The decay with a light band under a black median, beneath the others."""

    @override
    def figures(self) -> dict[str, Figure]:
        figures = super().figures()
        (plot,) = figures["fig_decay"].get_plots()
        (curve,) = plot.curves
        curve.band = BandStyle(alpha=0.4, fill="lightgrey")
        curve.order = -1
        curve.kwargs["color"] = "black"
        return figures


def test_the_band_of_a_curve_has_its_style_and_order(
    toy_with_uncertainty: Path,
) -> None:
    """The opacity and the fill of `Curve.band` and the order of the curve."""
    run_ = draws_run(toy_with_uncertainty)
    (band,) = initialized(ToyBandStyle, run_)._figures["fig_decay"].get_plots()[0].bands
    assert (band.alpha, band.fill, band.color, band.order) == (
        0.4,
        "lightgrey",
        "black",
        -1,
    )
    # without a style, the defaults of a band
    (band,) = initialized(ToyDecay, run_)._figures["fig_decay"].get_plots()[0].bands
    assert (band.alpha, band.fill) == (None, None)


def test_a_curve_over_another_variable_draws_the_fitted_values(
    toy_with_uncertainty: Path,
) -> None:
    exp = initialized(ToyPhase, draws_run(toy_with_uncertainty))
    (plot,) = exp._figures["fig_decay"].get_plots()
    (band,) = plot.bands
    assert band.y.task_id == "task_decay"
    (curve,) = [c for c in plot.curves if c.y.task_id == "task_decay_fitted"]
    assert curve.x.task_id == "task_decay_fitted"
    assert curve.name == "A over A (fit)"
    # below it a line of every draw, without a legend entry
    lines = [c for c in plot.curves if c.y.task_id == "task_decay"]
    assert plot.curves[: len(lines)] == lines
    assert [line.y.sel for line in lines] == [
        {UNCERTAINTY_DIMENSION: k} for k in range(3)
    ]
    assert len({line.y.sid for line in lines}) == 3
    assert all(line.name is None for line in lines)
    assert all(line.kwargs["alpha"] == 0.3 for line in lines)
    # every line of a draw is drawn before the curve of the fitted values
    (fitted,) = [c.order for c in plot.curves if c.y.task_id == "task_decay_fitted"]
    assert fitted is not None
    assert all(line.order is not None and line.order < fitted for line in lines)
    assert isinstance(exp._simulations["decay_fitted"], Simulation)
    assert exp._tasks["task_decay_fitted"].simulation_id == "decay_fitted"


class ToyInitialScan(ToyDecay):
    """The decay at three initial concentrations, A at its end over them."""

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:  # ty: ignore[incompatible-method-override]
        return {
            **super().simulations(),
            "scan_initial": Scan(
                Simulation(end=10, steps=50),
                [Dimension("dim_initial", values={"[A]": Q([0.5, 1, 2], "mM")})],
            ),
        }

    @override
    def tasks(self) -> dict[str, Any]:
        from sbmlsim.task import Task

        return {
            **super().tasks(),
            "task_scan_initial": Task(model="model", simulation="scan_initial"),
        }

    @override
    def figures(self) -> dict[str, Figure]:
        figures = super().figures()
        (plot,) = figures["fig_decay"].get_plots()
        plot.curves.append(
            Curve(
                x=Data(index="dim_initial.[A]", task="task_scan_initial"),
                y=Data(index="[A]", task="task_scan_initial"),
                name="A over the initial A",
            )
        )
        return figures


def test_a_curve_over_a_dimension_of_its_scan_draws_a_band(
    toy_with_uncertainty: Path,
) -> None:
    """The values of a dimension are the same in every draw, the curve has a band."""
    exp = initialized(ToyInitialScan, draws_run(toy_with_uncertainty))
    (plot,) = exp._figures["fig_decay"].get_plots()
    assert not [c for c in plot.curves if c.y.task_id is not None]
    band = next(b for b in plot.bands if b.y.task_id == "task_scan_initial")
    assert band.x.index == "dim_initial.[A]"
    assert band.name == "A over the initial A"
    assert "scan_initial_fitted" not in exp._simulations


class ToyOnModel(ToyExperiment):
    """The decay on the model of the setting `model`."""

    @override
    def models(self) -> dict[str, AbstractModel | Path]:
        return {"model": AbstractModel(self.settings["model"])}


def test_the_draws_reach_another_variant(
    records: AdoptedRecords, toy_with_uncertainty: Path, tmp_path: Path
) -> None:
    """The draws of the default variant run on another one, which has the same ids.

    Every draw of the rate decays from the start of the other variant:
    A(t) = 0.8 exp(-k t).
    """
    other = toy_model_file(tmp_path / "other.xml", records, initial=0.8)
    run_ = draws_run(toy_with_uncertainty)
    runner = ExperimentRunner(
        experiment_classes=[ToyOnModel],
        base_path=TOY_PATH,
        simulator=Simulator(n_workers=1),
        on_error="raise",
        uncertainty=run_,
        model=other,
    )
    (exp,) = runner.experiments.values()
    simulation = exp._simulations["decay"]
    assert isinstance(simulation, Scan)
    assert [d.id for d in simulation.dimensions] == [UNCERTAINTY_DIMENSION]
    exp.run(runner.simulator, output_path=None)
    result = exp.results["task_decay"]
    rates = np.asarray(run_.dimension.values["k"], dtype=float)
    assert len(set(rates)) == len(rates) == 3
    for index, k in enumerate(rates):
        times, values = point_timecourse(
            result, "[A]", **{UNCERTAINTY_DIMENSION: index}
        )
        np.testing.assert_allclose(
            np.asarray(values),
            0.8 * np.exp(-k * np.asarray(times)),
            rtol=1e-6,
            atol=1e-8,
        )


# ----------------------------------------------------------------------------
# the run of a project and the kind simulate
# ----------------------------------------------------------------------------
def test_a_project_runs_its_experiments_over_the_draws_in_a_pool(
    toy_out: Path, toy_with_uncertainty: Path, tmp_path: Path
) -> None:
    """The draws reach the workers of a pool, whose results are those of a serial run."""
    project = adopted(toy_out, {"default": toy_with_uncertainty})
    outs: dict[int, Path] = {}
    for n_workers in (2, 1):
        out = outs[n_workers] = tmp_path / f"workers_{n_workers}"
        results = project.run_experiments(
            ["ToyDecay", "ToyDecayHalf"],
            out,
            n_workers=n_workers,
            progress=False,
            figure_formats=["png"],
            save_results=True,
            uncertainty=UncertaintySettings(draws=3, seed=2),
            collect_figures=True,
        )
        assert not any(result.failed for result in results)
        assert (out / "index.html").exists()
        collected = sorted(p.name for p in (out / FIGURES_DIR).iterdir())
        assert collected == ["ToyDecayHalf_fig_decay.png", "ToyDecay_fig_decay.png"]
        # the parent keeps its experiments for the report, over the same draws
        decay = next(r.experiment for r in results if r.experiment.sid == "ToyDecay")
        assert decay.uncertainty is not None
        assert decay.uncertainty.settings.draws == 3
        assert isinstance(decay._simulations["decay"], Scan)
    files = sorted(p.relative_to(outs[1]) for p in outs[1].rglob("*.nc"))
    assert sorted(f.name for f in files) == [
        "ToyDecayHalf_task_decay.nc",
        "ToyDecay_task_decay.nc",
    ]
    for file in files:
        serial = ScanResult.from_netcdf(outs[1] / file)
        pooled = ScanResult.from_netcdf(outs[2] / file)
        xr.testing.assert_identical(pooled.ds, serial.ds)
    drawn = ScanResult.from_netcdf(outs[1] / "ToyDecay" / "ToyDecay_task_decay.nc")
    assert drawn.ds.sizes[UNCERTAINTY_DIMENSION] == 3


def test_the_figures_are_collected_before_the_failures_are_raised(
    tmp_path: Path,
) -> None:
    class ToyBroken(ToyDecay):
        variant = "missing"

    with pytest.raises(ExperimentRunError):
        PROJECT.run_experiments(
            [ToyDecay, ToyBroken],
            tmp_path,
            n_workers=1,
            progress=False,
            figure_formats=["svg"],
            collect_figures=True,
        )
    assert list((tmp_path / FIGURES_DIR).glob("ToyDecay_*.svg"))


def test_the_simulate_kind_runs_over_the_draws(
    toy_out: Path,
    toy_with_uncertainty: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tests.project_toy.PROJECT",
        adopted(toy_out, {"default": toy_with_uncertainty}),
    )
    spec = {
        "project": "tests.project_toy:PROJECT",
        "experiments": ["ToyDecay"],
        "uncertainty": {"draws": 3},
    }
    summary = run.execute("simulate", spec, tmp_path / "out", workers=1)
    assert summary["draws"] == 3
    assert summary["failed"] == 0
    planned = json.loads((tmp_path / "out" / "spec.json").read_text(encoding="utf-8"))
    assert planned["uncertainty"]["seed"] == summary["seed"]
    assert list((tmp_path / "out" / "ToyDecay").glob("*fig_decay*"))


def test_the_draws_of_the_simulate_kind_are_checked(tmp_path: Path) -> None:
    spec = {
        "project": "tests.project_toy:PROJECT",
        "uncertainty": {"draws": 1},
    }
    with pytest.raises((ValidationError, ConfigurationError), match="two draws"):
        run.execute("simulate", spec, tmp_path / "out", workers=1)
    # the model of the toy project has no distributions
    spec = {"project": "tests.project_toy:PROJECT", "uncertainty": {"draws": 3}}
    with pytest.raises(ConfigurationError, match="No parameter"):
        run.execute("simulate", spec, tmp_path / "other", workers=1)


def test_a_spec_of_draws_is_checked_without_the_experiments() -> None:
    """The run layer parses a spec of draws without importing the experiments."""
    code = (
        "import sys\n"
        "from sbmlsim.run.scan_kinds import SimulateSpec\n"
        "SimulateSpec(project='a:b', uncertainty={'draws': 3})\n"
        "try:\n"
        "    SimulateSpec(project='a:b', uncertainty={'quantiles': [0.9, 0.1]})\n"
        "except ValueError as err:\n"
        "    assert 'quantiles' in str(err)\n"
        "else:\n"
        "    raise AssertionError('not checked')\n"
        "assert 'sbmlsim.experiment' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ----------------------------------------------------------------------------
# the draws which the engine cannot simulate
# ----------------------------------------------------------------------------
def growth_model_file(path: Path, records: AdoptedRecords) -> Path:
    """Write a toy model whose A grows as `k A^2`, which fails at `t = 1 / k`.

    The rate is the one of the adopted fit with its uncertainty, so the draws
    of the fit are rates of the growth: a draw fails when the end of the
    simulation is past `1 / k` of its own rate.

    Args:
        path: the SBML file.
        records: the records of the adopted fits.

    Returns:
        The SBML file.
    """
    model = toy_model(0.2)
    model.parameters = [
        Parameter("k", **records.parameter("k", unit=U.per_min), name="rate"),
        Parameter("Aref", 1.0, unit=U.mM, name="reference concentration"),
    ]
    model.reactions = [
        Reaction(
            "GROWTH",
            equation="-> A",
            formula=("k * A * A * Vc / Aref", U.mmole_per_min),
            compartment="Vc",
        )
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    create_model(
        model=model,
        filepath=path,
        sbml_level=3,
        sbml_version=2,
        validate=False,
        create_markdown=False,
        create_antimony=False,
    )
    return path


def growth_experiment(path: Path, end: float) -> type[ToyExperiment]:
    """Get an experiment of the growth model which simulates up to a time."""

    class ToyGrowth(ToyExperiment):
        """The growth of A, which fails for the draws of a large rate."""

        @override
        def models(self) -> dict[str, AbstractModel | Path]:
            return {"model": AbstractModel(path)}

        @override
        def simulations(self) -> dict[str, Simulation]:
            return {"decay": Simulation(end=end, steps=50)}

    return ToyGrowth


@pytest.fixture(scope="module")
def growth(records: AdoptedRecords, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Get the toy model whose A grows with the drawn rate."""
    return growth_model_file(tmp_path_factory.mktemp("growth") / "growth.xml", records)


def growth_rates(path: Path, draws: int, seed: int) -> list[float]:
    """Get the drawn rates of the growth model, in the order of the draws."""
    dimension = uncertainty_dimension(path, draws, seed)
    return [float(v) for v in dimension.values["k"]]


def test_a_draw_the_engine_cannot_simulate_is_flagged(
    toy_out: Path,
    growth: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The draws which fail are NaN and counted, the band is the ones which ran."""
    draws, seed = 6, 2
    rates = growth_rates(growth, draws, seed)
    # the end is past the blowup of the three largest rates and before the
    # blowup of the three smallest ones
    order = sorted(rates)
    end = 2 / (order[2] + order[3])
    failed = [1 if 1 / rate < end else 0 for rate in rates]
    assert sum(failed) == 3
    project = adopted(toy_out, {"default": growth})
    out = tmp_path / "flagged"
    with caplog.at_level(logging.WARNING):
        (result,) = project.run_experiments(
            [growth_experiment(growth, end)],
            out,
            n_workers=1,
            progress=False,
            figure_formats=["svg"],
            save_results=True,
            uncertainty=UncertaintySettings(draws=draws, seed=seed),
        )
    capfd.readouterr()
    assert not result.failed
    assert "3 of the 6 draws of the task 'task_decay'" in caplog.text
    assert "quantiles of the 3 draws which ran" in caplog.text
    assert (out / "ToyGrowth" / "ToyGrowth_fig_decay.svg").exists()
    drawn = ScanResult.from_netcdf(out / "ToyGrowth" / "ToyGrowth_task_decay.nc")
    assert drawn.ds["status"].values.tolist() == failed
    values = drawn.ds["[A]"].values
    assert np.isnan(values[np.array(failed) == 1]).all()
    assert np.isfinite(values[np.array(failed) == 0]).all()


def test_the_draws_of_a_run_which_raises_end_their_experiment(
    toy_out: Path, growth: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """`on_error="raise"` keeps the strict behaviour: the experiment fails."""
    draws, seed = 6, 2
    order = sorted(growth_rates(growth, draws, seed))
    end = 2 / (order[2] + order[3])
    project = adopted(toy_out, {"default": growth})
    with pytest.raises(ExperimentRunError, match="of the scan failed"):
        project.run_experiments(
            [growth_experiment(growth, end)],
            tmp_path / "raised",
            n_workers=1,
            progress=False,
            figure_formats=["svg"],
            uncertainty=UncertaintySettings(draws=draws, seed=seed, on_error="raise"),
        )
    capfd.readouterr()


def test_an_experiment_whose_draws_all_fail_is_an_error(
    toy_out: Path, growth: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A band of no draw is no band: the experiment fails with its own error."""
    draws, seed = 6, 2
    order = sorted(growth_rates(growth, draws, seed))
    project = adopted(toy_out, {"default": growth})
    with pytest.raises(ExperimentRunError, match="Every one of the 6 draws"):
        project.run_experiments(
            # past the blowup of every rate, the smallest one included
            [growth_experiment(growth, 2 / order[0])],
            tmp_path / "all_failed",
            n_workers=1,
            progress=False,
            figure_formats=["svg"],
            uncertainty=UncertaintySettings(draws=draws, seed=seed),
        )
    capfd.readouterr()


def test_the_simulations_which_are_not_over_the_draws_raise(
    toy_with_uncertainty: Path,
) -> None:
    """Only the scan over the draws flags, every other simulation raises."""
    run_ = draws_run(toy_with_uncertainty)
    exp = initialized(ToyDecay, run_)
    assert exp._on_error(exp._simulations["decay"]) == "flag"
    assert exp._on_error(Simulation(end=1)) == "raise"
    assert (
        exp._on_error(Scan(Simulation(end=1), [Dimension("d", values={"k": [0.1]})]))
        == "raise"
    )
    strict = UncertaintyRun(
        UncertaintySettings(draws=3, on_error="raise"), run_.dimension
    )
    assert initialized(ToyDecay, strict)._on_error(exp._simulations["decay"]) == "raise"
    assert initialized(ToyDecay, None)._on_error(exp._simulations["decay"]) == "raise"


@pytest.mark.parametrize(
    ("keep", "save", "reduced", "compact"),
    [
        (False, False, True, True),
        (True, False, True, False),
        (False, True, True, False),
        (False, False, False, False),
    ],
)
def test_report_observables_are_local_to_a_discarded_uncertainty_run(
    toy_with_uncertainty: Path,
    tmp_path: Path,
    keep: bool,
    save: bool,
    reduced: bool,
    compact: bool,
) -> None:
    """A report may select scalar endpoints without changing the saved task."""
    from sbmlsim.simulation import Formula

    class Report(ToyExperiment):
        @override
        def uncertainty_report_outputs(self, simulation_id: str) -> tuple:
            assert simulation_id == "decay"
            return [Formula("peak", "max([A])")], ["[A]"]

    exp = initialized(Report, draws_run(toy_with_uncertainty))
    simulator = Simulator(n_workers=1)
    with patch.object(simulator, "run", wraps=simulator.run) as simulate:
        exp.run(
            simulator,
            output_path=tmp_path,
            figure_formats=["png"],
            keep_results=keep,
            save_results=save,
            reduced_selections=reduced,
        )
    expected = ["peak", "[A]"] if compact else None
    assert simulate.call_args.kwargs.get("keep") == expected
    assert not exp._report_only
    exp.run(simulator)
    assert "peak" not in exp.results["task_decay"]
