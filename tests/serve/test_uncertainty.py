"""The band of the draws of the uncertainty of a panel, in the service and in a bundle.

The HCTZ model of the other tests carries no distribution of its parameters, so
these tests write one: a copy of its SBML whose absorption rate `Ka_dis_hctz`
has the distrib uncertainty of a fit, a lognormal of its own value as the
median, which is what the factory of a model writes from an adopted fit
(`sbmlsim.fit.records.AdoptedRecords.parameter`). The panel of the tests
declares a sample of four draws of it, so a request for two runs a prefix of
that sample.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import libsbml
import numpy as np
import pytest

from examples.panels.hctz import HCTZ_RENAL_PLASMA, PROJECT
from sbmlsim.fit.error_model import FittedNoise, ObservationNoise
from sbmlsim.panel import Panel, PanelUncertainty
from sbmlsim.plot.points import nan_quantile
from sbmlsim.project import Project
from sbmlsim.serve.payload import UncertaintyPayload
from sbmlsim.serve.runner import (
    DrawsError,
    ModelEntry,
    ModelRegistry,
    PanelRunner,
    check_draws,
    panel_noise,
)
from sbmlsim.simulation.sampling.model_distributions import (
    ModelDistributions,
    parameter_distributions,
    uncertainty_dimension,
    uncertainty_name,
)
from tests.serve.conftest import DATA_PANEL, PANEL, SIMULATE

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

#: the parameter of the HCTZ model whose fit the band is drawn from, the rate
#: of the absorption of the dose, which every curve of the panel follows
PARAMETER = "Ka_dis_hctz"
#: the name of the uncertainties of that model, the fit they come from
FIT = "fit HCTZ_1"
#: the uncertainty the panel of these tests declares
UNCERTAINTY = PanelUncertainty(draws=2, max_draws=4, level=0.8, seed=0)


def with_distribution(source: Path, path: Path) -> Path:
    """Write the model of a source with a distrib distribution of `PARAMETER`.

    The distribution is the lognormal of the value of the parameter as its
    median and a coefficient of variation of about 20 %, truncated to the
    bounds a fit would carry, as `sbmlsim.distrib` writes it.
    """
    document: libsbml.SBMLDocument = libsbml.readSBMLFromFile(str(source))
    document.enablePackage(libsbml.DistribExtension.getXmlnsL3V1V1(), "distrib", True)
    document.setPackageRequired("distrib", False)
    model: libsbml.Model = document.getModel()
    parameter: libsbml.Parameter = model.getParameter(PARAMETER)
    plugin = parameter.getPlugin("distrib")
    uncertainty = plugin.createUncertainty()
    assert uncertainty.setName(FIT) == libsbml.LIBSBML_OPERATION_SUCCESS
    child = uncertainty.createUncertParameter()
    child.setType(libsbml.DISTRIB_UNCERTTYPE_DISTRIBUTION)
    value = parameter.getValue()
    formula = f"lognormal({math.log(value)}, 0.2, {value / 4}, {value * 4})"
    assert child.setMath(libsbml.parseL3Formula(formula)) == (
        libsbml.LIBSBML_OPERATION_SUCCESS
    )
    assert libsbml.writeSBMLToFile(document, str(path)) == 1
    return path


@pytest.fixture(scope="module")
def sbml(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The SBML of the HCTZ model whose absorption rate carries a distribution."""
    return with_distribution(
        PROJECT.variant_path("default"),
        tmp_path_factory.mktemp("uncertain") / "hctz_body_flat.xml",
    )


@pytest.fixture(scope="module")
def panel() -> Panel:
    """The plasma panel of the HCTZ model, which declares a band of four draws."""
    simulation = HCTZ_RENAL_PLASMA.simulation.model_copy(
        update={"uncertainty": UNCERTAINTY}
    )
    return HCTZ_RENAL_PLASMA.model_copy(update={"simulation": simulation})


@pytest.fixture(scope="module")
def project(sbml: Path, panel: Panel) -> Project:
    """The project of the panel, on the model which carries the distribution."""
    return PROJECT.replace(
        variants={"default": sbml},
        panels={**dict(PROJECT.load_panels()), panel.id: panel},
    )


@pytest.fixture(scope="module")
def registry(project: Project) -> ModelRegistry:
    return ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=project, title="Hydrochlorothiazide")}
    )


@pytest.fixture(scope="module")
def runner(registry: ModelRegistry) -> PanelRunner:
    return PanelRunner(registry)


def test_the_model_of_the_tests_carries_the_distribution_of_its_fit(
    sbml: Path,
) -> None:
    assert uncertainty_name(sbml) == FIT
    dimension = uncertainty_dimension(sbml, draws=4, seed=0)
    draws = np.asarray(dimension.values[PARAMETER], dtype=float)
    assert draws.shape == (4,)
    # the draws are around the value of the parameter, which is their median
    value = 0.351832524244915
    assert np.all((draws > value / 2) & (draws < value * 2))
    assert float(np.median(draws)) == pytest.approx(value, rel=0.1)


def test_the_domains_of_a_model_are_no_uncertainties_of_its_fit(
    sbml: Path, tmp_path: Path
) -> None:
    """A domain is a distrib uncertainty named `domain`, no draw and no name.

    The factory of a model writes the domains of `sbmlsim.domains` next to the
    uncertainties of the adopted fits, many more of them, e.g. on the fitted
    parameter itself: the name of the fit and the distributions are the ones
    of the uncertainties of the fit alone.
    """
    from sbmlsim.domains import Domain, domains
    from tests.simulator.models import with_domains

    document: libsbml.SBMLDocument = libsbml.readSBMLFromFile(str(sbml))
    model: libsbml.Model = document.getModel()
    constants = [p.getId() for p in model.getListOfParameters() if p.getConstant()]
    # the fitted parameter has a domain next to its distribution
    ids = list(dict.fromkeys([PARAMETER, *constants[:20]]))
    text = with_domains(
        sbml.read_text(encoding="utf-8"),
        {sid: Domain(0.0, math.inf) for sid in ids},
    )
    domained = tmp_path / "with_domains.xml"
    domained.write_text(text, encoding="utf-8")
    assert len(domains(text)) == len(ids)
    assert uncertainty_name(domained) == FIT
    assert parameter_distributions(domained) == parameter_distributions(sbml)
    read = ModelDistributions.read(domained)
    assert read.name == FIT
    assert dict(read.distributions) == parameter_distributions(sbml)


def test_one_read_of_the_distributions_gives_what_the_functions_give(
    sbml: Path,
) -> None:
    """`ModelDistributions` parses the SBML once for all three answers."""
    read = ModelDistributions.read(sbml)
    assert read.path == sbml
    assert read.name == uncertainty_name(sbml) == FIT
    assert dict(read.distributions) == parameter_distributions(sbml)
    drawn = read.dimension(draws=4, seed=0)
    expected = uncertainty_dimension(sbml, draws=4, seed=0)
    assert drawn.id == expected.id
    np.testing.assert_array_equal(
        np.asarray(drawn.values[PARAMETER], dtype=float),
        np.asarray(expected.values[PARAMETER], dtype=float),
    )


def test_the_draws_of_a_model_without_distributions_are_refused(
    tmp_path: Path,
) -> None:
    read = ModelDistributions.read(PROJECT.variant_path("default"))
    assert (read.distributions, read.name) == ({}, "")
    with pytest.raises(ValueError, match="has a distribution"):
        read.dimension(draws=4, seed=0)
    empty = tmp_path / "empty.xml"
    empty.write_text(
        libsbml.writeSBMLToString(libsbml.SBMLDocument(3, 2)), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="has no SBML model"):
        ModelDistributions.read(empty)


def test_the_band_of_a_point_is_the_percentiles_of_its_draws(
    runner: PanelRunner, panel: Panel
) -> None:
    result = runner.run("hctz", panel, {}, {}, draws=4)
    band = result.uncertainty
    assert band is not None
    assert (band.draws, band.fit, band.level) == (4, FIT, 0.8)
    assert band.failed == ()
    # a request of one point carries the curve of every draw as well
    assert band.curves is not None
    assert sorted(band.curves) == sorted(curve.id for curve in panel.curves)
    for curve in panel.curves:
        drawn = np.asarray(band.curves[curve.id], dtype=float)
        assert drawn.shape == (4, len(result.x))
        (one,) = band.band[curve.id]
        # the band is the 10th and the 90th percentile of those four draws
        np.testing.assert_allclose(one.low, nan_quantile(drawn.T, 0.1))
        np.testing.assert_allclose(one.high, nan_quantile(drawn.T, 0.9))
        low = np.asarray(one.low, dtype=float)
        high = np.asarray(one.high, dtype=float)
        assert np.all(high >= low)
        # the draws differ, so the band has a width where the curve is not 0
        nominal = np.asarray(result.curves[curve.id][0], dtype=float)
        peak = int(np.argmax(nominal))
        assert high[peak] > low[peak]
        assert low[peak] <= nominal[peak] <= high[peak]


def test_the_draws_a_request_asks_for_are_the_first_ones_of_the_sample(
    runner: PanelRunner, panel: Panel
) -> None:
    """A prefix of the sample is a sample of its own, so two draws are the first two."""
    four = runner.run("hctz", panel, {}, {}, draws=4)
    two = runner.run("hctz", panel, {}, {}, draws=2)
    assert four.uncertainty is not None
    assert two.uncertainty is not None
    assert two.uncertainty.curves is not None
    assert four.uncertainty.curves is not None
    for curve in panel.curves:
        first = np.asarray(four.uncertainty.curves[curve.id], dtype=float)[:2]
        np.testing.assert_array_equal(
            np.asarray(two.uncertainty.curves[curve.id], dtype=float), first
        )
    # and the curves of the panel are the ones of the run without a band
    plain = runner.run("hctz", panel, {}, {})
    assert plain.uncertainty is None
    assert plain.curves == four.curves


def test_a_band_travels_for_every_point_of_a_grid(
    runner: PanelRunner, panel: Panel
) -> None:
    # the dose of the panel is a choice knob, so its grid runs its choices
    doses = len(next(knob for knob in panel.knobs if knob.id == "dose").choices)
    result = runner.run("hctz", panel, {}, {"dose": doses}, draws=4)
    band = result.uncertainty
    assert band is not None
    # the draws themselves stay behind: over a grid the band travels alone
    assert band.curves is None
    for curve in panel.curves:
        points = band.band[curve.id]
        assert len(points) == doses
        for point, row in zip(points, result.curves[curve.id], strict=True):
            nominal = np.asarray(row, dtype=float)
            low = np.asarray(point.low, dtype=float)
            high = np.asarray(point.high, dtype=float)
            peak = int(np.argmax(nominal))
            assert low[peak] <= nominal[peak] <= high[peak]
        # a larger dose is a larger band, as it is a larger curve
        first = np.asarray(points[0].high, dtype=float)
        last = np.asarray(points[-1].high, dtype=float)
        assert float(np.nanmax(last)) > float(np.nanmax(first))


def test_the_draws_of_a_request_are_the_ones_the_panel_declares(
    runner: PanelRunner, panel: Panel
) -> None:
    assert check_draws(panel, 0) == 0
    assert check_draws(panel, 4) == 4
    with pytest.raises(DrawsError, match="carries 4 draws of its uncertainty, 5"):
        check_draws(panel, 5)
    with pytest.raises(DrawsError, match="carries 4 draws"):
        runner.run("hctz", panel, {}, {}, draws=5)
    # a panel which declares no uncertainty runs no draw, whatever it was asked
    plain = HCTZ_RENAL_PLASMA
    assert plain.simulation.uncertainty is None
    assert check_draws(plain, 4) == 0
    assert runner.run("hctz", plain, {}, {}, draws=4).uncertainty is None


def test_the_route_answers_the_band_and_hashes_the_draws(client: TestClient) -> None:
    pytest.importorskip("fastapi")
    # the declaration states the most draws a request may ask for, which
    # sbmlsim-web reads into `max_draws` of its event `sbmlsim-result` and
    # bounds the draws control of an app by; a panel without a band states none
    declared = client.get(PANEL).json()["simulation"]["uncertainty"]
    assert declared["max_draws"] == UNCERTAINTY.max_draws
    assert client.get(DATA_PANEL).json()["simulation"]["uncertainty"] is None
    plain = client.post(SIMULATE, json={})
    assert plain.status_code == 200
    assert plain.json()["uncertainty"] is None

    answer = client.post(SIMULATE, json={"draws": 2})
    assert answer.status_code == 200
    body = answer.json()
    uncertainty = body["uncertainty"]
    assert uncertainty["draws"] == 2
    assert uncertainty["fit"] == FIT
    assert uncertainty["level"] == 0.8
    assert uncertainty["failed"] == []
    assert sorted(uncertainty["band"]) == sorted(body["curves"])
    (one,) = uncertainty["band"]["[Cve_hctz]"]
    assert len(one["low"]) == len(body["x"])
    assert len(uncertainty["curves"]["[Cve_hctz]"]) == 2
    # the draws are part of what was simulated, so they are part of its hash
    assert body["spec_hash"] != plain.json()["spec_hash"]
    assert (
        client.post(SIMULATE, json={"draws": 4}).json()["spec_hash"]
        != (body["spec_hash"])
    )
    # a request which asks a panel of the curves alone for draws is the
    # request without them, the answer it gets
    other = client.post("/api/models/hctz/panels/renal_urine/simulate", json={})
    drawn = client.post(
        "/api/models/hctz/panels/renal_urine/simulate", json={"draws": 2}
    )
    assert drawn.json()["spec_hash"] == other.json()["spec_hash"]
    assert drawn.json()["uncertainty"] is None

    over = client.post(SIMULATE, json={"draws": 5})
    assert over.status_code == 422
    assert "carries 4 draws of its uncertainty, 5" in over.json()["detail"]
    # and a number which is no count of draws is no request at all
    assert client.post(SIMULATE, json={"draws": -1}).status_code == 422
    assert client.post(SIMULATE, json={"draws": 1.5}).status_code == 422


def test_the_sample_of_a_bundle_is_the_sample_of_the_service(
    registry: ModelRegistry, sbml: Path, panel: Panel
) -> None:
    """A static bundle carries the sample, so it answers the band of the service."""
    from sbmlsim.serve.export import build_bundle

    bundle = build_bundle(registry, "hctz")
    run: dict[str, Any] = bundle.content["answers"][bundle.content["variant"]][
        "panels"
    ][panel.id]["run"]
    sample = run["uncertainty"]
    assert sample["fit"] == FIT
    assert (sample["level"], sample["seed"]) == (0.8, 0)
    assert (sample["default_draws"], sample["max_draws"]) == (2, 4)
    assert sample["parameters"] == [PARAMETER]
    expected = uncertainty_dimension(sbml, draws=4, seed=0)
    np.testing.assert_allclose(
        np.asarray(sample["draws"], dtype=float).ravel(),
        np.asarray(expected.values[PARAMETER], dtype=float),
    )
    # the declaration of the panel says what a client may ask for
    declaration = bundle.content["answers"][bundle.content["variant"]]["panels"][
        panel.id
    ]["declaration"]
    assert declaration["simulation"]["uncertainty"] == {
        "draws": 2,
        "max_draws": 4,
        "level": 0.8,
        "seed": 0,
    }
    # a panel which declares none carries none
    other = bundle.content["answers"][bundle.content["variant"]]["panels"][
        "renal_urine"
    ]
    assert other["run"]["uncertainty"] is None
    assert other["declaration"]["simulation"]["uncertainty"] is None


def test_a_bundle_reads_the_distributions_of_a_model_once(
    project: Project, panel: Panel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The panels of a bundle share the parse of the model and its sample.

    A panel of a large model took 0.2 s of parsing its SBML twice per panel
    (the distributions and the name of the fit), which made the export of a
    model of 45 panels with bands 20 s; the sample of the panels of one model,
    draws and seed is drawn once and every panel carries its own copy.
    """
    from sbmlsim.serve import export

    twin = panel.model_copy(update={"id": f"{panel.id}_twin"})
    shared = project.replace(panels={**dict(project.load_panels()), twin.id: twin})
    registry = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=shared, title="Hydrochlorothiazide")}
    )
    reads: list[Path] = []
    read = ModelDistributions.read

    def counted(path: Path) -> ModelDistributions:
        reads.append(path)
        return read(path)

    monkeypatch.setattr(ModelDistributions, "read", staticmethod(counted))
    bundle = export.build_bundle(registry, "hctz")
    panels = bundle.content["answers"][bundle.content["variant"]]["panels"]
    one, two = (
        panels[panel.id]["run"]["uncertainty"],
        panels[twin.id]["run"]["uncertainty"],
    )
    assert reads == [shared.variant_path("default").resolve()]
    assert one == two
    assert one["draws"] is not two["draws"]
    assert one["draws"][0] is not two["draws"][0]


def _app_with_seed(project: Project, panel: Panel, seed: int) -> Any:
    """The service of the plasma panel with a band of the given seed."""
    from sbmlsim.serve.app import create_app

    declared = UNCERTAINTY.model_copy(update={"seed": seed})
    simulation = panel.simulation.model_copy(update={"uncertainty": declared})
    seeded = panel.model_copy(update={"simulation": simulation})
    registry = ModelRegistry(
        {
            "hctz": ModelEntry(
                id="hctz",
                project=project.replace(
                    panels={**dict(project.load_panels()), seeded.id: seeded}
                ),
                title="Hydrochlorothiazide",
            )
        }
    )
    return create_app(registry)


def test_the_largest_seed_of_a_band_runs(project: Project, panel: Panel) -> None:
    """A seed of 64 bits is the largest the sample of sbmlsim-core takes."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sbmlsim.panel import MAX_SEED

    declared = PanelUncertainty(draws=2, max_draws=4, level=0.8, seed=MAX_SEED)
    assert declared.seed == 2**64 - 1
    with TestClient(_app_with_seed(project, panel, MAX_SEED)) as client:
        answer = client.post(SIMULATE, json={"draws": 2})
        assert answer.status_code == 200
        assert answer.json()["uncertainty"] is not None


#: the fitted noise of the plasma concentration, an additive SD in mM which
#: the band converts to the uM of its curve, and of the kidney, a log noise
PLASMA_NOISE = ObservationNoise(
    kind="combined", a=0.0002, b=0.1, unit="mM", group="Cve_hctz", fit="HCTZ_1"
)
KIDNEY_NOISE = ObservationNoise(kind="log", s=0.3, group="Cki", fit="HCTZ_1")


@pytest.fixture
def noisy(project: Project, monkeypatch: pytest.MonkeyPatch) -> ModelRegistry:
    """The registry of the model whose adopted fit estimated the noise of two curves."""
    fitted = FittedNoise(
        entries=(
            ("Hctz_plasma", "[Cve_hctz]", PLASMA_NOISE),
            ("Hctz_kidney", "[Cki_plasma_hctz]", KIDNEY_NOISE),
        )
    )
    monkeypatch.setattr(Project, "fitted_noise", lambda self: fitted)
    return ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=project, title="Hydrochlorothiazide")}
    )


def test_a_curve_of_a_fitted_error_model_carries_its_prediction_band(
    noisy: ModelRegistry, panel: Panel
) -> None:
    """The quantiles of the level of the mixture of the noise over the draws of a curve."""
    result = PanelRunner(noisy).run("hctz", panel, {}, {}, draws=4)
    band = result.uncertainty
    assert band is not None
    # the additive SD in the unit of its curve, uM
    plasma = band.noise["[Cve_hctz]"]
    assert plasma.a == pytest.approx(0.2, rel=1e-12)
    assert replace(plasma, a=0.2, unit=None) == replace(PLASMA_NOISE, a=0.2, unit=None)
    assert band.noise["[Cki_plasma_hctz]"] == KIDNEY_NOISE
    assert band.curves is not None
    low_level, high_level = (1 - band.level) / 2, (1 + band.level) / 2
    for curve, noise in band.noise.items():
        drawn = np.asarray(band.curves[curve], dtype=float)
        low, high = noise.prediction_band(drawn.T, (low_level, high_level))
        (one,) = band.prediction[curve]
        np.testing.assert_array_equal(one.low, low)
        np.testing.assert_array_equal(one.high, high)
        # it holds the band of the draws where its noise has members
        (draws,) = band.band[curve]
        finite = np.isfinite(low)
        assert np.all(np.asarray(one.low)[finite] <= np.asarray(draws.low)[finite])
        assert np.all(np.asarray(one.high)[finite] >= np.asarray(draws.high)[finite])
    # the payload of the answer, a time without a member is `null`
    payload = UncertaintyPayload.of(band)
    assert payload.noise["[Cve_hctz]"].model_dump() == plasma.to_dict()
    kidney = payload.prediction["[Cki_plasma_hctz]"][0]
    assert kidney.low[0] is None  # no plasma concentration before the dose


def test_a_model_without_a_fitted_error_model_has_no_prediction_band(
    runner: PanelRunner, panel: Panel
) -> None:
    band = runner.run("hctz", panel, {}, {}, draws=2).uncertainty
    assert band is not None
    assert (band.noise, band.prediction) == ({}, {})
    payload = UncertaintyPayload.of(band)
    assert (payload.noise, payload.prediction) == ({}, {})


def test_a_bundle_carries_the_noise_of_the_curves(
    noisy: ModelRegistry, panel: Panel
) -> None:
    """The page answers the prediction bands of the service from the noise of the recipe."""
    from sbmlsim.serve.export import CONTRACT, build_bundle

    bundle = build_bundle(noisy, "hctz")
    assert bundle.content["contract"] == CONTRACT == "panelbundle/8"
    answers = bundle.content["answers"][bundle.content["variant"]]["panels"]
    sample = answers[panel.id]["run"]["uncertainty"]
    plasma = sample["noise"]["[Cve_hctz]"]
    assert plasma["a"] == pytest.approx(0.2, rel=1e-12)
    assert {**plasma, "a": 0.2} == {**PLASMA_NOISE.to_dict(), "a": 0.2}
    assert sample["noise"]["[Cki_plasma_hctz]"] == KIDNEY_NOISE.to_dict()
    # a panel without an uncertainty carries none
    assert answers["renal_urine"]["run"]["uncertainty"] is None


def test_the_noise_of_an_observable_in_other_dimensions_is_left_out(
    project: Project, panel: Panel, caplog: pytest.LogCaptureFixture
) -> None:
    fitted = FittedNoise(
        entries=(("E", "[Cve_hctz]", replace(PLASMA_NOISE, unit="mmol")),),
        project="hctz",
    )
    entry = ModelEntry(id="hctz", project=project, title="H")
    model = PanelRunner(ModelRegistry({"hctz": entry})).model(entry, "default")
    with caplog.at_level(logging.WARNING):
        # every request of the panel resolves its noise, the warning is one
        for _ in range(3):
            assert panel_noise(fitted, model, panel) == {}
    assert (
        "The curve '[Cve_hctz]' of the panel 'renal_plasma' of the project 'hctz' "
        "has no prediction band" in caplog.text
    )
    assert caplog.text.count("has no prediction band") == 1


def test_an_ambiguous_observable_is_named_once_over_requests_and_bundles(
    project: Project,
    panel: Panel,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The service and its bundle resolve the noise of every panel again, not the warning."""
    from sbmlsim.serve.export import build_bundle

    other = replace(PLASMA_NOISE, group="Cve_hctz_2", fit="HCTZ_2")
    fitted = FittedNoise(
        entries=(
            ("Hctz_plasma", "[Cve_hctz]", PLASMA_NOISE),
            ("Hctz_iv", "[Cve_hctz]", other),
        )
    )
    monkeypatch.setattr(Project, "fitted_noise", lambda self: fitted)
    registry = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=project, title="H")}
    )
    runner = PanelRunner(registry)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            band = runner.run("hctz", panel, {}, {}, draws=2).uncertainty
            assert band is not None and "[Cve_hctz]" not in band.noise
        build_bundle(registry, "hctz")
    assert caplog.text.count("'[Cve_hctz]' is in the error groups") == 1


def test_the_hash_of_a_request_of_draws_covers_the_fitted_noise(
    noisy: ModelRegistry,
    project: Project,
    panel: Panel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The records give the noise, so an answer of other noise has another hash."""
    from sbmlsim.serve.app import _spec_hash
    from sbmlsim.serve.payload import SimulateRequest

    def spec_hash(registry: ModelRegistry, request: SimulateRequest) -> str:
        return _spec_hash(registry.entry("hctz"), panel, request, "sha", "default")

    drawn, plain = SimulateRequest(values={}, draws=2), SimulateRequest(values={})
    noisy_hashes = (spec_hash(noisy, drawn), spec_hash(noisy, plain))
    monkeypatch.undo()
    registry = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=project, title="H")}
    )
    assert noisy_hashes[0] != spec_hash(registry, drawn)
    # a request without draws answers no prediction band
    assert noisy_hashes[1] == spec_hash(registry, plain)


def test_records_which_cannot_be_read_give_no_noise(
    project: Project,
    panel: Panel,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The draws come from the SBML: a model of old records keeps its band of the draws."""

    def unreadable(self: Project) -> FittedNoise:
        raise ValueError("a record of an older version, rewrite it with migrate")

    monkeypatch.setattr(Project, "fitted_noise", unreadable)
    entry = ModelEntry(id="hctz", project=project, title="H")
    with caplog.at_level(logging.WARNING):
        band = (
            PanelRunner(ModelRegistry({"hctz": entry}))
            .run("hctz", panel, {}, {}, draws=2)
            .uncertainty
        )
        assert not entry.noise()
    assert band is not None and band.band and band.prediction == {}
    assert caplog.text.count("cannot be read") == 1
